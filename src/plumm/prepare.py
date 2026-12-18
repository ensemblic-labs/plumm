"""A solvated, parameterized system from a bare PDB (and SDF ligands).

from_pdb() takes the protein as a PDB file, with or without hydrogens, caps its chain termini (ACE, NME), protonates it
for a pH, adds the ligands (SDF files with their atoms already assigned), parameterizes the protein with an Amber force
field and the ligands with an Open Force Field (SMIRNOFF) force field, solvates it in a box of a chosen shape and
padding, and returns an inputs.Setup that runs with PLUMM like the one of a GROMACS or Amber input.

The ligands' partial charges are predicted with OpenFF NAGL (a graph neural network trained on AM1-BCC charges): no
quantum chemistry or conformer search runs.

Needs the optional dependencies pdbfixer, openmmforcefields, openff-toolkit, openff-nagl and rdkit (and propka for
ph_method="propka").
"""

from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit

from .inputs import Setup

__all__ = ["from_pdb", "cap_termini"]

# Water models by name: the Modeller's solvent model and the force field's water file (in the protein force field's
# directory).
WATER = {"tip3p": "tip3p", "tip3pfb": "tip3pfb", "spce": "spce", "tip4pew": "tip4pew", "opc": "opc"}
MODELLER_MODEL = {"tip3p": "tip3p", "tip3pfb": "tip3p", "spce": "spce", "tip4pew": "tip4pew", "opc": "tip4pew"}
BOX_SHAPES = ("cube", "dodecahedron", "octahedron")
DEFAULT_CHARGE_MODEL = "openff-gnn-am1bcc-1.0.0.pt"
DEFAULT_LIGAND_FORCEFIELD = "openff-2.2.1"
PEPTIDE_BOND = 0.2  # nm: a larger C-N distance between consecutive residues is a chain break
CYCLIC_PEPTIDE_BOND = 0.22  # nm: max C_last-N_first distance for head-to-tail cyclic auto-detection
METAL_COORDINATION_CUTOFF = 0.26  # nm (2.6 Å): coordination cutoff for Zn/Mg structural sites
DEFAULT_METAL_RESTRAINT_K = 1000.0  # kJ/mol/nm^2: harmonic coordination restraint spring constant

# Supported structural metal ions in keep_heterogens:
# residue name -> (element symbol, coordination cutoff nm, deprotonate coordinating CYS -> CYM, donor atom names).
_STRUCTURAL_METALS = {
    "ZN": ("Zn", METAL_COORDINATION_CUTOFF, True, ("SG", "ND1", "NE2", "OD1", "OD2", "OE1", "OE2")),
    "MG": ("Mg", METAL_COORDINATION_CUTOFF, False, ("ND1", "NE2", "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "O")),
    "CA": ("Ca", 0.28, False, ("ND1", "NE2", "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "O")),
}
SUPPORTED_HETEROGENS = tuple(sorted(_STRUCTURAL_METALS))


def _require(module, package=None):
    try:
        return __import__(module, fromlist=["_"])
    except ImportError as error:
        raise ImportError(f"{module} is required for plumm.from_pdb (conda install -c conda-forge "
                          f"{package or module})") from error


# ---------------------------------------------------------------------------------------------------------------
# Capping


def _place(a, b, c, length, angle, torsion):
    """The position of an atom D at `length` from C, with the angle B-C-D `angle` and the torsion A-B-C-D `torsion`
    (radians): the natural-extension reference frame."""
    bc = c-b
    bc /= np.linalg.norm(bc)
    n = np.cross(b-a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d = np.array([-length*np.cos(angle), length*np.sin(angle)*np.cos(torsion), length*np.sin(angle)*np.sin(torsion)])
    return c+d[0]*bc+d[1]*m+d[2]*n


def _torsion(a, b, c, d):
    """The torsion A-B-C-D in radians."""
    b0, b1, b2 = a-b, c-b, d-c
    b1 = b1/np.linalg.norm(b1)
    v, w = b0-(b0 @ b1)*b1, b2-(b2 @ b1)*b1
    return np.arctan2(np.cross(b1, v) @ w, v @ w)


def _atom(residue, name):
    return next((a for a in residue.atoms() if a.name == name), None)


def protein_chains(topology, positions):
    """Lists of consecutive amino-acid residues without a break: chains split where the C-N distance of neighbouring
    residues is not a peptide bond or where the chain ends."""
    x = np.array(positions.value_in_unit(unit.nanometer))
    residues = [r for r in topology.residues() if r.name in ("ACE", "NME") or (
        _atom(r, "N") is not None and _atom(r, "CA") is not None and _atom(r, "C") is not None)]
    segments, current = [], []
    for residue in residues:
        if current:
            previous = current[-1]
            same = previous.chain.index == residue.chain.index
            c, n = _atom(previous, "C"), _atom(residue, "N")
            bonded = same and c is not None and n is not None and np.linalg.norm(x[c.index]-x[n.index]) < PEPTIDE_BOND
            if not bonded:
                segments.append(current)
                current = []
        current.append(residue)
    if current:
        segments.append(current)
    return segments


def _normalize_heterogens(keep_heterogens):
    """Validate and normalize keep_heterogens into canonical uppercase residue names."""
    if isinstance(keep_heterogens, bool):
        raise TypeError("keep_heterogens must be a sequence of residue names, not bool")
    if not keep_heterogens:
        return ()
    items = (keep_heterogens,) if isinstance(keep_heterogens, str) else tuple(keep_heterogens)
    names = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"keep_heterogens entries must be non-empty residue name strings, got {item!r}")
        name = item.strip().upper()
        if name not in names:
            names.append(name)
    unsupported = [name for name in names if name not in _STRUCTURAL_METALS]
    if unsupported:
        raise NotImplementedError(
            f"keep_heterogens supports structural metal ions {SUPPORTED_HETEROGENS}, not {unsupported}; "
            "add other cofactors as SDF ligands"
        )
    return tuple(names)


def _normalize_metal_restraints(metal_restraints):
    """Resolve metal_restraints into a spring constant in kJ/mol/nm^2, or None if disabled."""
    if isinstance(metal_restraints, bool):
        return DEFAULT_METAL_RESTRAINT_K if metal_restraints else None
    if metal_restraints is None:
        return None
    k = float(metal_restraints)
    if not np.isfinite(k) or k < 0:
        raise ValueError("metal_restraints must be a boolean, None, or a finite non-negative spring constant")
    return k if k > 0 else None


def _cyclic_segment_mask(segments, positions, cyclic_chains=None):
    """Return a boolean list identifying which segments from protein_chains() are closed head-to-tail rings."""
    if isinstance(cyclic_chains, bool):
        if not cyclic_chains:
            return [False]*len(segments)
        for segment in segments:
            if len(segment) < 2 or segment[0].name == "ACE" or segment[-1].name == "NME":
                raise ValueError("cyclic_chains=True requires uncapped protein chains of at least 2 residues")
        chain_counts = {}
        for segment in segments:
            idx = segment[0].chain.index
            chain_counts[idx] = chain_counts.get(idx, 0)+1
        if any(count > 1 for count in chain_counts.values()):
            raise ValueError("cyclic_chains=True cannot close a chain that has a break")
        return [True]*len(segments)

    x = np.array(positions.value_in_unit(unit.nanometer))
    if cyclic_chains is None:
        flags = []
        for segment in segments:
            first, last = segment[0], segment[-1]
            c_last, n_first = _atom(last, "C"), _atom(first, "N")
            closed = (
                len(segment) >= 2
                and first.name != "ACE"
                and last.name != "NME"
                and c_last is not None
                and n_first is not None
                and np.linalg.norm(x[c_last.index]-x[n_first.index]) < CYCLIC_PEPTIDE_BOND
            )
            flags.append(closed)
        return flags

    items = (cyclic_chains,) if isinstance(cyclic_chains, (str, int)) else tuple(cyclic_chains)
    if not items:
        return [False]*len(segments)
    by_id = {}
    by_index = {}
    for seg_idx, segment in enumerate(segments):
        chain = segment[0].chain
        by_id.setdefault(chain.id, []).append(seg_idx)
        by_index.setdefault(chain.index, []).append(seg_idx)
    selected = set()
    for item in items:
        if isinstance(item, bool):
            raise TypeError("cyclic_chains entries must be chain ID strings or chain indices, not bool")
        if isinstance(item, str):
            matches = by_id.get(item)
        elif isinstance(item, (int, np.integer)):
            matches = by_index.get(int(item))
        else:
            raise TypeError(f"cyclic_chains entries must be chain ID strings or chain indices, got {item!r}")
        if not matches:
            raise ValueError(f"cyclic_chains entry {item!r} did not match any protein chain")
        if len(matches) > 1:
            raise ValueError(f"cyclic chain {item!r} has multiple segments (chain break or duplicate chain ID)")
        seg_idx = matches[0]
        segment = segments[seg_idx]
        if len(segment) < 2 or segment[0].name == "ACE" or segment[-1].name == "NME":
            raise ValueError(f"cyclic chain {item!r} must be an uncapped chain of at least 2 residues")
        selected.add(seg_idx)
    return [i in selected for i in range(len(segments))]


def _rebuild_protein_topology(topology, positions, *, cyclic_chains=None, cap=True):
    """Build (topology, positions, n_capped, n_cyclic), capping linear segments (if `cap`) and closing cyclic rings."""
    x = np.array(positions.value_in_unit(unit.nanometer))
    segments = protein_chains(topology, positions)
    cyclic_flags = _cyclic_segment_mask(segments, positions, cyclic_chains)
    if not cap and not any(cyclic_flags):
        return topology, positions, 0, 0
    additions = {}  # residue index -> ("before" | "after", residue name, [(atom name, element, position)])
    remove = []
    n_capped = 0
    n_cyclic = sum(cyclic_flags)
    for segment, is_cyclic in zip(segments, cyclic_flags):
        first, last = segment[0], segment[-1]
        if is_cyclic:
            # A closed peptide carbonyl C cannot carry OXT/OP3 once bonded to N_first.
            remove.extend(a for a in last.atoms() if a.name in ("OXT", "OP3"))
            continue
        if not cap:
            continue
        if first.name != "ACE":
            n, ca, c = (x[_atom(first, k).index] for k in ("N", "CA", "C"))
            # The ACE carbonyl C is trans-bonded to N; the torsion C(ace)-N-CA-C is phi of the first residue,
            # chosen as the common beta-region value -120 degrees.
            c_ace = _place(c, ca, n, 0.1335, np.radians(121.9), np.radians(-120.0))
            o_ace = _place(ca, n, c_ace, 0.1229, np.radians(122.5), np.radians(0.0))
            ch3 = _place(ca, n, c_ace, 0.1522, np.radians(116.2), np.radians(180.0))
            additions[first.index] = ("before", "ACE", [("CH3", "C", ch3), ("C", "C", c_ace), ("O", "O", o_ace)])
            n_capped += 1
        if last.name != "NME":
            n, ca, c = (x[_atom(last, k).index] for k in ("N", "CA", "C"))
            # The NME N is trans-bonded to C, in the plane of the carbonyl, opposite its O: psi = torsion(N, CA, C, O)+180.
            o = _atom(last, "O")
            psi = _torsion(n, ca, c, x[o.index])+np.pi if o is not None else np.radians(140.0)
            n_nme = _place(n, ca, c, 0.1335, np.radians(116.2), psi)
            ch3 = _place(ca, c, n_nme, 0.1449, np.radians(121.9), np.radians(180.0))
            additions[last.index] = ("after", "NME", [("N", "N", n_nme), ("C", "C", ch3)])  # OpenMM names the methyl C
            remove.extend(a for a in last.atoms() if a.name in ("OXT", "OP3"))
            n_capped += 1
    segment_of = {r.index: i for i, segment in enumerate(segments) for r in segment}
    removed = {a.index for a in remove}
    new = app.Topology()
    new.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    new_positions, chain, key = [], None, None
    atom_map = {}
    for residue in topology.residues():
        if (segment_of.get(residue.index), residue.chain.index) != key:  # a segment is a chain of its own
            key = (segment_of.get(residue.index), residue.chain.index)
            chain = new.addChain(residue.chain.id)
        if additions.get(residue.index, ("",))[0] == "before":
            _add_residue(new, chain, additions[residue.index][1], additions[residue.index][2], new_positions)
        new_residue = new.addResidue(residue.name, chain, residue.id, residue.insertionCode)
        for atom in residue.atoms():
            if atom.index not in removed:
                atom_map[atom.index] = new.addAtom(atom.name, atom.element, new_residue, atom.id)
                new_positions.append(x[atom.index])
        if additions.get(residue.index, ("",))[0] == "after":
            _add_residue(new, chain, additions[residue.index][1], additions[residue.index][2], new_positions)
    new.createStandardBonds()
    existing_bonds = {frozenset((a.index, b.index)) for a, b in new.bonds()}
    for bond in topology.bonds():
        a, b = bond[0].index, bond[1].index
        if a in atom_map and b in atom_map:
            na, nb = atom_map[a], atom_map[b]
            pair = frozenset((na.index, nb.index))
            if pair not in existing_bonds:
                new.addBond(na, nb, bond.type, bond.order)
                existing_bonds.add(pair)
    for segment, is_cyclic in zip(segments, cyclic_flags):
        if is_cyclic:
            c_last = atom_map[_atom(segment[-1], "C").index]
            n_first = atom_map[_atom(segment[0], "N").index]
            pair = frozenset((c_last.index, n_first.index))
            if pair not in existing_bonds:
                new.addBond(c_last, n_first)
                existing_bonds.add(pair)
    return new, np.array(new_positions)*unit.nanometer, n_capped, n_cyclic


def cap_termini(topology, positions, *, cyclic_chains=None):
    """(topology, positions) with ACE on the N-terminus and NME on the C-terminus of each linear protein segment: of
    each chain, and of each part between chain breaks. Closed head-to-tail cyclic segments (`||C_last - N_first|| < 0.22`
    nm, or selected via `cyclic_chains`) skip ACE/NME capping and receive an explicit C_last-N_first peptide bond.
    A segment that already starts with ACE or ends with NME is left as it is. The terminal OXT atom is removed, and
    the caps' hydrogens are left to the protonation.

    The caps' heavy atoms are built from the terminal residue's backbone, in a trans peptide bond. Their conformation
    (the torsion about the new bond) is a choice: minimize before dynamics.
    """
    new, new_positions, _, _ = _rebuild_protein_topology(topology, positions, cyclic_chains=cyclic_chains, cap=True)
    return new, new_positions


def _add_residue(topology, chain, name, atoms, positions):
    residue = topology.addResidue(name, chain)
    for atom_name, element, position in atoms:
        topology.addAtom(atom_name, app.Element.getBySymbol(element), residue)
        positions.append(position)


# ---------------------------------------------------------------------------------------------------------------
# Heterogens and metal coordination


def _extract_heterogens(topology, positions, keep_names, standard_residues):
    """Extract kept monoatomic metal heterogens before PDBFixer.removeHeterogens() strips heterogens."""
    if not keep_names:
        return []
    keep_set = set(keep_names)
    x = np.array(positions.value_in_unit(unit.nanometer))
    kept = []
    for residue in topology.residues():
        name = residue.name.strip().upper()
        if name in standard_residues or name not in keep_set:
            continue
        atoms = list(residue.atoms())
        if len(atoms) != 1:
            raise ValueError(f"kept heterogen {residue.name!r} must be a single-atom ion, found {len(atoms)} atoms")
        atom = atoms[0]
        kept.append((name, residue.chain.id, residue.id, residue.insertionCode, x[atom.index].copy()))
    return kept


def _append_heterogens(topology, positions, kept_heterogens):
    """Append retained structural metal ions in separate chains and return {residue.index: metal_name}."""
    if not kept_heterogens:
        return topology, positions, {}
    ion_top = app.Topology()
    ion_pos = []
    for name, chain_id, res_id, ins_code, pos_nm in kept_heterogens:
        symbol = _STRUCTURAL_METALS[name][0]
        chain = ion_top.addChain(chain_id)
        residue = ion_top.addResidue(name, chain, res_id, ins_code)
        ion_top.addAtom(name, app.Element.getBySymbol(symbol), residue)
        ion_pos.append(pos_nm)
    modeller = app.Modeller(topology, positions)
    start_idx = modeller.topology.getNumResidues()
    modeller.add(ion_top, np.array(ion_pos)*unit.nanometer)
    metal_indices = {
        start_idx+offset: name
        for offset, (name, _, _, _, _) in enumerate(kept_heterogens)
    }
    return modeller.topology, modeller.positions, metal_indices


def _disulfide_sulfurs(topology):
    """Set of SG atom indices participating in a disulfide bond."""
    bonded = set()
    for a, b in topology.bonds():
        if a.residue != b.residue and a.name == "SG" and b.name == "SG":
            bonded.add(a.index)
            bonded.add(b.index)
    return bonded


def _apply_metal_variants(topology, positions, metal_residue_indices, variants):
    """Assign CYM (via OpenMM's CYX variant on non-disulfide CYS) and HID/HIE to metal-coordinating residues.

    Returns (n_cym, n_his) counts of coordinated residues adjusted.
    """
    if not metal_residue_indices:
        return 0, 0
    x = np.array(positions.value_in_unit(unit.nanometer))
    disulfides = _disulfide_sulfurs(topology)
    residues = list(topology.residues())
    metals_cys = []
    metals_his = []
    for res_idx, metal_name in metal_residue_indices.items():
        _, cutoff, deprotonates_cys, _ = _STRUCTURAL_METALS[metal_name]
        metal_atom = next(residues[res_idx].atoms())
        pos = x[metal_atom.index]
        metals_his.append((pos, cutoff))
        if deprotonates_cys:
            metals_cys.append((pos, cutoff))

    n_cym = n_his = 0
    for residue in residues:
        if residue.index in metal_residue_indices:
            continue
        if residue.name == "CYS" and metals_cys:
            sg = _atom(residue, "SG")
            if sg is not None and sg.index not in disulfides:
                p_sg = x[sg.index]
                if any(np.linalg.norm(p_sg-m_pos) <= cutoff for m_pos, cutoff in metals_cys):
                    variants[residue.index] = "CYX"  # Without a disulfide bond, Amber matches CYM (-1 charge)
                    n_cym += 1
        elif residue.name == "HIS" and metals_his:
            nd1, ne2 = _atom(residue, "ND1"), _atom(residue, "NE2")
            if nd1 is None or ne2 is None:
                continue
            nd1_hits = [float(np.linalg.norm(x[nd1.index]-m_pos)) for m_pos, cutoff in metals_his
                        if np.linalg.norm(x[nd1.index]-m_pos) <= cutoff]
            ne2_hits = [float(np.linalg.norm(x[ne2.index]-m_pos)) for m_pos, cutoff in metals_his
                        if np.linalg.norm(x[ne2.index]-m_pos) <= cutoff]
            if nd1_hits or ne2_hits:
                # Protonate the non-coordinating nitrogen so the metal-bound nitrogen retains its lone pair.
                d_nd1 = min(nd1_hits) if nd1_hits else np.inf
                d_ne2 = min(ne2_hits) if ne2_hits else np.inf
                variants[residue.index] = "HIE" if d_nd1 <= d_ne2 else "HID"
                n_his += 1
    return n_cym, n_his


def _add_metal_restraints(system, topology, positions, metal_residue_indices, n_solute_residues, k):
    """Add harmonic coordination restraints between kept structural metals and coordinating protein donors."""
    if not metal_residue_indices or not k:
        return 0
    x = np.array(positions.value_in_unit(unit.nanometer))
    disulfides = _disulfide_sulfurs(topology)
    residues = list(topology.residues())
    restraints = mm.HarmonicBondForce()
    restraints.setUsesPeriodicBoundaryConditions(True)
    restraints.setName("metal_coordination_restraints")
    protein_residues = [
        r for r in residues[:n_solute_residues]
        if r.index not in metal_residue_indices and _atom(r, "CA") is not None
    ]
    for res_idx, metal_name in metal_residue_indices.items():
        _, cutoff, _, donors = _STRUCTURAL_METALS[metal_name]
        donor_set = set(donors)
        metal_atom = next(residues[res_idx].atoms())
        m_pos = x[metal_atom.index]
        for residue in protein_residues:
            if residue.name == "HIS":
                candidates = [a for a in (_atom(residue, "ND1"), _atom(residue, "NE2"))
                              if a is not None and a.name in donor_set]
                if not candidates:
                    continue
                best = min(candidates, key=lambda a: np.linalg.norm(x[a.index]-m_pos))
                dist = float(np.linalg.norm(x[best.index]-m_pos))
                if dist <= cutoff:
                    restraints.addBond(metal_atom.index, best.index, dist*unit.nanometer,
                                       k*unit.kilojoule_per_mole/unit.nanometer**2)
                continue
            for atom in residue.atoms():
                if atom.name not in donor_set:
                    continue
                if residue.name == "CYS" and atom.name == "SG" and atom.index in disulfides:
                    continue
                dist = float(np.linalg.norm(x[atom.index]-m_pos))
                if dist <= cutoff:
                    restraints.addBond(metal_atom.index, atom.index, dist*unit.nanometer,
                                       k*unit.kilojoule_per_mole/unit.nanometer**2)
    if restraints.getNumBonds():
        system.addForce(restraints)
    return restraints.getNumBonds()


# ---------------------------------------------------------------------------------------------------------------
# Protonation


def _propka_variants(topology, positions, ph):
    """Modeller.addHydrogens variants (one per residue) from PROPKA's pKa values at `ph`, for the residues that
    PROPKA finds to be off their standard protonation state: ASH, GLH, LYN and HIP."""
    propka = _require("propka.run", "propka")
    import tempfile
    sequential = topology.getNumChains() <= 26
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/"protein.pdb"
        with open(path, "w") as handle:
            app.PDBFile.writeFile(topology, positions, handle, keepIds=not sequential)
        container = propka.single(str(path), optargs=["--quiet"], write_pka=False)
    pka = {}
    for group in next(iter(container.conformations.values())).groups:
        pka[(group.atom.chain_id, group.atom.res_num, group.atom.res_name)] = group.pka_value
    variants = []
    for chain in topology.chains():
        chain_id = chr(ord("A")+chain.index) if sequential else chain.id
        for pos_in_chain, residue in enumerate(chain.residues()):
            variant = None
            if residue.name in ("ASP", "GLU", "LYS", "HIS"):
                if sequential:
                    value = pka.get((chain_id, pos_in_chain+1, residue.name))
                else:
                    try:
                        value = pka.get((chain_id, int(residue.id), residue.name))
                    except ValueError:
                        value = None
                if value is not None:
                    if residue.name == "ASP" and value > ph:
                        variant = "ASH"
                    elif residue.name == "GLU" and value > ph:
                        variant = "GLH"
                    elif residue.name == "LYS" and value < ph:
                        variant = "LYN"
                    elif residue.name == "HIS" and value > ph:
                        variant = "HIP"
            variants.append(variant)
    return variants


def _pick_his_tautomer(x, residue, bonded, acceptors):
    """Select HID or HIE for an unrestrained neutral HIS using OpenMM's hydrogen-bond donor check."""
    nd1, ne2 = _atom(residue, "ND1"), _atom(residue, "NE2")
    if nd1 is None or ne2 is None:
        raise ValueError(f"HIS residue ({residue.index}) is missing ND1 or NE2")

    def _estimate_h(atom):
        delta = np.zeros(3)
        for other in bonded[atom.index]:
            delta += x[atom.index]-x[other.index]
        norm = np.linalg.norm(delta)
        return x[atom.index]+0.1*(delta/norm if norm > 0 else np.array([1.0, 0.0, 0.0]))

    def _hbond(donor_pos, h_pos):
        dh = h_pos-donor_pos
        dh /= np.linalg.norm(dh)
        cos_limit = np.cos(np.radians(50.0))
        for acc in acceptors:
            if acc.residue == residue:
                continue
            acc_pos = x[acc.index]
            if np.linalg.norm(donor_pos-acc_pos) > 0.35:
                continue
            ha = acc_pos-h_pos
            ha_norm = np.linalg.norm(ha)
            if ha_norm > 0 and np.dot(dh, ha/ha_norm) > cos_limit:
                return True
        return False

    nd1_bonded = _hbond(x[nd1.index], _estimate_h(nd1))
    if nd1_bonded:
        return "HID"
    ne2_bonded = _hbond(x[ne2.index], _estimate_h(ne2))
    return "HIE" if ne2_bonded else "HID"


def _resolve_cyclic_first_variants(topology, positions, ph, variants):
    """Prevent Modeller.addHydrogens from adding N-terminal H2/H3 on closed head-to-tail cyclic chains.

    Modeller treats chain._residues[0] as N-terminal regardless of bonds; specifying an explicit internal
    [(name, parent), ...] hydrogen list overrides terminal selection while honoring `variants` and `ph`.
    """
    bonded = {atom.index: [] for atom in topology.atoms()}
    for a, b in topology.bonds():
        bonded[a.index].append(b)
        bonded[b.index].append(a)
    cyclic_first = []
    for chain in topology.chains():
        chain_residues = list(chain.residues())
        if len(chain_residues) < 2:
            continue
        first, last = chain_residues[0], chain_residues[-1]
        n_first, c_last = _atom(first, "N"), _atom(last, "C")
        if n_first is not None and c_last is not None and c_last in bonded[n_first.index]:
            cyclic_first.append(first)
    if not cyclic_first:
        return variants
    app.Modeller._loadStandardHydrogenDefinitions()
    x = np.array(positions.value_in_unit(unit.nanometer))
    acceptors = [atom for atom in topology.atoms() if atom.element in (app.Element.getBySymbol("O"),
                                                                        app.Element.getBySymbol("N"))]
    for first in cyclic_first:
        spec = app.Modeller._residueHydrogens.get(first.name)
        if spec is None or isinstance(variants[first.index], list):
            continue
        variant = variants[first.index]
        if variant is None:
            if first.name == "CYS":
                sg = _atom(first, "SG")
                if sg is not None and any(other.residue != first for other in bonded[sg.index]):
                    variant = "CYX"
            elif first.name == "HIS":
                variant = "HIP" if ph <= 6.5 else _pick_his_tautomer(x, first, bonded, acceptors)
        parent_names = {a.name for a in first.atoms() if a.element != app.Element.getBySymbol("H")}
        variants[first.index] = [
            (h.name, h.parent)
            for h in spec.hydrogens
            if (
                (variant is None and ph <= h.maxph)
                or (h.variants is None and ph <= h.maxph)
                or (h.variants is not None and variant in h.variants)
            )
            and (h.terminal is None or "-" in h.terminal)
            and h.parent in parent_names
        ]
    return variants


# ---------------------------------------------------------------------------------------------------------------
# Ligands


def load_ligands(paths, charge_model=DEFAULT_CHARGE_MODEL):
    """OpenFF Molecules from SDF files (every molecule of each), with NAGL partial charges and the files' coordinates
    as their one conformer. Atoms must already be complete, with hydrogens and a 3D conformer."""
    _require("rdkit", "rdkit")
    toolkit = _require("openff.toolkit", "openff-toolkit")
    nagl = _require("openff.toolkit.utils.nagl_wrapper", "openff-nagl")
    registry = toolkit.utils.toolkit_registry.ToolkitRegistry([toolkit.utils.RDKitToolkitWrapper(),
                                                               nagl.NAGLToolkitWrapper()])
    molecules = []
    for path in paths:
        loaded = toolkit.topology.Molecule.from_file(str(path), file_format="sdf", allow_undefined_stereo=True)
        loaded = loaded if isinstance(loaded, list) else [loaded]
        for molecule in loaded:
            if not molecule.n_conformers:
                raise ValueError(f"{path}: no 3D coordinates")
            molecule.assign_partial_charges(charge_model, toolkit_registry=registry)
            molecules.append(molecule)
    return molecules


# ---------------------------------------------------------------------------------------------------------------
# System


def from_pdb(pdb, ligands=(), *, ph=7.4, ph_method="simple", box_shape="dodecahedron", padding=1.0,
             ionic_strength=0.15, positive_ion="Na+", negative_ion="Cl-", cap=True, protein_forcefield="amber14",
             water_model="tip3p", ligand_forcefield=DEFAULT_LIGAND_FORCEFIELD, charge_model=DEFAULT_CHARGE_MODEL,
             add_missing_residues=False, keep_heterogens=(), metal_restraints=True, cyclic_chains=None,
             temperature=300.0, pressure=1.0, timestep=0.004, friction=1.0, cutoff=1.0, hydrogen_mass=3.0,
             ewald_tolerance=5e-4, barostat=True, barostat_interval=25, seed=None):
    """A Setup from a PDB (a protein, any chains) and SDF ligands, solvated and parameterized.

    pdb              the protein's PDB file. Waters and heterogens are removed unless listed in `keep_heterogens`;
                     hydrogens are removed and added again; missing heavy atoms of the residues are built;
                     non-standard residues become their standard parents. Missing residues (REMARK 465) are not built
                     unless add_missing_residues: the chain is broken there.
    ligands          SDF files (paths) with every atom assigned, hydrogens included, at their 3D positions in the
                     protein's frame; the file's molecules are all added.
    ph               the pH for the protonation states
    ph_method        "simple" (OpenMM's, from the residues' standard pKa values: the same for every residue of a type)
                     or "propka" (PROPKA's pKa values for ASP, GLU, LYS and HIS in their environment)
    box_shape        "dodecahedron" (rhombic), "octahedron" (truncated) or "cube"
    padding          nm between the solute and the box's edge, as GROMACS's editconf -d (the solute is at least
                     2*padding from its periodic images: Modeller's own padding is that distance)
    ionic_strength   mol/L of salt, with the ions that neutralize the system
    cap              ACE and NME on linear chain termini (and either side of a chain break); closed head-to-tail
                     cyclic chains are left uncapped and joined by an explicit C_last-N_first peptide bond.
    protein_forcefield, water_model  "amber14" or "amber19", and "tip3p", "tip3pfb", "spce", "tip4pew" or "opc"
    ligand_forcefield  an Open Force Field name for openmmforcefields (default openff-2.2.1: Sage 2.2.1)
    charge_model     the NAGL model (default openff-gnn-am1bcc-1.0.0.pt)
    keep_heterogens  structural metal ion residue names to retain from the PDB (supported: "ZN", "MG", "CA"; other
                     cofactors belong in `ligands` as SDF files). Coordinating CYS (SG within 0.26 nm of ZN) become
                     deprotonated CYM, and coordinating HIS (ND1/NE2 within cutoff) become HID/HIE with the metal-bound
                     nitrogen unprotonated.
    metal_restraints  True (default 1000 kJ/mol/nm^2), a spring constant in kJ/mol/nm^2, or False/None/0 to disable
                     harmonic coordination restraints between kept structural metals and coordinating protein donors.
    cyclic_chains    None (auto-detect closed chains with ||C_last - N_first|| < 0.22 nm), False/() to disable
                     cyclization, True for all protein chains, or chain IDs/indices to force head-to-tail closure.
    The remaining options set the Setup's dynamics (as in from_gromacs): PME at `cutoff` nm, constraints on bonds to
    hydrogen, a MonteCarloBarostat at `pressure` bar, LangevinMiddle at `temperature` and `friction`.

    The system is not minimized: call Setup.minimize() before dynamics.
    """
    if timestep >= 0.004 and (hydrogen_mass is None or hydrogen_mass <= 1.5):
        raise ValueError("A timestep of 4 fs or longer requires hydrogen mass repartitioning")
    if box_shape not in BOX_SHAPES:
        raise ValueError(f"box_shape must be one of {BOX_SHAPES}")
    if water_model not in WATER:
        raise ValueError(f"water_model must be one of {sorted(WATER)}")
    if ph_method not in ("simple", "propka"):
        raise ValueError("ph_method must be 'simple' or 'propka'")
    if protein_forcefield not in ("amber14", "amber19"):
        raise ValueError("protein_forcefield must be 'amber14' or 'amber19'")
    keep_names = _normalize_heterogens(keep_heterogens)
    restraint_k = _normalize_metal_restraints(metal_restraints)
    pdbfixer = _require("pdbfixer")
    notes = []

    # Protein: standard residues, heavy atoms
    fixer = pdbfixer.PDBFixer(filename=str(pdb))
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    standard_residues = (
        set(pdbfixer.pdbfixer.proteinResidues)
        | set(pdbfixer.pdbfixer.dnaResidues)
        | set(pdbfixer.pdbfixer.rnaResidues)
        | {"N", "UNK", "ACE", "NME", "HOH", "WAT", "DOD"}
    )
    kept_heterogens = _extract_heterogens(fixer.topology, fixer.positions, keep_names, standard_residues)
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    if not add_missing_residues:
        fixer.missingResidues = {}
    fixer.findMissingAtoms()
    if cap:
        fixer.missingTerminals = {}
    elif fixer.missingTerminals:
        segments = protein_chains(fixer.topology, fixer.positions)
        for segment, is_cyclic in zip(segments, _cyclic_segment_mask(segments, fixer.positions, cyclic_chains)):
            if is_cyclic:
                fixer.missingTerminals.pop(segment[-1], None)
    fixer.addMissingAtoms()
    topology, positions = fixer.topology, fixer.positions
    hydrogens = [a for a in topology.atoms() if a.element is not None and a.element.symbol == "H"]
    if hydrogens:
        modeller = app.Modeller(topology, positions)
        modeller.delete(hydrogens)
        topology, positions = modeller.topology, modeller.positions
    topology, positions, n_capped, n_cyclic = _rebuild_protein_topology(
        topology, positions, cyclic_chains=cyclic_chains, cap=cap
    )
    if n_capped:
        notes.append("termini capped with ACE and NME")
    if n_cyclic:
        notes.append(f"{n_cyclic} head-to-tail cyclic chain(s) closed")
    topology.createDisulfideBonds(positions)
    topology, positions, metal_residue_indices = _append_heterogens(topology, positions, kept_heterogens)
    if kept_heterogens:
        counts = {name: sum(1 for item in kept_heterogens if item[0] == name) for name in keep_names}
        summary = ", ".join(f"{count} {name}" for name, count in counts.items() if count)
        if summary:
            notes.append(f"kept structural ion(s): {summary}")

    # Protonation
    forcefield_files = [f"{protein_forcefield}-all.xml", f"{protein_forcefield}/{WATER[water_model]}.xml"]
    forcefield = app.ForceField(*forcefield_files)
    variants = _propka_variants(topology, positions, ph) if ph_method == "propka" else [None]*topology.getNumResidues()
    n_cym, n_his = _apply_metal_variants(topology, positions, metal_residue_indices, variants)
    if n_cym:
        notes.append(f"{n_cym} metal-coordinating CYS assigned CYM")
    if n_his:
        notes.append(f"{n_his} metal-coordinating HIS assigned HID/HIE")
    variants = _resolve_cyclic_first_variants(topology, positions, ph, variants)
    modeller = app.Modeller(topology, positions)
    modeller.addHydrogens(forcefield, pH=ph, variants=variants)
    notes.append(f"protonated for pH {ph} ({ph_method})")

    # Ligands
    ligand_paths = [ligands] if isinstance(ligands, (str, Path)) else list(ligands)
    if ligand_paths:
        molecules = load_ligands(ligand_paths, charge_model)
        generator = _require("openmmforcefields.generators", "openmmforcefields").SMIRNOFFTemplateGenerator(
            molecules=molecules, forcefield=ligand_forcefield)
        forcefield.registerTemplateGenerator(generator.generator)
        for index, molecule in enumerate(molecules):
            ligand = molecule.to_topology().to_openmm()
            for residue in ligand.residues():
                residue.name = f"L{index:02d}"
            modeller.add(ligand, molecule.conformers[0].to("nanometer").magnitude*unit.nanometer)
        notes.append(f"{len(molecules)} ligand(s): {ligand_forcefield}, charges {charge_model}")

    # Solvent
    n_solute_residues = modeller.topology.getNumResidues()
    modeller.addSolvent(forcefield, model=MODELLER_MODEL[water_model], padding=2*padding*unit.nanometer,
                        boxShape=box_shape, ionicStrength=ionic_strength*unit.molar, positiveIon=positive_ion,
                        negativeIon=negative_ion, neutralize=True)
    box = modeller.topology.getPeriodicBoxVectors()
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME,
                                     nonbondedCutoff=cutoff*unit.nanometer, constraints=app.HBonds, rigidWater=True,
                                     ewaldErrorTolerance=ewald_tolerance,
                                     hydrogenMass=hydrogen_mass*unit.amu if hydrogen_mass else None)
    if metal_residue_indices and restraint_k:
        n_restraints = _add_metal_restraints(
            system, modeller.topology, modeller.positions, metal_residue_indices, n_solute_residues, restraint_k
        )
        if n_restraints:
            notes.append(f"{n_restraints} metal-ligand coordination restraint(s) (k={restraint_k:g} kJ/mol/nm^2)")
    if barostat:
        system.addForce(mm.MonteCarloBarostat(pressure*unit.bar, temperature*unit.kelvin, barostat_interval))
    return Setup(modeller.topology, system, modeller.positions, box, None, temperature, timestep, friction,
                 pressure if barostat else None, None, seed, notes)
