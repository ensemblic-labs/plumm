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


def cap_termini(topology, positions):
    """(topology, positions) with ACE on the N-terminus and NME on the C-terminus of each protein segment: of each
    chain, and of each part between chain breaks. A segment that already starts with ACE or ends with NME is left as
    it is. The terminal OXT atom is removed, and the caps' hydrogens are left to the protonation.

    The caps' heavy atoms are built from the terminal residue's backbone, in a trans peptide bond. Their conformation
    (the torsion about the new bond) is a choice: minimize before dynamics.
    """
    x = np.array(positions.value_in_unit(unit.nanometer))
    segments = protein_chains(topology, positions)
    additions = {}  # residue index -> ("before" | "after", residue name, [(atom name, element, position)])
    remove = []
    for segment in segments:
        first, last = segment[0], segment[-1]
        if first.name != "ACE":
            n, ca, c = (x[_atom(first, k).index] for k in ("N", "CA", "C"))
            # The ACE carbonyl C is trans-bonded to N; the torsion C(ace)-N-CA-C is phi of the first residue,
            # chosen as the common beta-region value -120 degrees.
            c_ace = _place(c, ca, n, 0.1335, np.radians(121.9), np.radians(-120.0))
            o_ace = _place(ca, n, c_ace, 0.1229, np.radians(122.5), np.radians(0.0))
            ch3 = _place(ca, n, c_ace, 0.1522, np.radians(116.2), np.radians(180.0))
            additions[first.index] = ("before", "ACE", [("CH3", "C", ch3), ("C", "C", c_ace), ("O", "O", o_ace)])
        if last.name != "NME":
            n, ca, c = (x[_atom(last, k).index] for k in ("N", "CA", "C"))
            # The NME N is trans-bonded to C, in the plane of the carbonyl, opposite its O: psi = torsion(N, CA, C, O)+180.
            o = _atom(last, "O")
            psi = _torsion(n, ca, c, x[o.index])+np.pi if o is not None else np.radians(140.0)
            n_nme = _place(n, ca, c, 0.1335, np.radians(116.2), psi)
            ch3 = _place(ca, c, n_nme, 0.1449, np.radians(121.9), np.radians(180.0))
            additions[last.index] = ("after", "NME", [("N", "N", n_nme), ("C", "C", ch3)])  # OpenMM names the methyl C
            remove.extend(a for a in last.atoms() if a.name in ("OXT", "OP3"))
    segment_of = {r.index: i for i, segment in enumerate(segments) for r in segment}
    removed = {a.index for a in remove}
    new = app.Topology()
    new.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    new_positions, chain, key = [], None, None
    for residue in topology.residues():
        if (segment_of.get(residue.index), residue.chain.index) != key:  # a segment is a chain of its own
            key = (segment_of.get(residue.index), residue.chain.index)
            chain = new.addChain()
        if additions.get(residue.index, ("",))[0] == "before":
            _add_residue(new, chain, additions[residue.index][1], additions[residue.index][2], new_positions)
        new_residue = new.addResidue(residue.name, chain, residue.id, residue.insertionCode)
        for atom in residue.atoms():
            if atom.index not in removed:
                new.addAtom(atom.name, atom.element, new_residue, atom.id)
                new_positions.append(x[atom.index])
        if additions.get(residue.index, ("",))[0] == "after":
            _add_residue(new, chain, additions[residue.index][1], additions[residue.index][2], new_positions)
    new.createStandardBonds()
    return new, np.array(new_positions)*unit.nanometer


def _add_residue(topology, chain, name, atoms, positions):
    residue = topology.addResidue(name, chain)
    for atom_name, element, position in atoms:
        topology.addAtom(atom_name, app.Element.getBySymbol(element), residue)
        positions.append(position)


# ---------------------------------------------------------------------------------------------------------------
# Protonation


def _propka_variants(topology, positions, ph):
    """Modeller.addHydrogens variants (one per residue) from PROPKA's pKa values at `ph`, for the residues that
    PROPKA finds to be off their standard protonation state: ASH, GLH, LYN and HIP."""
    propka = _require("propka.run", "propka")
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/"protein.pdb"
        with open(path, "w") as handle:
            app.PDBFile.writeFile(topology, positions, handle, keepIds=True)
        container = propka.single(str(path), optargs=["--quiet"], write_pka=False)
    pka = {}
    for group in next(iter(container.conformations.values())).groups:
        pka[(group.atom.chain_id, group.atom.res_num, group.atom.res_name)] = group.pka_value
    variants = []
    for residue in topology.residues():
        key = (residue.chain.id, int(residue.id), residue.name)
        value = pka.get(key)
        variant = None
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
             add_missing_residues=False, keep_heterogens=(), temperature=300.0, pressure=1.0, timestep=0.004,
             friction=1.0, cutoff=1.0, hydrogen_mass=3.0, ewald_tolerance=5e-4, barostat=True,
             barostat_interval=25, seed=None):
    """A Setup from a PDB (a protein, any chains) and SDF ligands, solvated and parameterized.

    pdb              the protein's PDB file. Waters and heterogens are removed (keep_heterogens is reserved and raises
                     NotImplementedError: add a cofactor as an SDF ligand); hydrogens are removed and added again; missing
                     heavy atoms of the residues are built; non-standard residues become their standard parents.
                     Missing residues (REMARK 465) are not built unless add_missing_residues: the chain is broken there.
    ligands          SDF files (paths) with every atom assigned, hydrogens included, at their 3D positions in the
                     protein's frame; the file's molecules are all added.
    ph               the pH for the protonation states
    ph_method        "simple" (OpenMM's, from the residues' standard pKa values: the same for every residue of a type)
                     or "propka" (PROPKA's pKa values for ASP, GLU, LYS and HIS in their environment)
    box_shape        "dodecahedron" (rhombic), "octahedron" (truncated) or "cube"
    padding          nm between the solute and the box's edge, as GROMACS's editconf -d (the solute is at least
                     2*padding from its periodic images: Modeller's own padding is that distance)
    ionic_strength   mol/L of salt, with the ions that neutralize the system
    cap              ACE and NME on the chain termini (and either side of a chain break)
    protein_forcefield, water_model  "amber14" or "amber19", and "tip3p", "tip3pfb", "spce", "tip4pew" or "opc"
    ligand_forcefield  an Open Force Field name for openmmforcefields (default openff-2.2.1: Sage 2.2.1)
    charge_model     the NAGL model (default openff-gnn-am1bcc-1.0.0.pt)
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
    if keep_heterogens:
        raise NotImplementedError("keep_heterogens is not implemented; add a cofactor as an SDF ligand")
    pdbfixer = _require("pdbfixer")
    notes = []

    # Protein: standard residues, heavy atoms
    fixer = pdbfixer.PDBFixer(filename=str(pdb))
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    if not add_missing_residues:
        fixer.missingResidues = {}
    fixer.findMissingAtoms()
    if cap:
        fixer.missingTerminals = {}
    fixer.addMissingAtoms()
    topology, positions = fixer.topology, fixer.positions
    hydrogens = [a for a in topology.atoms() if a.element is not None and a.element.symbol == "H"]
    if hydrogens:
        modeller = app.Modeller(topology, positions)
        modeller.delete(hydrogens)
        topology, positions = modeller.topology, modeller.positions
    if cap:
        topology, positions = cap_termini(topology, positions)
        notes.append("termini capped with ACE and NME")
    topology.createDisulfideBonds(positions)

    # Protonation
    forcefield_files = [f"{protein_forcefield}-all.xml", f"{protein_forcefield}/{WATER[water_model]}.xml"]
    forcefield = app.ForceField(*forcefield_files)
    variants = _propka_variants(topology, positions, ph) if ph_method == "propka" else None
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
    modeller.addSolvent(forcefield, model=MODELLER_MODEL[water_model], padding=2*padding*unit.nanometer,
                        boxShape=box_shape, ionicStrength=ionic_strength*unit.molar, positiveIon=positive_ion,
                        negativeIon=negative_ion, neutralize=True)
    box = modeller.topology.getPeriodicBoxVectors()
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME,
                                     nonbondedCutoff=cutoff*unit.nanometer, constraints=app.HBonds, rigidWater=True,
                                     ewaldErrorTolerance=ewald_tolerance,
                                     hydrogenMass=hydrogen_mass*unit.amu if hydrogen_mass else None)
    if barostat:
        system.addForce(mm.MonteCarloBarostat(pressure*unit.bar, temperature*unit.kelvin, barostat_interval))
    return Setup(modeller.topology, system, modeller.positions, box, None, temperature, timestep, friction,
                 pressure if barostat else None, None, seed, notes)
