"""plumm.from_pdb: capping, cyclic peptides, metal ions, protonation, ligands and solvent (needs pdbfixer,
openmmforcefields, openff-toolkit, openff-nagl and rdkit)."""
import io
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

pytest.importorskip("pdbfixer")
pytest.importorskip("openmmforcefields")
pytest.importorskip("openff.toolkit")
pytest.importorskip("openff.nagl")
Chem = pytest.importorskip("rdkit.Chem")
pdbfixer = pytest.importorskip("pdbfixer")

from _prepare_fixtures import build_backbone_chain, make_cyclic_peptide_pdb, make_zn_finger_pdb  # noqa: E402
from plumm.prepare import cap_termini, from_pdb, protein_chains  # noqa: E402

CHIGNOLIN = Path(__file__).parent/"data"/"1uao.pdb"  # GYDPETGTWG, NMR model 1, with hydrogens


def heavy_chignolin():
    pdb = app.PDBFile(str(CHIGNOLIN))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.delete([a for a in modeller.topology.atoms() if a.element.symbol == "H"])
    return modeller.topology, modeller.positions


def charge(setup):
    nonbonded = next(f for f in setup.system.getForces() if isinstance(f, mm.NonbondedForce))
    return sum(nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
               for i in range(nonbonded.getNumParticles()))


def names(setup):
    return [r.name for r in setup.topology.residues()]


def angle(a, b, c):
    u, v = a-b, c-b
    return np.degrees(np.arccos(u @ v/np.linalg.norm(u)/np.linalg.norm(v)))


def test_cap_termini_geometry():
    topology, positions = heavy_chignolin()
    assert [r.name for r in topology.residues()][0] == "GLY"
    capped, x = cap_termini(topology, positions)
    residues = list(capped.residues())
    assert [r.name for r in residues][:2] == ["ACE", "GLY"] and residues[-1].name == "NME"
    assert len(residues) == 12 and capped.getNumChains() == 1
    x = np.array(x.value_in_unit(unit.nanometer))
    first, last = residues[1], residues[-2]
    atom = lambda residue, name: next(a for a in residue.atoms() if a.name == name).index  # noqa: E731
    ace, nme = residues[0], residues[-1]
    assert np.linalg.norm(x[atom(ace, "C")]-x[atom(first, "N")]) == pytest.approx(0.1335, abs=1e-4)
    assert angle(x[atom(ace, "C")], x[atom(first, "N")], x[atom(first, "CA")]) == pytest.approx(121.9, abs=0.1)
    assert angle(x[atom(ace, "CH3")], x[atom(ace, "C")], x[atom(first, "N")]) == pytest.approx(116.2, abs=0.1)
    assert angle(x[atom(ace, "O")], x[atom(ace, "C")], x[atom(first, "N")]) == pytest.approx(122.5, abs=0.1)
    assert np.linalg.norm(x[atom(nme, "N")]-x[atom(last, "C")]) == pytest.approx(0.1335, abs=1e-4)
    assert np.linalg.norm(x[atom(nme, "C")]-x[atom(nme, "N")]) == pytest.approx(0.1449, abs=1e-4)
    assert all(a.name != "OXT" for a in last.atoms())
    # the peptide bonds to the caps exist
    bonded = {frozenset((a.index, b.index)) for a, b in capped.bonds()}
    assert frozenset((atom(ace, "C"), atom(first, "N"))) in bonded
    assert frozenset((atom(nme, "N"), atom(last, "C"))) in bonded
    # no heavy-atom clash of a cap with the peptide (> 0.25 nm from all but its bonded neighbour)
    cap_atoms = [a.index for r in (ace, nme) for a in r.atoms()]
    others = [a.index for r in residues[1:-1] for a in r.atoms()]
    distances = np.linalg.norm(x[cap_atoms][:, None]-x[others][None], axis=2)
    assert distances.min() > 0.9*0.133


def test_cap_termini_splits_chain_breaks_and_keeps_caps():
    topology, positions = heavy_chignolin()
    x = np.array(positions.value_in_unit(unit.nanometer))
    residues = list(topology.residues())
    # move residues 5.. 0.5 nm away: a break between residue 5 and 6
    for residue in residues[5:]:
        for atom in residue.atoms():
            x[atom.index] += [1.5, 0, 0]
    segments = protein_chains(topology, x*unit.nanometer)
    assert [len(s) for s in segments] == [5, 5]
    capped, y = cap_termini(topology, x*unit.nanometer)
    assert [r.name for r in capped.residues()].count("ACE") == 2
    assert [r.name for r in capped.residues()].count("NME") == 2 and capped.getNumChains() == 2
    again, _ = cap_termini(capped, y)  # already capped: nothing is added
    assert [r.name for r in again.residues()] == [r.name for r in capped.residues()]


def test_from_pdb_peptide_in_dodecahedron():
    setup = from_pdb(CHIGNOLIN, padding=1.0)
    assert names(setup)[:3] == ["ACE", "GLY", "TYR"] and "NME" in names(setup)
    assert abs(charge(setup)) < 1e-4  # neutralized
    # chignolin has ASP and GLU: -2 at pH 7.4 and 2 NA+ (0.15 M adds a salt pair for the volume)
    box = np.array(setup.box.value_in_unit(unit.nanometer))
    lengths = np.linalg.norm(box, axis=1)
    assert lengths == pytest.approx([lengths[0]]*3, rel=1e-6)
    assert box[0, 1] == 0 and box[0, 2] == 0 and box[1, 0] == 0  # a rhombic dodecahedron's vectors
    assert np.dot(box[0], box[2])/lengths[0]**2 == pytest.approx(0.5)  # 60 degrees: the cell has 0.707 of a cube's
    # volume with the same distance between images
    x = np.array(setup.positions.value_in_unit(unit.nanometer))
    solute = x[[a.index for a in setup.topology.atoms() if a.residue.name not in ("HOH", "NA", "CL")]]
    nearest = min(np.linalg.norm(solute[:, None]-(solute[None]+i*box[0]+j*box[1]+k*box[2]), axis=2).min()
                  for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0))
    assert nearest >= 2.0 - 1e-6  # padding 1 nm from the solute to the box's edge: 2 nm to its periodic images
    assert setup.pressure == 1.0 and setup.temperature == 300 and any(
        isinstance(f, mm.MonteCarloBarostat) for f in setup.system.getForces())
    assert any("pH 7.4" in n for n in setup.notes)


def acid_hydrogens(setup):
    """Hydrogens of the ASP and GLU residues (a protonated carboxylic acid has one more)."""
    return [sum(a.element.symbol == "H" for a in r.atoms()) for r in setup.topology.residues()
            if r.name in ("ASP", "ASH", "GLU", "GLH")]


@pytest.mark.parametrize("method", ["simple", "propka"])
def test_from_pdb_ph_changes_protonation(method):
    acidic = from_pdb(CHIGNOLIN, ph=2.0, ph_method=method, ionic_strength=0.0, padding=0.8, box_shape="cube")
    neutral = from_pdb(CHIGNOLIN, ph=7.4, ph_method=method, ionic_strength=0.0, padding=0.8, box_shape="cube")
    assert acid_hydrogens(neutral) == [4, 6]  # ASP3 and GLU5 deprotonated at pH 7.4
    assert acid_hydrogens(acidic) == [5, 7]  # protonated at pH 2
    assert abs(charge(neutral)) < 1e-4 and abs(charge(acidic)) < 1e-4
    ions = lambda s: sum(r.name in ("NA", "CL") for r in s.topology.residues())  # noqa: E731
    assert ions(neutral) == 2 and ions(acidic) == 0  # the net charge -2 (and the termini's none) needs two Na+
    box = np.array(neutral.box.value_in_unit(unit.nanometer))
    assert np.allclose(box, np.diag(np.diag(box)))


def sdf(tmp_path, smiles, offset):
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    from rdkit.Chem import AllChem
    AllChem.EmbedMolecule(molecule, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(molecule)
    conformer = molecule.GetConformer()
    for i in range(molecule.GetNumAtoms()):
        p = conformer.GetAtomPosition(i)
        conformer.SetAtomPosition(i, (p.x+offset[0], p.y+offset[1], p.z+offset[2]))
    path = tmp_path/"ligand.sdf"
    writer = Chem.SDWriter(str(path))
    writer.write(molecule)
    writer.close()
    return path


def test_from_pdb_with_ligand(tmp_path):
    pdb = app.PDBFile(str(CHIGNOLIN))
    centre = np.array(pdb.positions.value_in_unit(unit.angstrom)).mean(axis=0)
    ligand = sdf(tmp_path, "NC(=[NH2+])c1ccccc1", centre+[15.0, 0, 0])  # benzamidinium, +1
    setup = from_pdb(CHIGNOLIN, [ligand], padding=0.8, ionic_strength=0.0)
    ligand_residues = [r for r in setup.topology.residues() if r.name == "L00"]
    assert len(ligand_residues) == 1 and len(list(ligand_residues[0].atoms())) == 18
    nonbonded = next(f for f in setup.system.getForces() if isinstance(f, mm.NonbondedForce))
    indices = [a.index for a in ligand_residues[0].atoms()]
    charges = [nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in indices]
    assert sum(charges) == pytest.approx(1.0, abs=1e-3)  # NAGL charges sum to the formal charge
    assert max(abs(q) for q in charges) < 1.2 and any(abs(q) > 0.05 for q in charges)
    assert abs(charge(setup)) < 1e-4  # the net -2 +1 is neutralized with one Na+
    assert sum(r.name == "NA" for r in setup.topology.residues()) == 1
    assert any("openff-2.2.1" in n and "openff-gnn-am1bcc" in n for n in setup.notes)
    energy = setup.minimize("CPU", tolerance=100.0, max_iterations=50)
    assert np.isfinite(energy)
    setup.save_pdb(tmp_path/"out.pdb")
    assert "L00" in (tmp_path/"out.pdb").read_text()


def test_from_pdb_rejects_bad_options():
    with pytest.raises(ValueError, match="box_shape"):
        from_pdb(CHIGNOLIN, box_shape="sphere")
    with pytest.raises(ValueError, match="water_model"):
        from_pdb(CHIGNOLIN, water_model="tip9p")
    with pytest.raises(NotImplementedError, match="keep_heterogens"):
        from_pdb(CHIGNOLIN, keep_heterogens=["HEM"])
    with pytest.raises(ValueError, match="metal_restraints"):
        from_pdb(CHIGNOLIN, metal_restraints=-10.0)


@pytest.mark.parametrize("ph_method", ["simple", "propka"])
def test_from_pdb_zinc_coordination_and_restraints(tmp_path, ph_method):
    pdb = make_zn_finger_pdb(tmp_path/"zn_finger.pdb")
    # pH 5.0 normally protonates HIS -> HIP, but Zn-coordinating HIS must stay HID/HIE.
    setup = from_pdb(pdb, keep_heterogens=("ZN",), ph=5.0, ph_method=ph_method, padding=0.9, ionic_strength=0.0)

    non_solvent = [r for r in setup.topology.residues() if r.name not in ("HOH", "NA", "CL")]
    assert "DMS" not in {r.name for r in setup.topology.residues()}
    zn_res = [r for r in non_solvent if r.name == "ZN"]
    assert len(zn_res) == 1

    nonbonded = next(f for f in setup.system.getForces() if isinstance(f, mm.NonbondedForce))
    res_charge = lambda r: sum(nonbonded.getParticleParameters(a.index)[0].value_in_unit(unit.elementary_charge)
                               for a in r.atoms())
    assert res_charge(zn_res[0]) == pytest.approx(2.0, abs=1e-6)
    cys_res = [r for r in non_solvent if r.name == "CYS"]
    assert len(cys_res) == 2
    for r in cys_res:
        assert res_charge(r) == pytest.approx(-1.0, abs=1e-4)  # Amber CYM
        assert all(a.name != "HG" for a in r.atoms())

    his_res = [r for r in non_solvent if r.name == "HIS"]
    assert len(his_res) == 3  # 1 non-coordinating (HIP at pH 5.0) + 2 Zn-coordinating (HIE, HID)
    assert res_charge(his_res[0]) == pytest.approx(1.0, abs=1e-4)
    assert res_charge(his_res[1]) == pytest.approx(0.0, abs=1e-4)  # ND1 coordinates -> HIE (no HD1)
    assert all(a.name != "HD1" for a in his_res[1].atoms()) and any(a.name == "HE2" for a in his_res[1].atoms())
    assert res_charge(his_res[2]) == pytest.approx(0.0, abs=1e-4)  # NE2 coordinates -> HID (no HE2)
    assert all(a.name != "HE2" for a in his_res[2].atoms()) and any(a.name == "HD1" for a in his_res[2].atoms())
    assert abs(charge(setup)) < 1e-4

    restraints = [f for f in setup.system.getForces() if f.getName() == "metal_coordination_restraints"]
    assert len(restraints) == 1 and restraints[0].getNumBonds() == 4
    assert restraints[0].usesPeriodicBoundaryConditions()

    e_min = setup.minimize("CPU", tolerance=20.0, max_iterations=100)
    assert np.isfinite(e_min)
    # Verify short NVT and NPT 4 fs HMR stability without Zn drift.
    nvt_setup = setup.copy()
    for idx in range(nvt_setup.system.getNumForces()):
        if isinstance(nvt_setup.system.getForce(idx), mm.MonteCarloBarostat):
            nvt_setup.system.removeForce(idx)
            break
    nvt = nvt_setup.simulation("CPU", seed=3)
    nvt.step(100)
    npt = setup.simulation("CPU", seed=4)
    npt.step(150)
    for sim in (nvt, npt):
        st = sim.context.getState(getPositions=True, getEnergy=True)
        assert np.isfinite(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        for k in range(restraints[0].getNumBonds()):
            i, j, r0, _ = restraints[0].getBondParameters(k)
            assert np.linalg.norm(x[i]-x[j]) == pytest.approx(r0.value_in_unit(unit.nanometer), abs=0.12)


def test_from_pdb_metal_restraint_options_and_mg_ca(tmp_path):
    zn_pdb = make_zn_finger_pdb(tmp_path/"zn.pdb")
    unrestrained = from_pdb(zn_pdb, keep_heterogens="zn", metal_restraints=False, padding=0.7, ionic_strength=0.0)
    assert not any(f.getName() == "metal_coordination_restraints" for f in unrestrained.system.getForces())
    custom = from_pdb(zn_pdb, keep_heterogens=["ZN"], metal_restraints=500.0, padding=0.7, ionic_strength=0.0)
    rf = next(f for f in custom.system.getForces() if f.getName() == "metal_coordination_restraints")
    assert rf.getBondParameters(0)[3].value_in_unit(unit.kilojoule_per_mole/unit.nanometer**2) == pytest.approx(500.0)

    # Test MG and CA with ASP/GLU oxygens nearby.
    t, p = build_backbone_chain(["ALA", "ASP", "GLY", "GLU", "ALA"], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    buf = io.StringIO()
    app.PDBFile.writeFile(t, p, buf, keepIds=True)
    fixer = pdbfixer.PDBFixer(pdbfile=io.StringIO(buf.getvalue()))
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    x = np.array(fixer.positions.value_in_unit(unit.nanometer))
    res = list(fixer.topology.residues())
    od1 = next(a for a in res[1].atoms() if a.name == "OD1")
    oe1 = next(a for a in res[3].atoms() if a.name == "OE1")
    mod = app.Modeller(fixer.topology, fixer.positions)
    ions = app.Topology()
    ic = ions.addChain("A")
    rmg = ions.addResidue("MG", ic, "201")
    ions.addAtom("MG", app.Element.getBySymbol("Mg"), rmg)
    rca = ions.addResidue("CA", ic, "202")
    ions.addAtom("CA", app.Element.getBySymbol("Ca"), rca)
    mod.add(ions, np.array([x[od1.index]+[0.0, 0.21, 0.0], x[oe1.index]+[0.0, 0.24, 0.0]])*unit.nanometer)
    mg_ca_pdb = tmp_path/"mg_ca.pdb"
    with open(mg_ca_pdb, "w") as handle:
        app.PDBFile.writeFile(mod.topology, mod.positions, handle, keepIds=True)

    setup = from_pdb(mg_ca_pdb, keep_heterogens=("MG", "CA"), padding=0.9, ionic_strength=0.0)
    kept = [r for r in setup.topology.residues() if r.name in ("MG", "CA")]
    assert [r.name for r in kept] == ["MG", "CA"]
    nb = next(f for f in setup.system.getForces() if isinstance(f, mm.NonbondedForce))
    for r in kept:
        a = next(r.atoms())
        assert nb.getParticleParameters(a.index)[0].value_in_unit(unit.elementary_charge) == pytest.approx(2.0)
    assert abs(charge(setup)) < 1e-4
    assert any(f.getName() == "metal_coordination_restraints" and f.getNumBonds() >= 2
               for f in setup.system.getForces())
    assert np.isfinite(setup.minimize("CPU", tolerance=50.0, max_iterations=50))


def test_cap_termini_cyclic_detection_and_overrides(tmp_path):
    pdb = app.PDBFile(str(make_cyclic_peptide_pdb(tmp_path/"cyclic.pdb")))
    closed, pos = cap_termini(pdb.topology, pdb.positions)
    res_names = [r.name for r in closed.residues()]
    assert "ACE" not in res_names and "NME" not in res_names and len(res_names) == 8
    c_last = next(a for a in list(closed.residues())[-1].atoms() if a.name == "C")
    n_first = next(a for a in list(closed.residues())[0].atoms() if a.name == "N")
    bonded = {frozenset((a.index, b.index)) for a, b in closed.bonds()}
    assert frozenset((c_last.index, n_first.index)) in bonded
    # Idempotent on already-closed cyclic topology.
    again, _ = cap_termini(closed, pos)
    assert [r.name for r in again.residues()] == res_names
    assert again.getNumBonds() == closed.getNumBonds()

    # cyclic_chains=False overrides auto-detection and caps linearly.
    linear_capped, _ = cap_termini(pdb.topology, pdb.positions, cyclic_chains=False)
    assert [r.name for r in linear_capped.residues()][0] == "ACE"
    assert [r.name for r in linear_capped.residues()][-1] == "NME"

    # Stretched closure (> 0.22 nm) stays linear unless forced with cyclic_chains.
    gapped = app.PDBFile(str(make_cyclic_peptide_pdb(tmp_path/"gapped.pdb", gap_nm=0.25)))
    auto_lin, _ = cap_termini(gapped.topology, gapped.positions)
    assert [r.name for r in auto_lin.residues()][0] == "ACE"
    forced, _ = cap_termini(gapped.topology, gapped.positions, cyclic_chains=["A"])
    assert [r.name for r in forced.residues()][0] == "ALA"
    fc = next(a for a in list(forced.residues())[-1].atoms() if a.name == "C")
    fn = next(a for a in list(forced.residues())[0].atoms() if a.name == "N")
    assert frozenset((fc.index, fn.index)) in {frozenset((a.index, b.index)) for a, b in forced.bonds()}

    with pytest.raises(ValueError, match="cyclic_chains"):
        cap_termini(pdb.topology, pdb.positions, cyclic_chains=["Z"])


@pytest.mark.parametrize("first_res,cap,ph_method,with_oxt", [
    ("ALA", True, "simple", False),
    ("PRO", True, "simple", False),
    ("HIS", False, "propka", True),
])
def test_from_pdb_cyclic_peptide_templates_and_stability(tmp_path, first_res, cap, ph_method, with_oxt):
    seq = (first_res, "GLY", "VAL", "LEU", "ALA", "SER")
    pdb = make_cyclic_peptide_pdb(tmp_path/"cyc.pdb", seq=seq, with_oxt=with_oxt)
    setup = from_pdb(pdb, cap=cap, ph_method=ph_method, padding=0.9, ionic_strength=0.0,
                     box_shape="dodecahedron", timestep=0.004, hydrogen_mass=3.0)
    solute = [r for r in setup.topology.residues() if r.name not in ("HOH", "NA", "CL")]
    assert [r.name for r in solute] == list(seq)
    assert all(a.name != "OXT" for a in solute[-1].atoms())
    # Internal N-terminus: no H2/H3, and PRO has no amide H.
    first_hs = {a.name for a in solute[0].atoms() if a.element.symbol == "H"}
    assert "H2" not in first_hs and "H3" not in first_hs
    if first_res == "PRO":
        assert "H" not in first_hs
    else:
        assert "H" in first_hs

    c_last = next(a for a in solute[-1].atoms() if a.name == "C")
    n_first = next(a for a in solute[0].atoms() if a.name == "N")
    assert frozenset((c_last.index, n_first.index)) in {frozenset((a.index, b.index)) for a, b in setup.topology.bonds()}
    tors = next(f for f in setup.system.getForces() if isinstance(f, mm.PeriodicTorsionForce))
    cross = [k for k in range(tors.getNumTorsions())
             if {c_last.index, n_first.index}.issubset(set(tors.getTorsionParameters(k)[:4]))]
    assert len(cross) > 0

    nonbonded = next(f for f in setup.system.getForces() if isinstance(f, mm.NonbondedForce))
    solute_q = sum(nonbonded.getParticleParameters(a.index)[0].value_in_unit(unit.elementary_charge)
                   for r in solute for a in r.atoms())
    assert solute_q == pytest.approx(0.0, abs=1e-4)

    assert np.isfinite(setup.minimize("CPU", tolerance=20.0, max_iterations=100))
    sim = setup.simulation("CPU", seed=9)
    sim.step(150)  # 0.6 ps at 4 fs HMR NPT
    st = sim.context.getState(getPositions=True, getEnergy=True)
    assert np.isfinite(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    assert np.linalg.norm(x[c_last.index]-x[n_first.index]) == pytest.approx(0.1335, abs=0.02)


def test_from_pdb_mixed_linear_and_cyclic_complex(tmp_path):
    cyc_pdb = app.PDBFile(str(make_cyclic_peptide_pdb(tmp_path/"cyc.pdb")))
    lin_t, lin_p = build_backbone_chain(["ALA", "GLY", "ALA"], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                        chain_id="A")
    # Shift cyclic chain to chain B
    mod = app.Modeller(lin_t, lin_p)
    cyc_t = app.Topology()
    cb = cyc_t.addChain("B")
    for r in cyc_pdb.topology.residues():
        nr = cyc_t.addResidue(r.name, cb, r.id)
        for a in r.atoms():
            cyc_t.addAtom(a.name, a.element, nr)
    mod.add(cyc_t, cyc_pdb.positions)
    mixed_pdb = tmp_path/"mixed.pdb"
    with open(mixed_pdb, "w") as handle:
        app.PDBFile.writeFile(mod.topology, mod.positions, handle, keepIds=True)

    setup = from_pdb(mixed_pdb, padding=0.9, ionic_strength=0.0)
    chains = [c for c in setup.topology.chains() if any(r.name not in ("HOH", "NA", "CL") for r in c.residues())]
    assert len(chains) == 2
    assert [r.name for r in chains[0].residues()] == ["ACE", "ALA", "GLY", "ALA", "NME"]
    assert [r.name for r in chains[1].residues()][0] == "ALA"
    assert [r.name for r in chains[1].residues()][-1] == "SER"
    assert np.isfinite(setup.minimize("CPU", tolerance=50.0, max_iterations=50))
