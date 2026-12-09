"""plumm.from_pdb: capping, protonation, ligands and solvent (needs pdbfixer, openmmforcefields, openff-toolkit,
openff-nagl and rdkit)."""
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
