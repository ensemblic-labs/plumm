"""Shared synthetic PDB builders for prepare and ACEMD parity tests (requires pdbfixer and openmm)."""
import io
import math

import numpy as np
import openmm as mm
from openmm import app, unit

from plumm.prepare import _place


def build_backbone_chain(seq, origin, x_dir, y_dir, chain_id="A", phi=-60.0, psi=-45.0):
    """Build heavy backbone atoms (N, CA, C, O) for a polypeptide chain with standard internal geometry."""
    u = np.asarray(x_dir, dtype=float)
    u /= np.linalg.norm(u)
    v = np.asarray(y_dir, dtype=float)
    v -= np.dot(v, u)*u
    v /= np.linalg.norm(v)
    top = app.Topology()
    chain = top.addChain(chain_id)
    pos = []
    n0 = np.asarray(origin, dtype=float)
    ca0 = n0+0.1458*u
    c0 = ca0+0.1525*(math.cos(math.radians(69.0))*u+math.sin(math.radians(69.0))*v)
    prev = None
    for idx, resname in enumerate(seq):
        residue = top.addResidue(resname, chain, str(idx+1))
        if idx == 0:
            n, ca, c = n0, ca0, c0
        else:
            pn, pca, pc = prev
            n = _place(pn, pca, pc, 0.1335, math.radians(116.2), math.radians(psi))
            ca = _place(pca, pc, n, 0.1458, math.radians(121.9), math.radians(180.0))
            c = _place(pc, n, ca, 0.1525, math.radians(111.0), math.radians(phi))
        o = _place(n, ca, c, 0.1229, math.radians(120.8), math.radians(psi+180.0))
        for aname, xyz, elem in (("N", n, "N"), ("CA", ca, "C"), ("C", c, "C"), ("O", o, "O")):
            top.addAtom(aname, app.Element.getBySymbol(elem), residue)
            pos.append(xyz)
        prev = (n, ca, c)
    return top, np.array(pos)*unit.nanometer


def make_zn_finger_pdb(path):
    """Write a clash-free two-chain Cys2His2 Zn(II) complex PDB with dummy HOH and DMS heterogens."""
    import pdbfixer

    t_a, p_a = build_backbone_chain(["ALA", "CYS", "GLY", "GLY", "CYS", "ALA"],
                                    [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], chain_id="A")
    t_b, p_b = build_backbone_chain(["HIS", "HIS", "GLY", "GLY", "HIS", "ALA"],
                                    [0.0, 0.65, 0.35], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], chain_id="B")
    mod = app.Modeller(t_a, p_a)
    mod.add(t_b, p_b)
    buf = io.StringIO()
    app.PDBFile.writeFile(mod.topology, mod.positions, buf, keepIds=True)
    fixer = pdbfixer.PDBFixer(pdbfile=io.StringIO(buf.getvalue()))
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    pos = np.array(fixer.positions.value_in_unit(unit.nanometer))
    res = list(fixer.topology.residues())
    sg1 = next(a for a in res[1].atoms() if a.name == "SG")
    sg4 = next(a for a in res[4].atoms() if a.name == "SG")
    nd1 = next(a for a in res[7].atoms() if a.name == "ND1")
    ne2 = next(a for a in res[10].atoms() if a.name == "NE2")
    zn_pos = np.mean([pos[sg1.index], pos[sg4.index], pos[nd1.index], pos[ne2.index]], axis=0)

    # Relax the heavy-atom complex around ZN so CYS/HIS donor distances lie cleanly inside 0.26 nm.
    m2 = app.Modeller(fixer.topology, fixer.positions)
    zt = app.Topology()
    zc = zt.addChain("A")
    zr = zt.addResidue("ZN", zc, "201")
    zt.addAtom("ZN", app.Element.getBySymbol("Zn"), zr)
    m2.add(zt, np.array([zn_pos])*unit.nanometer)
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    m2.addHydrogens(ff, variants=[None, "CYX", None, None, "CYX", None, None, "HIE", None, None, "HID", None, None])
    sys = ff.createSystem(m2.topology, nonbondedMethod=app.NoCutoff)
    res2 = list(m2.topology.residues())
    zn_idx = next(res2[12].atoms()).index
    bf = mm.HarmonicBondForce()
    for donor_idx, r0 in (
        (next(a for a in res2[1].atoms() if a.name == "SG").index, 0.232),
        (next(a for a in res2[4].atoms() if a.name == "SG").index, 0.232),
        (next(a for a in res2[7].atoms() if a.name == "ND1").index, 0.205),
        (next(a for a in res2[10].atoms() if a.name == "NE2").index, 0.205),
    ):
        bf.addBond(zn_idx, donor_idx, r0, 50000.0)
    sys.addForce(bf)
    ctx = mm.Context(sys, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
    ctx.setPositions(m2.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 1.0, 400)
    m3 = app.Modeller(m2.topology, ctx.getState(getPositions=True).getPositions())
    m3.delete([a for a in m3.topology.atoms() if a.element.symbol == "H"])
    extra = app.Topology()
    ec = extra.addChain("A")
    w = extra.addResidue("HOH", ec, "301")
    extra.addAtom("O", app.Element.getBySymbol("O"), w)
    d = extra.addResidue("DMS", ec, "401")
    extra.addAtom("S", app.Element.getBySymbol("S"), d)
    m3.add(extra, np.array([[2.0, 0.0, 0.0], [2.3, 0.0, 0.0]])*unit.nanometer)
    with open(path, "w") as handle:
        app.PDBFile.writeFile(m3.topology, m3.positions, handle, keepIds=True)
    return path


def make_cyclic_peptide_pdb(path, seq=("ALA", "GLY", "VAL", "LEU", "PRO", "ALA", "HIS", "SER"),
                            gap_nm=None, with_oxt=False):
    """Write heavy atoms for a closed (or gapped) head-to-tail macrocyclic peptide."""
    n_res = len(seq)
    n_bb = 3*n_res
    radius = (n_bb*0.142)/(2*math.pi)
    bb_pos = [
        np.array([radius*math.cos(2*math.pi*k/n_bb), radius*math.sin(2*math.pi*k/n_bb),
                  0.03*math.sin(4*math.pi*k/n_bb)])
        for k in range(n_bb)
    ]
    lines = []
    aid = 1
    for i, resname in enumerate(seq):
        n, ca, c = bb_pos[3*i], bb_pos[3*i+1], bb_pos[3*i+2]
        n_next = bb_pos[(3*i+3)%n_bb]
        v_out = (c-ca)/np.linalg.norm(c-ca)+(c-n_next)/np.linalg.norm(c-n_next)
        if np.linalg.norm(v_out) < 1e-6:
            v_out = np.array([c[0], c[1], 0.0])
        v_out /= np.linalg.norm(v_out)
        if i == n_res-1 and gap_nm is not None:
            c = n_next+gap_nm*(c-n_next)/np.linalg.norm(c-n_next)
        o = c+0.123*v_out
        for aname, xyz_nm, elem in (("N", n, "N"), ("CA", ca, "C"), ("C", c, "C"), ("O", o, "O")):
            xyz = xyz_nm*10.0
            lines.append(f"ATOM  {aid:5d}  {aname:<3s} {resname:3s} A{i+1:4d}    "
                         f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           {elem:>2s}")
            aid += 1
        if i == n_res-1 and with_oxt:
            oxt = (c+np.array([0.0, 0.0, 0.125]))*10.0
            lines.append(f"ATOM  {aid:5d}  OXT {resname:3s} A{i+1:4d}    "
                         f"{oxt[0]:8.3f}{oxt[1]:8.3f}{oxt[2]:8.3f}  1.00  0.00           O")
            aid += 1
    lines.extend(["TER", "END"])
    path.write_text("\n".join(lines)+"\n")
    return path
