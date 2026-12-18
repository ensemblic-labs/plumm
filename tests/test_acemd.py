"""Parity, PLUMED oracle, and unit tests for the GPU-resident ACEMD 5 PLUMM backend.

GPU/ACEMD tests skip unless ``acemd_engine`` and ``libplumm_acemd.so`` are available;
set ``PLUMM_TEST_ACEMD=1`` to fail instead of skipping. Set ``PLUMM_TEST_PLUMED=1``
to run direct ACEMD-vs-PLUMED ``driver`` oracle checks, and optionally set
``PLUMM_ACEMD_DHFR_DIR`` to run the periodic PME CUDA-graph test on DHFR instead of
the built-in solvated alanine dipeptide box.
"""

import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import (
    Center,
    ContactMap,
    Coordination,
    HarmonicRestraint,
    LowerWall,
    Metadynamics,
    MovingRestraint,
    OPES,
    OPESExplore,
    RMSD as PlumedRMSD,
    RationalSwitch,
    UpperWall,
    Variable,
    combine_walls,
)
from plumm.acemd import (
    AcemdBiasStack,
    AcemdHarmonicRestraint,
    AcemdLowerWall,
    AcemdMetadynamics,
    AcemdMovingRestraint,
    AcemdOPES,
    AcemdOPESExplore,
    AcemdUpperWall,
    acemd_combine_walls,
    available as acemd_lib_available,
    run_acemd,
)
from plumm.doctor import check_run
from plumm.io import read_table
from plumm.systems import alanine

try:
    import acemd_engine  # noqa: F401
    _ACEMD_IMPORTABLE = True
except ImportError:
    _ACEMD_IMPORTABLE = False


def require_acemd():
    """Skip unless acemd_engine and libplumm_acemd.so are available; PLUMM_TEST_ACEMD=1 fails instead."""
    if not (_ACEMD_IMPORTABLE and acemd_lib_available()):
        msg = "acemd_engine or libplumm_acemd.so not available (set PLUMM_TEST_ACEMD=1 to require ACEMD tests)"
        if os.getenv("PLUMM_TEST_ACEMD") == "1":
            raise RuntimeError(msg)
        pytest.skip(msg)


@pytest.fixture(autouse=True)
def _require_acemd_unless_offline(request):
    if request.cls is TestAcemdOffline:
        return
    require_acemd()

KCAL_A_TO_KJ_NM = 4.184 * 10.0


def _acemd_unbiased_forces(system, positions, precision="mixed"):
    res = run_acemd(system, positions, biases=(), steps=0, timestep=2.0,
                    thermostat=False, stepzero=True, precision=precision)
    return res["forces"] * KCAL_A_TO_KJ_NM


def _acemd_biased_step0(system, positions, bias, precision="mixed"):
    res = bias.run(system, positions, steps=0, timestep=2.0, thermostat=False,
                   stepzero=True, precision=precision)
    return res["forces"] * KCAL_A_TO_KJ_NM, res["state"]


def _openmm_group_eval(system, positions, force_obj):
    integrator = mm.VerletIntegrator(0.002 * unit.picosecond)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    f = force_obj.force if hasattr(force_obj, "force") else force_obj
    grp = 1 << f.getForceGroup()
    st = ctx.getState(getEnergy=True, getForces=True, groups=grp)
    e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    frc = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    return ctx, e, frc


def _perturbed_reference(positions, seed=7, scale_nm=0.05):
    rng = np.random.default_rng(seed)
    pos_nm = np.asarray(positions.value_in_unit(unit.nanometer), dtype=np.float64)
    # Apply a non-trivial rotation + noise so RMSD alignment & gradients are strongly exercised.
    theta = 0.7
    R = np.array([[math.cos(theta), -math.sin(theta), 0.0],
                  [math.sin(theta), math.cos(theta), 0.0],
                  [0.0, 0.0, 1.0]])
    return (pos_nm @ R.T + rng.normal(0.0, scale_nm, size=pos_nm.shape)) * unit.nanometer


# ---------------------------------------------------------------------------
# 1. OPES step-0 CV, energy, and force parity across all core CV types
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("explore", [False, True])
def test_torsion_2d_opes_step0_force_and_energy_parity(explore):
    """Exact CV, bias energy, and atom-by-atom bias force agreement against OpenMM+PLUMM."""
    _, sys_omm, positions, variables = alanine()
    _, sys_acemd, _, _ = alanine()

    omm_cls = OPESExplore if explore else OPES
    acemd_cls = AcemdOPESExplore if explore else AcemdOPES
    kwargs = dict(temperature=300, barrier=30, pace=100, report_interval=100, adaptive_sigma=True)

    omm_bias = omm_cls(sys_omm, variables, **kwargs)
    acemd_bias = acemd_cls(variables, **kwargs)

    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    cv_vals = np.array(omm_bias.force.getCollectiveVariableValues(ctx), dtype=float)
    seed_points = [
        (cv_vals + np.array([0.15, -0.20]), -28.0),
        (cv_vals + np.array([-0.25, 0.30]), -18.5),
        (np.array([math.pi - 0.05, -math.pi + 0.08]), -12.0),
        (cv_vals + np.array([0.12, -0.18]), -15.0),
    ]
    for pt, energy_kJ in seed_points:
        wrapped = [v.normalize(float(x)) for v, x in zip(variables, pt)]
        omm_bias._deposit(wrapped, energy_kJ, ctx)
        acemd_bias.deposit_host(wrapped, energy_kJ, time_ps=0.0)

    e = omm_bias.estimator
    omm_rows = np.array([[*k[:4], e._kernel_amplitude(k)] for k in e.kernels], dtype=float)
    np.testing.assert_allclose(acemd_bias.kernels(), omm_rows, rtol=1e-12, atol=1e-12)

    st_before = acemd_bias.state()
    assert st_before["zed"] == pytest.approx(e.Zed, rel=1e-12, abs=1e-12)
    assert st_before["rct"] == pytest.approx(omm_bias.rct, rel=1e-12, abs=1e-12)
    assert st_before["neff"] == pytest.approx(omm_bias.neff, rel=1e-12, abs=1e-12)
    assert st_before["nker"] == omm_bias.kernel_count

    group = 1 << omm_bias.force.getForceGroup()
    omm_state = ctx.getState(getEnergy=True, getForces=True, groups=group)
    omm_energy = omm_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    omm_bias_forces = omm_state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    acemd_unbiased = _acemd_unbiased_forces(sys_acemd, positions)
    acemd_biased, acemd_st = _acemd_biased_step0(sys_acemd, positions, acemd_bias)
    acemd_bias_forces = acemd_biased - acemd_unbiased

    np.testing.assert_allclose(acemd_st["cvs"], [v.normalize(x) for v, x in zip(variables, cv_vals)], atol=1e-6)
    assert acemd_st["energy_kJ"] == pytest.approx(omm_energy, rel=1e-6, abs=1e-5)
    np.testing.assert_allclose(acemd_bias_forces, omm_bias_forces, rtol=1e-4, atol=5e-3)
    assert np.linalg.norm(acemd_bias_forces) > 1.0
    acemd_bias.close()


def test_distance_angle_and_rg_step0_force_parity():
    """Verify Distance, Angle, and RadiusOfGyration CVs match OpenMM+PLUMM forces and energies."""
    _, sys_omm, positions, _ = alanine()
    _, sys_acemd, _, _ = alanine()
    heavy = [1, 4, 5, 6, 8, 10, 14, 15, 16, 18]
    variables = [
        Variable(cvpack.Distance(4, 14, name="d"), 0.05, 0.1, 1.0, 100),
        Variable(cvpack.Angle(4, 6, 8, name="a"), 0.15, 0.0, math.pi, 100),
        Variable(cvpack.RadiusOfGyration(heavy, name="rg"), 0.05, 0.05, 1.0, 100),
    ]
    omm_bias = OPES(sys_omm, variables, temperature=300, barrier=25, pace=100, adaptive_sigma=False)
    acemd_bias = AcemdOPES(variables, system=sys_acemd, temperature=300, barrier=25, pace=100, adaptive_sigma=False)

    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    cv_vals = np.array(omm_bias.force.getCollectiveVariableValues(ctx), dtype=float)
    pt = [float(cv_vals[0] + 0.03), float(cv_vals[1] - 0.08), float(cv_vals[2] + 0.02)]
    omm_bias._deposit(pt, -20.0, ctx)
    acemd_bias.deposit_host(pt, -20.0, time_ps=0.0)

    group = 1 << omm_bias.force.getForceGroup()
    omm_state = ctx.getState(getEnergy=True, getForces=True, groups=group)
    omm_energy = omm_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    omm_bias_forces = omm_state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    acemd_unbiased = _acemd_unbiased_forces(sys_acemd, positions)
    acemd_biased, acemd_st = _acemd_biased_step0(sys_acemd, positions, acemd_bias)
    acemd_bias_forces = acemd_biased - acemd_unbiased

    np.testing.assert_allclose(acemd_st["cvs"], cv_vals, atol=1e-6)
    assert acemd_st["energy_kJ"] == pytest.approx(omm_energy, rel=1e-6, abs=1e-5)
    np.testing.assert_allclose(acemd_bias_forces, omm_bias_forces, rtol=1e-4, atol=5e-3)
    assert np.linalg.norm(acemd_bias_forces) > 1.0
    acemd_bias.close()


@pytest.mark.parametrize("custom_weights", [False, True])
def test_centroid_com_distance_force_parity(custom_weights):
    """Verify COM / weighted centroid distance (CentroidFunction) matches OpenMM+PLUMM."""
    _, sys_omm, positions, _ = alanine()
    _, sys_acemd, _, _ = alanine()
    g1, g2 = [1, 4, 5], [14, 15, 16, 18]
    if custom_weights:
        cv = cvpack.CentroidFunction("distance(g1,g2)", unit.nanometer, [g1, g2],
                                     pbc=False, weighByMass=False, name="com_d")
    else:
        cv = cvpack.CentroidFunction("distance(g1,g2)", unit.nanometer, [g1, g2],
                                     pbc=False, weighByMass=True, name="com_d")
    var = Variable(cv, 0.05, 0.05, 1.5, 100)

    omm_bias = OPES(sys_omm, [var], temperature=300, barrier=25, pace=100, adaptive_sigma=False)
    acemd_bias = AcemdOPES([var], system=sys_acemd, temperature=300, barrier=25, pace=100, adaptive_sigma=False)

    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    cv_val = float(omm_bias.force.getCollectiveVariableValues(ctx)[0])
    omm_bias._deposit([cv_val + 0.03], -18.0, ctx)
    acemd_bias.deposit_host([cv_val + 0.03], -18.0, time_ps=0.0)

    group = 1 << omm_bias.force.getForceGroup()
    omm_state = ctx.getState(getEnergy=True, getForces=True, groups=group)
    omm_energy = omm_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    omm_bias_forces = omm_state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    acemd_unbiased = _acemd_unbiased_forces(sys_acemd, positions)
    acemd_biased, acemd_st = _acemd_biased_step0(sys_acemd, positions, acemd_bias)
    acemd_bias_forces = acemd_biased - acemd_unbiased

    assert acemd_st["cvs"][0] == pytest.approx(cv_val, abs=1e-6)
    assert acemd_st["energy_kJ"] == pytest.approx(omm_energy, rel=1e-6, abs=1e-5)
    np.testing.assert_allclose(acemd_bias_forces, omm_bias_forces, rtol=1e-4, atol=5e-3)
    assert np.linalg.norm(acemd_bias_forces) > 1.0
    acemd_bias.close()


def test_cvpack_rmsd_force_parity():
    """Verify cvpack.RMSD CV, bias energy, and atomic bias forces match OpenMM+PLUMM."""
    _, sys_omm, positions, _ = alanine()
    _, sys_acemd, _, _ = alanine()
    ref = _perturbed_reference(positions, seed=11)
    atoms = [1, 4, 5, 6, 8, 10, 14, 15, 16, 18]
    var = Variable(cvpack.RMSD(ref, atoms, name="rmsd"), 0.03, 0.0, 1.0, 100)

    omm_bias = OPES(sys_omm, [var], temperature=300, barrier=25, pace=100, adaptive_sigma=False)
    acemd_bias = AcemdOPES([var], system=sys_acemd, temperature=300, barrier=25, pace=100, adaptive_sigma=False)

    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    cv_val = float(omm_bias.force.getCollectiveVariableValues(ctx)[0])
    omm_bias._deposit([cv_val + 0.02], -18.0, ctx)
    acemd_bias.deposit_host([cv_val + 0.02], -18.0, time_ps=0.0)

    group = 1 << omm_bias.force.getForceGroup()
    omm_state = ctx.getState(getEnergy=True, getForces=True, groups=group)
    omm_energy = omm_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    omm_bias_forces = omm_state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    acemd_unbiased = _acemd_unbiased_forces(sys_acemd, positions)
    acemd_biased, acemd_st = _acemd_biased_step0(sys_acemd, positions, acemd_bias)
    acemd_bias_forces = acemd_biased - acemd_unbiased

    assert acemd_st["cvs"][0] == pytest.approx(cv_val, abs=1e-6)
    assert acemd_st["energy_kJ"] == pytest.approx(omm_energy, rel=1e-6, abs=1e-5)
    np.testing.assert_allclose(acemd_bias_forces, omm_bias_forces, rtol=1e-4, atol=5e-3)
    assert np.linalg.norm(acemd_bias_forces) > 1.0
    acemd_bias.close()


@pytest.mark.parametrize("mode", ["optimal_equal", "optimal_unequal", "simple_squared"])
def test_plumed_rmsd_force_parity(mode):
    """Verify plumm.RMSD (optimal equal, optimal unequal align/displace, simple squared) vs OpenMM+PLUMM."""
    _, sys_omm, positions, _ = alanine()
    _, sys_acemd, _, _ = alanine()
    ref = _perturbed_reference(positions, seed=19)
    atoms = [1, 4, 5, 6, 8, 10, 14, 15, 16, 18]
    if mode == "optimal_equal":
        cv = PlumedRMSD(ref, atoms, type="optimal", pbc=False, name="prmsd")
    elif mode == "optimal_unequal":
        align = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        displace = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.5, 0.5]
        cv = PlumedRMSD(ref, atoms, align=align, displace=displace, type="optimal", pbc=False, name="prmsd")
    else:
        cv = PlumedRMSD(ref, atoms, type="simple", squared=True, pbc=False, name="prmsd")
    var = Variable(cv, 0.03, 0.0, 1.5, 100)

    omm_bias = OPES(sys_omm, [var], temperature=300, barrier=25, pace=100, adaptive_sigma=False)
    acemd_bias = AcemdOPES([var], system=sys_acemd, temperature=300, barrier=25, pace=100, adaptive_sigma=False)

    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    cv_val = float(omm_bias.force.getCollectiveVariableValues(ctx)[0])
    omm_bias._deposit([cv_val + 0.02], -18.0, ctx)
    acemd_bias.deposit_host([cv_val + 0.02], -18.0, time_ps=0.0)

    group = 1 << omm_bias.force.getForceGroup()
    omm_state = ctx.getState(getEnergy=True, getForces=True, groups=group)
    omm_energy = omm_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    omm_bias_forces = omm_state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    acemd_unbiased = _acemd_unbiased_forces(sys_acemd, positions)
    acemd_biased, acemd_st = _acemd_biased_step0(sys_acemd, positions, acemd_bias)
    acemd_bias_forces = acemd_biased - acemd_unbiased

    assert acemd_st["cvs"][0] == pytest.approx(cv_val, abs=1e-6)
    assert acemd_st["energy_kJ"] == pytest.approx(omm_energy, rel=1e-6, abs=1e-5)
    np.testing.assert_allclose(acemd_bias_forces, omm_bias_forces, rtol=1e-4, atol=5e-3)
    assert np.linalg.norm(acemd_bias_forces) > 1.0
    acemd_bias.close()


@pytest.mark.parametrize("kind", ["coord_groups", "coord_center", "contactmap_cmdist"])
def test_coordination_and_contactmap_force_parity(kind):
    """Verify plumm.Coordination (groups & Center) and ContactMap (cmdist) match OpenMM+PLUMM."""
    _, sys_omm, positions, _ = alanine()
    _, sys_acemd, _, _ = alanine()
    sw1 = RationalSwitch(r_0=0.4, d_0=0.0, nn=6, mm=12, d_max=0.8)
    sw2 = RationalSwitch(r_0=0.35, d_0=0.05, nn=4, mm=8, d_max=0.7)

    if kind == "coord_groups":
        cv = Coordination([1, 4, 5], [14, 15, 16, 18], switch=sw1, pbc=False, name="coord")
    elif kind == "coord_center":
        c1 = Center([1, 4, 5], weights=[1.0, 2.0, 1.0])
        c2 = Center([14, 15, 16, 18])
        cv = Coordination([c1], [c2, 8, 10], switch=sw1, pbc=False, name="coord")
    else:
        cv = ContactMap([(4, 14), (1, 18), (5, 15)], [sw1, sw2, sw1],
                        weights=[1.0, 1.5, 0.8], references=[0.7, 0.3, 0.5],
                        cmdist=True, pbc=False, name="cmap")
    var = Variable(cv, 0.2, 0.0, 20.0, 100)

    omm_bias = OPES(sys_omm, [var], temperature=300, barrier=25, pace=100, adaptive_sigma=False)
    acemd_bias = AcemdOPES([var], system=sys_acemd, temperature=300, barrier=25, pace=100, adaptive_sigma=False)

    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    cv_val = float(omm_bias.force.getCollectiveVariableValues(ctx)[0])
    omm_bias._deposit([cv_val + 0.15], -18.0, ctx)
    acemd_bias.deposit_host([cv_val + 0.15], -18.0, time_ps=0.0)

    group = 1 << omm_bias.force.getForceGroup()
    omm_state = ctx.getState(getEnergy=True, getForces=True, groups=group)
    omm_energy = omm_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    omm_bias_forces = omm_state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    acemd_unbiased = _acemd_unbiased_forces(sys_acemd, positions)
    acemd_biased, acemd_st = _acemd_biased_step0(sys_acemd, positions, acemd_bias)
    acemd_bias_forces = acemd_biased - acemd_unbiased

    assert acemd_st["cvs"][0] == pytest.approx(cv_val, abs=1e-6)
    assert acemd_st["energy_kJ"] == pytest.approx(omm_energy, rel=1e-6, abs=1e-5)
    np.testing.assert_allclose(acemd_bias_forces, omm_bias_forces, rtol=1e-4, atol=5e-3)
    assert np.linalg.norm(acemd_bias_forces) > 1.0
    acemd_bias.close()


# ---------------------------------------------------------------------------
# 2. Restraints, Walls, Combined Walls, and MovingRestraint
# ---------------------------------------------------------------------------

def test_harmonic_and_walls_force_and_energy_parity():
    """Verify HarmonicRestraint, UpperWall, LowerWall, and acemd_combine_walls match OpenMM+PLUMM."""
    _, sys_omm, positions, variables = alanine()
    _, sys_acemd, _, _ = alanine()
    phi, psi = variables
    d_var = Variable(cvpack.Distance(4, 14, name="d"), 0.05, 0.1, 1.0, 100)

    # OpenMM reference values
    ctx0 = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx0.setPositions(positions)
    # Build separate OpenMM systems per check for exact comparison.
    # (a) HarmonicRestraint on periodic torsion
    _, s1, _, _ = alanine()
    h_omm = HarmonicRestraint(s1, phi, center=0.8, k=120.0, backend="device")
    _, e_h_omm, f_h_omm = _openmm_group_eval(s1, positions, h_omm.force)
    ac_unb = _acemd_unbiased_forces(sys_acemd, positions)
    with AcemdHarmonicRestraint(phi, center=0.8, k=120.0) as h_ac:
        f_h_ac, st_h = _acemd_biased_step0(sys_acemd, positions, h_ac)
    assert st_h["energy_kJ"] == pytest.approx(e_h_omm, rel=1e-6, abs=1e-5)
    np.testing.assert_allclose(f_h_ac - ac_unb, f_h_omm, rtol=1e-4, atol=5e-3)
    assert np.linalg.norm(f_h_omm) > 1.0

    # (b) Combined UpperWall + LowerWall (exp=3, eps=0.5, offset=0.05) on Distance + Torsion
    _, s2, _, _ = alanine()
    w1_omm = UpperWall(None, d_var, at=0.25, kappa=80.0, exp=3.0, eps=0.5, offset=0.05)
    w2_omm = LowerWall(None, psi, at=2.5, kappa=60.0, exp=2.0, eps=0.8, offset=0.1)
    comb_omm = combine_walls(s2, [w1_omm, w2_omm], backend="device")
    _, e_w_omm, f_w_omm = _openmm_group_eval(s2, positions, comb_omm)

    w1_ac = AcemdUpperWall(d_var, at=0.25, kappa=80.0, exp=3.0, eps=0.5, offset=0.05, finalize=False)
    w2_ac = AcemdLowerWall(psi, at=2.5, kappa=60.0, exp=2.0, eps=0.8, offset=0.1, finalize=False)
    with acemd_combine_walls([w1_ac, w2_ac]) as comb_ac:
        f_w_ac, st_w = _acemd_biased_step0(sys_acemd, positions, comb_ac)
    assert st_w["energy_kJ"] == pytest.approx(e_w_omm, rel=1e-6, abs=1e-5)
    np.testing.assert_allclose(f_w_ac - ac_unb, f_w_omm, rtol=1e-4, atol=5e-3)
    assert np.linalg.norm(f_w_omm) > 1.0


def test_moving_restraint_md_and_exact_work(tmp_path):
    """Run steered MD with AcemdMovingRestraint and verify COLVAR + exact PLUMED trapezoidal work."""
    _, sys_omm, positions, variables = alanine()
    _, sys_acemd, _, _ = alanine()
    phi, _ = variables
    colvar_path = tmp_path / "MOVING_COLVAR"

    steps_sched = [0, 50, 100]
    at_sched = [-2.0, -1.0, 0.5]
    kappa_sched = [100.0, 200.0, 200.0]

    with AcemdMovingRestraint(
        [phi], steps_sched, at_sched, kappa_sched, verse=["B"],
        label="steer", colvar=colvar_path, report_interval=1,
    ) as mr:
        res = mr.run(sys_acemd, positions, steps=100, timestep=2.0, temperature=300.0,
                     damping=1.0, thermostat=True, seed=99)
        ac_total_work = mr.total_work

    fields, consts, table = read_table(colvar_path)
    assert fields == ["time", "phi", "steer.bias", "steer.force2",
                      "steer.phi_cntr", "steer.phi_work", "steer.phi_kappa", "steer.work"]
    assert table.shape == (101, 8)
    assert consts["min_phi"] == "-pi" and consts["max_phi"] == "pi"

    # Replay exact PLUMM MovingRestraint._calculate on the same CV trajectory and verify work matches bit-for-bit!
    omm_mr = MovingRestraint(sys_omm, [phi], steps_sched, at_sched, kappa_sched, verse=["B"], label="steer")
    for step_idx in range(101):
        e_ref, f2_ref, aa_ref, kk_ref = omm_mr._calculate(step_idx, [table[step_idx, 1]])
        assert table[step_idx, 2] == pytest.approx(e_ref, rel=1e-4, abs=1e-4)
        assert table[step_idx, 3] == pytest.approx(f2_ref, rel=1e-4, abs=1e-4)
        assert table[step_idx, 4] == pytest.approx(aa_ref[0], abs=1e-5)
        assert table[step_idx, 5] == pytest.approx(omm_mr.work[0], rel=1e-4, abs=1e-4)
        assert table[step_idx, 6] == pytest.approx(kk_ref[0], abs=1e-5)
    assert ac_total_work == pytest.approx(float(omm_mr.work[0]), rel=1e-4, abs=1e-4)
    assert res["step"] == 100


# ---------------------------------------------------------------------------
# 3. Multi-bias stacking + EXTRA_BIAS reweighting
# ---------------------------------------------------------------------------

def test_bias_stack_and_extra_bias_reweighting(tmp_path):
    """Verify AcemdBiasStack combines forces identically and OPES extra_biases logs & reweights accurately."""
    _, sys_omm, positions, variables = alanine()
    _, sys_acemd, _, _ = alanine()
    phi, psi = variables
    d_var = Variable(cvpack.Distance(4, 14, name="d"), 0.05, 0.1, 1.0, 100)

    # OpenMM reference: Wall + Harmonic + OPES(extra_biases=[wall])
    wall_omm = UpperWall(sys_omm, d_var, at=0.25, kappa=100.0, backend="device")
    harm_omm = HarmonicRestraint(sys_omm, psi, center=1.0, k=50.0, backend="device")
    opes_omm = OPES(sys_omm, [phi], temperature=300, barrier=25, pace=50, report_interval=50,
                    extra_biases=[wall_omm], adaptive_sigma=False)
    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    phi0 = float(opes_omm.force.getCollectiveVariableValues(ctx)[0])
    opes_omm._deposit([phi0 + 0.15], -15.0, ctx)

    groups_mask = ((1 << wall_omm.force.getForceGroup()) |
                   (1 << harm_omm.force.getForceGroup()) |
                   (1 << opes_omm.force.getForceGroup()))
    omm_total_bias_f = ctx.getState(getForces=True, groups=groups_mask).getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )

    out_dir = tmp_path / "stacked"
    with AcemdUpperWall(d_var, at=0.25, kappa=100.0) as wall_ac, \
         AcemdHarmonicRestraint(psi, center=1.0, k=50.0) as harm_ac, \
         AcemdOPES([phi], temperature=300, barrier=25, pace=50, report_interval=50,
                   extra_biases=[wall_ac], adaptive_sigma=False, output_dir=out_dir) as opes_ac:
        opes_ac.deposit_host([phi0 + 0.15], -15.0, time_ps=0.0)
        # Step-0 combined force parity
        ac_unb = _acemd_unbiased_forces(sys_acemd, positions)
        res0 = run_acemd(sys_acemd, positions, biases=[wall_ac, harm_ac, opes_ac],
                         steps=0, timestep=2.0, thermostat=False, stepzero=True)
        np.testing.assert_allclose(res0["forces"] * KCAL_A_TO_KJ_NM - ac_unb, omm_total_bias_f, rtol=1e-4, atol=5e-3)

    # Multi-step stacked MD with EXTRA_BIAS logging
    out_md = tmp_path / "stacked_md"
    with AcemdUpperWall(d_var, at=0.25, kappa=100.0) as wall_ac, \
         AcemdHarmonicRestraint(psi, center=1.0, k=50.0) as harm_ac, \
         AcemdOPES([phi], temperature=300, barrier=25, pace=50, report_interval=50,
                   extra_biases=[wall_ac], output_dir=out_md) as opes_ac, \
         AcemdBiasStack([wall_ac, harm_ac, opes_ac]) as stack:
        res = stack.run(sys_acemd, positions, steps=200, timestep=2.0, temperature=300.0,
                        damping=1.0, thermostat=True, seed=77)
        kT = opes_ac.kT

    assert res["step"] == 200
    c_fields, _, colvar = read_table(out_md / "COLVAR")
    _, _, kernels = read_table(out_md / "KERNELS")
    assert c_fields[-3:] == ["opes.extra_bias", "opes.total_bias", "opes.logweight"]
    assert colvar.shape == (5, 10)
    assert kernels.shape == (4, 5)
    # Verify total_bias == bias + extra_bias and logweight == total_bias / kT
    np.testing.assert_allclose(colvar[:, 8], colvar[:, 2] + colvar[:, 7], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(colvar[:, 9], colvar[:, 8] / kT, rtol=1e-12, atol=1e-12)
    # Verify KERNELS logweight matches COLVAR logweight at each deposition step (steps 50, 100, 150, 200)
    np.testing.assert_allclose(kernels[:, 4], colvar[1:, 9], rtol=1e-12, atol=1e-12)
    assert np.all(colvar[:, 7] > 0.0)  # wall energy actually contributed to extra_bias


# ---------------------------------------------------------------------------
# 4. GPU Adaptive-Sigma fluctuation tracking + update windows + excluded regions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("explore", [False, True])
def test_adaptive_sigma_gpu_tracker_and_doctor(tmp_path, explore):
    """Verify GPU adaptive-sigma tracker samples once per MD step, honors warmup, and passes plumm check."""
    _, system, positions, variables = alanine()
    out_dir = tmp_path / ("adapt_explore" if explore else "adapt_metad")
    cls = AcemdOPESExplore if explore else AcemdOPES

    with cls(variables, temperature=300, barrier=30, pace=50, report_interval=50,
             sigma_mode="adaptive", adaptive_sigma_stride=100, output_dir=out_dir) as bias:
        res = bias.run(system, positions, steps=300, timestep=2.0, temperature=300.0,
                       damping=1.0, thermostat=True, seed=123)
        ast = bias.adaptive_state()

    assert res["step"] == 300
    # Exactly 1 sample per MD step (steps 1..300), zero double-sampling on step0 or recomputeForces!
    assert ast["count"] == 300
    assert ast["initialized"] is True
    assert np.all(ast["sigma0"] > 0.0)

    _, _, colvar = read_table(out_dir / "COLVAR")
    _, _, kernels = read_table(out_dir / "KERNELS")
    # Steps 0, 50, 100, 150, 200, 250, 300 -> 7 COLVAR rows
    assert colvar.shape == (7, 8)
    # Warmup skips step 50 (< 100), deposits at steps 100, 150, 200, 250, 300 -> 5 KERNELS rows
    assert kernels.shape == (5, 7)
    assert kernels[0, 0] == pytest.approx(0.2)  # step 100 * 2 fs = 0.2 ps
    assert int(colvar[1, -1]) == 0              # still 0 kernels at step 50
    assert int(colvar[2, -1]) == 1              # first kernel deposited at step 100

    report = check_run(out_dir)
    assert not report.errors, f"plumm check reported errors: {report.errors}"


def test_update_window_and_excluded_regions(tmp_path):
    """Verify update_from/update_until and excluded_regions control OPES deposition cleanly."""
    _, system, positions, variables = alanine()
    out_dir = tmp_path / "windowed"
    # update_from=0.1 ps (step 50), update_until=0.3 ps (step 150) at dt=2 fs:
    # Step 50 activates update_started (PLUMED skips first update call), step 100 deposits, step 150+ stopped.
    with AcemdOPES(variables, temperature=300, barrier=30, pace=50, report_interval=50,
                   update_from=0.1, update_until=0.3, output_dir=out_dir) as bias:
        bias.run(system, positions, steps=250, timestep=2.0, temperature=300.0, damping=1.0, seed=5)
    _, _, kernels = read_table(out_dir / "KERNELS")
    assert kernels.shape == (1, 7)
    assert kernels[0, 0] == pytest.approx(0.2)  # only step 100 deposited

    # Excluded region covering the entire periodic domain -> 0 depositions
    out_ex = tmp_path / "excluded"
    with AcemdOPES(variables, temperature=300, barrier=30, pace=50, report_interval=50,
                   excluded_regions=[[(-math.pi, math.pi), (-math.pi, math.pi)]],
                   output_dir=out_ex) as bias:
        bias.run(system, positions, steps=150, timestep=2.0, temperature=300.0, damping=1.0, seed=5)
    _, _, k_ex = read_table(out_ex / "KERNELS")
    assert k_ex.shape == (0, 7)


# ---------------------------------------------------------------------------
# 5. End-to-end MD (vacuum & solvated periodic DHFR with CUDA graphs)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("explore", [False, True])
def test_end_to_end_opes_md_and_doctor(tmp_path, explore):
    """Run multi-step GPU OPES inside ACEMD with CUDA graphs, write PLUMED outputs, and pass plumm check."""
    _, system, positions, variables = alanine()
    out_dir = tmp_path / ("explore" if explore else "metad")
    cls = AcemdOPESExplore if explore else AcemdOPES

    with cls(variables, temperature=300, barrier=30, pace=50, report_interval=50,
             output_dir=out_dir) as bias:
        res = bias.run(system, positions, steps=500, timestep=2.0, temperature=300,
                       damping=1.0, thermostat=True, seed=42)

    assert res["step"] == 500
    assert np.all(np.isfinite(res["positions"]))
    assert np.all(np.isfinite(res["forces"]))

    c_fields, c_const, colvar = read_table(out_dir / "COLVAR")
    k_fields, k_const, kernels = read_table(out_dir / "KERNELS")

    assert c_fields == ["time", "phi", "psi", "opes.bias", "opes.rct", "opes.zed", "opes.neff", "opes.nker"]
    assert k_fields == ["time", "phi", "psi", "sigma_phi", "sigma_psi", "height", "logweight"]
    assert colvar.shape == (11, 8)
    assert kernels.shape == (10, 7)
    assert colvar[0, 0] == pytest.approx(0.0)
    assert colvar[-1, 0] == pytest.approx(1.0)
    assert kernels[0, 0] == pytest.approx(0.1)
    assert kernels[-1, 0] == pytest.approx(1.0)
    assert int(colvar[0, -1]) == 0
    assert int(colvar[-1, -1]) >= 1
    assert c_const["min_phi"] == "-pi" and c_const["max_phi"] == "pi"
    assert k_const["action"] == ("OPES_METAD_EXPLORE_kernels" if explore else "OPES_METAD_kernels")

    report = check_run(out_dir)
    assert not report.errors, f"plumm check reported errors: {report.errors}"


def test_solvated_periodic_dhfr_opes_and_wall_cuda_graphs(tmp_path):
    """Verify periodic PME + constraints + 16-step CUDA graph batching + GPU OPES + RMSD wall.

    Uses ``PLUMM_ACEMD_DHFR_DIR`` (containing ``dhfr.prmtop`` and ``dhfr.pdb``) when set,
    otherwise builds a self-contained solvated periodic alanine dipeptide box via OpenMM.
    """
    dhfr_env = os.getenv("PLUMM_ACEMD_DHFR_DIR")
    if dhfr_env:
        dhfr_dir = Path(dhfr_env)
        if not (dhfr_dir / "dhfr.prmtop").is_file() or not (dhfr_dir / "dhfr.pdb").is_file():
            raise FileNotFoundError(f"PLUMM_ACEMD_DHFR_DIR={dhfr_dir} does not contain dhfr.prmtop and dhfr.pdb")
        prmtop = app.AmberPrmtopFile(str(dhfr_dir / "dhfr.prmtop"))
        pdb = app.PDBFile(str(dhfr_dir / "dhfr.pdb"))
        topology, positions = prmtop.topology, pdb.positions
        system = prmtop.createSystem(
            nonbondedMethod=app.PME,
            nonbondedCutoff=0.9 * unit.nanometer,
            switchDistance=0.75 * unit.nanometer,
            constraints=app.HBonds,
            rigidWater=True,
            hydrogenMass=4.0 * unit.amu,
        )
        atoms = list(topology.atoms())
        res2 = [a for a in atoms if a.residue.index == 1]
        by_name = {a.name: a.index for a in res2}
        res1_c = next(a.index for a in atoms if a.residue.index == 0 and a.name == "C")
        phi_var = Variable(cvpack.Torsion(res1_c, by_name["N"], by_name["CA"], by_name["C"], name="phi"),
                           0.35, -math.pi, math.pi, 129)
        rmsd_atoms = [a.index for a in atoms if a.name == "CA"][:20]
    else:
        data_dir = Path(__file__).resolve().parent / "data"
        prmtop = app.AmberPrmtopFile(str(data_dir / "diala.prmtop"))
        inpcrd = app.AmberInpcrdFile(str(data_dir / "diala.inpcrd"))
        ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
        modeller = app.Modeller(prmtop.topology, inpcrd.positions)
        modeller.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(2.4, 2.4, 2.4) * unit.nanometer)
        topology, positions = modeller.topology, modeller.positions
        system = ff.createSystem(
            topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=0.9 * unit.nanometer,
            constraints=app.HBonds,
            rigidWater=True,
            hydrogenMass=4.0 * unit.amu,
        )
        phi_var = Variable(cvpack.Torsion(4, 6, 8, 14, name="phi"), 0.35, -math.pi, math.pi, 129)
        rmsd_atoms = [1, 4, 6, 8, 14, 16, 18]

    rmsd_var = Variable(PlumedRMSD(positions, rmsd_atoms, type="optimal", pbc=True, name="ca_rmsd"),
                        0.05, 0.0, 2.0, 100)

    out_dir = tmp_path / "dhfr_opes_wall"
    with AcemdUpperWall(rmsd_var, at=0.5, kappa=500.0, label="rmsd_wall") as wall, \
         AcemdOPES([phi_var], temperature=300, barrier=30, pace=100, report_interval=100,
                   extra_biases=[wall], sigma_mode="adaptive", adaptive_sigma_stride=100,
                   output_dir=out_dir) as bias, \
         AcemdBiasStack([wall, bias]) as stack:
        res = stack.run(system, positions, steps=200, timestep=4.0, temperature=300,
                        damping=0.1, thermostat=True, seed=123)
        ast = bias.adaptive_state()

    assert res["step"] == 200
    assert ast["count"] == 200
    assert ast["initialized"] is True
    assert np.all(np.isfinite(res["positions"]))
    c_fields, _, colvar = read_table(out_dir / "COLVAR")
    _, _, kernels = read_table(out_dir / "KERNELS")
    assert colvar.shape == (3, 10)   # steps 0, 100, 200 (+ extra_bias, total_bias, logweight)
    assert kernels.shape == (2, 5)   # steps 100, 200
    assert colvar[-1, 0] == pytest.approx(0.8)
    assert int(colvar[-1, c_fields.index("opes.nker")]) >= 1
    report = check_run(out_dir)
    assert not report.errors, f"plumm check reported errors: {report.errors}"


# ---------------------------------------------------------------------------
# 6. Metadynamics (standard & well-tempered)
# ---------------------------------------------------------------------------

def test_metadynamics_step0_force_energy_and_fes_parity():
    """Verify AcemdMetadynamics energy, atom-by-atom forces, and WT free_energy() match OpenMM+PLUMM."""
    _, sys_omm, positions, variables = alanine()
    _, sys_acemd, _, _ = alanine()
    fine_vars = [Variable(v.cv, v.sigma, v.minimum, v.maximum, 257) for v in variables]

    omm_m = Metadynamics(sys_omm, fine_vars, temperature=300, height=1.5, pace=50, bias_factor=6, backend="host")
    ac_m = AcemdMetadynamics(fine_vars, temperature=300, height=1.5, pace=50, bias_factor=6)

    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    cv0 = np.array(omm_m.force.getCollectiveVariableValues(ctx), dtype=float)
    hills = [
        (cv0 + np.array([0.18, -0.22]), 1.5),
        (cv0 + np.array([-0.25, 0.15]), 1.1),
        (np.array([math.pi - 0.05, -math.pi + 0.06]), 0.9),
    ]
    for pt, h in hills:
        w = [v.normalize(float(x)) for v, x in zip(fine_vars, pt)]
        omm_m._deposit(w, h, ctx)
        ac_m.deposit_host(w, h, time_ps=0.0)

    group = 1 << omm_m.force.getForceGroup()
    omm_st = ctx.getState(getEnergy=True, getForces=True, groups=group)
    omm_e = omm_st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    omm_f = omm_st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    ac_unb = _acemd_unbiased_forces(sys_acemd, positions)
    ac_biased, ac_st = _acemd_biased_step0(sys_acemd, positions, ac_m)
    ac_f = ac_biased - ac_unb

    np.testing.assert_allclose(ac_st["cvs"], [v.normalize(x) for v, x in zip(fine_vars, cv0)], atol=1e-6)
    assert ac_st["energy_kJ"] == pytest.approx(omm_e, rel=1e-4, abs=1e-4)
    np.testing.assert_allclose(ac_f, omm_f, rtol=5e-4, atol=5e-3)
    assert np.linalg.norm(ac_f) > 1.0
    np.testing.assert_allclose(ac_m.free_energy(), omm_m.free_energy(), rtol=1e-12, atol=1e-12)
    ac_m.close()


@pytest.mark.parametrize("bias_factor", [None, 6.0])
def test_metadynamics_end_to_end_md_and_doctor(tmp_path, bias_factor):
    """Run standard and well-tempered GPU Metadynamics in ACEMD, verify HILLS damping & plumm check."""
    _, system, positions, variables = alanine()
    out_dir = tmp_path / ("standard_metad" if bias_factor is None else "wt_metad")
    d_var = Variable(cvpack.Distance(4, 14, name="d"), 0.05, 0.1, 1.0, 100)

    with AcemdUpperWall(d_var, at=0.8, kappa=50.0) as wall, \
         AcemdMetadynamics(variables, temperature=300, height=1.2, pace=50, bias_factor=bias_factor,
                           report_interval=50, output_dir=out_dir) as metad, \
         AcemdBiasStack([wall, metad]) as stack:
        res = stack.run(system, positions, steps=400, timestep=2.0, temperature=300.0,
                        damping=1.0, thermostat=True, seed=31)
        kT = metad.kT

    assert res["step"] == 400
    assert np.all(np.isfinite(res["positions"]))

    c_fields, c_const, colvar = read_table(out_dir / "COLVAR")
    h_fields, h_const, hills = read_table(out_dir / "HILLS")
    assert c_fields == ["time", "phi", "psi", "metad.bias"]
    assert h_fields == ["time", "phi", "psi", "sigma_phi", "sigma_psi", "height", "biasf"]
    assert h_const["kerneltype"] == "stretched-gaussian"
    assert h_const["multivariate"] == "false"
    assert colvar.shape == (9, 4)   # steps 0, 50, ..., 400
    assert hills.shape == (8, 7)    # steps 50, ..., 400
    assert colvar[0, 3] == pytest.approx(0.0)

    if bias_factor is None:
        np.testing.assert_allclose(hills[:, 5], 1.2, rtol=1e-12)
        np.testing.assert_allclose(hills[:, 6], -1.0)
    else:
        scale = bias_factor / (bias_factor - 1.0)
        expected_h = 1.2 * np.exp(-colvar[1:, 3] / (kT * (bias_factor - 1.0))) * scale
        np.testing.assert_allclose(hills[:, 5], expected_h, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(hills[:, 6], bias_factor)

    report = check_run(out_dir)
    assert not report.errors, f"plumm check reported errors: {report.errors}"


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_metadynamics_grid_1d_2d_3d_parity(dim):
    """GPU cubic spline grid in 1D, 2D, and 3D matches OpenMM plumm.Metadynamics."""
    from plumm import Metadynamics, Variable
    from plumm.acemd import AcemdMetadynamics

    _, sys_ac, positions, variables = alanine()
    if dim == 1:
        vlist = [variables[0]]
        centers = [[-1.0], [0.5]]
    elif dim == 2:
        vlist = list(variables)
        centers = [[-1.0, 0.8], [0.4, -0.7]]
    else:
        vlist = [
            Variable(cvpack.Distance(4, 8, pbc=False, name="d1"), 0.05, 0.05, 0.8, 25),
            Variable(cvpack.Distance(8, 14, pbc=False, name="d2"), 0.05, 0.05, 0.8, 25),
            Variable(cvpack.Distance(4, 16, pbc=False, name="d4_16"), 0.05, 0.1, 0.8, 33),
        ]
        centers = [[0.24, 0.24, 0.35], [0.28, 0.20, 0.42]]

    _, sys_omm, _, _ = alanine()
    omm_m = Metadynamics(sys_omm, vlist, temperature=300, height=1.5, bias_factor=6.0, pace=100, report_interval=100)
    ac_m = AcemdMetadynamics(vlist, temperature=300, height=1.5, bias_factor=6.0, pace=100, report_interval=100, grid=True)

    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    for c, h in zip(centers, [1.5, 0.9]):
        omm_m._deposit(c, h, ctx)
        ac_m.deposit_host(c, h, time_ps=0.0)

    st = ctx.getState(getEnergy=True, getForces=True, groups=1 << omm_m.force.getForceGroup())
    omm_e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    omm_f = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    unb_f = _acemd_unbiased_forces(sys_ac, positions)
    res = ac_m.run(sys_ac, positions, steps=0, timestep=2.0, thermostat=False, stepzero=True,
                   precision="mixed", deterministic=True)
    ac_f = res["forces"] * KCAL_A_TO_KJ_NM - unb_f
    ac_e = res["state"]["energy_kJ"]

    assert abs(ac_e - omm_e) < 1e-11
    np.testing.assert_allclose(ac_f, omm_f, atol=2e-4, rtol=1e-4)
    np.testing.assert_allclose(ac_m.bias_grid(), omm_m.grid, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(ac_m.free_energy(), omm_m.free_energy(), atol=1e-11, rtol=1e-11)
    ac_m.close()


def test_metadynamics_direct_vs_grid_mode():
    """AcemdMetadynamics(grid=False) agrees with grid=True on smooth hills."""
    from plumm.acemd import AcemdMetadynamics

    _, sys_ac, positions, variables = alanine()
    unb_f = _acemd_unbiased_forces(sys_ac, positions)
    with (
        AcemdMetadynamics(variables, temperature=300, height=1.2, bias_factor=6.0, pace=100, grid=True) as m_grid,
        AcemdMetadynamics(variables, temperature=300, height=1.2, bias_factor=6.0, pace=100, grid=False) as m_dir,
    ):
        for c, h in ([[-1.1, 0.7], 1.2], [[-0.9, 1.0], 0.8]):
            m_grid.deposit_host(c, h)
            m_dir.deposit_host(c, h)
        r_g = m_grid.run(sys_ac, positions, steps=0, timestep=2.0, thermostat=False, stepzero=True, deterministic=True)
        r_d = m_dir.run(sys_ac, positions, steps=0, timestep=2.0, thermostat=False, stepzero=True, deterministic=True)
        assert abs(r_g["state"]["energy_kJ"] - r_d["state"]["energy_kJ"]) < 1e-4
        fg = r_g["forces"] * KCAL_A_TO_KJ_NM - unb_f
        fd = r_d["forces"] * KCAL_A_TO_KJ_NM - unb_f
        np.testing.assert_allclose(fg, fd, atol=5e-3, rtol=5e-3)


def test_eabf_step0_and_multistep_md_and_drr_outputs(tmp_path):
    """AcemdExtendedABF runs GPU eABF+CZAR, matches step-0 ExtendedABF, and writes DRR files."""
    from plumm.abf import ExtendedABF, read_gradients
    from plumm.acemd import AcemdExtendedABF

    _, sys_ac, positions, variables = alanine()
    _, sys_omm, _, _ = alanine()
    seed = 1234567

    omm_abf = ExtendedABF(sys_omm, variables, temperature=300, bins=24, kappa=200.0, tau=0.5,
                          friction=8.0, full_samples=50, seed=seed, report_interval=50, backend="host")
    ctx = mm.Context(sys_omm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    omm_abf._dt = 0.002
    omm_abf._c1 = np.exp(-0.5 * omm_abf.friction * omm_abf._dt)
    omm_abf._c2 = np.sqrt(omm_abf.extended_kT * (1.0 - omm_abf._c1 ** 2) / omm_abf.mass)
    cv0 = np.array([v.normalize(x) for v, x in zip(variables, omm_abf.force.getCollectiveVariableValues(ctx))])
    omm_abf._calculate(cv0)
    omm_abf._update(0)

    out_dir = tmp_path / "eabf"
    with AcemdExtendedABF(variables, temperature=300, bins=24, kappa=200.0, tau=0.5, friction=8.0,
                          full_samples=50, seed=seed, report_interval=50, output_dir=out_dir) as ac_abf:
        r0 = ac_abf.run(sys_ac, positions, steps=0, timestep=2.0, thermostat=False, stepzero=True,
                        precision="mixed", deterministic=True)
        st0 = r0["state"]
        assert st0["initialized"]
        assert st0["last_step"] == 0
        np.testing.assert_allclose(st0["lambda_force"], omm_abf._lambda_force, atol=1e-12)
        np.testing.assert_allclose(st0["lambda"], omm_abf._lambda, atol=1e-12)
        np.testing.assert_allclose(st0["velocity"], omm_abf._velocity, atol=1e-12)
        np.testing.assert_allclose(st0["spring_force"], omm_abf._spring_force, atol=1e-12)
        assert abs(st0["energy_kJ"] - omm_abf._energy) < 1e-12

    out_md = tmp_path / "eabf_md"
    d_var = Variable(cvpack.Distance(4, 16, pbc=False, name="d4_16"), 0.05, 0.1, 0.8, 36)
    with AcemdExtendedABF([d_var], temperature=300, bins=35, kappa=500.0, tau=0.5, friction=8.0,
                          full_samples=20, extended_walls=[(0.15, 0.75)], extended_wall_kappa=1000.0,
                          seed=99, report_interval=50, output_dir=out_md) as eabf:
        res = eabf.run(sys_ac, positions, steps=500, timestep=2.0, temperature=300.0,
                       thermostat=True, precision="mixed", seed=42)
        assert res["state"]["last_step"] == 500
        assert int(eabf.counts("czar").sum()) == 501
        assert int(eabf.counts("abf").sum()) == 501
        centers, fe = eabf.free_energy("czar")
        assert centers.shape == (35, 1)
        assert np.isfinite(fe).sum() >= 2
        eabf.write_gradients()

    parsed = read_gradients(out_md / "eabf", estimator="czar")
    assert int(parsed["counts"].sum()) == 501
    assert (out_md / "eabf.czar.pmf").exists()
    assert (out_md / "COLVAR").exists()


def test_acemd_simulation_chunked_step_and_state_swap():
    """AcemdSimulation supports chunked step(), set_state(), and potential_energy_kJ()."""
    from plumm.acemd import AcemdHarmonicRestraint, AcemdSimulation

    _, sys_ac, positions, variables = alanine()
    with AcemdHarmonicRestraint(variables[0], center=-1.0, k=100.0) as rest:
        with AcemdSimulation(sys_ac, positions, biases=[rest], timestep=2.0, temperature=300.0,
                             thermostat=True, precision="mixed", seed=7) as sim:
            sim.step(100)
            assert sim.current_step == 100
            s1 = sim.state()
            e1 = sim.potential_energy_kJ()
            sim.step(100)
            assert sim.current_step == 200
            s2 = sim.state()
            assert not np.allclose(s1["positions"], s2["positions"])
            sim.set_state(positions=s1["positions"], velocities=s1["velocities"], box=s1["box"], tilt=s1["tilt"])
            e1_again = sim.potential_energy_kJ()
            assert abs(e1_again - e1) < 1e-3


@pytest.mark.parametrize("kind", ["opes", "opes_explore", "metad"])
def test_multiple_walkers_shared_bias_and_outputs(kind, tmp_path):
    """2-walker AcemdMultipleWalkers produces identical bias state on both walkers and clean outputs."""
    from plumm.acemd import AcemdMetadynamics, AcemdMultipleWalkers, AcemdOPES, AcemdOPESExplore
    from plumm.doctor import check_run

    _, sys0, pos0, variables = alanine()
    _, sys1, pos1, _ = alanine()
    d0, d1 = tmp_path / f"{kind}_w0", tmp_path / f"{kind}_w1"

    if kind == "opes":
        b0 = AcemdOPES(variables, temperature=300, barrier=30, pace=100, report_interval=100, output_dir=d0)
        b1 = AcemdOPES(variables, temperature=300, barrier=30, pace=100, report_interval=100, output_dir=d1)
    elif kind == "opes_explore":
        b0 = AcemdOPESExplore(variables, temperature=300, barrier=30, pace=100, report_interval=100, output_dir=d0)
        b1 = AcemdOPESExplore(variables, temperature=300, barrier=30, pace=100, report_interval=100, output_dir=d1)
    else:
        b0 = AcemdMetadynamics(variables, temperature=300, height=1.2, bias_factor=6.0, pace=100,
                               report_interval=100, output_dir=d0, grid=True)
        b1 = AcemdMetadynamics(variables, temperature=300, height=1.2, bias_factor=6.0, pace=100,
                               report_interval=100, output_dir=d1, grid=True)

    with AcemdMultipleWalkers([b0, b1]) as mw:
        mw.run([sys0, sys1], [pos0, pos1], steps=500, timestep=2.0, temperature=300.0, seeds=[11, 22])
        if kind == "metad":
            assert b0.state()["hill_count"] == 10
            assert b1.state()["hill_count"] == 10
            np.testing.assert_allclose(b0.bias_grid(), b1.bias_grid(), atol=1e-13, rtol=1e-13)
            assert (d0 / "HILLS").exists() and not (d1 / "HILLS").exists()
        else:
            assert b0.state()["deposition_count"] == 10
            assert b1.state()["deposition_count"] == 10
            np.testing.assert_allclose(b0.kernels(), b1.kernels(), atol=1e-13, rtol=1e-13)
            assert abs(b0.state()["zed"] - b1.state()["zed"]) < 1e-13
            assert (d0 / "KERNELS").exists() and not (d1 / "KERNELS").exists()

    assert (d0 / "COLVAR").exists() and (d1 / "COLVAR").exists()
    rep0 = check_run(d0, kernels_per_deposition=2)
    assert not rep0.errors, f"plumm check walker 0 errors: {rep0.errors}"


@pytest.mark.parametrize("bias_order", ["consistent", "plumed"])
def test_replica_exchange_hrex_with_restraints_and_opes(bias_order, tmp_path):
    """3-replica AcemdReplicaExchange runs HREX with restraints and OPES, swapping configs and logging."""
    from plumm.acemd import AcemdHarmonicRestraint, AcemdOPES, AcemdReplicaExchange, AcemdSimulation
    from plumm.io import read_table

    _, sys0, pos0, variables = alanine()
    _, sys1, pos1, _ = alanine()
    _, sys2, pos2, _ = alanine()

    b0 = AcemdHarmonicRestraint(variables[0], center=-1.2, k=5.0)
    b1 = AcemdOPES(variables, temperature=300, barrier=20, pace=100, report_interval=100, output_dir=tmp_path / "r1")
    b2 = AcemdHarmonicRestraint(variables[0], center=-1.1, k=5.0)

    sims = [
        AcemdSimulation(sys0, pos0, biases=[b0], timestep=2.0, temperature=300.0, seed=101),
        AcemdSimulation(sys1, pos1, biases=[b1], timestep=2.0, temperature=300.0, seed=102),
        AcemdSimulation(sys2, pos2, biases=[b2], timestep=2.0, temperature=300.0, seed=103),
    ]
    out_dir = tmp_path / f"hrex_{bias_order}"
    with AcemdReplicaExchange(sims, [b0, b1, b2], temperature=300.0, exchange_interval=100,
                              seed=42, output_dir=out_dir, bias_order=bias_order) as hrex:
        hrex.step(600)
        rates = hrex.acceptance_rates()
        assert hrex.attempt_count == 6
        assert len(rates) == 2
        assert np.all(np.isfinite(rates))
        assert np.any(rates > 0.0)
        assert sorted(hrex.replica_index) == [0, 1, 2]

    ex_fields, _, ex_data = read_table(out_dir / "EXCHANGES")
    ri_fields, _, ri_data = read_table(out_dir / "REPLICA_INDEX")
    assert ex_fields == ["time", "step", "replica_a", "replica_b", "delta", "probability", "accepted"]
    assert ri_fields == ["time", "step", "r0", "r1", "r2"]
    assert len(ex_data) == 6
    assert len(ri_data) == 6
    from openmm.app.internal.xtc_utils import read_xtc
    for rank in range(3):
        traj = out_dir / str(rank) / "trajectory.xtc"
        assert traj.is_file()
        coords, _, times, steps = read_xtc(os.fsencode(traj))
        assert coords.shape == (22, 3, 7)
        np.testing.assert_array_equal(steps, np.arange(0, 700, 100, dtype=np.int32))
        np.testing.assert_allclose(times, steps * 0.002, atol=1e-4)


_SOLVATED_CACHE = None


def _solvated_alanine_periodic():
    """Cached small periodic solvated alanine dipeptide (~1,800 atoms) for FrameCV/NPT tests."""
    global _SOLVATED_CACHE
    if _SOLVATED_CACHE is None:
        top, _, pos, _ = alanine()
        ff = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
        modeller = app.Modeller(top, pos)
        modeller.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(2.6, 2.6, 2.6) * unit.nanometer)
        system = ff.createSystem(
            modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
            constraints=app.HBonds, rigidWater=True,
        )
        _SOLVATED_CACHE = (
            mm.XmlSerializer.serialize(system),
            np.asarray(modeller.positions.value_in_unit(unit.nanometer), dtype=np.float64) * unit.nanometer,
        )
    sys_xml, pos = _SOLVATED_CACHE
    return mm.XmlSerializer.deserialize(sys_xml), pos


@pytest.mark.parametrize("expr,use_center", [
    ("z", False),
    ("sqrt(x*x+y*y)", True),
    ("(sqrt(x*x+y*y)-(0.9)+0.5*z)*step(-z+1.2)+(sqrt(x*x+y*y)-0.3)*step(z-1.2)", True),
])
def test_frame_distance_step0_force_and_energy_parity(expr, use_center):
    """FrameDistance (z, radius, SH3 funnel expression) matches OpenMM Reference to machine/FP32 precision."""
    from plumm import Center, FittedFrame, FrameDistance, HarmonicRestraint, Variable
    from plumm.acemd import AcemdHarmonicRestraint, run_acemd

    system, pos = _solvated_alanine_periodic()
    pos_nm = pos.value_in_unit(unit.nanometer)
    tmpl_atoms = [4, 6, 8, 10, 14, 16, 18]
    # Rotate and shift reference slightly so Kearsley rotation is nontrivial
    rng = np.random.default_rng(7)
    ref = pos_nm[tmpl_atoms] + rng.normal(0.0, 0.03, size=(len(tmpl_atoms), 3))
    weights = np.array([1.0, 2.0, 1.5, 1.0, 0.5, 1.0, 1.2])
    frame = FittedFrame(ref, tmpl_atoms, weights, pbc=True)
    origin = pos_nm[tmpl_atoms].mean(axis=0) - np.array([0.05, 0.03, 0.15])
    point = Center([1, 5, 9, 15]) if use_center else 15
    cv = FrameDistance(frame, origin, point, expr, pbc=True, name="fdist")
    var = Variable(cv, None, -10.0, 10.0, 21)

    # OpenMM Reference unbiased vs restrained
    sys_u = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    sys_b = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    HarmonicRestraint(sys_b, var, center=-0.25, k=250.0, backend="host")

    def ref_eval(s):
        ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        ctx.setPositions(pos)
        st = ctx.getState(getEnergy=True, getForces=True)
        return (
            st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
        )

    e_u_ref, f_u_ref = ref_eval(sys_u)
    e_b_ref, f_b_ref = ref_eval(sys_b)
    e_bias_ref = e_b_ref - e_u_ref
    f_bias_ref = f_b_ref - f_u_ref

    # Reference CV value
    cv_val_ref, _ = cv._FrameCVKernel__evaluate if hasattr(cv, "_FrameCVKernel__evaluate") else (None, None)
    del cv_val_ref
    ctx_cv = mm.Context(sys_u, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx_cv.setPositions(pos)
    cv_ref = float(cv.getEffectiveEnergy(ctx_cv) if hasattr(cv, "getEffectiveEnergy") else
                   cv._kernel_eval if hasattr(cv, "_kernel_eval") else 0.0)
    del cv_ref
    from plumm.frame import _FrameCVKernel
    box_nm = np.array([v.value_in_unit(unit.nanometer) for v in system.getDefaultPeriodicBoxVectors()])
    cv_ref, _ = _FrameCVKernel(cv._spec).evaluate(pos_nm[cv._particles], box_nm)

    # ACEMD unbiased vs restrained
    res_u = run_acemd(system, pos, biases=[], steps=0, stepzero=True, deterministic=True, thermostat=False)
    with AcemdHarmonicRestraint(var, center=-0.25, k=250.0, system=system) as r:
        res_b = run_acemd(system, pos, biases=[r], steps=0, stepzero=True, deterministic=True, thermostat=False)
        st = res_b["states"][0]

    f_bias_ac = (res_b["forces"] - res_u["forces"]) * (4.184 * 10.0)
    assert abs(st["cvs"][0] - cv_ref) < 1e-12
    assert abs(st["energy_kJ"] - e_bias_ref) < 1e-10
    assert np.max(np.abs(f_bias_ac - f_bias_ref)) < 1e-3


def test_frame_coordination_step0_force_and_energy_parity():
    """FrameCoordination on solvent oxygens with RationalSwitch + D_MAX matches OpenMM Reference."""
    from plumm import FittedFrame, FrameCoordination, HarmonicRestraint, RationalSwitch, Variable
    from plumm.acemd import AcemdHarmonicRestraint, run_acemd
    from plumm.frame import _FrameCVKernel

    system, pos = _solvated_alanine_periodic()
    pos_nm = pos.value_in_unit(unit.nanometer)
    tmpl_atoms = [4, 6, 8, 10, 14, 16, 18]
    rng = np.random.default_rng(13)
    ref = pos_nm[tmpl_atoms] + rng.normal(0.0, 0.025, size=(len(tmpl_atoms), 3))
    frame = FittedFrame(ref, tmpl_atoms, pbc=True)
    origin = pos_nm[tmpl_atoms].mean(axis=0)
    # All water oxygens (solute has 22 atoms; TIP3P waters follow every 3 atoms)
    water_o = list(range(22, system.getNumParticles(), 3))
    assert len(water_o) > 100
    sw = RationalSwitch(0.25, 0.0, 2, 6, d_max=0.6)
    cv = FrameCoordination(frame, origin, water_o, switch=sw, pbc=True, name="nv9")
    var = Variable(cv, None, 0.0, float(len(water_o)), 21)

    box_nm = np.array([v.value_in_unit(unit.nanometer) for v in system.getDefaultPeriodicBoxVectors()])
    cv_ref, _ = _FrameCVKernel(cv._spec).evaluate(pos_nm[cv._particles], box_nm)
    assert cv_ref > 0.1  # ensure active waters inside D_MAX

    sys_u = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    sys_b = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    HarmonicRestraint(sys_b, var, center=cv_ref + 0.5, k=50.0, backend="host")

    def ref_eval(s):
        ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        ctx.setPositions(pos)
        st = ctx.getState(getEnergy=True, getForces=True)
        return (
            st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
        )

    e_u_ref, f_u_ref = ref_eval(sys_u)
    e_b_ref, f_b_ref = ref_eval(sys_b)
    e_bias_ref = e_b_ref - e_u_ref
    f_bias_ref = f_b_ref - f_u_ref

    res_u = run_acemd(system, pos, biases=[], steps=0, stepzero=True, deterministic=True, thermostat=False)
    with AcemdHarmonicRestraint(var, center=cv_ref + 0.5, k=50.0, system=system) as r:
        res_b = run_acemd(system, pos, biases=[r], steps=0, stepzero=True, deterministic=True, thermostat=False)
        st = res_b["states"][0]

    f_bias_ac = (res_b["forces"] - res_u["forces"]) * (4.184 * 10.0)
    assert abs(st["cvs"][0] - cv_ref) < 1e-12
    assert abs(st["energy_kJ"] - e_bias_ref) < 1e-10
    assert np.max(np.abs(f_bias_ac - f_bias_ref)) < 1e-3


def test_opes_expanded_force_scaling_and_unscaled_cobias():
    """AcemdOPESExpanded scales physical forces by (1 + dV/dU) while leaving PLUMM CV biases unscaled."""
    from plumm import MultiThermal
    from plumm.acemd import AcemdHarmonicRestraint, AcemdOPESExpanded, AcemdSimulation

    _, system, pos, variables = alanine()
    # 1. Measure unbiased physical energy and forces
    with AcemdSimulation(system, pos, biases=[], timestep=2.0, temperature=300.0,
                         thermostat=False, deterministic=True) as sim_u:
        u_phys_kJ = sim_u.potential_energy_kJ()
        f_phys = sim_u.forces()

    # 2. Measure standalone harmonic restraint energy and forces
    r_only = AcemdHarmonicRestraint(variables[0], center=0.5, k=120.0)
    with AcemdSimulation(system, pos, biases=[r_only], timestep=2.0, temperature=300.0,
                         thermostat=False, deterministic=True) as sim_r:
        u_with_r_kJ = sim_r.potential_energy_kJ()
        f_with_r = sim_r.forces()
    r_only.close()
    e_restraint_kJ = u_with_r_kJ - u_phys_kJ
    f_restraint = f_with_r - f_phys

    # 3. Attach both AcemdHarmonicRestraint and AcemdOPESExpanded with known DeltaF
    temps = [300.0, 330.0, 370.0]
    kT = 300.0 * unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)
    slopes = [(300.0 / t - 1.0) / kT for t in temps]
    # Choose DeltaF near d_k * U so all temperatures have nontrivial Boltzmann weights
    delta_f = [kT * d * u_phys_kJ for d in slopes]

    r_both = AcemdHarmonicRestraint(variables[0], center=0.5, k=120.0)
    exp_bias = AcemdOPESExpanded(MultiThermal(temperatures=temps), temperature=300.0, pace=100)
    exp_bias.set_parameters(temps, delta_f)

    with AcemdSimulation(system, pos, biases=[r_both, exp_bias], timestep=2.0, temperature=300.0,
                         thermostat=False, deterministic=True) as sim_both:
        u_total_kJ = sim_both.potential_energy_kJ()
        f_total = sim_both.forces()
        st = exp_bias.state()
    r_both.close()
    exp_bias.close()

    # Analytical V(U) and dV/dU
    exps = [-d * u_phys_kJ + f / kT for d, f in zip(slopes, delta_f)]
    top = max(exps)
    ws = [math.exp(x - top) for x in exps]
    v_ref = -kT * (top + math.log(sum(ws) / len(ws)))
    dv_du_ref = kT * sum(d * w for d, w in zip(slopes, ws)) / sum(ws)

    assert abs(st["phys_energy_kJ"] - u_phys_kJ) < 1e-6
    assert abs(st["energy_kJ"] - v_ref) < 1e-10
    assert abs(st["dV_dU"] - dv_du_ref) < 1e-12
    assert abs(u_total_kJ - (u_phys_kJ + e_restraint_kJ + v_ref)) < 1e-6

    # Physical forces must be scaled by (1 + dV/dU); restraint force must NOT be scaled!
    expected_f = (1.0 + dv_du_ref) * f_phys + f_restraint
    assert abs(dv_du_ref) > 0.05  # nontrivial scaling
    assert np.max(np.abs(f_total - expected_f)) < 5e-4


def test_opes_expanded_multistep_auto_temp_steps_and_npt(tmp_path):
    """AcemdOPESExpanded runs auto temp_steps estimation, updates DeltaF on GPU inside CUDA graphs + NPT."""
    from plumm import MultiThermal
    from plumm.acemd import AcemdOPESExpanded, AcemdSimulation
    from plumm.io import read_table

    system, pos = _solvated_alanine_periodic()
    system.addForce(mm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))
    out_dir = tmp_path / "opesX"

    with AcemdOPESExpanded(
        MultiThermal(temp_max=370.0), temperature=300.0, pace=10, observation_steps=5,
        print_stride=2, report_interval=10, output_dir=out_dir,
    ) as bias:
        with AcemdSimulation(system, pos, biases=[bias], timestep=2.0, temperature=300.0,
                             damping=1.0, thermostat=True, barostat=True, seed=123) as sim:
            sim.step(120)
            st = bias.state()
            sim.flush_outputs()

        assert st["count"] >= 2
        assert not st["automatic"]
        assert st["counter"] == 8  # init at step 50 (counter=1), then steps 60,70,80,90,100,110,120 -> 8
        assert np.all(np.isfinite(st["delta_f_values"]))
        assert math.isfinite(st["rct"])
        assert st["temperatures"][0] == pytest.approx(300.0, rel=1e-6)
        assert st["temperatures"][-1] == pytest.approx(370.0, rel=1e-6)

    cv_fields, _, cv_data = read_table(out_dir / "COLVAR")
    df_fields, df_consts, df_data = read_table(out_dir / "DELTAFS")
    assert cv_fields == ["time", "ene", "opesX.bias"]
    assert len(cv_data) == 13  # steps 0, 10, ..., 120
    assert df_fields[:2] == ["time", "rct"]
    assert len(df_fields) == 2 + st["count"]
    assert df_consts["print_stride"] == "2"
    assert len(df_data) >= 4


def test_mpi_replica_exchange_matches_in_process_hrex(tmp_path):
    """AcemdMPIReplicaExchange (collective pairwise sendrecv + allgather) matches AcemdReplicaExchange exactly."""
    import queue
    import threading
    from plumm.acemd import AcemdHarmonicRestraint, AcemdMPIReplicaExchange, AcemdReplicaExchange, AcemdSimulation

    # In-process multi-thread MPI communicator faithfully implementing MPI_COMM_WORLD semantics.
    class _LocalCommHub:
        def __init__(self, size):
            self.size = size
            self.barrier = threading.Barrier(size)
            self.shared = {}
            self.mailboxes = {(s, d, t): queue.Queue() for s in range(size) for d in range(size) for t in (10, 11)}

    class _LocalComm:
        def __init__(self, hub, rank):
            self._hub, self._rank = hub, rank

        def Get_rank(self):
            return self._rank

        def Get_size(self):
            return self._hub.size

        def Barrier(self):
            self._hub.barrier.wait()

        def bcast(self, value, root=0):
            if self._rank == root:
                self._hub.shared["bcast"] = value
            self._hub.barrier.wait()
            out = self._hub.shared["bcast"]
            self._hub.barrier.wait()
            return out

        def allgather(self, value):
            self._hub.shared[("ag", self._rank)] = value
            self._hub.barrier.wait()
            out = [self._hub.shared[("ag", r)] for r in range(self._hub.size)]
            self._hub.barrier.wait()
            return out

        def sendrecv(self, sendobj, dest, sendtag, source, recvtag):
            self._hub.mailboxes[(self._rank, dest, sendtag)].put(sendobj)
            return self._hub.mailboxes[(source, self._rank, recvtag)].get()

    hub = _LocalCommHub(2)
    mpi_out = tmp_path / "mpi_hrex"
    errors = []

    def worker(rank):
        try:
            comm = _LocalComm(hub, rank)
            _, system, pos, variables = alanine()
            center = -1.2 if rank == 0 else -1.1
            bias = AcemdHarmonicRestraint(variables[0], center=center, k=5.0)
            sim = AcemdSimulation(system, pos, biases=[bias], timestep=2.0, temperature=300.0, seed=101 + rank)
            with AcemdMPIReplicaExchange(
                sim, bias, temperature=300.0, exchange_interval=50,
                seed=77, output_dir=mpi_out, bias_order="consistent", comm=comm,
            ) as hrex:
                hrex.step(200)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors

    ex_fields, _, ex_data = read_table(mpi_out / "EXCHANGES")
    ri_fields, _, ri_data = read_table(mpi_out / "REPLICA_INDEX")
    assert ex_fields == ["time", "step", "replica_a", "replica_b", "delta", "probability", "accepted"]
    assert ri_fields == ["time", "step", "r0", "r1"]
    assert len(ex_data) == 2
    assert len(ri_data) == 4

    # Deterministic bit-for-bit parity with in-process AcemdReplicaExchange
    _, sys0, pos0, v0 = alanine()
    _, sys1, pos1, v1 = alanine()
    b0 = AcemdHarmonicRestraint(v0[0], center=-1.2, k=5.0)
    b1 = AcemdHarmonicRestraint(v1[0], center=-1.1, k=5.0)
    sims = [
        AcemdSimulation(sys0, pos0, biases=[b0], timestep=2.0, temperature=300.0, seed=101),
        AcemdSimulation(sys1, pos1, biases=[b1], timestep=2.0, temperature=300.0, seed=102),
    ]
    ref_out = tmp_path / "ref_hrex"
    with AcemdReplicaExchange(sims, [b0, b1], temperature=300.0, exchange_interval=50,
                              seed=77, output_dir=ref_out, bias_order="consistent") as hrex:
        hrex.step(200)
    _, _, ex_ref = read_table(ref_out / "EXCHANGES")
    _, _, ri_ref = read_table(ref_out / "REPLICA_INDEX")
    assert np.allclose(ex_data, ex_ref, rtol=1e-5, atol=1e-5)
    assert np.array_equal(ri_data, ri_ref)
    from openmm.app.internal.xtc_utils import read_xtc
    for rank in range(2):
        mpi_traj = mpi_out / str(rank) / "trajectory.xtc"
        ref_traj = ref_out / str(rank) / "trajectory.xtc"
        assert mpi_traj.is_file() and ref_traj.is_file()
        c_mpi, _, t_mpi, s_mpi = read_xtc(os.fsencode(mpi_traj))
        c_ref, _, t_ref, s_ref = read_xtc(os.fsencode(ref_traj))
        np.testing.assert_array_equal(s_mpi, [0, 50, 100, 150, 200])
        np.testing.assert_array_equal(s_mpi, s_ref)
        np.testing.assert_allclose(t_mpi, t_ref, atol=1e-5)
        np.testing.assert_allclose(c_mpi, c_ref, atol=5e-3)

    # Disabling trajectories via trajectory_interval=0 writes no trajectory.xtc files.
    _, s0, p0, _ = alanine()
    _, s1, p1, _ = alanine()
    no_traj = tmp_path / "no_traj"
    with AcemdReplicaExchange(
        [AcemdSimulation(s0, p0, timestep=2.0, temperature=300.0, seed=1),
         AcemdSimulation(s1, p1, timestep=2.0, temperature=300.0, seed=2)],
        temperature=300.0, exchange_interval=50, seed=7, output_dir=no_traj, trajectory_interval=0,
    ) as hrex:
        hrex.step(100)
    assert not (no_traj / "0" / "trajectory.xtc").exists()
    assert not (no_traj / "1" / "trajectory.xtc").exists()


def test_replica_exchange_plumed_bias_order_holds_until_after_own_energy(tmp_path):
    """On a deposition step, bias_order='plumed' evaluates u_own before the hill and u_cross after it
    (shifting delta upward by beta*V_hill(x_partner) >= 0 relative to 'consistent', never downward)."""
    from plumm.acemd import AcemdMetadynamics, AcemdReplicaExchange, AcemdSimulation

    deltas = {}
    for order in ("consistent", "plumed"):
        _, s0, p0, v0 = alanine()
        _, s1, p1, v1 = alanine()
        b0 = AcemdMetadynamics([v0[0]], temperature=300.0, height=4.0, pace=10, report_interval=10, grid=False)
        b1 = AcemdMetadynamics([v1[0]], temperature=300.0, height=4.0, pace=10, report_interval=10, grid=False)
        sims = [
            AcemdSimulation(s0, p0, biases=[b0], timestep=1.0, temperature=300.0, seed=11, deterministic=True),
            AcemdSimulation(s1, p1, biases=[b1], timestep=1.0, temperature=300.0, seed=22, deterministic=True),
        ]
        out = tmp_path / f"order_{order}"
        with AcemdReplicaExchange(sims, [b0, b1], temperature=300.0, exchange_interval=10,
                                  seed=7, output_dir=out, bias_order=order, trajectory_interval=0) as hrex:
            hrex.step(10)
            deltas[order] = hrex._exchanges_log[0][4]
            assert b0.state()["hill_count"] == 1 and b1.state()["hill_count"] == 1
    # At step 10 (first hill deposited), "plumed" adds the new hill only to partner cross-terms (>= 0).
    assert deltas["plumed"] > deltas["consistent"] + 1e-4


def test_mpi_replica_exchange_mpirun_subprocess(tmp_path):
    """Real 2-rank mpirun test for AcemdMPIReplicaExchange (skipped if host mpirun/mpi4py PMI disagrees)."""
    import shutil
    import subprocess

    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("mpirun not available")
    env = os.environ.copy()
    env.setdefault("OMPI_ALLOW_RUN_AS_ROOT", "1")
    env.setdefault("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")
    probe = subprocess.run(
        [mpirun, "-np", "2", sys.executable, "-c",
         "from mpi4py import MPI; import sys; sys.exit(0 if MPI.COMM_WORLD.Get_size() == 2 else 2)"],
        env=env, capture_output=True, text=True, timeout=30,
    )
    if probe.returncode != 0:
        pytest.skip("mpirun -np 2 does not form a 2-rank mpi4py communicator on this host")

    script = tmp_path / "run_mpi_hrex.py"
    mpi_out = tmp_path / "mpi_hrex"
    script.write_text(f"""
from mpi4py import MPI
from plumm.acemd import AcemdHarmonicRestraint, AcemdMPIReplicaExchange, AcemdSimulation
from plumm.systems import alanine

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
_, system, pos, variables = alanine()
bias = AcemdHarmonicRestraint(variables[0], center=-1.2 if rank == 0 else -1.1, k=5.0)
sim = AcemdSimulation(system, pos, biases=[bias], timestep=2.0, temperature=300.0, seed=101 + rank)
with AcemdMPIReplicaExchange(sim, bias, temperature=300.0, exchange_interval=50,
                             seed=77, output_dir={str(mpi_out)!r}, bias_order="consistent", comm=comm) as hrex:
    hrex.step(200)
""")
    res = subprocess.run(
        [mpirun, "-np", "2", sys.executable, str(script)],
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == 0, f"mpirun failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    _, _, ex_data = read_table(mpi_out / "EXCHANGES")
    assert len(ex_data) == 2


def test_read_plumed_acemd_end_to_end(tmp_path):
    """read_plumed_acemd translates a FIT_TO_TEMPLATE + funnel + NV9 + RMSD + OPES_EXPANDED plumed.dat."""
    from plumm.acemd import AcemdOPESExpanded, AcemdOPESExplore, AcemdSimulation, read_plumed_acemd

    system, pos = _solvated_alanine_periodic()
    pos_nm = pos.value_in_unit(unit.nanometer)
    tmpl = [4, 6, 8, 10, 14, 16, 18]
    pdb_lines = [
        f"ATOM  {a + 1:5d}  CA  ALA X{i + 1:4d}    {pos_nm[a, 0]*10:8.3f}{pos_nm[a, 1]*10:8.3f}{pos_nm[a, 2]*10:8.3f}  1.00  1.00"
        for i, a in enumerate(tmpl)
    ]
    (tmp_path / "fit.pdb").write_text("\n".join(pdb_lines) + "\nEND\n")
    v1 = pos_nm[tmpl].mean(axis=0) - np.array([0.0, 0.0, 0.2])
    v9 = pos_nm[tmpl].mean(axis=0)
    n_atoms = system.getNumParticles()
    (tmp_path / "plumed.dat").write_text(f"""
FIT_TO_TEMPLATE STRIDE=1 REFERENCE=fit.pdb TYPE=OPTIMAL
WO: GROUP ATOMS=23-{n_atoms}:3
v1: FIXEDATOM AT={v1[0]:.4f},{v1[1]:.4f},{v1[2]:.4f}
v9: FIXEDATOM AT={v9[0]:.4f},{v9[1]:.4f},{v9[2]:.4f}
lig: CENTER ATOMS=2,6,10,16
d1: DISTANCE ATOMS=v1,lig COMPONENTS
radius: MATHEVAL ARG=d1.x,d1.y VAR=x,y FUNC=sqrt(x*x+y*y) PERIODIC=NO
funnel: MATHEVAL ARG=radius,d1.z VAR=r,z FUNC=(r-(0.9)+0.5*z)*step(-z+1.2)+(r-0.3)*step(z-1.2) PERIODIC=NO
UPPER_WALLS AT=0 ARG=funnel KAPPA=1000.0 LABEL=funnelwall
UPPER_WALLS AT=2.0 ARG=d1.z KAPPA=1000.0 EXP=2 LABEL=upper_wall
LOWER_WALLS AT=-0.5 ARG=d1.z KAPPA=1000.0 EXP=2 LABEL=lower_wall
NV9: COORDINATION GROUPA=v9 GROUPB=WO SWITCH={{RATIONAL D_0=0.0 R_0=0.25 NN=2 MM=6 D_MAX=0.6}} NLIST NL_CUTOFF=2.0 NL_STRIDE=20
rmsdINIT: RMSD REFERENCE=fit.pdb TYPE=OPTIMAL
rmsdwallINIT: UPPER_WALLS ARG=rmsdINIT AT=0.2 KAPPA=1000.0 EXP=2 OFFSET=0
ene: ENERGY
ecv: ECV_MULTITHERMAL ARG=ene TEMP_MAX=350 TEMP_STEPS=4
opesX: OPES_EXPANDED ARG=ecv.* PACE=10
OPES_METAD_EXPLORE LABEL=opes ARG=d1.z,radius SIGMA=0.05,0.05 PACE=20 BARRIER=20
OPES_METAD_EXPLORE LABEL=opesE1 ARG=NV9 SIGMA=0.1 PACE=20 BARRIER=3
""")
    grids = {
        "d1.z": (-1.5, 3.0, 46),
        "radius": (0.0, 2.0, 41),
        "NV9": (0.0, 30.0, 61),
    }
    wall_bounds = {"funnel": (-2.0, 2.0), "d1.z": (-1.5, 3.0), "rmsdINIT": (0.0, 1.0)}
    parsed = read_plumed_acemd(
        tmp_path / "plumed.dat", system, tmp_path / "out", temperature=300.0,
        grids=grids, wall_bounds=wall_bounds, report={"opes": 20, "opesE1": 20, "opesX": 10},
    )
    assert any(isinstance(b, AcemdOPESExpanded) for b in parsed.biases)
    assert sum(isinstance(b, AcemdOPESExplore) for b in parsed.biases) == 2
    try:
        with AcemdSimulation(system, pos, biases=parsed.biases, timestep=2.0, temperature=300.0, seed=55) as sim:
            sim.step(40)
            e = sim.potential_energy_kJ()
            assert math.isfinite(e)
            sim.flush_outputs()
    finally:
        for b in parsed.biases:
            b.close()


@pytest.mark.plumed
@pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")
def test_acemd_matches_plumed_driver(tmp_path):
    """Direct oracle check against ``plumed driver --dump-forces`` for TORSION, METAD, OPES_METAD, and RMSD."""
    executable = shutil.which("plumed")
    assert executable, "PLUMM_TEST_PLUMED requested but no plumed executable found"

    _, sys_acemd, positions, variables = alanine()
    pos_nm = np.asarray(positions.value_in_unit(unit.nanometer), dtype=np.float64)
    n_atoms = pos_nm.shape[0]
    xyz = f"{n_atoms}\n10.0 10.0 10.0\n" + "".join(
        f"X {x:.12f} {y:.12f} {z:.12f}\n" for x, y, z in pos_nm
    )

    # 1. TORSION + METAD (stretched Gaussian hill) + RESTRAINT on RMSD TYPE=OPTIMAL.
    unb_f = _acemd_unbiased_forces(sys_acemd, positions)
    oracle_metad = tmp_path / "plumed_metad"
    oracle_metad.mkdir()
    (oracle_metad / "traj.xyz").write_text(xyz * 2)
    (oracle_metad / "plumed.dat").write_text(
        "phi: TORSION ATOMS=5,7,9,15 NOPBC\n"
        "psi: TORSION ATOMS=7,9,15,17 NOPBC\n"
        "metad: METAD ARG=phi,psi SIGMA=0.35,0.35 HEIGHT=1.5 PACE=1 BIASFACTOR=6 TEMP=300 FILE=HILLS\n"
        "PRINT ARG=phi,psi,metad.bias STRIDE=1 FILE=COLVAR FMT=%.14f\n"
    )
    subprocess.run(
        [executable, "driver", "--ixyz", "traj.xyz", "--length-units", "nm",
         "--dump-forces", "forces", "--dump-forces-fmt", "%.14f"],
        cwd=oracle_metad, check=True, capture_output=True, text=True,
    )
    _, _, p_colvar = read_table(oracle_metad / "COLVAR")
    _, _, p_hills = read_table(oracle_metad / "HILLS")
    # Frame 1 (index 1) sees the single hill deposited at frame 0 (index 0).
    p_phi, p_psi, p_bias = float(p_colvar[1, 1]), float(p_colvar[1, 2]), float(p_colvar[1, 3])
    blocks = (oracle_metad / "forces").read_text().splitlines()
    p_forces = np.array([[float(v) for v in row.split()[1:]]
                         for row in blocks[(n_atoms + 2) + 2 : 2 * (n_atoms + 2)]])

    with AcemdMetadynamics(variables, temperature=300, height=1.5, pace=100, bias_factor=6, grid=False) as ac_m:
        ac_m.deposit_host([float(p_hills[0, 1]), float(p_hills[0, 2])], float(p_hills[0, 5]), time_ps=0.0)
        ac_f, ac_st = _acemd_biased_step0(sys_acemd, positions, ac_m)
        ac_bias_f = ac_f - unb_f
    assert ac_st["cvs"][0] == pytest.approx(p_phi, abs=1e-10)
    assert ac_st["cvs"][1] == pytest.approx(p_psi, abs=1e-10)
    assert ac_st["energy"] == pytest.approx(p_bias, abs=1e-6)
    np.testing.assert_allclose(ac_bias_f, p_forces, atol=5e-3, rtol=1e-4)

    # 2. RMSD TYPE=OPTIMAL + harmonic RESTRAINT.
    rmsd_atoms = [1, 4, 6, 8, 14, 16, 18]
    ref_pos = _perturbed_reference(positions, seed=11, scale_nm=0.04)
    oracle_rmsd = tmp_path / "plumed_rmsd"
    oracle_rmsd.mkdir()
    (oracle_rmsd / "ref.pdb").write_text(
        "".join(
            f"ATOM  {idx+1:5d}  C   ALA A   1    {ref_pos[idx,0]*10:8.3f}{ref_pos[idx,1]*10:8.3f}{ref_pos[idx,2]*10:8.3f}  1.00  1.00\n"
            for idx in rmsd_atoms
        ) + "END\n"
    )
    (oracle_rmsd / "traj.xyz").write_text(xyz)
    (oracle_rmsd / "plumed.dat").write_text(
        "rmsd: RMSD REFERENCE=ref.pdb TYPE=OPTIMAL NOPBC\n"
        "re: RESTRAINT ARG=rmsd AT=0.02 KAPPA=200.0\n"
        "PRINT ARG=rmsd,re.bias STRIDE=1 FILE=COLVAR FMT=%.14f\n"
    )
    subprocess.run(
        [executable, "driver", "--ixyz", "traj.xyz", "--length-units", "nm",
         "--dump-forces", "forces", "--dump-forces-fmt", "%.14f"],
        cwd=oracle_rmsd, check=True, capture_output=True, text=True,
    )
    _, _, r_colvar = read_table(oracle_rmsd / "COLVAR")
    r_blocks = (oracle_rmsd / "forces").read_text().splitlines()
    r_forces = np.array([[float(v) for v in row.split()[1:]] for row in r_blocks[2 : n_atoms + 2]])
    # Match PDB 0.001 Å rounding in the reference coordinates.
    ref_rounded = np.round(ref_pos * 10.0, 3) / 10.0
    rmsd_var = Variable(PlumedRMSD(ref_rounded, rmsd_atoms, type="optimal", pbc=False, name="rmsd"),
                        0.05, 0.0, 2.0, 100)
    with AcemdHarmonicRestraint(rmsd_var, at=0.02, kappa=200.0) as ac_r:
        ac_rf, ac_rst = _acemd_biased_step0(sys_acemd, positions, ac_r)
        ac_r_bias_f = ac_rf - unb_f
    assert ac_rst["cvs"][0] == pytest.approx(float(r_colvar[0, 1]), abs=1e-7)
    assert ac_rst["energy"] == pytest.approx(float(r_colvar[0, 2]), abs=1e-5)
    np.testing.assert_allclose(ac_r_bias_f, r_forces, atol=5e-3, rtol=1e-4)


def _openmm_reference_energy_and_forces(system, positions, box=None):
    """Evaluate total potential energy (kJ/mol) and forces (kJ/mol/nm) on OpenMM Reference."""
    sys_copy = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    ctx = mm.Context(sys_copy, mm.VerletIntegrator(0.001 * unit.picosecond), mm.Platform.getPlatformByName("Reference"))
    if box is not None:
        ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(positions)
    st = ctx.getState(getEnergy=True, getForces=True)
    e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    frc = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    return e, frc


def _relative_unconstrained_force_error(system, positions, f_test, f_ref):
    """Relative RMS force error after projecting out constrained bond directions (matching rigid water / HBonds)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    x = np.asarray(positions.value_in_unit(unit.nanometer), dtype=np.float64)
    n = system.getNumParticles()
    diff = (f_test - f_ref).ravel()
    n_cons = system.getNumConstraints()
    if n_cons:
        rows, cols, vals = [], [], []
        for k in range(n_cons):
            i, j, _ = system.getConstraintParameters(k)
            r = x[i] - x[j]
            r /= np.linalg.norm(r)
            for d in range(3):
                rows.extend((k, k))
                cols.extend((3 * i + d, 3 * j + d))
                vals.extend((r[d], -r[d]))
        g = sp.csr_matrix((vals, (rows, cols)), shape=(n_cons, 3 * n))
        diff = diff - g.T @ spl.lsqr(g.T, diff, atol=1e-12, btol=1e-12, iter_lim=10000)[0]
    return float(np.sqrt((diff.reshape(-1, 3) ** 2).sum(1).mean() / (f_ref ** 2).sum(1).mean()))


def test_from_pdb_dodecahedron_hmr4fs_step0_parity_and_npt():
    """from_pdb(..., box_shape='dodecahedron', timestep=0.004, hydrogen_mass=3.0) matches OpenMM in ACEMD and runs NPT."""
    pytest.importorskip("pdbfixer")
    from plumm.acemd import AcemdSimulation, _box_from_system
    from plumm.prepare import from_pdb

    chignolin = Path(__file__).resolve().parent / "data" / "1uao.pdb"
    setup = from_pdb(chignolin, box_shape="dodecahedron", padding=0.9, ionic_strength=0.15,
                     timestep=0.004, hydrogen_mass=3.0, barostat=True)
    setup.minimize("CPU", tolerance=20.0, max_iterations=150)

    diag, tilt = _box_from_system(setup.system)
    assert tilt[0] == pytest.approx(0.0, abs=1e-10)
    assert tilt[1] == pytest.approx(0.5 * diag[0], rel=1e-5)
    assert tilt[2] == pytest.approx(0.5 * diag[1], rel=1e-5)

    e_omm, f_omm = _openmm_reference_energy_and_forces(setup.system, setup.positions, setup.box)
    with AcemdSimulation(setup.system, setup.positions, timestep=4.0, temperature=300.0,
                         thermostat=False, barostat=False, deterministic=True) as sim0:
        e_ac = sim0.potential_energy_kJ()
        f_ac = sim0.forces() * KCAL_A_TO_KJ_NM
    assert e_ac == pytest.approx(e_omm, rel=1e-3, abs=5.0)
    assert _relative_unconstrained_force_error(setup.system, setup.positions, f_ac, f_omm) < 2e-3

    # Verify periodic PlumedRMSD restraint parity in the triclinic dodecahedron box.
    ca_atoms = [a.index for a in setup.topology.atoms() if a.name == "CA"]
    ref_pos = _perturbed_reference(setup.positions, seed=19, scale_nm=0.04)
    rmsd_var = Variable(PlumedRMSD(ref_pos, ca_atoms, type="optimal", pbc=True, name="ca_rmsd"),
                        0.05, 0.0, 2.0, 100)
    sys_b = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(setup.system))
    HarmonicRestraint(sys_b, rmsd_var, center=0.02, k=200.0, backend="host")
    e_b_omm, f_b_omm = _openmm_reference_energy_and_forces(sys_b, setup.positions, setup.box)
    with AcemdHarmonicRestraint(rmsd_var, center=0.02, k=200.0, system=setup.system) as ac_r:
        with AcemdSimulation(setup.system, setup.positions, biases=[ac_r], timestep=4.0, temperature=300.0,
                             thermostat=False, barostat=False, deterministic=True) as sim_b:
            e_b_ac = sim_b.potential_energy_kJ()
            f_b_ac = sim_b.forces() * KCAL_A_TO_KJ_NM
            st_r = ac_r.state()
    assert st_r["energy_kJ"] == pytest.approx(e_b_omm - e_omm, rel=1e-4, abs=1e-3)
    assert e_b_ac - e_ac == pytest.approx(e_b_omm - e_omm, rel=1e-4, abs=1e-2)
    np.testing.assert_allclose(f_b_ac - f_ac, f_b_omm - f_omm, rtol=1e-3, atol=2e-2)

    # 4 fs HMR NPT stability with isotropic triclinic box scaling.
    with AcemdSimulation(setup.system, setup.positions, timestep=4.0, temperature=300.0,
                         damping=1.0, thermostat=True, barostat=True, seed=42) as sim_npt:
        sim_npt.step(250)  # 1.0 ps
        st = sim_npt.state()
        e_npt = sim_npt.potential_energy_kJ()
    assert st["step"] == 250
    assert math.isfinite(e_npt)
    assert np.all(np.isfinite(st["positions"]))
    assert st["tilt"][1] / st["box"][0] == pytest.approx(0.5, rel=1e-5)
    assert st["tilt"][2] / st["box"][1] == pytest.approx(0.5, rel=1e-5)


def test_from_pdb_cyclic_peptide_acemd_parity_and_npt(tmp_path):
    """Head-to-tail macrocyclic peptide from_pdb() matches OpenMM step-0 energy/forces and runs 4 fs HMR NPT in ACEMD."""
    pytest.importorskip("pdbfixer")
    from plumm.acemd import AcemdSimulation
    from plumm.prepare import from_pdb
    from _prepare_fixtures import make_cyclic_peptide_pdb

    pdb = make_cyclic_peptide_pdb(tmp_path / "cyclic.pdb")
    setup = from_pdb(pdb, box_shape="dodecahedron", padding=0.9, ionic_strength=0.0,
                     timestep=0.004, hydrogen_mass=3.0, barostat=True)
    setup.minimize("CPU", tolerance=20.0, max_iterations=150)

    e_omm, f_omm = _openmm_reference_energy_and_forces(setup.system, setup.positions, setup.box)
    with AcemdSimulation(setup.system, setup.positions, timestep=4.0, temperature=300.0,
                         thermostat=False, barostat=False, deterministic=True) as sim0:
        e_ac = sim0.potential_energy_kJ()
        f_ac = sim0.forces() * KCAL_A_TO_KJ_NM
    assert e_ac == pytest.approx(e_omm, rel=1e-3, abs=5.0)
    assert _relative_unconstrained_force_error(setup.system, setup.positions, f_ac, f_omm) < 2e-3

    solute = [r for r in setup.topology.residues() if r.name not in ("HOH", "NA", "CL")]
    c_last = next(a.index for a in solute[-1].atoms() if a.name == "C")
    n_first = next(a.index for a in solute[0].atoms() if a.name == "N")

    with AcemdSimulation(setup.system, setup.positions, timestep=4.0, temperature=300.0,
                         damping=1.0, thermostat=True, barostat=True, seed=17) as sim_npt:
        sim_npt.step(250)  # 1.0 ps
        st = sim_npt.state()
        e_npt = sim_npt.potential_energy_kJ()
    assert math.isfinite(e_npt) and np.all(np.isfinite(st["positions"]))
    pos_nm = st["positions"] * 0.1
    assert np.linalg.norm(pos_nm[c_last] - pos_nm[n_first]) == pytest.approx(0.1335, abs=0.02)


def test_from_pdb_zinc_coordination_acemd_parity_and_npt(tmp_path):
    """Zn(II)-coordinated peptide with CYM, HID/HIE, and coordination restraints matches OpenMM and runs NPT in ACEMD."""
    pytest.importorskip("pdbfixer")
    from plumm.acemd import AcemdSimulation
    from plumm.prepare import from_pdb
    from _prepare_fixtures import make_zn_finger_pdb

    pdb = make_zn_finger_pdb(tmp_path / "zn_finger.pdb")
    setup = from_pdb(pdb, keep_heterogens=("ZN",), box_shape="dodecahedron", padding=0.9,
                     ionic_strength=0.0, timestep=0.004, hydrogen_mass=3.0, barostat=True)
    setup.minimize("CPU", tolerance=20.0, max_iterations=150)

    e_omm, f_omm = _openmm_reference_energy_and_forces(setup.system, setup.positions, setup.box)
    with AcemdSimulation(setup.system, setup.positions, timestep=4.0, temperature=300.0,
                         thermostat=False, barostat=False, deterministic=True) as sim0:
        e_ac = sim0.potential_energy_kJ()
        f_ac = sim0.forces() * KCAL_A_TO_KJ_NM
    assert e_ac == pytest.approx(e_omm, rel=1e-3, abs=5.0)
    assert _relative_unconstrained_force_error(setup.system, setup.positions, f_ac, f_omm) < 2e-3

    rf = next(f for f in setup.system.getForces() if f.getName() == "metal_coordination_restraints")
    with AcemdSimulation(setup.system, setup.positions, timestep=4.0, temperature=300.0,
                         damping=1.0, thermostat=True, barostat=True, seed=23) as sim_npt:
        sim_npt.step(250)  # 1.0 ps
        st = sim_npt.state()
        e_npt = sim_npt.potential_energy_kJ()
    assert math.isfinite(e_npt) and np.all(np.isfinite(st["positions"]))
    pos_nm = st["positions"] * 0.1
    for k in range(rf.getNumBonds()):
        i, j, r0, _ = rf.getBondParameters(k)
        assert np.linalg.norm(pos_nm[i] - pos_nm[j]) == pytest.approx(r0.value_in_unit(unit.nanometer), abs=0.12)


class TestAcemdOffline:
    """Pure-Python checks for plumm.acemd that always run in CI without ACEMD or a GPU."""

    def test_box_from_system_dodecahedron_tilt(self):
        from plumm.acemd import _box_from_system

        L = 4.0  # nm
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(
            mm.Vec3(L, 0.0, 0.0) * unit.nanometer,
            mm.Vec3(0.0, L, 0.0) * unit.nanometer,
            mm.Vec3(0.5 * L, 0.5 * L, math.sqrt(0.5) * L) * unit.nanometer,
        )
        # NonbondedForce with CutoffPeriodic makes system.usesPeriodicBoundaryConditions() True.
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        system.addForce(nb)
        diag, tilt = _box_from_system(system)
        np.testing.assert_allclose(diag, [40.0, 40.0, math.sqrt(0.5) * 40.0], rtol=1e-12)
        np.testing.assert_allclose(tilt, [0.0, 20.0, 20.0], rtol=1e-12)

    def test_available_and_library_path_override(self, monkeypatch, tmp_path):
        from plumm import acemd

        missing = tmp_path / "does_not_exist.so"
        monkeypatch.setenv("PLUMM_ACEMD_LIBRARY", str(missing))
        monkeypatch.setattr(acemd, "_LIB", None)
        with pytest.raises(ImportError, match="does not exist"):
            acemd.library_path()
        assert acemd.available() is False
        with pytest.raises(ImportError, match="does not exist"):
            acemd.load()

    def test_require_acemd_fails_when_flag_set(self, monkeypatch):
        mod = sys.modules[__name__]
        monkeypatch.setattr(mod, "_ACEMD_IMPORTABLE", False)
        monkeypatch.setenv("PLUMM_TEST_ACEMD", "1")
        with pytest.raises(RuntimeError, match="PLUMM_TEST_ACEMD=1"):
            mod.require_acemd()

    def test_checkpoints_and_restart_fail_loudly(self):
        from plumm.acemd import (
            AcemdBiasStack,
            AcemdExtendedABF,
            AcemdMPIReplicaExchange,
            AcemdMetadynamics,
            AcemdMultipleWalkers,
            AcemdOPES,
            AcemdOPESExpanded,
            AcemdOPESExplore,
            AcemdReplicaExchange,
        )

        for cls in (
            AcemdOPES,
            AcemdOPESExplore,
            AcemdMetadynamics,
            AcemdBiasStack,
            AcemdOPESExpanded,
            AcemdExtendedABF,
            AcemdMultipleWalkers,
            AcemdReplicaExchange,
            AcemdMPIReplicaExchange,
        ):
            obj = cls.__new__(cls)
            with pytest.raises(NotImplementedError, match="checkpointing or restart"):
                obj.save_checkpoint()
            with pytest.raises(NotImplementedError, match="checkpointing or restart"):
                obj.load_checkpoint()

    def test_read_plumed_acemd_parses_cvs_and_rejects_restart(self, tmp_path):
        from plumm.acemd import read_plumed_acemd

        valid = tmp_path / "valid.dat"
        valid.write_text(
            "rg: GYRATION ATOMS=1-22\n"
            "ene: ENERGY\n"
            "ecv: ECV_MULTITHERMAL ARG=ene TEMP_MAX=350\n"
            "opesX: OPES_EXPANDED ARG=ecv.* PACE=50\n"
            "opes: OPES_METAD_EXPLORE ARG=rg SIGMA=0.05 PACE=50 BARRIER=20\n"
        )
        parsed = read_plumed_acemd(valid, None, biases=False)
        assert "rg" in parsed.cvs
        assert parsed.biases == []

        for label, bad_text in (
            ("restart_action", "RESTART\nrg: GYRATION ATOMS=1-22\n"),
            ("restart_explore", "rg: GYRATION ATOMS=1-22\nopes: OPES_METAD_EXPLORE ARG=rg SIGMA=0.05 PACE=10 BARRIER=20 RESTART=YES\n"),
            ("restart_expanded", "ene: ENERGY\necv: ECV_MULTITHERMAL ARG=ene TEMP_MAX=350\nx: OPES_EXPANDED ARG=ecv.* PACE=10 RESTART=YES\n"),
        ):
            p = tmp_path / f"{label}.dat"
            p.write_text(bad_text)
            with pytest.raises(ValueError, match="unsupported"):
                read_plumed_acemd(p, None, biases=False)


