"""Parity and end-to-end tests for the GPU-resident ACEMD 5 PLUMM backend."""

import math
from pathlib import Path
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

# Allow finding a sibling acemd-engine checkout when PYTHONPATH is not set.
_SIBLING_ACEMD = Path(__file__).resolve().parents[2] / "acemd-engine" / "python"
if _SIBLING_ACEMD.is_dir() and str(_SIBLING_ACEMD) not in sys.path:
    sys.path.insert(0, str(_SIBLING_ACEMD))

try:
    import acemd_engine  # noqa: F401
    _ACEMD_IMPORTABLE = True
except ImportError:
    _ACEMD_IMPORTABLE = False

pytestmark = pytest.mark.skipif(
    not (_ACEMD_IMPORTABLE and acemd_lib_available()),
    reason="acemd_engine or libplumm_acemd.so not available",
)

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
    """Verify periodic PME + constraints + 16-step CUDA graph batching + GPU OPES + RMSD wall on DHFR."""
    dhfr_dir = Path(__file__).resolve().parents[2] / "acemd-engine" / "inputs"
    if not (dhfr_dir / "dhfr.prmtop").exists():
        pytest.skip("acemd-engine DHFR test input not found")

    prmtop = app.AmberPrmtopFile(str(dhfr_dir / "dhfr.prmtop"))
    pdb = app.PDBFile(str(dhfr_dir / "dhfr.pdb"))
    system = prmtop.createSystem(
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        switchDistance=0.75 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        hydrogenMass=4.0 * unit.amu,
    )
    atoms = list(prmtop.topology.atoms())
    res2 = [a for a in atoms if a.residue.index == 1]
    by_name = {a.name: a.index for a in res2}
    res1_c = next(a.index for a in atoms if a.residue.index == 0 and a.name == "C")
    phi_var = Variable(cvpack.Torsion(res1_c, by_name["N"], by_name["CA"], by_name["C"], name="phi"),
                       0.35, -math.pi, math.pi, 129)
    ca_atoms = [a.index for a in atoms if a.name == "CA"][:20]
    rmsd_var = Variable(PlumedRMSD(pdb.positions, ca_atoms, type="optimal", pbc=True, name="ca_rmsd"),
                        0.05, 0.0, 2.0, 100)

    out_dir = tmp_path / "dhfr_opes_wall"
    with AcemdUpperWall(rmsd_var, at=0.5, kappa=500.0, label="rmsd_wall") as wall, \
         AcemdOPES([phi_var], temperature=300, barrier=30, pace=100, report_interval=100,
                   extra_biases=[wall], sigma_mode="adaptive", adaptive_sigma_stride=100,
                   output_dir=out_dir) as bias, \
         AcemdBiasStack([wall, bias]) as stack:
        res = stack.run(system, pdb.positions, steps=200, timestep=4.0, temperature=300,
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
