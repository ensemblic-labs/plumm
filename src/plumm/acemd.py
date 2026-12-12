"""GPU-resident PLUMM bias backend for the ACEMD 5 engine (acemd-engine).

Attaches PLUMM CVs, OPES (with optional GPU adaptive-sigma fluctuation tracking,
update windows, excluded regions, and extra_biases), harmonic restraints, walls,
and moving restraints directly to ACEMD's force-evaluation stream through
``acemd5_add_bias_hook`` without running OpenMM at simulation time.

All CV values, energies, and output tables (``COLVAR``, ``KERNELS``) use
PLUMED/OpenMM units (nm, radians, kJ/mol, ps); conversions to and from ACEMD's
internal units (A, kcal/mol, AKMA) happen inside the CUDA kernels.
"""

import ctypes
import math
import os
from pathlib import Path
import tempfile

import cvpack
import numpy as np
import openmm as mm
from openmm import unit

from .io import TableWriter, periodic_metadata
from .variables import Variable, positive_int, scalar

CV_DISTANCE = 0
CV_TORSION = 1
CV_RMSD = 2
CV_ANGLE = 3
CV_RADIUS_OF_GYRATION = 4
CV_CENTROID_DISTANCE = 5
CV_PLUMED_RMSD = 7
CV_SWITCHING_SUM = 8

_VERSE_CODE = {"B": 0, "U": 1, "L": 2}

_LIB = None


def library_path():
    """Locate libplumm_acemd.so via $PLUMM_ACEMD_LIBRARY or next to this package."""
    env = os.environ.get("PLUMM_ACEMD_LIBRARY")
    if env:
        if not os.path.exists(env):
            raise ImportError(f"PLUMM_ACEMD_LIBRARY={env} does not exist")
        return os.path.abspath(env)
    here = Path(__file__).resolve().parent
    for cand in (here / "_acemd" / "libplumm_acemd.so",
                 here.parent.parent / "native" / "acemd" / "build" / "libplumm_acemd.so"):
        if cand.exists():
            return str(cand)
    raise ImportError("PLUMM ACEMD CUDA library not found; build native/acemd first")


def load():
    """Load libplumm_acemd.so and bind its C API once per process."""
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(library_path())
    vp = ctypes.c_void_p
    ip = ctypes.POINTER(ctypes.c_int)
    dp = ctypes.POINTER(ctypes.c_double)
    ci = ctypes.c_int
    cd = ctypes.c_double
    i64 = ctypes.c_int64
    i64p = ctypes.POINTER(ctypes.c_int64)

    lib.plumm_acemd_last_error.restype = ctypes.c_char_p

    # CVSet builder
    lib.plumm_acemd_cvset_create.restype = vp
    lib.plumm_acemd_cvset_destroy.argtypes = [vp]
    lib.plumm_acemd_cvset_add_distance.argtypes = [vp, ci, ci, ci]
    lib.plumm_acemd_cvset_add_distance.restype = ci
    lib.plumm_acemd_cvset_add_angle.argtypes = [vp, ci, ci, ci, ci]
    lib.plumm_acemd_cvset_add_angle.restype = ci
    lib.plumm_acemd_cvset_add_torsion.argtypes = [vp, ci, ci, ci, ci, ci]
    lib.plumm_acemd_cvset_add_torsion.restype = ci
    lib.plumm_acemd_cvset_add_rg.argtypes = [vp, ip, ci, ci]
    lib.plumm_acemd_cvset_add_rg.restype = ci
    lib.plumm_acemd_cvset_add_centroid_distance.argtypes = [vp, ip, dp, ci, ip, dp, ci, ci]
    lib.plumm_acemd_cvset_add_centroid_distance.restype = ci
    lib.plumm_acemd_cvset_add_rmsd.argtypes = [vp, ip, dp, ci]
    lib.plumm_acemd_cvset_add_rmsd.restype = ci
    lib.plumm_acemd_cvset_add_plumed_rmsd.argtypes = [vp, ip, dp, dp, dp, ci, ci, ci, ci]
    lib.plumm_acemd_cvset_add_plumed_rmsd.restype = ci
    lib.plumm_acemd_cvset_add_switching_sum.argtypes = [
        vp, ip, ci, ip, ci, ip, dp, ci, dp, ci, ip, ip, dp, dp, ci, ci, ci, ci,
    ]
    lib.plumm_acemd_cvset_add_switching_sum.restype = ci

    # OPES
    lib.plumm_acemd_opes_create_from_cvset.argtypes = [
        vp, dp, dp, ci, ci, cd, cd, cd, cd, cd, cd, cd, ci, ci, i64, dp, dp, cd, i64, i64,
        cd, ci, cd, dp, ci,
    ]
    lib.plumm_acemd_opes_create_from_cvset.restype = vp
    lib.plumm_acemd_opes_destroy.argtypes = [vp]
    lib.plumm_acemd_opes_add_extra_bias.argtypes = [vp, vp]
    lib.plumm_acemd_opes_add_extra_bias.restype = ci
    lib.plumm_acemd_opes_compute_fn.restype = vp
    lib.plumm_acemd_opes_step_fn.restype = vp
    lib.plumm_acemd_opes_step_period.argtypes = [vp]
    lib.plumm_acemd_opes_step_period.restype = i64
    lib.plumm_acemd_opes_energy_ptr.argtypes = [vp]
    lib.plumm_acemd_opes_energy_ptr.restype = vp
    lib.plumm_acemd_opes_set_state.argtypes = [vp, dp, ci, cd, cd, cd, i64, i64]
    lib.plumm_acemd_opes_set_state.restype = ci
    lib.plumm_acemd_opes_deposit_host.argtypes = [vp, dp, cd, cd]
    lib.plumm_acemd_opes_deposit_host.restype = ci
    lib.plumm_acemd_opes_get_state.argtypes = [vp, dp, dp, dp, dp, dp, dp, dp, ip, i64p]
    lib.plumm_acemd_opes_get_state.restype = ci
    lib.plumm_acemd_opes_get_adaptive_state.argtypes = [vp, i64p, ip, dp, dp, dp]
    lib.plumm_acemd_opes_get_adaptive_state.restype = ci
    lib.plumm_acemd_opes_get_kernels.argtypes = [vp, dp, ci]
    lib.plumm_acemd_opes_get_kernels.restype = ci
    lib.plumm_acemd_opes_colvar_stride.argtypes = [vp]
    lib.plumm_acemd_opes_colvar_stride.restype = ci
    lib.plumm_acemd_opes_colvar_count.argtypes = [vp]
    lib.plumm_acemd_opes_colvar_count.restype = ci
    lib.plumm_acemd_opes_get_colvar.argtypes = [vp, dp, ci]
    lib.plumm_acemd_opes_get_colvar.restype = ci
    lib.plumm_acemd_opes_kernel_log_count.argtypes = [vp]
    lib.plumm_acemd_opes_kernel_log_count.restype = ci
    lib.plumm_acemd_opes_get_kernel_log.argtypes = [vp, dp, ci]
    lib.plumm_acemd_opes_get_kernel_log.restype = ci
    lib.plumm_acemd_opes_clear_logs.argtypes = [vp]

    # Metadynamics
    lib.plumm_acemd_metad_create.argtypes = [vp, dp, dp, dp, ci, cd, cd, cd, i64, i64]
    lib.plumm_acemd_metad_create.restype = vp
    lib.plumm_acemd_metad_destroy.argtypes = [vp]
    lib.plumm_acemd_metad_compute_fn.restype = vp
    lib.plumm_acemd_metad_step_fn.restype = vp
    lib.plumm_acemd_metad_step_period.argtypes = [vp]
    lib.plumm_acemd_metad_step_period.restype = i64
    lib.plumm_acemd_metad_energy_ptr.argtypes = [vp]
    lib.plumm_acemd_metad_energy_ptr.restype = vp
    lib.plumm_acemd_metad_deposit_host.argtypes = [vp, dp, cd, cd]
    lib.plumm_acemd_metad_deposit_host.restype = ci
    lib.plumm_acemd_metad_get_state.argtypes = [vp, dp, dp, ip]
    lib.plumm_acemd_metad_get_state.restype = ci
    lib.plumm_acemd_metad_get_hills.argtypes = [vp, dp, ci]
    lib.plumm_acemd_metad_get_hills.restype = ci
    lib.plumm_acemd_metad_colvar_count.argtypes = [vp]
    lib.plumm_acemd_metad_colvar_count.restype = ci
    lib.plumm_acemd_metad_get_colvar.argtypes = [vp, dp, ci]
    lib.plumm_acemd_metad_get_colvar.restype = ci
    lib.plumm_acemd_metad_hills_log_count.argtypes = [vp]
    lib.plumm_acemd_metad_hills_log_count.restype = ci
    lib.plumm_acemd_metad_get_hills_log.argtypes = [vp, dp, ci]
    lib.plumm_acemd_metad_get_hills_log.restype = ci
    lib.plumm_acemd_metad_clear_logs.argtypes = [vp]

    # Restraints & Walls
    lib.plumm_acemd_restraint_create.argtypes = [vp, dp, dp, ip, i64]
    lib.plumm_acemd_restraint_create.restype = vp
    lib.plumm_acemd_restraint_add_harmonic.argtypes = [vp, ci, cd, cd]
    lib.plumm_acemd_restraint_add_harmonic.restype = ci
    lib.plumm_acemd_restraint_add_wall.argtypes = [vp, ci, ci, cd, cd, cd, cd, cd]
    lib.plumm_acemd_restraint_add_wall.restype = ci
    lib.plumm_acemd_restraint_add_moving.argtypes = [vp, ci, ci, ci, i64p, dp, dp]
    lib.plumm_acemd_restraint_add_moving.restype = ci
    lib.plumm_acemd_restraint_finalize.argtypes = [vp]
    lib.plumm_acemd_restraint_finalize.restype = ci
    lib.plumm_acemd_restraint_destroy.argtypes = [vp]
    lib.plumm_acemd_restraint_compute_fn.restype = vp
    lib.plumm_acemd_restraint_step_fn.restype = vp
    lib.plumm_acemd_restraint_step_period.argtypes = [vp]
    lib.plumm_acemd_restraint_step_period.restype = i64
    lib.plumm_acemd_restraint_energy_ptr.argtypes = [vp]
    lib.plumm_acemd_restraint_energy_ptr.restype = vp
    lib.plumm_acemd_restraint_get_state.argtypes = [vp, dp, dp, dp, dp, dp]
    lib.plumm_acemd_restraint_get_state.restype = ci
    lib.plumm_acemd_restraint_colvar_stride.argtypes = [vp]
    lib.plumm_acemd_restraint_colvar_stride.restype = ci
    lib.plumm_acemd_restraint_colvar_count.argtypes = [vp]
    lib.plumm_acemd_restraint_colvar_count.restype = ci
    lib.plumm_acemd_restraint_get_colvar.argtypes = [vp, dp, ci]
    lib.plumm_acemd_restraint_get_colvar.restype = ci
    lib.plumm_acemd_restraint_clear_logs.argtypes = [vp]

    _LIB = lib
    return _LIB


def available():
    try:
        load()
    except (ImportError, OSError):
        return False
    return True


def _ip(arr):
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a, (a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if a.size else None)


def _dp(arr):
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a, (a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if a.size else None)


def _i64p(arr):
    a = np.ascontiguousarray(arr, dtype=np.int64)
    return a, (a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if a.size else None)


def _build_cvset(lib, variables, system=None):
    """Build a native plumm_acemd_cvset_t for any supported plumm.Variable sequence."""
    from .rmsd import RMSD as PlumedRMSD
    from .switching import _SwitchingCV

    cvset = lib.plumm_acemd_cvset_create()
    if not cvset:
        raise RuntimeError("Failed to create CVSet")
    try:
        for v in variables:
            cv = v.cv
            pbc = 1 if cv.usesPeriodicBoundaryConditions() else 0
            if isinstance(cv, cvpack.Distance):
                if cv.getNumBonds() != 1 or cv.getEnergyFunction() != "r":
                    raise ValueError(f"{v.name}: unexpected Distance definition")
                a, b, _ = cv.getBondParameters(0)
                rc = lib.plumm_acemd_cvset_add_distance(cvset, int(a), int(b), pbc)
            elif isinstance(cv, cvpack.Angle):
                if cv.getNumAngles() != 1 or cv.getEnergyFunction() != "theta":
                    raise ValueError(f"{v.name}: unexpected Angle definition")
                a, b, c, _ = cv.getAngleParameters(0)
                rc = lib.plumm_acemd_cvset_add_angle(cvset, int(a), int(b), int(c), pbc)
            elif isinstance(cv, cvpack.Torsion):
                if cv.getNumTorsions() != 1 or cv.getEnergyFunction() != "theta":
                    raise ValueError(f"{v.name}: unexpected Torsion definition")
                a, b, c, d, _ = cv.getTorsionParameters(0)
                rc = lib.plumm_acemd_cvset_add_torsion(cvset, int(a), int(b), int(c), int(d), pbc)
            elif isinstance(cv, (cvpack.RadiusOfGyration, cvpack.RadiusOfGyrationSq)):
                if (cv.getNumCollectiveVariables() != 1 or not isinstance(cv.getCollectiveVariable(0), mm.RGForce) or
                        cv.getEnergyFunction() not in ("rg", "rg^2")):
                    raise ValueError(f"{v.name}: unexpected radius of gyration definition")
                particles = list(cv.getCollectiveVariable(0).getParticles())
                if not particles:
                    if system is None:
                        raise ValueError(f"{v.name}: pass system= when RGForce uses all particles")
                    particles = list(range(system.getNumParticles()))
                a_arr, a_ptr = _ip(particles)
                rc = lib.plumm_acemd_cvset_add_rg(cvset, a_ptr, len(a_arr), 1 if cv.getEnergyFunction() == "rg^2" else 0)
            elif isinstance(cv, cvpack.CentroidFunction):
                if (cv.getEnergyFunction().replace(" ", "") != "distance(g1,g2)" or cv.getNumGroups() != 2 or
                        cv.getNumBonds() != 1 or list(cv.getBondParameters(0)[0]) != [0, 1] or
                        cv.getNumPerBondParameters() or cv.getNumGlobalParameters()):
                    raise ValueError(f"{v.name}: only CentroidFunction distance(g1,g2) is supported")
                groups, weights = [], []
                for g in range(2):
                    particles, w = cv.getGroupParameters(g)
                    particles = list(particles)
                    w = list(w)
                    if not w:
                        if system is None:
                            raise ValueError(f"{v.name}: pass system= when CentroidFunction uses default mass weights")
                        w = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in particles]
                    groups.append(particles)
                    weights.append(w)
                g1_a, g1_ap = _ip(groups[0])
                g1_w, g1_wp = _dp(weights[0])
                g2_a, g2_ap = _ip(groups[1])
                g2_w, g2_wp = _dp(weights[1])
                rc = lib.plumm_acemd_cvset_add_centroid_distance(
                    cvset, g1_ap, g1_wp, len(g1_a), g2_ap, g2_wp, len(g2_a), pbc)
            elif type(cv) is cvpack.RMSD:
                particles = list(cv.getParticles())
                if not particles:
                    if system is None:
                        raise ValueError(f"{v.name}: pass system= when RMSDForce uses all particles")
                    particles = list(range(system.getNumParticles()))
                ref_all = cv.getReferencePositions().value_in_unit(unit.nanometer)
                ref = np.asarray([tuple(ref_all[i]) for i in particles], dtype=np.float64).reshape(-1)
                p_arr, p_ptr = _ip(particles)
                r_arr, r_ptr = _dp(ref)
                rc = lib.plumm_acemd_cvset_add_rmsd(cvset, p_ptr, r_ptr, len(p_arr))
            elif isinstance(cv, PlumedRMSD):
                spec = cv._native_spec()
                p_arr, p_ptr = _ip(spec["atoms"])
                r_arr, r_ptr = _dp(np.asarray(spec["reference"], dtype=np.float64).reshape(-1))
                a_arr, a_ptr = _dp(spec["align"])
                d_arr, d_ptr = _dp(spec["displace"])
                rc = lib.plumm_acemd_cvset_add_plumed_rmsd(
                    cvset, p_ptr, r_ptr, a_ptr, d_ptr, len(p_arr),
                    1 if spec["optimal"] else 0,
                    1 if spec["squared"] else 0,
                    1 if spec["pbc"] else 0,
                )
            elif isinstance(cv, _SwitchingCV):
                spec = cv._native_spec()
                p_arr, p_ptr = _ip(spec["atoms"])
                cs_arr, cs_ptr = _ip(spec["center_starts"])
                n_centers = max(0, len(cs_arr) - 1)
                cm_arr, cm_ptr = _ip(spec["center_members"])
                cw_arr, cw_ptr = _dp(spec["center_weights"])
                sw_raw = np.asarray(spec["switches"], dtype=np.float64).reshape(-1)
                sw_arr, sw_ptr = _dp(sw_raw)
                pr_arr, pr_ptr = _ip(spec["pairs"])
                ps_arr, ps_ptr = _ip(spec["pair_switches"])
                pw_arr, pw_ptr = _dp(spec["pair_weights"])
                pf_arr, pf_ptr = _dp(spec["pair_references"])
                rc = lib.plumm_acemd_cvset_add_switching_sum(
                    cvset, p_ptr, len(p_arr),
                    cs_ptr, n_centers, cm_ptr, cw_ptr, len(cm_arr),
                    sw_ptr, len(spec["switches"]),
                    pr_ptr, ps_ptr, pw_ptr, pf_ptr, len(ps_arr),
                    1 if spec["pbc"] else 0,
                    1 if spec["squared_distance"] else 0,
                    1 if spec["cmdist"] else 0,
                )
            else:
                raise ValueError(f"{v.name}: CV type {type(cv).__name__} is not supported by the ACEMD backend")
            if rc < 0:
                raise RuntimeError(f"{v.name}: failed to add CV to ACEMD CVSet")
    except Exception:
        lib.plumm_acemd_cvset_destroy(cvset)
        raise
    return cvset


def _positions_angstrom(positions):
    if unit.is_quantity(positions):
        arr = np.asarray(positions.value_in_unit(unit.angstrom), dtype=np.float64)
    else:
        arr = np.asarray(positions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _box_from_system(system, box=None, box_tilt=None):
    if box is not None:
        diag = np.asarray(box.value_in_unit(unit.angstrom) if unit.is_quantity(box) else box, dtype=np.float64)
        if diag.shape == (3, 3):
            tilt = np.array([diag[1, 0], diag[2, 0], diag[2, 1]], dtype=np.float64)
            diag = np.array([diag[0, 0], diag[1, 1], diag[2, 2]], dtype=np.float64)
        else:
            diag = diag.reshape(3)
            tilt = np.zeros(3, dtype=np.float64) if box_tilt is None else np.asarray(box_tilt, dtype=np.float64).reshape(3)
        return diag, tilt
    if system.usesPeriodicBoundaryConditions():
        va, vb, vc = system.getDefaultPeriodicBoxVectors()
        a = np.array(va.value_in_unit(unit.angstrom), dtype=np.float64)
        b = np.array(vb.value_in_unit(unit.angstrom), dtype=np.float64)
        c = np.array(vc.value_in_unit(unit.angstrom), dtype=np.float64)
        return np.array([a[0], b[1], c[2]], dtype=np.float64), np.array([b[0], c[0], c[1]], dtype=np.float64)
    return np.array([50.0, 50.0, 50.0], dtype=np.float64), np.zeros(3, dtype=np.float64)


def run_acemd(system, positions, biases=(), *, box=None, box_tilt=None, steps=0, timestep=4.0,
              temperature=300.0, damping=1.0, thermostat=True, minimize=0, stepzero=False,
              precision="mixed", deterministic=False, trajectory_file="output.dcd",
              trajectory_period=None, seed=None, device=None, acemd_output_dir=None):
    """Run an OpenMM System with zero or more GPU-resident PLUMM biases inside ACEMD 5."""
    from acemd_engine import Engine, run_settings, system_arrays

    # Deduplicate biases while preserving order (extra_biases attached before OPES).
    ordered = []
    seen = set()
    def _collect(b):
        if id(b) in seen:
            return
        for eb in getattr(b, "_extra_biases", ()):
            _collect(eb)
        seen.add(id(b))
        ordered.append(b)
    for b in biases:
        _collect(b)

    rec = system_arrays(system)
    rec["positions"] = _positions_angstrom(positions)
    rec["box"], rec["box_tilt"] = _box_from_system(system, box=box, box_tilt=box_tilt)
    temp = scalar(temperature, unit.kelvin)
    rec["temperature"] = temp
    tperiod = max(int(steps), 1) if trajectory_period is None else int(trajectory_period)
    rec.update(run_settings({
        "run": int(steps),
        "minimize": int(minimize),
        "timestep": float(timestep),
        "thermostat": bool(thermostat),
        "thermostattemperature": float(temp),
        "thermostatdamping": float(damping),
        "trajectoryfile": trajectory_file,
        "trajectoryperiod": tperiod,
        "stepzero": bool(stepzero),
    }, platform_kwargs={"precision": precision, "deterministic": bool(deterministic)}))
    if seed is not None:
        rec["seed"] = int(seed)

    tmp_ctx = None
    if acemd_output_dir is not None:
        out_dir = Path(acemd_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rec["output_dir"] = str(out_dir)
    else:
        first_out = next((getattr(b, "output_dir", None) for b in ordered if getattr(b, "output_dir", None)), None)
        if first_out is not None:
            Path(first_out).mkdir(parents=True, exist_ok=True)
            rec["output_dir"] = str(first_out)
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="plumm_acemd_")
            rec["output_dir"] = tmp_ctx.name

    engine = Engine(device=device)
    try:
        engine.set(rec)
        for b in ordered:
            b.attach(engine)
        engine.initialize()
        engine.run()
        pos, vel, out_box, out_tilt, step = engine.state()
        frc = engine.forces()
    finally:
        engine.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    flushed = [b.flush_outputs() for b in ordered]
    return dict(
        positions=pos, velocities=vel, forces=frc,
        box=out_box, tilt=out_tilt, step=step,
        outputs=flushed,
        states=[b.state() for b in ordered],
    )


class AcemdOPES:
    """GPU-resident OPES_METAD bias running inside ACEMD 5 via its C/CUDA bias hook."""

    _explore = False
    _algorithm = "OPES_METAD"

    def __init__(self, variables, *, system=None, temperature=300, barrier=40, bias_factor=None,
                 pace=500, report_interval=500, compression_threshold=1.0,
                 adaptive_sigma=True, sigma_min=None, epsilon=None,
                 kernel_cutoff=None, output_dir=None, label="opes",
                 sigma_mode="specified", adaptive_sigma_stride=None,
                 extra_biases=(), excluded_regions=None, update_from=0, update_until=None):
        self._h = None
        self._lib = load()
        self._writers = {}
        self.variables = tuple(variables)
        if not 1 <= len(self.variables) <= 3:
            raise ValueError("OPES supports one to three variables")
        if any(v.sigma is None for v in self.variables):
            raise ValueError("Every Variable needs a sigma")
        if len({v.name for v in self.variables}) != len(self.variables):
            raise ValueError("CV names must be unique")
        if len({v.periodic for v in self.variables}) != 1:
            raise ValueError("Mixed periodic/nonperiodic CVs are not supported")
        if not label.isidentifier():
            raise ValueError("label must be an identifier")

        self.label = label
        self.temperature = scalar(temperature, unit.kelvin)
        self.barrier = scalar(barrier, unit.kilojoule_per_mole)
        if self.temperature <= 0 or self.barrier <= 0:
            raise ValueError("temperature and barrier must be positive")
        self.kT = self.temperature * unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)
        self.bias_factor = self.barrier / self.kT if bias_factor is None else float(bias_factor)
        if math.isnan(self.bias_factor) or self.bias_factor <= 1:
            raise ValueError("bias_factor must be > 1 (or inf)")
        if self._explore and not math.isfinite(self.bias_factor):
            raise ValueError("AcemdOPESExplore requires a finite bias_factor")
        self.prefactor = self.bias_factor - 1 if self._explore else 1 - 1 / self.bias_factor
        self.epsilon = math.exp(-self.barrier / (self.prefactor * self.kT)) if epsilon is None else float(epsilon)
        if not math.isfinite(self.epsilon) or not 0 < self.epsilon < 1:
            raise ValueError("epsilon must be finite and in (0, 1)")
        cutoff_prefactor = 1 if self._explore else self.prefactor
        self.kernel_cutoff = (math.sqrt(2 * self.barrier / (cutoff_prefactor * self.kT))
                              if kernel_cutoff is None else float(kernel_cutoff))
        self.compression_threshold = float(compression_threshold)
        if not math.isfinite(self.kernel_cutoff) or self.kernel_cutoff <= 0:
            raise ValueError("kernel_cutoff must be finite and positive")
        if not math.isfinite(self.compression_threshold) or not 0 <= self.compression_threshold < self.kernel_cutoff:
            raise ValueError("Require 0 <= compression_threshold < kernel_cutoff")
        if not isinstance(adaptive_sigma, bool):
            raise TypeError("adaptive_sigma must be a boolean")
        self.adaptive_sigma = adaptive_sigma
        if sigma_mode not in {"specified", "adaptive"}:
            raise ValueError("sigma_mode must be 'specified' or 'adaptive'")
        self.sigma_mode = sigma_mode
        if sigma_mode == "adaptive" and not math.isfinite(self.bias_factor):
            raise ValueError("Adaptive sigma requires a finite bias_factor")
        if sigma_mode == "specified" and adaptive_sigma_stride is not None:
            raise ValueError("adaptive_sigma_stride requires sigma_mode='adaptive'")
        self.pace = positive_int(pace, "pace")
        self.report_interval = positive_int(report_interval, "report_interval")
        self.adaptive_sigma_stride = (
            positive_int(10 * self.pace if adaptive_sigma_stride is None else adaptive_sigma_stride,
                         "adaptive_sigma_stride")
            if sigma_mode == "adaptive" else 0
        )
        if sigma_mode == "adaptive" and self.adaptive_sigma_stride < self.pace:
            raise ValueError("adaptive_sigma_stride must be at least pace")

        self.update_from = scalar(update_from, unit.picosecond)
        self.update_until = None if update_until is None else scalar(update_until, unit.picosecond)
        if self.update_from < 0 or (self.update_until is not None and self.update_until < self.update_from):
            raise ValueError("Require 0 <= update_from <= update_until (ps)")

        self.sigma0 = np.array([v.sigma for v in self.variables], dtype=np.float64)
        if self._explore:
            self.sigma0 *= math.sqrt(self.bias_factor)
        if sigma_min is None:
            self.sigma_min = np.zeros(len(self.variables), dtype=np.float64)
        else:
            if len(sigma_min) != len(self.variables):
                raise ValueError("sigma_min must have one value per CV")
            self.sigma_min = np.array([scalar(s, v.cv.getUnit()) for s, v in zip(sigma_min, self.variables)],
                                      dtype=np.float64)
            if np.any(self.sigma_min <= 0) or (sigma_mode == "specified" and np.any(self.sigma_min > self.sigma0)):
                raise ValueError("Require 0 < sigma_min <= initial sigma")

        self.excluded_regions = []
        for region in (() if excluded_regions is None else excluded_regions):
            if len(region) != len(self.variables):
                raise ValueError("Each excluded region needs one pair of bounds per CV")
            box_bounds = []
            for bounds, v in zip(region, self.variables):
                low, high = [scalar(x, v.cv.getUnit()) for x in bounds]
                if not v.minimum <= low < high <= v.maximum:
                    raise ValueError("Excluded region bounds must be ordered and inside the domain")
                box_bounds.append([low, high])
            self.excluded_regions.append(box_bounds)

        self._extra_biases = tuple(extra_biases)
        if self._extra_biases and self._explore:
            raise ValueError("extra_biases is supported only by OPES_METAD")

        self.output_dir = None if output_dir is None else Path(output_dir)
        initial_weight = self.epsilon ** self.prefactor
        if initial_weight == 0:
            raise ValueError("Initial OPES weight underflow")

        cvset = _build_cvset(self._lib, self.variables, system=system)
        try:
            min_a, min_p = _dp([v.minimum for v in self.variables])
            max_a, max_p = _dp([v.maximum for v in self.variables])
            s0_a, s0_p = _dp(self.sigma0)
            smin_a, smin_p = _dp(self.sigma_min)
            excl_flat = [x for box in self.excluded_regions for pair in box for x in pair]
            ex_a, ex_p = _dp(excl_flat)
            cutoff2 = self.kernel_cutoff ** 2
            val_at_cutoff = math.exp(-0.5 * cutoff2)
            threshold2 = self.compression_threshold ** 2

            self._h = self._lib.plumm_acemd_opes_create_from_cvset(
                cvset, min_p, max_p,
                1 if self.variables[0].periodic else 0,
                1 if self._explore else 0,
                self.kT, self.bias_factor, self.prefactor, self.epsilon,
                cutoff2, val_at_cutoff, threshold2,
                1 if self.adaptive_sigma else 0,
                1 if self.sigma_mode == "adaptive" else 0,
                int(self.adaptive_sigma_stride),
                s0_p, smin_p, initial_weight,
                self.pace, self.report_interval,
                self.update_from,
                1 if self.update_until is not None else 0,
                0.0 if self.update_until is None else self.update_until,
                ex_p, len(self.excluded_regions),
            )
            if not self._h:
                self._raise()
        finally:
            self._lib.plumm_acemd_cvset_destroy(cvset)

        for eb in self._extra_biases:
            ptr = eb.energy_ptr()
            if self._lib.plumm_acemd_opes_add_extra_bias(self._h, ptr) != 0:
                self._raise()

    def _raise(self):
        raise RuntimeError(self._lib.plumm_acemd_last_error().decode("utf-8", "replace"))

    def energy_ptr(self):
        return self._lib.plumm_acemd_opes_energy_ptr(self._h)

    def attach(self, engine):
        """Register this OPES bias on an uninitialized acemd_engine.Engine."""
        compute_fn = self._lib.plumm_acemd_opes_compute_fn()
        step_fn = self._lib.plumm_acemd_opes_step_fn()
        step_period = int(self._lib.plumm_acemd_opes_step_period(self._h))
        engine.add_bias_hook(self.label, compute_fn, step_fn, step_period, self._h)

    def set_state(self, rows, sum_weights, sum_weights_sq, zed, deposition_count, revision=None):
        dim = len(self.variables)
        arr, ptr = _dp(np.asarray(rows, dtype=np.float64).reshape(-1, 2 * dim + 1))
        rev = deposition_count if revision is None else revision
        rc = self._lib.plumm_acemd_opes_set_state(
            self._h, ptr, arr.shape[0],
            float(sum_weights), float(sum_weights_sq), float(zed), int(deposition_count), int(rev),
        )
        if rc != 0:
            self._raise()

    def deposit_host(self, values, energy_kJ, time_ps=0.0):
        arr, ptr = _dp(np.asarray(values, dtype=np.float64).reshape(len(self.variables)))
        if self._lib.plumm_acemd_opes_deposit_host(self._h, ptr, float(energy_kJ), float(time_ps)) != 0:
            self._raise()

    def state(self):
        dim = len(self.variables)
        cvs = np.zeros(dim, dtype=np.float64)
        energy, rct, zed, neff = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        sw, sw2 = ctypes.c_double(), ctypes.c_double()
        nker = ctypes.c_int()
        dep = ctypes.c_int64()
        rc = self._lib.plumm_acemd_opes_get_state(
            self._h, cvs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(energy), ctypes.byref(rct), ctypes.byref(zed), ctypes.byref(neff),
            ctypes.byref(sw), ctypes.byref(sw2), ctypes.byref(nker), ctypes.byref(dep),
        )
        if rc != 0:
            self._raise()
        return dict(
            cvs=cvs, energy_kJ=energy.value, rct=rct.value, zed=zed.value, neff=neff.value,
            sum_weights=sw.value, sum_weights_sq=sw2.value, nker=nker.value, deposition_count=dep.value,
        )

    def adaptive_state(self):
        dim = len(self.variables)
        cnt = ctypes.c_int64()
        init = ctypes.c_int()
        mean = np.zeros(dim, dtype=np.float64)
        m2 = np.zeros(dim, dtype=np.float64)
        s0 = np.zeros(dim, dtype=np.float64)
        dp = ctypes.POINTER(ctypes.c_double)
        rc = self._lib.plumm_acemd_opes_get_adaptive_state(
            self._h, ctypes.byref(cnt), ctypes.byref(init),
            mean.ctypes.data_as(dp), m2.ctypes.data_as(dp), s0.ctypes.data_as(dp),
        )
        if rc != 0:
            self._raise()
        return dict(count=cnt.value, initialized=bool(init.value), mean=mean, m2=m2, sigma0=s0)

    def kernels(self):
        dim = len(self.variables)
        n = int(self._lib.plumm_acemd_opes_get_kernels(self._h, None, 0))
        if n <= 0:
            return np.zeros((0, 2 * dim + 1), dtype=np.float64)
        out = np.zeros((n, 2 * dim + 1), dtype=np.float64)
        self._lib.plumm_acemd_opes_get_kernels(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
        return out

    def colvar_rows(self):
        stride = int(self._lib.plumm_acemd_opes_colvar_stride(self._h))
        n = int(self._lib.plumm_acemd_opes_colvar_count(self._h))
        if n <= 0:
            return np.zeros((0, stride), dtype=np.float64)
        out = np.zeros((n, stride), dtype=np.float64)
        self._lib.plumm_acemd_opes_get_colvar(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
        return out

    def kernel_log_rows(self):
        dim = len(self.variables)
        n = int(self._lib.plumm_acemd_opes_kernel_log_count(self._h))
        if n <= 0:
            return np.zeros((0, 2 * dim + 3), dtype=np.float64)
        out = np.zeros((n, 2 * dim + 3), dtype=np.float64)
        self._lib.plumm_acemd_opes_get_kernel_log(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
        return out

    def _schemas(self):
        names = [v.name for v in self.variables]
        constants = dict(
            action=self._algorithm + "_kernels",
            biasfactor=format(self.bias_factor, ".16g"),
            epsilon=format(self.epsilon, ".16g"),
            kernel_cutoff=format(self.kernel_cutoff, ".16g"),
            compression_threshold=format(self.compression_threshold, ".16g"),
            **periodic_metadata(self.variables),
        )
        colvar_fields = ["time", *names, *(self.label + "." + x for x in ("bias", "rct", "zed", "neff", "nker"))]
        if self._extra_biases:
            colvar_fields.extend(self.label + "." + x for x in ("extra_bias", "total_bias", "logweight"))
        return {
            "KERNELS": (["time", *names, *("sigma_" + n for n in names), "height", "logweight"], constants),
            "COLVAR": (colvar_fields, periodic_metadata(self.variables)),
        }

    def flush_outputs(self):
        colvar = self.colvar_rows()
        klog = self.kernel_log_rows()
        if self.output_dir is not None:
            if not self._writers:
                for name, (fields, constants) in self._schemas().items():
                    self._writers[name] = TableWriter(self.output_dir / name, fields, constants)
            for row in colvar:
                self._writers["COLVAR"].write(row)
            for row in klog:
                self._writers["KERNELS"].write(row)
        self._lib.plumm_acemd_opes_clear_logs(self._h)
        return colvar, klog

    def run(self, system, positions, *, box=None, box_tilt=None, steps=0, timestep=4.0,
            temperature=None, damping=1.0, thermostat=True, minimize=0, stepzero=False,
            precision="mixed", deterministic=False, trajectory_file="output.dcd",
            trajectory_period=None, seed=None, device=None, acemd_output_dir=None):
        temp = self.temperature if temperature is None else temperature
        res = run_acemd(
            system, positions, biases=[self], box=box, box_tilt=box_tilt, steps=steps,
            timestep=timestep, temperature=temp, damping=damping, thermostat=thermostat,
            minimize=minimize, stepzero=stepzero, precision=precision, deterministic=deterministic,
            trajectory_file=trajectory_file, trajectory_period=trajectory_period,
            seed=seed, device=device, acemd_output_dir=acemd_output_dir,
        )
        colvar, klog = res["outputs"][-1]
        return dict(
            positions=res["positions"], velocities=res["velocities"], forces=res["forces"],
            box=res["box"], tilt=res["tilt"], step=res["step"],
            colvar=colvar, kernels=klog, state=res["states"][-1],
        )

    def close(self):
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()
        if self._h:
            self._lib.plumm_acemd_opes_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class AcemdOPESExplore(AcemdOPES):
    """GPU-resident OPES_METAD_EXPLORE bias running inside ACEMD 5."""

    _explore = True
    _algorithm = "OPES_METAD_EXPLORE"


class AcemdMetadynamics:
    """GPU-resident standard or well-tempered metadynamics (PLUMED stretched-gaussian hills) inside ACEMD 5."""

    def __init__(self, variables, *, system=None, temperature=300, height=1.2, pace=500,
                 bias_factor=6, report_interval=500, output_dir=None, label="metad"):
        self._h = None
        self._lib = load()
        self._writers = {}
        self.variables = tuple(variables)
        if not 1 <= len(self.variables) <= 3:
            raise ValueError("Metadynamics supports one to three variables")
        if any(v.sigma is None for v in self.variables):
            raise ValueError("Every Variable needs a sigma")
        if len({v.name for v in self.variables}) != len(self.variables):
            raise ValueError("CV names must be unique")
        if len({v.periodic for v in self.variables}) != 1:
            raise ValueError("Mixed periodic/nonperiodic CVs are not supported")
        if not label.isidentifier():
            raise ValueError("label must be an identifier")

        self.label = label
        self.temperature = scalar(temperature, unit.kelvin)
        self.height = scalar(height, unit.kilojoule_per_mole)
        if self.temperature <= 0 or self.height <= 0:
            raise ValueError("temperature and height must be positive")
        self.bias_factor = None if bias_factor is None else float(bias_factor)
        if self.bias_factor is not None and (not math.isfinite(self.bias_factor) or self.bias_factor <= 1):
            raise ValueError("bias_factor must be finite and > 1, or None")
        self.kT = self.temperature * unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)
        self.pace = positive_int(pace, "pace")
        self.report_interval = positive_int(report_interval, "report_interval")
        self.output_dir = None if output_dir is None else Path(output_dir)

        cvset = _build_cvset(self._lib, self.variables, system=system)
        try:
            min_a, min_p = _dp([v.minimum for v in self.variables])
            max_a, max_p = _dp([v.maximum for v in self.variables])
            sig_a, sig_p = _dp([v.sigma for v in self.variables])
            self._h = self._lib.plumm_acemd_metad_create(
                cvset, min_p, max_p, sig_p,
                1 if self.variables[0].periodic else 0,
                self.kT, self.height,
                0.0 if self.bias_factor is None else self.bias_factor,
                self.pace, self.report_interval,
            )
            if not self._h:
                self._raise()
        finally:
            self._lib.plumm_acemd_cvset_destroy(cvset)

    def _raise(self):
        raise RuntimeError(self._lib.plumm_acemd_last_error().decode("utf-8", "replace"))

    def energy_ptr(self):
        return self._lib.plumm_acemd_metad_energy_ptr(self._h)

    def attach(self, engine):
        compute_fn = self._lib.plumm_acemd_metad_compute_fn()
        step_fn = self._lib.plumm_acemd_metad_step_fn()
        step_period = int(self._lib.plumm_acemd_metad_step_period(self._h))
        engine.add_bias_hook(self.label, compute_fn, step_fn, step_period, self._h)

    def deposit_host(self, center, applied_height, time_ps=0.0):
        arr, ptr = _dp(np.asarray(center, dtype=np.float64).reshape(len(self.variables)))
        if self._lib.plumm_acemd_metad_deposit_host(self._h, ptr, float(applied_height), float(time_ps)) != 0:
            self._raise()

    def state(self):
        dim = len(self.variables)
        cvs = np.zeros(dim, dtype=np.float64)
        energy = ctypes.c_double()
        count = ctypes.c_int()
        rc = self._lib.plumm_acemd_metad_get_state(
            self._h, cvs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(energy), ctypes.byref(count),
        )
        if rc != 0:
            self._raise()
        return dict(cvs=cvs, energy_kJ=energy.value, hill_count=count.value)

    def hills(self):
        dim = len(self.variables)
        n = int(self._lib.plumm_acemd_metad_get_hills(self._h, None, 0))
        if n <= 0:
            return np.zeros((0, dim + 1), dtype=np.float64)
        out = np.zeros((n, dim + 1), dtype=np.float64)
        self._lib.plumm_acemd_metad_get_hills(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
        return out

    def free_energy(self):
        """Well-tempered asymptotic FES estimate on the Variable grid (OpenMM axis order, CV0 fastest)."""
        if self.bias_factor is None:
            raise ValueError("A standard MetaD bias is not a converged free-energy estimator")
        from .metadynamics import CUTOFF, STRETCH
        shape = tuple(v.grid_points for v in reversed(self.variables))
        grid = np.zeros(shape, dtype=np.float64)
        exp_cut = math.exp(-CUTOFF)
        for row in self.hills():
            q = np.zeros_like(grid)
            for i, v in enumerate(self.variables):
                s = [1] * grid.ndim
                s[-1 - i] = v.grid_points
                q += (0.5 * (v.difference(v.axis, row[i]) / v.sigma) ** 2).reshape(s)
            grid += row[-1] * np.where(q < CUTOFF, STRETCH * (np.exp(-q) - exp_cut), 0.0)
        return -self.bias_factor / (self.bias_factor - 1.0) * grid

    def colvar_rows(self):
        dim = len(self.variables)
        n = int(self._lib.plumm_acemd_metad_colvar_count(self._h))
        if n <= 0:
            return np.zeros((0, dim + 2), dtype=np.float64)
        out = np.zeros((n, dim + 2), dtype=np.float64)
        self._lib.plumm_acemd_metad_get_colvar(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
        return out

    def hills_log_rows(self):
        dim = len(self.variables)
        n = int(self._lib.plumm_acemd_metad_hills_log_count(self._h))
        if n <= 0:
            return np.zeros((0, 2 * dim + 3), dtype=np.float64)
        out = np.zeros((n, 2 * dim + 3), dtype=np.float64)
        self._lib.plumm_acemd_metad_get_hills_log(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
        return out

    def _schemas(self):
        names = [v.name for v in self.variables]
        periodic = periodic_metadata(self.variables)
        return {
            "HILLS": (["time", *names, *("sigma_" + n for n in names), "height", "biasf"],
                      {"multivariate": "false", "kerneltype": "stretched-gaussian", **periodic}),
            "COLVAR": (["time", *names, self.label + ".bias"], periodic),
        }

    def flush_outputs(self):
        colvar = self.colvar_rows()
        hlog = self.hills_log_rows()
        if self.output_dir is not None:
            if not self._writers:
                for name, (fields, constants) in self._schemas().items():
                    self._writers[name] = TableWriter(self.output_dir / name, fields, constants)
            for row in colvar:
                self._writers["COLVAR"].write(row)
            for row in hlog:
                self._writers["HILLS"].write(row)
        self._lib.plumm_acemd_metad_clear_logs(self._h)
        return colvar, hlog

    def run(self, system, positions, *, box=None, box_tilt=None, steps=0, timestep=4.0,
            temperature=None, damping=1.0, thermostat=True, minimize=0, stepzero=False,
            precision="mixed", deterministic=False, trajectory_file="output.dcd",
            trajectory_period=None, seed=None, device=None, acemd_output_dir=None):
        temp = self.temperature if temperature is None else temperature
        res = run_acemd(
            system, positions, biases=[self], box=box, box_tilt=box_tilt, steps=steps,
            timestep=timestep, temperature=temp, damping=damping, thermostat=thermostat,
            minimize=minimize, stepzero=stepzero, precision=precision, deterministic=deterministic,
            trajectory_file=trajectory_file, trajectory_period=trajectory_period,
            seed=seed, device=device, acemd_output_dir=acemd_output_dir,
        )
        colvar, hlog = res["outputs"][-1]
        return dict(
            positions=res["positions"], velocities=res["velocities"], forces=res["forces"],
            box=res["box"], tilt=res["tilt"], step=res["step"],
            colvar=colvar, hills=hlog, state=res["states"][-1],
        )

    def close(self):
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()
        if self._h:
            self._lib.plumm_acemd_metad_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class AcemdRestraint:
    """Base GPU-resident restraint/wall hook for ACEMD 5 (shared CVSet, zero host callbacks when static)."""

    def __init__(self, variables, *, system=None, label="restraint", colvar=None, report_interval=0):
        self._h = None
        self._lib = load()
        self._writer = None
        self.variables = tuple(variables)
        if not label.isidentifier():
            raise ValueError("label must be an identifier")
        self.label = label
        self.colvar_path = None if colvar is None else Path(colvar)
        self.report_interval = int(report_interval)
        self._moving_names = []

        cvset = _build_cvset(self._lib, self.variables, system=system)
        try:
            min_a, min_p = _dp([v.minimum for v in self.variables])
            max_a, max_p = _dp([v.maximum for v in self.variables])
            per_a, per_p = _ip([1 if v.periodic else 0 for v in self.variables])
            self._h = self._lib.plumm_acemd_restraint_create(
                cvset, min_p, max_p, per_p, self.report_interval,
            )
            if not self._h:
                self._raise()
        finally:
            self._lib.plumm_acemd_cvset_destroy(cvset)

    def _raise(self):
        raise RuntimeError(self._lib.plumm_acemd_last_error().decode("utf-8", "replace"))

    def _finalize(self):
        if self._lib.plumm_acemd_restraint_finalize(self._h) != 0:
            self._raise()

    def energy_ptr(self):
        return self._lib.plumm_acemd_restraint_energy_ptr(self._h)

    def attach(self, engine):
        compute_fn = self._lib.plumm_acemd_restraint_compute_fn()
        step_period = int(self._lib.plumm_acemd_restraint_step_period(self._h))
        step_fn = self._lib.plumm_acemd_restraint_step_fn() if step_period > 0 else None
        engine.add_bias_hook(self.label, compute_fn, step_fn, step_period, self._h)

    def state(self):
        dim = len(self.variables)
        cvs = np.zeros(dim, dtype=np.float64)
        energy = ctypes.c_double()
        force2 = ctypes.c_double()
        nm = len(self._moving_names)
        work = np.zeros(nm, dtype=np.float64)
        total_work = ctypes.c_double()
        dp = ctypes.POINTER(ctypes.c_double)
        rc = self._lib.plumm_acemd_restraint_get_state(
            self._h, cvs.ctypes.data_as(dp), ctypes.byref(energy), ctypes.byref(force2),
            work.ctypes.data_as(dp) if nm else None, ctypes.byref(total_work),
        )
        if rc != 0:
            self._raise()
        return dict(cvs=cvs, energy_kJ=energy.value, force2=force2.value,
                    work=work, total_work=total_work.value)

    def colvar_rows(self):
        stride = int(self._lib.plumm_acemd_restraint_colvar_stride(self._h))
        n = int(self._lib.plumm_acemd_restraint_colvar_count(self._h))
        if n <= 0:
            return np.zeros((0, stride), dtype=np.float64)
        out = np.zeros((n, stride), dtype=np.float64)
        self._lib.plumm_acemd_restraint_get_colvar(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
        return out

    def flush_outputs(self):
        rows = self.colvar_rows()
        if self.colvar_path is not None and len(rows):
            if self._writer is None:
                names = [v.name for v in self.variables]
                if self._moving_names:
                    fields = ["time", *names, f"{self.label}.bias", f"{self.label}.force2"]
                    for name in self._moving_names:
                        fields += [f"{self.label}.{name}_cntr", f"{self.label}.{name}_work",
                                   f"{self.label}.{name}_kappa"]
                    fields.append(f"{self.label}.work")
                    fmt = " %f"
                else:
                    fields = ["time", *names, f"{self.label}.bias"]
                    fmt = "%23.16g"
                self._writer = TableWriter(self.colvar_path, fields, periodic_metadata(self.variables), fmt=fmt)
            for row in rows:
                self._writer.write(row)
        self._lib.plumm_acemd_restraint_clear_logs(self._h)
        return rows

    def run(self, system, positions, **kwargs):
        res = run_acemd(system, positions, biases=[self], **kwargs)
        return dict(
            positions=res["positions"], velocities=res["velocities"], forces=res["forces"],
            box=res["box"], tilt=res["tilt"], step=res["step"],
            colvar=res["outputs"][0], state=res["states"][0],
        )

    def close(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self._h:
            self._lib.plumm_acemd_restraint_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class AcemdHarmonicRestraint(AcemdRestraint):
    """GPU-resident harmonic restraint 0.5 * k * (s - center)^2 inside ACEMD 5."""

    def __init__(self, variable: Variable, center, k, *, system=None, label="restraint",
                 colvar=None, report_interval=0):
        c = scalar(center, variable.cv.getUnit())
        kv = scalar(k, unit.kilojoule_per_mole / variable.cv.getUnit() ** 2)
        if kv < 0:
            raise ValueError("k must be nonnegative")
        super().__init__([variable], system=system, label=label, colvar=colvar, report_interval=report_interval)
        if self._lib.plumm_acemd_restraint_add_harmonic(self._h, 0, c, kv) != 0:
            self._raise()
        self._finalize()


class _AcemdWall(AcemdRestraint):
    _upper = True

    def __init__(self, variable: Variable, at, kappa, *, exp=2.0, eps=1.0, offset=0.0,
                 system=None, label=None, colvar=None, report_interval=0, finalize=True):
        label = label or ("uwall" if self._upper else "lwall")
        cv_unit = variable.cv.getUnit()
        self.at = scalar(at, cv_unit)
        self.offset = scalar(offset, cv_unit)
        self.eps = scalar(eps, cv_unit)
        self.exp = scalar(exp, unit.dimensionless)
        self.kappa = scalar(kappa, unit.kilojoule_per_mole)
        if self.kappa < 0 or self.eps <= 0 or self.exp < 1:
            raise ValueError("Require kappa >= 0, eps > 0 and exp >= 1")
        if finalize:
            super().__init__([variable], system=system, label=label, colvar=colvar, report_interval=report_interval)
            if self._lib.plumm_acemd_restraint_add_wall(
                self._h, 0, 1 if self._upper else 0, self.at, self.kappa, self.exp, self.eps, self.offset
            ) != 0:
                self._raise()
            self._finalize()
        else:
            # Lightweight spec holder for acemd_combine_walls.
            self._h = None
            self._lib = None
            self._writer = None
            self.variables = (variable,)
            self.label = label


class AcemdUpperWall(_AcemdWall):
    """GPU-resident PLUMED UPPER_WALLS inside ACEMD 5."""
    _upper = True


class AcemdLowerWall(_AcemdWall):
    """GPU-resident PLUMED LOWER_WALLS inside ACEMD 5."""
    _upper = False


def acemd_combine_walls(walls, *, system=None, label="walls", colvar=None, report_interval=0):
    """Combine multiple AcemdUpperWall/AcemdLowerWall objects into a single GPU hook with deduplicated CVs."""
    walls = list(walls)
    if not walls or any(not isinstance(w, _AcemdWall) for w in walls):
        raise ValueError("acemd_combine_walls takes AcemdUpperWall / AcemdLowerWall instances")
    variables, idx_by_cv = [], {}
    for w in walls:
        v = w.variables[0]
        key = id(v.cv)
        if key not in idx_by_cv:
            idx_by_cv[key] = len(variables)
            variables.append(v)
    combined = AcemdRestraint(variables, system=system, label=label, colvar=colvar, report_interval=report_interval)
    for w in walls:
        cv_idx = idx_by_cv[id(w.variables[0].cv)]
        if combined._lib.plumm_acemd_restraint_add_wall(
            combined._h, cv_idx, 1 if w._upper else 0, w.at, w.kappa, w.exp, w.eps, w.offset
        ) != 0:
            combined._raise()
    combined._finalize()
    return combined


class AcemdMovingRestraint(AcemdRestraint):
    """GPU-resident PLUMED MOVINGRESTRAINT inside ACEMD 5 with exact trapezoidal work accumulation."""

    def __init__(self, variables, steps, at, kappa, *, verse=None, system=None,
                 label="moving", colvar=None, report_interval=500):
        variables = tuple(variables) if isinstance(variables, (list, tuple)) else (variables,)
        if len({v.name for v in variables}) != len(variables):
            raise ValueError("CV names must be unique")
        steps_list = [int(s) for s in steps]
        if not steps_list or any(b < a for a, b in zip(steps_list, steps_list[1:])) or steps_list[0] < 0:
            raise ValueError("steps must be nonnegative and nondecreasing")
        if len(at) != len(steps_list) or len(kappa) != len(steps_list):
            raise ValueError("Give one at and one kappa entry per scheduled step")
        at_arr = np.array([[scalar(x, v.cv.getUnit()) for x, v in zip(np.atleast_1d(row), variables)] for row in at],
                          dtype=np.float64)
        k_arr = np.array([[scalar(x, unit.kilojoule_per_mole / v.cv.getUnit() ** 2)
                           for x, v in zip(np.atleast_1d(row), variables)] for row in kappa], dtype=np.float64)
        if at_arr.shape != (len(steps_list), len(variables)) or k_arr.shape != at_arr.shape:
            raise ValueError("Each at and kappa entry needs one value per CV")
        if np.any(k_arr < 0):
            raise ValueError("kappa must be nonnegative")
        verses = list(verse or ["B"] * len(variables))
        if len(verses) != len(variables) or any(x not in _VERSE_CODE for x in verses):
            raise ValueError("verse must give 'B', 'U' or 'L' per CV")

        super().__init__(variables, system=system, label=label, colvar=colvar,
                         report_interval=positive_int(report_interval, "report_interval"))
        self._moving_names = [v.name for v in variables]
        st_a, st_p = _i64p(steps_list)
        for i, v_code in enumerate(verses):
            aa, ap = _dp(at_arr[:, i])
            ka, kp = _dp(k_arr[:, i])
            if self._lib.plumm_acemd_restraint_add_moving(
                self._h, i, _VERSE_CODE[v_code], len(st_a), st_p, ap, kp
            ) != 0:
                self._raise()
        self._finalize()

    @property
    def total_work(self):
        return self.state()["total_work"]


class AcemdBiasStack:
    """Stack multiple GPU-resident ACEMD biases (OPES, restraints, walls) on one simulation."""

    def __init__(self, biases):
        self.biases = tuple(biases)
        if not self.biases:
            raise ValueError("AcemdBiasStack requires at least one bias")

    def attach(self, engine):
        for b in self.biases:
            b.attach(engine)

    def flush_outputs(self):
        return [b.flush_outputs() for b in self.biases]

    def run(self, system, positions, **kwargs):
        return run_acemd(system, positions, biases=self.biases, **kwargs)

    def close(self):
        for b in self.biases:
            b.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
