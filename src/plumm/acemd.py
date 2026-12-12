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
import secrets
import tempfile
import threading

import cvpack
import numpy as np
import openmm as mm
from openmm import unit

from .abf import _Grid, integrate_gradient
from .io import TableWriter, periodic_metadata
from .replica_exchange import _uniform
from .variables import Variable, positive_int, scalar

KCAL_TO_KJ = 4.184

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
    lib.plumm_acemd_opes_prepare_walker_kernel.argtypes = [vp, dp, cd, cd, cd, dp]
    lib.plumm_acemd_opes_prepare_walker_kernel.restype = ci
    lib.plumm_acemd_opes_deposit_batch.argtypes = [vp, ci, dp, dp, dp, cd, ci]
    lib.plumm_acemd_opes_deposit_batch.restype = ci
    lib.plumm_acemd_opes_set_auto_deposit.argtypes = [vp, ci]
    lib.plumm_acemd_opes_set_hold.argtypes = [vp, ci]
    lib.plumm_acemd_opes_has_held.argtypes = [vp]
    lib.plumm_acemd_opes_has_held.restype = ci
    lib.plumm_acemd_opes_release_hold.argtypes = [vp]
    lib.plumm_acemd_opes_release_hold.restype = ci
    lib.plumm_acemd_opes_record_colvar_now.argtypes = [vp, cd, cd]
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
    lib.plumm_acemd_metad_create.argtypes = [vp, dp, dp, dp, ip, ci, cd, cd, cd, i64, i64]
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
    lib.plumm_acemd_metad_deposit_batch.argtypes = [vp, ci, dp, dp, cd, ci]
    lib.plumm_acemd_metad_deposit_batch.restype = ci
    lib.plumm_acemd_metad_set_auto_deposit.argtypes = [vp, ci]
    lib.plumm_acemd_metad_set_hold.argtypes = [vp, ci]
    lib.plumm_acemd_metad_has_held.argtypes = [vp]
    lib.plumm_acemd_metad_has_held.restype = ci
    lib.plumm_acemd_metad_release_hold.argtypes = [vp]
    lib.plumm_acemd_metad_release_hold.restype = ci
    lib.plumm_acemd_metad_record_colvar_now.argtypes = [vp, cd]
    lib.plumm_acemd_metad_get_grid.argtypes = [vp, dp, ci]
    lib.plumm_acemd_metad_get_grid.restype = ci
    lib.plumm_acemd_metad_set_grid.argtypes = [vp, dp, ci]
    lib.plumm_acemd_metad_set_grid.restype = ci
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

    # Extended-system ABF (eABF + CZAR)
    u64 = ctypes.c_uint64
    lib.plumm_acemd_eabf_create.argtypes = [
        vp, dp, dp, ip, ip, dp, dp, dp, cd, cd, dp, dp, dp, dp, u64, i64,
    ]
    lib.plumm_acemd_eabf_create.restype = vp
    lib.plumm_acemd_eabf_destroy.argtypes = [vp]
    lib.plumm_acemd_eabf_compute_fn.restype = vp
    lib.plumm_acemd_eabf_step_fn.restype = vp
    lib.plumm_acemd_eabf_step_period.argtypes = [vp]
    lib.plumm_acemd_eabf_step_period.restype = i64
    lib.plumm_acemd_eabf_energy_ptr.argtypes = [vp]
    lib.plumm_acemd_eabf_energy_ptr.restype = vp
    lib.plumm_acemd_eabf_get_state.argtypes = [vp, dp, dp, i64p]
    lib.plumm_acemd_eabf_get_state.restype = ci
    lib.plumm_acemd_eabf_set_state.argtypes = [vp, dp, i64]
    lib.plumm_acemd_eabf_set_state.restype = ci
    lib.plumm_acemd_eabf_grid_size.argtypes = [vp]
    lib.plumm_acemd_eabf_grid_size.restype = ci
    lib.plumm_acemd_eabf_get_grids.argtypes = [vp, dp, dp, dp, dp]
    lib.plumm_acemd_eabf_get_grids.restype = ci
    lib.plumm_acemd_eabf_set_grids.argtypes = [vp, dp, dp, dp, dp]
    lib.plumm_acemd_eabf_set_grids.restype = ci
    lib.plumm_acemd_eabf_colvar_stride.argtypes = [vp]
    lib.plumm_acemd_eabf_colvar_stride.restype = ci
    lib.plumm_acemd_eabf_colvar_count.argtypes = [vp]
    lib.plumm_acemd_eabf_colvar_count.restype = ci
    lib.plumm_acemd_eabf_get_colvar.argtypes = [vp, dp, ci]
    lib.plumm_acemd_eabf_get_colvar.restype = ci
    lib.plumm_acemd_eabf_clear_logs.argtypes = [vp]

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

    def flush_outputs(self, *, write_kernels=True):
        colvar = self.colvar_rows()
        klog = self.kernel_log_rows()
        if self.output_dir is not None:
            if not self._writers:
                for name, (fields, constants) in self._schemas().items():
                    if name == "KERNELS" and not write_kernels:
                        continue
                    self._writers[name] = TableWriter(self.output_dir / name, fields, constants)
            for row in colvar:
                self._writers["COLVAR"].write(row)
            if "KERNELS" in self._writers:
                for row in klog:
                    self._writers["KERNELS"].write(row)
        self._lib.plumm_acemd_opes_clear_logs(self._h)
        return colvar, klog

    def _set_auto_deposit(self, enabled):
        self._lib.plumm_acemd_opes_set_auto_deposit(self._h, 1 if enabled else 0)

    def _set_hold(self, hold):
        self._lib.plumm_acemd_opes_set_hold(self._h, 1 if hold else 0)

    def _has_held(self):
        return bool(self._lib.plumm_acemd_opes_has_held(self._h))

    def _release_hold(self):
        rc = int(self._lib.plumm_acemd_opes_release_hold(self._h))
        if rc < 0:
            self._raise()
        return bool(rc)

    def _record_colvar_now(self, time_ps, extra_kJ=0.0):
        self._lib.plumm_acemd_opes_record_colvar_now(self._h, float(time_ps), float(extra_kJ))

    def _prepare_walker_kernel(self, values, weight, logweight, size_for_shrink):
        dim = len(self.variables)
        val_a, val_p = _dp(np.asarray(values, dtype=np.float64).reshape(dim))
        row = np.zeros(2 * dim + 1, dtype=np.float64)
        rc = self._lib.plumm_acemd_opes_prepare_walker_kernel(
            self._h, val_p, float(weight), float(logweight), float(size_for_shrink),
            row.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            self._raise()
        return row

    def deposit_batch(self, kernels_rows, weights, logweights, time_ps=0.0, write_log=True):
        dim = len(self.variables)
        rows = np.ascontiguousarray(kernels_rows, dtype=np.float64).reshape(-1, 2 * dim + 1)
        w_a, w_p = _dp(weights)
        lw_a, lw_p = _dp(logweights)
        rc = int(self._lib.plumm_acemd_opes_deposit_batch(
            self._h, len(rows),
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if len(rows) else None,
            w_p, lw_p, float(time_ps), 1 if write_log else 0,
        ))
        if rc < 0:
            self._raise()
        return bool(rc)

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
    """GPU-resident standard or well-tempered metadynamics (PLUMED stretched-gaussian hills) inside ACEMD 5.

    By default ``grid=True`` evaluates the bias on a 1D-3D GPU cubic spline grid
    (matching OpenMM's SplineFitter and ``plumm.Metadynamics``), giving O(1)
    per-step evaluation regardless of hill count. Pass ``grid=False`` for exact
    direct hill summation without a grid.
    """

    def __init__(self, variables, *, system=None, temperature=300, height=1.2, pace=500,
                 bias_factor=6, report_interval=500, output_dir=None, label="metad", grid=True):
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
        self.use_grid = bool(grid)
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
            if self.use_grid:
                gp_a, gp_p = _ip([v.grid_points for v in self.variables])
            else:
                gp_a, gp_p = None, None
            self._h = self._lib.plumm_acemd_metad_create(
                cvset, min_p, max_p, sig_p, gp_p,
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

    def deposit_batch(self, centers, applied_heights, time_ps=0.0, write_log=True):
        dim = len(self.variables)
        c_arr = np.ascontiguousarray(centers, dtype=np.float64).reshape(-1, dim)
        h_a, h_p = _dp(applied_heights)
        rc = int(self._lib.plumm_acemd_metad_deposit_batch(
            self._h, len(c_arr),
            c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if len(c_arr) else None,
            h_p, float(time_ps), 1 if write_log else 0,
        ))
        if rc < 0:
            self._raise()
        return bool(rc)

    def _set_auto_deposit(self, enabled):
        self._lib.plumm_acemd_metad_set_auto_deposit(self._h, 1 if enabled else 0)

    def _set_hold(self, hold):
        self._lib.plumm_acemd_metad_set_hold(self._h, 1 if hold else 0)

    def _has_held(self):
        return bool(self._lib.plumm_acemd_metad_has_held(self._h))

    def _release_hold(self):
        rc = int(self._lib.plumm_acemd_metad_release_hold(self._h))
        if rc < 0:
            self._raise()
        return bool(rc)

    def _record_colvar_now(self, time_ps):
        self._lib.plumm_acemd_metad_record_colvar_now(self._h, float(time_ps))

    def bias_grid(self):
        """Current GPU bias grid values (kJ/mol) in OpenMM axis order (CV0 fastest)."""
        if not self.use_grid:
            raise ValueError("bias_grid() requires grid=True")
        shape = tuple(v.grid_points for v in reversed(self.variables))
        n = int(np.prod(shape))
        out = np.zeros(n, dtype=np.float64)
        got = int(self._lib.plumm_acemd_metad_get_grid(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n))
        if got != n:
            self._raise()
        return out.reshape(shape)

    def set_bias_grid(self, values):
        """Upload bias grid values (OpenMM axis order, CV0 fastest) and rebuild GPU spline fields."""
        if not self.use_grid:
            raise ValueError("set_bias_grid() requires grid=True")
        arr, ptr = _dp(np.asarray(values, dtype=np.float64).ravel())
        if self._lib.plumm_acemd_metad_set_grid(self._h, ptr, len(arr)) != 0:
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
        if self.use_grid:
            return -self.bias_factor / (self.bias_factor - 1.0) * self.bias_grid()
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

    def flush_outputs(self, *, write_hills=True):
        colvar = self.colvar_rows()
        hlog = self.hills_log_rows()
        if self.output_dir is not None:
            if not self._writers:
                for name, (fields, constants) in self._schemas().items():
                    if name == "HILLS" and not write_hills:
                        continue
                    self._writers[name] = TableWriter(self.output_dir / name, fields, constants)
            for row in colvar:
                self._writers["COLVAR"].write(row)
            if "HILLS" in self._writers:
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


class AcemdExtendedABF:
    """GPU-resident extended-system ABF (eABF + CZAR, PLUMED DRR) inside ACEMD 5.

    Runs the exact extended-variable Langevin dynamics and ABF/CZAR grid updates
    from ``native/include/PlummExtendedLogic.inc`` on the GPU inside ACEMD's
    CUDA graphs.
    """

    def __init__(self, variables, *, system=None, temperature=300, bins=None, kappa=None, tau=0.5,
                 friction=8.0, extended_temperature=None, full_samples=500, max_factor=1.0,
                 extended_walls=None, extended_wall_kappa=None, seed=None, report_interval=500,
                 output_dir=None, label="eabf"):
        self._h = None
        self._lib = load()
        self._writers = {}
        self.variables = tuple(variables)
        d = len(self.variables)
        if not 1 <= d <= 3:
            raise ValueError("ExtendedABF supports one to three variables")
        if len({v.name for v in self.variables}) != d:
            raise ValueError("CV names must be unique")
        if not label.isidentifier():
            raise ValueError("label must be an identifier")
        self.label = label
        r = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin)
        self.temperature = scalar(temperature, unit.kelvin)
        self.extended_temperature = (self.temperature if extended_temperature is None
                                     else scalar(extended_temperature, unit.kelvin))
        if self.temperature <= 0 or self.extended_temperature <= 0:
            raise ValueError("Temperatures must be positive")
        self.kT, self.extended_kT = r * self.temperature, r * self.extended_temperature

        def per_cv(value, name, to_unit):
            values = list(value) if np.ndim(value) else [value] * d
            if len(values) != d:
                raise ValueError(f"{name} needs one value per CV")
            return np.array([scalar(x, to_unit(v)) for x, v in zip(values, self.variables)], dtype=np.float64)

        bins_in = [v.grid_points - 1 for v in self.variables] if bins is None else bins
        bins_list = [positive_int(b, "bins") for b in (list(bins_in) if np.ndim(bins_in) else [bins_in] * d)]
        if len(bins_list) != d:
            raise ValueError("bins needs one value per CV")
        self.grid = _Grid([v.minimum for v in self.variables], [v.maximum for v in self.variables],
                          bins_list, [v.periodic for v in self.variables])
        self.czar = _Grid(self.grid.minima, self.grid.maxima, bins_list, self.grid.periodic)
        self._real_periodic = [self.grid.real_periodic(i, (v.minimum, v.maximum)) and v.periodic
                               for i, v in enumerate(self.variables)]

        self.kappa = (self.extended_kT / self.grid.widths ** 2 if kappa is None else
                      per_cv(kappa, "kappa", lambda v: unit.kilojoule_per_mole / v.cv.getUnit() ** 2))
        self.tau = per_cv(tau, "tau", lambda v: unit.picosecond)
        self.friction = per_cv(friction, "friction", lambda v: unit.picosecond ** -1)
        self.max_factor = per_cv(max_factor, "max_factor", lambda v: unit.dimensionless)
        if np.any(self.kappa <= 0) or np.any(self.tau <= 0) or np.any(self.friction < 0) or np.any(self.max_factor < 0):
            raise ValueError("Require kappa > 0, tau > 0, friction >= 0 and max_factor >= 0")
        self.full_samples = float(full_samples)
        if not self.full_samples > 0:
            raise ValueError("full_samples must be positive")
        self.mass = self.kappa * self.tau ** 2 / (4.0 * math.pi ** 2)

        if extended_walls is None:
            extended_walls = [None] * d
        if len(extended_walls) != d:
            raise ValueError("extended_walls needs one entry (None or (lower, upper)) per CV")
        self.extended_walls = [None if w is None else tuple(scalar(x, v.cv.getUnit()) for x in w)
                               for w, v in zip(extended_walls, self.variables)]
        if any(w is not None and not w[0] < w[1] for w in self.extended_walls):
            raise ValueError("Each extended wall needs lower < upper")
        wall_lo = np.zeros(d, dtype=np.float64)
        wall_hi = np.zeros(d, dtype=np.float64)
        wall_k = np.zeros(d, dtype=np.float64)
        if any(w is not None for w in self.extended_walls):
            if extended_wall_kappa is None:
                raise ValueError("extended_walls needs extended_wall_kappa")
            wk = per_cv(extended_wall_kappa, "extended_wall_kappa",
                        lambda v: unit.kilojoule_per_mole / v.cv.getUnit() ** 2)
            if np.any(wk < 0):
                raise ValueError("extended_wall_kappa must be nonnegative")
            for i, w in enumerate(self.extended_walls):
                if w is not None:
                    wall_lo[i], wall_hi[i], wall_k[i] = w[0], w[1], wk[i]

        self.seed = secrets.randbits(63) if seed is None else int(seed)
        if not 0 <= self.seed < 2 ** 63:
            raise ValueError("seed must be in [0, 2**63)")
        self.report_interval = positive_int(report_interval, "report_interval")
        self.output_dir = None if output_dir is None else Path(output_dir)

        cvset = _build_cvset(self._lib, self.variables, system=system)
        try:
            min_a, min_p = _dp(self.grid.minima)
            max_a, max_p = _dp(self.grid.maxima)
            bins_a, bins_p = _ip(self.grid.bins)
            per_a, per_p = _ip([1 if v.periodic else 0 for v in self.variables])
            k_a, k_p = _dp(self.kappa)
            m_a, m_p = _dp(self.mass)
            f_a, f_p = _dp(self.friction)
            mf_a, mf_p = _dp(self.max_factor)
            wl_a, wl_p = _dp(wall_lo)
            wh_a, wh_p = _dp(wall_hi)
            wk_a, wk_p = _dp(wall_k)
            self._h = self._lib.plumm_acemd_eabf_create(
                cvset, min_p, max_p, bins_p, per_p, k_p, m_p, f_p,
                self.extended_kT, self.full_samples, mf_p, wl_p, wh_p, wk_p,
                ctypes.c_uint64(self.seed), self.report_interval,
            )
            if not self._h:
                self._raise()
        finally:
            self._lib.plumm_acemd_cvset_destroy(cvset)

    def _raise(self):
        raise RuntimeError(self._lib.plumm_acemd_last_error().decode("utf-8", "replace"))

    def energy_ptr(self):
        return self._lib.plumm_acemd_eabf_energy_ptr(self._h)

    def attach(self, engine):
        compute_fn = self._lib.plumm_acemd_eabf_compute_fn()
        step_fn = self._lib.plumm_acemd_eabf_step_fn()
        step_period = int(self._lib.plumm_acemd_eabf_step_period(self._h))
        engine.add_bias_hook(self.label, compute_fn, step_fn, step_period, self._h)

    def state(self):
        d = len(self.variables)
        cvs = np.zeros(d, dtype=np.float64)
        st = np.zeros(23, dtype=np.float64)
        last_step = ctypes.c_int64(-1)
        dp = ctypes.POINTER(ctypes.c_double)
        rc = self._lib.plumm_acemd_eabf_get_state(
            self._h, cvs.ctypes.data_as(dp), st.ctypes.data_as(dp), ctypes.byref(last_step),
        )
        if rc != 0:
            self._raise()
        return {
            "cvs": cvs,
            "initialized": bool(st[0]),
            "lambda": st[1:1 + d].copy(),
            "lambda_force": st[4:4 + d].copy(),
            "velocity": st[7:7 + d].copy(),
            "velocity_last": st[10:10 + d].copy(),
            "velocity_reported": st[13:13 + d].copy(),
            "bias_force": st[16:16 + d].copy(),
            "spring_force": st[19:19 + d].copy(),
            "energy_kJ": float(st[22]),
            "last_step": int(last_step.value),
        }

    def sync_grids(self):
        """Pull GPU ABF and CZAR accumulator grids into self.grid and self.czar."""
        d = len(self.variables)
        n = int(self._lib.plumm_acemd_eabf_grid_size(self._h))
        ac = np.zeros(n, dtype=np.float64)
        asum = np.zeros((n, d), dtype=np.float64)
        cc = np.zeros(n, dtype=np.float64)
        csum = np.zeros((n, d), dtype=np.float64)
        dp = ctypes.POINTER(ctypes.c_double)
        if self._lib.plumm_acemd_eabf_get_grids(
            self._h, ac.ctypes.data_as(dp), asum.ctypes.data_as(dp),
            cc.ctypes.data_as(dp), csum.ctypes.data_as(dp),
        ) != 0:
            self._raise()
        self.grid.counts[:] = np.rint(ac).astype(np.int64)
        self.grid.sums[:] = asum
        self.czar.counts[:] = np.rint(cc).astype(np.int64)
        self.czar.sums[:] = csum

    def gradients(self, estimator="czar"):
        self.sync_grids()
        if estimator == "abf":
            return self.grid.centers(), self.grid.mean_gradient()
        if estimator == "z":
            return self.czar.centers(), self.czar.mean_gradient()
        if estimator != "czar":
            raise ValueError("estimator must be 'czar', 'abf' or 'z'")
        result = self.czar.mean_gradient()
        filled = self.czar.counts > 0
        result[filled] -= self.kT * self.czar.log_count_derivatives(self._real_periodic)[filled]
        return self.czar.centers(), result

    def counts(self, estimator="czar"):
        self.sync_grids()
        return (self.grid if estimator == "abf" else self.czar).counts.copy()

    def free_energy(self, estimator="czar"):
        centers, gradient = self.gradients(estimator)
        grid = self.grid if estimator == "abf" else self.czar
        return centers, integrate_gradient(gradient, grid.counts, grid.bins, grid.widths, self._real_periodic)

    def write_gradients(self, prefix=None):
        """Write PLUMED DRR TEXTOUTPUT files (.abf/.czar/.z .grad/.count, and 1D .pmf)."""
        self.sync_grids()
        if prefix is None:
            if self.output_dir is None:
                raise ValueError("Pass prefix or set output_dir")
            self.output_dir.mkdir(parents=True, exist_ok=True)
            prefix = self.output_dir / self.label
        prefix = Path(prefix)
        order = self.grid.file_order()
        centers = self.grid.centers()[order]
        header = self.grid.header()
        for ext, grad, cnt in (
            ("abf", self.gradients("abf")[1], self.grid.counts),
            ("czar", self.gradients("czar")[1], self.czar.counts),
            ("z", self.gradients("z")[1], self.czar.counts),
        ):
            suffix_g = "zgrad" if ext == "z" else f"{ext}.grad"
            suffix_c = "zcount" if ext == "z" else f"{ext}.count"
            g_rows = np.hstack([centers, grad[order]])
            c_rows = np.column_stack([centers, cnt[order]])
            with open(f"{prefix}.{suffix_g}", "w") as f:
                f.write(header)
                for row in g_rows:
                    f.write(" ".join(f"{x:.9f}" for x in row) + "\n")
            with open(f"{prefix}.{suffix_c}", "w") as f:
                f.write(header)
                for row in c_rows:
                    f.write(" ".join(f"{x:.9f}" for x in row[:-1]) + f" {int(row[-1])}\n")
            if len(self.variables) == 1 and ext in ("abf", "czar"):
                c1, fe = self.free_energy(ext)
                with open(f"{prefix}.{ext}.pmf", "w") as f:
                    for x, val in zip(c1[:, 0], fe):
                        if math.isfinite(val):
                            f.write(f"{x:.9f} {val:.9f}\n")

    def colvar_rows(self):
        stride = int(self._lib.plumm_acemd_eabf_colvar_stride(self._h))
        n = int(self._lib.plumm_acemd_eabf_colvar_count(self._h))
        if n <= 0:
            return np.zeros((0, stride), dtype=np.float64)
        out = np.zeros((n, stride), dtype=np.float64)
        self._lib.plumm_acemd_eabf_get_colvar(self._h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
        return out

    def _schemas(self):
        names = [v.name for v in self.variables]
        fields = ["time", *names, self.label + ".bias"]
        for suffix in ("fict", "vfict", "biasforce", "springforce"):
            fields += [f"{self.label}.{n}_{suffix}" for n in names]
        return {"COLVAR": (fields, periodic_metadata(self.variables))}

    def flush_outputs(self):
        rows = self.colvar_rows()
        if self.output_dir is not None:
            if not self._writers:
                for name, (fields, constants) in self._schemas().items():
                    self._writers[name] = TableWriter(self.output_dir / name, fields, constants, fmt=" %.12g")
            for row in rows:
                self._writers["COLVAR"].write(row)
        self._lib.plumm_acemd_eabf_clear_logs(self._h)
        return rows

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
        self.sync_grids()
        return dict(
            positions=res["positions"], velocities=res["velocities"], forces=res["forces"],
            box=res["box"], tilt=res["tilt"], step=res["step"],
            colvar=res["outputs"][0], state=res["states"][0],
        )

    def close(self):
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()
        if self._h:
            self._lib.plumm_acemd_eabf_destroy(self._h)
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


def _collect_biases_ordered(biases):
    """Collect biases with any _extra_biases placed before the OPES bias that reads them."""
    ordered, seen = [], set()

    def _visit(b):
        if id(b) in seen:
            return
        for eb in getattr(b, "_extra_biases", ()):
            _visit(eb)
        seen.add(id(b))
        ordered.append(b)

    for b in biases:
        _visit(b)
    return ordered


class AcemdSimulation:
    """Persistent initialized ACEMD 5 Engine with attached PLUMM GPU biases for chunked stepping,
    multiple walkers, and Hamiltonian replica exchange.
    """

    def __init__(self, system, positions, *, biases=(), box=None, box_tilt=None,
                 timestep=4.0, temperature=300.0, damping=1.0, thermostat=True,
                 precision="mixed", deterministic=False, trajectory_file="output.dcd",
                 trajectory_period=10**9, seed=None, device=None, acemd_output_dir=None):
        from acemd_engine import Engine, run_settings, system_arrays

        self.system = system
        self.timestep = float(timestep)
        self.temperature = scalar(temperature, unit.kelvin)
        self.device = -1 if device is None else int(device)
        self.biases = tuple(_collect_biases_ordered(biases))
        self._tmpdir = None
        if acemd_output_dir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="plumm_acemd_sim_")
            out_dir = self._tmpdir.name
        else:
            out_dir = str(Path(acemd_output_dir))
            Path(out_dir).mkdir(parents=True, exist_ok=True)

        records = system_arrays(system)
        records["positions"] = _positions_angstrom(positions)
        if box is None:
            box_diag, tilt = _box_from_system(system)
        else:
            box_diag = np.asarray(box, dtype=np.float64).reshape(3)
            tilt = np.zeros(3, dtype=np.float64) if box_tilt is None else np.asarray(box_tilt, dtype=np.float64).reshape(3)
        if box_diag is not None:
            records["box"] = box_diag
            records["box_tilt"] = tilt
        records["temperature"] = self.temperature

        settings = {
            "run": 0,
            "timestep": self.timestep,
            "thermostat": bool(thermostat),
            "thermostattemperature": self.temperature,
            "thermostatdamping": float(damping),
            "trajectoryfile": trajectory_file,
            "trajectoryperiod": int(trajectory_period),
            "deterministic": bool(deterministic),
        }
        records.update(run_settings(settings, platform_kwargs={"precision": precision}))
        if seed is not None:
            records["seed"] = int(seed)
        records["output_dir"] = out_dir

        self.engine = Engine(device=device)
        try:
            self.engine.set(records)
            for b in self.biases:
                b.attach(self.engine)
            self.engine.initialize()
        except Exception:
            self.close()
            raise
        self._initialized_md = False

    @property
    def current_step(self):
        return int(self.engine.state()[4])

    @property
    def time_ps(self):
        return self.current_step * self.timestep * 1e-3

    def step(self, steps):
        self.engine.step(int(steps))
        self._initialized_md = True

    def state(self):
        pos, vel, box, tilt, step = self.engine.state()
        return dict(positions=pos, velocities=vel, box=box, tilt=tilt, step=int(step))

    def set_state(self, positions=None, velocities=None, box=None, tilt=None):
        self.engine.set_state(positions=positions, velocities=velocities, box=box, tilt=tilt)

    def potential_energy_kJ(self):
        """Total potential energy (kJ/mol) including all attached bias hooks."""
        return self.engine.potential_energy() * KCAL_TO_KJ

    def forces(self):
        return self.engine.forces()

    def recompute_forces(self, drop_graphs=False):
        self.engine.recompute_forces(drop_graphs=drop_graphs)

    def flush_outputs(self):
        return [b.flush_outputs() for b in self.biases]

    def close(self):
        if getattr(self, "engine", None) is not None:
            self.engine.close()
            self.engine = None
        if getattr(self, "_tmpdir", None) is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _acemd_device_rings(simulations, concurrent=None):
    """Group AcemdSimulation indices sharing a GPU into turn-taking rings."""
    if concurrent is False:
        return [list(range(len(simulations)))]
    if concurrent is True:
        return [[i] for i in range(len(simulations))]
    rings = {}
    for rank, sim in enumerate(simulations):
        rings.setdefault(sim.device, []).append(rank)
    return list(rings.values())


def _advance_simulations(simulations, steps, concurrent=None, per_sim_fn=None):
    """Advance multiple AcemdSimulations in parallel across distinct GPUs or in turns on a shared GPU."""
    rings = _acemd_device_rings(simulations, concurrent)
    errors = [None] * len(simulations)

    def _run_ring(ring):
        for rank in ring:
            try:
                if per_sim_fn is not None:
                    per_sim_fn(rank, simulations[rank], steps)
                else:
                    simulations[rank].step(steps)
            except BaseException as exc:
                errors[rank] = exc
                return

    if len(rings) == 1:
        _run_ring(rings[0])
    else:
        threads = [threading.Thread(target=_run_ring, args=(ring,), daemon=True) for ring in rings]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    for err in errors:
        if err is not None:
            raise err


class AcemdMultipleWalkers:
    """Multiple ACEMD 5 walkers sharing one OPES, OPESExplore, or Metadynamics bias
    (PLUMED ``WALKERS_MPI`` semantics).

    All walkers exchange their kernels/hills at every ``pace`` step and apply
    them in walker order so every walker holds the identical bias at all times.
    Only walker 0 writes ``KERNELS`` or ``HILLS``; every walker writes its own
    ``COLVAR``.
    """

    def __init__(self, biases, *, concurrent=None):
        self.biases = list(biases)
        if concurrent not in (None, True, False):
            raise ValueError("concurrent must be None, True, or False")
        self.concurrent = concurrent
        if not self.biases:
            raise ValueError("AcemdMultipleWalkers needs at least one bias")
        first = self.biases[0]
        if not isinstance(first, (AcemdOPES, AcemdMetadynamics)):
            raise TypeError("AcemdMultipleWalkers supports AcemdOPES, AcemdOPESExplore, and AcemdMetadynamics")
        if len({id(b) for b in self.biases}) != len(self.biases):
            raise ValueError("Each walker needs its own bias instance")
        for b in self.biases:
            if type(b) is not type(first):
                raise ValueError("All walkers must use the same bias class")
            if b.pace != first.pace or b.report_interval != first.report_interval:
                raise ValueError("All walkers must share the same pace and report_interval")
            if len(b.variables) != len(first.variables):
                raise ValueError("All walkers must use the same number of CVs")
        dirs = [b.output_dir.resolve() for b in self.biases if b.output_dir is not None]
        if len(set(dirs)) != len(dirs):
            raise ValueError("Each walker needs its own output_dir")
        for b in self.biases:
            b._set_auto_deposit(False)
        self._started = False
        self._update_started = False

    def __len__(self):
        return len(self.biases)

    def _deposit_step(self, simulations, step):
        first = self.biases[0]
        time_ps = step * simulations[0].timestep * 1e-3

        if isinstance(first, AcemdMetadynamics):
            centers, heights = [], []
            for b in self.biases:
                st = b.state()
                h = b.height
                if b.bias_factor is not None:
                    h *= math.exp(-st["energy_kJ"] / (b.kT * (b.bias_factor - 1.0)))
                centers.append(st["cvs"])
                heights.append(h)
            for rank, (sim, b) in enumerate(zip(simulations, self.biases)):
                drop = b.deposit_batch(centers, heights, time_ps=time_ps, write_log=(rank == 0))
                sim.recompute_forces(drop_graphs=drop)
            return

        # OPES / OPESExplore WALKERS_MPI semantics
        if time_ps < first.update_from:
            return
        if first.update_until is not None and time_ps >= first.update_until:
            return
        if not self._update_started:
            self._update_started = True
            return

        # Gather per-walker CV, bias energy, extra_bias energy, and eligibility
        states, extras, weights, logweights, contribute = [], [], [], [], []
        for b in self.biases:
            st = b.state()
            states.append(st)
            extra_e = sum(eb.state()["energy_kJ"] for eb in getattr(b, "_extra_biases", ()))
            extras.append(extra_e)
            cvs = st["cvs"]
            excl = any(
                all(lo <= cvs[i] < hi for i, (lo, hi) in enumerate(box))
                for box in b.excluded_regions
            )
            warmup_wait = (b.sigma_mode == "adaptive" and
                           b.adaptive_state()["count"] < b.adaptive_sigma_stride and
                           st["deposition_count"] == 0)
            ok = (not excl) and (not warmup_wait)
            contribute.append(ok)
            if ok:
                lw = (st["energy_kJ"] + extra_e) / b.kT
                w = math.exp(lw)
                if not math.isfinite(w) or w <= 0.0:
                    raise FloatingPointError("OPES reweighting overflow/underflow")
                weights.append(w)
                logweights.append(lw)

        if not weights:
            return

        st0 = states[0]
        sw_new = st0["sum_weights"] + sum(weights)
        sw2_new = st0["sum_weights_sq"] + sum(w * w for w in weights)
        neff = (1.0 + sw_new) ** 2 / (1.0 + sw2_new)
        size = (st0["deposition_count"] + 1 + len(weights)) if first._explore else neff

        kernel_rows = []
        w_iter = iter(zip(weights, logweights))
        for b, st, ok in zip(self.biases, states, contribute):
            if not ok:
                continue
            w, lw = next(w_iter)
            kernel_rows.append(b._prepare_walker_kernel(st["cvs"], w, lw, size))

        for rank, (sim, b) in enumerate(zip(simulations, self.biases)):
            drop = b.deposit_batch(kernel_rows, weights, logweights, time_ps=time_ps, write_log=(rank == 0))
            sim.recompute_forces(drop_graphs=drop)

    def _record_reports(self, simulations, step):
        time_ps = step * simulations[0].timestep * 1e-3
        for b in self.biases:
            if isinstance(b, AcemdOPES):
                extra_e = sum(eb.state()["energy_kJ"] for eb in getattr(b, "_extra_biases", ()))
                b._record_colvar_now(time_ps, extra_kJ=extra_e)
            else:
                b._record_colvar_now(time_ps)

    def step(self, simulations, steps):
        """Advance all walkers by ``steps`` with synchronized shared depositions."""
        simulations = list(simulations)
        if len(simulations) != len(self.biases):
            raise ValueError("Pass one AcemdSimulation per walker")
        steps = int(steps)
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        if len({s.timestep for s in simulations}) != 1:
            raise ValueError("All walkers must use the same timestep")

        first = self.biases[0]
        if not self._started:
            _advance_simulations(simulations, 0, self.concurrent)
            self._started = True
            if isinstance(first, AcemdOPES) and first.update_from <= 0.0 and (
                first.update_until is None or first.update_until > 0.0
            ):
                self._update_started = True
            self._record_reports(simulations, simulations[0].current_step)

        current = simulations[0].current_step
        if any(s.current_step != current for s in simulations):
            raise ValueError("All walkers must be at the same step")
        target = current + steps
        pace = first.pace
        rep = first.report_interval

        while current < target:
            next_dep = current + pace - (current % pace)
            next_rep = current + rep - (current % rep)
            nxt = min(target, next_dep, next_rep)
            _advance_simulations(simulations, nxt - current, self.concurrent)
            current = nxt
            do_rep = (current % rep == 0)
            do_dep = (current % pace == 0)
            if isinstance(first, AcemdMetadynamics):
                if do_rep:
                    self._record_reports(simulations, current)
                if do_dep:
                    self._deposit_step(simulations, current)
            else:
                if do_dep:
                    self._deposit_step(simulations, current)
                if do_rep:
                    self._record_reports(simulations, current)

        for rank, b in enumerate(self.biases):
            if isinstance(b, AcemdOPES):
                b.flush_outputs(write_kernels=(rank == 0))
            else:
                b.flush_outputs(write_hills=(rank == 0))

    def run(self, systems, positions_list, *, steps, timestep=4.0, temperature=None, damping=1.0,
            thermostat=True, precision="mixed", deterministic=False, seeds=None, devices=None,
            extra_biases_per_walker=None):
        """Convenience driver: build one AcemdSimulation per walker, run ``steps``, and close."""
        n = len(self.biases)
        if len(systems) != n or len(positions_list) != n:
            raise ValueError("Pass one system and one positions array per walker")
        temp = self.biases[0].temperature if temperature is None else temperature
        seeds = [None] * n if seeds is None else list(seeds)
        devices = [None] * n if devices is None else list(devices)
        extras = [() for _ in range(n)] if extra_biases_per_walker is None else list(extra_biases_per_walker)
        sims = []
        try:
            for i in range(n):
                sims.append(AcemdSimulation(
                    systems[i], positions_list[i],
                    biases=[*extras[i], self.biases[i]],
                    timestep=timestep, temperature=temp, damping=damping,
                    thermostat=thermostat, precision=precision, deterministic=deterministic,
                    seed=seeds[i], device=devices[i],
                ))
            self.step(sims, steps)
            return [dict(state=s.state(), bias_state=b.state()) for s, b in zip(sims, self.biases)]
        finally:
            for s in sims:
                s.close()

    def close(self):
        for b in self.biases:
            b.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class AcemdReplicaExchange:
    """Hamiltonian replica exchange (HREX) across ACEMD 5 simulations with optional PLUMM biases.

    Implements the same alternating-pair Metropolis exchange criterion,
    counter-based RNG, ``bias_order`` ("consistent" or "plumed"), and
    ``EXCHANGES`` / ``REPLICA_INDEX`` output files as ``plumm.ReplicaExchange``.
    """

    def __init__(self, simulations, biases=None, *, temperature, exchange_interval, seed=None,
                 output_dir=None, concurrent=None, bias_order="consistent"):
        self.simulations = list(simulations)
        n = len(self.simulations)
        if n < 2:
            raise ValueError("AcemdReplicaExchange requires at least two replicas")
        self.biases = [None] * n if biases is None else list(biases)
        if len(self.biases) != n:
            raise ValueError("Pass one bias (or None) per replica")
        if bias_order not in ("consistent", "plumed"):
            raise ValueError("bias_order must be 'consistent' or 'plumed'")
        if concurrent not in (None, True, False):
            raise ValueError("concurrent must be None, True, or False")
        self.temperature = scalar(temperature, unit.kelvin)
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        self.beta = 1.0 / (self.temperature * unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin))
        self.exchange_interval = positive_int(exchange_interval, "exchange_interval")
        self.seed = secrets.randbits(63) if seed is None else int(seed)
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.concurrent = concurrent
        self.bias_order = bias_order
        self.replica_index = list(range(n))
        self.attempt_count = 0
        self._attempts_per_pair = np.zeros(n - 1, dtype=np.int64)
        self._accepted_per_pair = np.zeros(n - 1, dtype=np.int64)
        self._writers = {}
        self._exchanges_log = []

    def _open_outputs(self):
        if self.output_dir is None or self._writers:
            return
        n = len(self.simulations)
        self._writers["EXCHANGES"] = TableWriter(
            self.output_dir / "EXCHANGES",
            ["time", "step", "replica_a", "replica_b", "delta", "probability", "accepted"],
            {},
        )
        self._writers["REPLICA_INDEX"] = TableWriter(
            self.output_dir / "REPLICA_INDEX",
            ["time", "step", *(f"r{i}" for i in range(n))],
            {},
        )

    def _energy_at(self, sim, own_state, other_state):
        sim.set_state(positions=other_state["positions"], box=other_state["box"], tilt=other_state["tilt"])
        e = sim.potential_energy_kJ()
        sim.set_state(positions=own_state["positions"], box=own_state["box"], tilt=own_state["tilt"])
        return e

    def _attempt_exchanges(self, step):
        self.attempt_count += 1
        attempt = self.attempt_count
        time_ps = step * self.simulations[0].timestep * 1e-3
        parity = attempt % 2
        pairs = [(i - 1, i) for i in range(1, len(self.simulations)) if i % 2 == parity]

        states = {}
        own_energies = {}
        for a, b in pairs:
            for idx in (a, b):
                states[idx] = self.simulations[idx].state()
                own_energies[idx] = self.simulations[idx].potential_energy_kJ()

        swaps = []
        for a, b in pairs:
            u_aa = own_energies[a]
            u_bb = own_energies[b]
            u_ab = self._energy_at(self.simulations[a], states[a], states[b])
            u_ba = self._energy_at(self.simulations[b], states[b], states[a])
            delta = self.beta * ((u_ab - u_aa) + (u_ba - u_bb))
            prob = 1.0 if delta <= 0.0 else (0.0 if delta > 100.0 else math.exp(-delta))
            accepted = (delta <= 0.0) or (_uniform(self.seed, attempt, a) < prob)
            self._attempts_per_pair[a] += 1
            if accepted:
                self._accepted_per_pair[a] += 1
                swaps.append((a, b))
            row = (time_ps, step, a, b, delta, prob, int(accepted))
            self._exchanges_log.append(row)
            if "EXCHANGES" in self._writers:
                self._writers["EXCHANGES"].write(row)

        # Release any held bias updates at each replica's OWN pre-exchange configuration.
        if self.bias_order == "consistent":
            for sim, bias in zip(self.simulations, self.biases):
                if bias is not None and hasattr(bias, "_has_held") and bias._has_held():
                    drop = bias._release_hold()
                    sim.recompute_forces(drop_graphs=drop)

        # Perform accepted coordinate + velocity + box swaps.
        for a, b in swaps:
            sa, sb = states[a], states[b]
            self.simulations[a].set_state(
                positions=sb["positions"], velocities=sb["velocities"], box=sb["box"], tilt=sb["tilt"],
            )
            self.simulations[b].set_state(
                positions=sa["positions"], velocities=sa["velocities"], box=sa["box"], tilt=sa["tilt"],
            )
            self.simulations[a].recompute_forces(drop_graphs=True)
            self.simulations[b].recompute_forces(drop_graphs=True)
            self.replica_index[a], self.replica_index[b] = self.replica_index[b], self.replica_index[a]

        if "REPLICA_INDEX" in self._writers:
            self._writers["REPLICA_INDEX"].write([time_ps, step, *self.replica_index])

    def step(self, steps):
        """Advance all replicas by ``steps``, attempting exchanges every ``exchange_interval`` steps."""
        steps = int(steps)
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        if len({s.timestep for s in self.simulations}) != 1:
            raise ValueError("All replicas must use the same timestep")
        self._open_outputs()
        current = self.simulations[0].current_step
        if any(s.current_step != current for s in self.simulations):
            raise ValueError("All replicas must be at the same step")
        target = current + steps
        iv = self.exchange_interval

        while current < target:
            next_ex = current + iv - (current % iv)
            nxt = min(target, next_ex)
            is_exchange = (nxt % iv == 0)
            if is_exchange and self.bias_order == "consistent":
                for b in self.biases:
                    if b is not None and hasattr(b, "_set_hold"):
                        b._set_hold(True)
            try:
                _advance_simulations(self.simulations, nxt - current, self.concurrent)
            finally:
                if is_exchange and self.bias_order == "consistent":
                    for b in self.biases:
                        if b is not None and hasattr(b, "_set_hold"):
                            b._set_hold(False)
            current = nxt
            if is_exchange:
                self._attempt_exchanges(current)

        for sim in self.simulations:
            sim.flush_outputs()

    def acceptance_rates(self):
        return np.where(self._attempts_per_pair > 0,
                        self._accepted_per_pair / np.maximum(self._attempts_per_pair, 1), np.nan)

    def close(self):
        for w in self._writers.values():
            w.close()
        self._writers.clear()
        for sim in self.simulations:
            sim.close()
        for b in self.biases:
            if b is not None:
                b.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
