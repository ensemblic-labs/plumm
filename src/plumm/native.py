"""Optional compiled OpenMM backend for supported CVPack CVs.

``pip install`` builds it when OpenMM's headers are available (see
docs/native.md). One ``CVBiasForce`` evaluates Distance, Angle, Torsion, RMSD,
radius-of-gyration, centroid-distance and contact (pair-sum) CVs on the platform. It can

- track adaptive-sigma statistics inside force evaluation (``DeviceTracker``),
  alongside the default ``CustomCVForce`` bias; and/or
- apply the grid bias itself, with OpenMM's spline interpolation, replacing
  the host-mediated ``CustomCVForce`` evaluation.

There is no SWIG module: forces are created from XML by OpenMM's serializer
(the plugin registers the proxy), and Context-dependent calls use a small C
API through ctypes, on the C++ objects behind OpenMM's Python wrappers.
"""

import ctypes
import math
from pathlib import Path
import xml.etree.ElementTree as ElementTree

import cvpack
import numpy as np
import openmm as mm
from openmm import unit

# pip-built libraries live in plumm/_libs; a development CMake build in plumm/_native.
_CANDIDATES = [Path(__file__).with_name(name) for name in ("_libs", "_native")]
_lib = None
_error = None
_platform_errors = {}

DISTANCE, TORSION, RMSD, ANGLE, RADIUS_OF_GYRATION, CENTROID_DISTANCE, PAIR_SUM, PLUMED_RMSD, SWITCHING_SUM, FRAME_CV = range(10)


def _library_directory():
    """Next to this module, or wherever the installed distribution put plumm/_libs
    (e.g. site-packages, for an editable scikit-build-core install)."""
    for directory in _CANDIDATES:
        if (directory/"libPlummNative.so").exists():
            return directory
    try:
        from importlib.metadata import PackageNotFoundError, distribution
        for file in distribution("plumm").files or ():
            if file.name == "libPlummNative.so":
                return Path(file.locate()).parent
    except PackageNotFoundError:
        pass
    return _CANDIDATES[0]


def load():
    """Load the native libraries and register platform kernels; raise ImportError if unavailable."""
    global _lib, _error
    if _lib is not None:
        return _lib
    if _error is not None:
        raise ImportError(_error)
    directory = _library_directory()
    try:
        # Loading registers the CVBiasForce serialization proxy.
        lib = ctypes.CDLL(str(directory/"libPlummNative.so"), mode=ctypes.RTLD_GLOBAL)
    except OSError as error:
        _error = (f"PLUMM native backend is not built ({error}). Reinstall PLUMM in an environment providing "
                  "OpenMM's headers (pip install --no-build-isolation .); see docs/native.md")
        raise ImportError(_error) from error
    p, d = ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)
    lib.plummLastError.restype = ctypes.c_char_p
    lib.plummIsCVBiasForce.argtypes = [p]
    lib.plummSetActive.argtypes = [p, p, ctypes.c_int, ctypes.c_int]
    lib.plummGetTrackerState.argtypes = [p, p, d, ctypes.c_int]
    lib.plummSetTrackerState.argtypes = [p, p, ctypes.c_longlong, ctypes.c_int, d, d, ctypes.c_int]
    lib.plummGetCVValues.argtypes = [p, p, d, ctypes.c_int]
    lib.plummUpdateBiasGrid.argtypes = [p, p, d, ctypes.c_longlong]
    i, f = ctypes.c_int, ctypes.c_double
    lib.plummUpdateBiasFromKernels.argtypes = [p, p, d, d, d, i, i, i, i, f, f, f, f, f, d]
    lib.plummGetProbabilityGrid.argtypes = [p, p, d, i, i]
    lib.plummSetProbabilityGrid.argtypes = [p, p, d, ctypes.c_longlong, i]
    lib.plummDepositionLayout.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.plummConfigureDeposition.argtypes = [p, p, d, i, d, i, f, f]
    lib.plummSetDepositionState.argtypes = [p, p, d, i, i]
    lib.plummGetDepositionState.argtypes = [p, p, d, i]
    lib.plummGetBiasEnergy.argtypes = [p, p, d]
    lib.plummProcessCurrentStep.argtypes = [p, p]
    lib.plummGetDepositionLog.argtypes = [p, p, ctypes.POINTER(d), ctypes.POINTER(i)]
    lib.plummExpandedSetParameters.argtypes = [p, p, d, d, i]
    lib.plummExpandedGetEnergies.argtypes = [p, p, d]
    layout = (ctypes.c_int*3)()
    lib.plummDepositionLayout(layout)
    if tuple(layout) != (DEPOSITION_PARAMETERS, DEPOSITION_STATE, DEPOSITION_RECORD):
        raise ImportError(f"PLUMM native deposition layout {tuple(layout)} does not match plumm.native; rebuild")
    lib.plummAddHill.argtypes = [p, p, d, d, i, f, f, f, f]
    lib.plummGetBiasGrid.argtypes = [p, p, d, i]
    lib.plummDepositKernels.argtypes = [p, p, d, i, f, f, f, f, f, f, d]
    lib.plummComputeKernelNormalization.argtypes = [p, p, f, f, f, d]
    lib.plummUpdateBiasFromKernelSet.argtypes = [p, p, i, i, i, f, f, f, f, f, d]
    lib.plummGetKernelSet.argtypes = [p, p, i, d, i]
    lib.plummSetKernelSet.argtypes = [p, p, d, ctypes.c_longlong]
    lib.plummExtendedLayout.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.plummConfigureExtendedSystem.argtypes = [p, p, d, i, ctypes.c_ulonglong]
    lib.plummGetExtendedState.argtypes = [p, p, d, i]
    lib.plummSetExtendedState.argtypes = [p, p, d, i]
    lib.plummGetExtendedGrids.argtypes = [p, p, d, ctypes.c_longlong]
    lib.plummSetExtendedGrids.argtypes = [p, p, d, ctypes.c_longlong]
    layout = (ctypes.c_int*3)()
    lib.plummExtendedLayout(layout)
    if tuple(layout) != (EXTENDED_PARAMETERS, EXTENDED_STATE, X_STRIDE):
        raise ImportError(f"PLUMM native extended-system layout {tuple(layout)} does not match plumm.native; rebuild")
    for name in ("Reference", "CUDA"):
        path = directory/f"libPlummNative{name}.so"
        if not path.exists():
            _platform_errors[name] = "not built"
            continue
        try:
            mm.Platform.loadPluginLibrary(str(path))
        except mm.OpenMMException as error:
            _platform_errors[name] = str(error)
    _lib = lib
    return _lib


def available():
    try:
        load()
    except ImportError:
        return False
    return True


def platform_errors():
    """Platforms whose kernels could not be registered, with reasons."""
    load()
    return dict(_platform_errors)


def _pair_sum_reason(cv):
    """Why a CustomNonbondedForce-based CV (e.g. NumberOfContacts) cannot be a device pair sum, or None."""
    if cv.getNumInteractionGroups() != 1:
        return "needs exactly one interaction group"
    if (cv.getNumPerParticleParameters() or cv.getNumGlobalParameters() or cv.getNumTabulatedFunctions() or
            cv.getNumEnergyParameterDerivatives() or getattr(cv, "getNumComputedValues", lambda: 0)()):
        return "parameters, tabulated or computed values are not supported"
    if cv.getNonbondedMethod() not in (mm.CustomNonbondedForce.CutoffNonPeriodic,
                                       mm.CustomNonbondedForce.CutoffPeriodic):
        return "needs a cutoff method"
    if cv.getUseLongRangeCorrection():
        return "a long-range correction is not supported"
    return None


def unsupported_reason(variable):
    """Return why a Variable cannot be evaluated natively, or None."""
    cv = variable.cv
    from .rmsd import RMSD as PlumedRMSD
    from .switching import _SwitchingCV
    from .frame import _FrameCV
    if isinstance(cv, (PlumedRMSD, _SwitchingCV, _FrameCV)):
        return None
    if isinstance(cv, cvpack.Distance):
        if cv.getNumBonds() != 1 or cv.getEnergyFunction() != "r":
            return f"{variable.name}: unexpected Distance definition"
        return None
    if isinstance(cv, cvpack.Torsion):
        if cv.getNumTorsions() != 1 or cv.getEnergyFunction() != "theta":
            return f"{variable.name}: unexpected Torsion definition"
        return None
    if isinstance(cv, cvpack.Angle):
        if cv.getNumAngles() != 1 or cv.getEnergyFunction() != "theta":
            return f"{variable.name}: unexpected Angle definition"
        return None
    if type(cv) is cvpack.RMSD:
        return None
    if isinstance(cv, (cvpack.RadiusOfGyration, cvpack.RadiusOfGyrationSq)):
        if (cv.getNumCollectiveVariables() != 1 or not isinstance(cv.getCollectiveVariable(0), mm.RGForce) or
                cv.getEnergyFunction() not in ("rg", "rg^2")):
            return f"{variable.name}: unexpected radius of gyration definition"
        return None
    if isinstance(cv, cvpack.CentroidFunction):
        if (cv.getEnergyFunction().replace(" ", "") != "distance(g1,g2)" or cv.getNumGroups() != 2 or
                cv.getNumBonds() != 1 or list(cv.getBondParameters(0)[0]) != [0, 1] or
                cv.getNumPerBondParameters() or cv.getNumGlobalParameters()):
            return f"{variable.name}: only a CentroidFunction of distance(g1,g2) between two groups is supported"
        return None
    if isinstance(cv, mm.CustomNonbondedForce) and isinstance(cv, cvpack.CollectiveVariable):
        reason = _pair_sum_reason(cv)
        return None if reason is None else f"{variable.name}: {type(cv).__name__} {reason}"
    return f"{variable.name}: {type(cv).__name__} is not supported by the native backend"


def check_supported(variables):
    """Raise ValueError for unsupported CVs, then ImportError if the build is missing."""
    reasons = [r for r in map(unsupported_reason, variables) if r]
    if reasons:
        raise ValueError("; ".join(reasons))
    load()


def _number(value):
    return repr(float(value))


def cv_specs(system, variables):
    """Spec dicts (kind, atoms, pbc and kind-specific fields) for each supported Variable."""
    specs = []
    from .rmsd import RMSD as PlumedRMSD
    from .switching import _SwitchingCV
    from .frame import _FrameCV
    for v in variables:
        cv = v.cv
        pbc = cv.usesPeriodicBoundaryConditions()
        if isinstance(cv, (PlumedRMSD, _SwitchingCV, _FrameCV)):
            if pbc and not system.usesPeriodicBoundaryConditions():
                raise ValueError(f"{v.name}: pbc=True needs a periodic System; pass pbc=False")
            specs.append(cv._native_spec())
        elif isinstance(cv, cvpack.Distance):
            a, b, _ = cv.getBondParameters(0)
            specs.append(dict(kind=DISTANCE, atoms=[a, b], pbc=pbc))
        elif isinstance(cv, cvpack.Torsion):
            a, b, c, d, _ = cv.getTorsionParameters(0)
            specs.append(dict(kind=TORSION, atoms=[a, b, c, d], pbc=pbc))
        elif isinstance(cv, cvpack.Angle):
            a, b, c, _ = cv.getAngleParameters(0)
            specs.append(dict(kind=ANGLE, atoms=[a, b, c], pbc=pbc))
        elif isinstance(cv, cvpack.RMSD):
            # An empty RMSDForce group means every particle; CVPack forbids it.
            particles = list(cv.getParticles()) or list(range(system.getNumParticles()))
            reference = cv.getReferencePositions().value_in_unit(unit.nanometer)
            specs.append(dict(kind=RMSD, atoms=particles, pbc=False, reference=[tuple(reference[i]) for i in particles]))
        elif isinstance(cv, (cvpack.RadiusOfGyration, cvpack.RadiusOfGyrationSq)):
            particles = list(cv.getCollectiveVariable(0).getParticles()) or list(range(system.getNumParticles()))
            specs.append(dict(kind=RADIUS_OF_GYRATION, atoms=particles, pbc=False,
                              squared=cv.getEnergyFunction() == "rg^2"))
        elif isinstance(cv, cvpack.CentroidFunction):
            groups, weights = [], []
            for g in range(2):
                particles, w = cv.getGroupParameters(g)
                particles = list(particles)
                # Empty weights mean masses, as CustomCentroidBondForce.
                w = list(w) or [system.getParticleMass(i).value_in_unit(unit.dalton) for i in particles]
                groups.append(particles)
                weights.append(w)
            specs.append(dict(kind=CENTROID_DISTANCE, atoms=groups[0]+groups[1], pbc=pbc, groups=groups,
                              weights=weights))
        else:
            group1, group2 = (list(g) for g in cv.getInteractionGroupParameters(0))
            exclusions = [tuple(cv.getExclusionParticles(i)) for i in range(cv.getNumExclusions())]
            switching = cv.getSwitchingDistance().value_in_unit(unit.nanometer) if cv.getUseSwitchingFunction() else 0
            specs.append(dict(kind=PAIR_SUM, atoms=group1+group2, groups=[group1, group2], exclusions=exclusions,
                              expression=cv.getEnergyFunction(),
                              cutoff=cv.getCutoffDistance().value_in_unit(unit.nanometer), switching=switching,
                              pbc=cv.getNonbondedMethod() == mm.CustomNonbondedForce.CutoffPeriodic))
    return specs


def _spec(spec):
    """Accept (kind, atoms, pbc, reference) tuples as well as spec dicts."""
    if isinstance(spec, dict):
        return spec
    kind, atoms, pbc, reference = spec
    return dict(kind=kind, atoms=atoms, pbc=pbc, reference=reference)


def force_xml(specs, name, *, grid=None, tracking=None, force_group=0, extended=None, expression=None):
    """XML for OpenMM's serializer, in the schema of the plugin's CVBiasForce proxy.

    grid is (sizes, minima, maxima, values with x fastest, periodic); tracking is
    (stride, update_from, update_until or None); extended is (bins, minima, maxima).
    """
    stride, update_from, update_until = tracking if tracking is not None else (0, 0.0, None)
    bounded = update_until is not None and math.isfinite(update_until)
    root = ElementTree.Element("Force", type="PlummCVBiasForce", version="2", forceGroup=str(force_group),
                               name=name, stride=str(int(stride)), updateFrom=_number(update_from),
                               bounded="1" if bounded else "0", updateUntil=_number(update_until if bounded else 0),
                               hasBiasGrid="1" if grid is not None else "0")
    if expression is not None:
        root.set("biasExpression", expression)
    cvs = ElementTree.SubElement(root, "CVs")
    for spec in map(_spec, specs):
        kind, atoms = spec["kind"], spec["atoms"]
        cv = ElementTree.SubElement(cvs, "CV", type=str(kind), pbc="1" if spec["pbc"] else "0")
        if kind == RMSD:
            particles = ElementTree.SubElement(cv, "Particles")
            for atom, (x, y, z) in zip(atoms, spec["reference"]):
                ElementTree.SubElement(particles, "Particle", index=str(atom), x=_number(x), y=_number(y), z=_number(z))
        elif kind == PLUMED_RMSD:
            cv.set("optimal", "1" if spec["optimal"] else "0")
            cv.set("squared", "1" if spec["squared"] else "0")
            particles = ElementTree.SubElement(cv, "Particles")
            for atom, (x, y, z), a, w in zip(atoms, spec["reference"], spec["align"], spec["displace"]):
                ElementTree.SubElement(particles, "Particle", index=str(atom), x=_number(x), y=_number(y), z=_number(z),
                                       align=_number(a), displace=_number(w))
        elif kind == FRAME_CV:
            cv.set("mode", str(spec["mode"]))
            cv.set("framePbc", "1" if spec["frame_pbc"] else "0")
            cv.set("pointPbc", "1" if spec.get("point_pbc") else "0")
            cv.set("expression", spec.get("expression", ""))
            for k, value in zip(("ox", "oy", "oz"), spec["origin"]):
                cv.set(k, _number(value))
            particles = ElementTree.SubElement(cv, "Particles")
            for atom in atoms:
                ElementTree.SubElement(particles, "Particle", index=str(atom))
            frame = ElementTree.SubElement(cv, "Template")
            for (x, y, z), w in zip(spec["frame_reference"], spec["frame_weights"]):
                ElementTree.SubElement(frame, "Atom", x=_number(x), y=_number(y), z=_number(z), weight=_number(w))
            point = ElementTree.SubElement(cv, "Point")
            for j, w in zip(spec.get("point_members", []), spec.get("point_weights", [])):
                ElementTree.SubElement(point, "Member", index=str(j), weight=_number(w))
            partners = ElementTree.SubElement(cv, "Partners")
            for j in spec.get("partners", []):
                ElementTree.SubElement(partners, "Partner", index=str(j))
            switch = ElementTree.SubElement(cv, "Switch")
            if "switch" in spec:
                r0, d0, nn, mm, dmax = spec["switch"]
                switch.attrib.update(r0=_number(r0), d0=_number(d0), nn=str(int(nn)), mm=str(int(mm)), dmax=_number(dmax))
        elif kind == SWITCHING_SUM:
            cv.set("squaredDistance", "1" if spec["squared_distance"] else "0")
            cv.set("cmdist", "1" if spec["cmdist"] else "0")
            particles = ElementTree.SubElement(cv, "Particles")
            for atom in atoms:
                ElementTree.SubElement(particles, "Particle", index=str(atom))
            centers = ElementTree.SubElement(cv, "Centers")
            starts = spec["center_starts"]
            for c in range(len(starts)-1):
                center = ElementTree.SubElement(centers, "Center")
                for j in range(starts[c], starts[c+1]):
                    ElementTree.SubElement(center, "Member", index=str(spec["center_members"][j]),
                                           weight=_number(spec["center_weights"][j]))
            switches = ElementTree.SubElement(cv, "Switches")
            for r0, d0, nn, mm, dmax in spec["switches"]:
                ElementTree.SubElement(switches, "Switch", r0=_number(r0), d0=_number(d0), nn=str(int(nn)),
                                       mm=str(int(mm)), dmax=_number(dmax))
            pairs = ElementTree.SubElement(cv, "Pairs")
            for k, switch in enumerate(spec["pair_switches"]):
                ElementTree.SubElement(pairs, "Pair", a=str(spec["pairs"][2*k]), b=str(spec["pairs"][2*k+1]),
                                       switch=str(switch), weight=_number(spec["pair_weights"][k]),
                                       reference=_number(spec["pair_references"][k]))
        elif kind == RADIUS_OF_GYRATION:
            cv.set("squared", "1" if spec["squared"] else "0")
            particles = ElementTree.SubElement(cv, "Particles")
            for atom in atoms:
                ElementTree.SubElement(particles, "Particle", index=str(atom))
        elif kind in (CENTROID_DISTANCE, PAIR_SUM):
            for g, name in enumerate(("Group1", "Group2")):
                group = ElementTree.SubElement(cv, name)
                for j, atom in enumerate(spec["groups"][g]):
                    particle = ElementTree.SubElement(group, "Particle", index=str(atom))
                    if kind == CENTROID_DISTANCE:
                        particle.set("weight", _number(spec["weights"][g][j]))
            if kind == PAIR_SUM:
                cv.set("expression", spec["expression"])
                cv.set("cutoff", _number(spec["cutoff"]))
                cv.set("switchingDistance", _number(spec["switching"]))
                excluded = ElementTree.SubElement(cv, "Exclusions")
                for a, b in spec["exclusions"]:
                    ElementTree.SubElement(excluded, "Exclusion", p1=str(a), p2=str(b))
        else:
            for i, atom in enumerate(atoms):
                cv.set(f"p{i+1}", str(atom))
    if grid is not None:
        sizes, minima, maxima, values, periodic = grid
        node = ElementTree.SubElement(root, "BiasGrid", periodic="1" if periodic else "0")
        axes = ElementTree.SubElement(node, "Axes")
        for size, lo, hi in zip(sizes, minima, maxima):
            ElementTree.SubElement(axes, "Axis", size=str(int(size)), min=_number(lo), max=_number(hi))
        values_node = ElementTree.SubElement(node, "Values")
        for value in values:
            ElementTree.SubElement(values_node, "V", v=_number(value))
    if extended is not None:
        root.set("hasExtendedSystem", "1")
        node = ElementTree.SubElement(root, "ExtendedSystem")
        for bins, lo, hi in zip(*extended):
            ElementTree.SubElement(node, "Axis", bins=str(int(bins)), min=_number(lo), max=_number(hi))
    return ElementTree.tostring(root, encoding="unicode")


def describe(force):
    """Parse an OpenMM Force that is a CVBiasForce into a dict (via its XML)."""
    root = ElementTree.fromstring(mm.XmlSerializer.serialize(force))
    if root.get("type") != "PlummCVBiasForce":
        raise TypeError("not a PLUMM CVBiasForce")
    cvs = []
    for cv in root.find("CVs"):
        kind = int(cv.get("type"))
        if kind == RMSD:
            particles = cv.find("Particles")
            cvs.append(dict(type=kind, pbc=cv.get("pbc") == "1", atoms=[int(p.get("index")) for p in particles],
                            reference=[[float(p.get(k)) for k in "xyz"] for p in particles]))
        elif kind == PLUMED_RMSD:
            particles = cv.find("Particles")
            cvs.append(dict(type=kind, pbc=cv.get("pbc") == "1", atoms=[int(p.get("index")) for p in particles],
                            reference=[[float(p.get(k)) for k in "xyz"] for p in particles],
                            align=[float(p.get("align")) for p in particles],
                            displace=[float(p.get("displace")) for p in particles],
                            optimal=cv.get("optimal") == "1", squared=cv.get("squared") == "1"))
        elif kind == SWITCHING_SUM:
            starts, members, weights = [0], [], []
            for center in cv.find("Centers"):
                for member in center:
                    members.append(int(member.get("index")))
                    weights.append(float(member.get("weight")))
                starts.append(len(members))
            pairs = list(cv.find("Pairs"))
            cvs.append(dict(type=kind, pbc=cv.get("pbc") == "1", atoms=[int(p.get("index")) for p in cv.find("Particles")],
                            squared_distance=cv.get("squaredDistance") == "1", cmdist=cv.get("cmdist") == "1",
                            center_starts=starts, center_members=members, center_weights=weights,
                            pairs=[int(p.get(e)) for p in pairs for e in "ab"],
                            pair_switches=[int(p.get("switch")) for p in pairs],
                            pair_weights=[float(p.get("weight")) for p in pairs],
                            pair_references=[float(p.get("reference")) for p in pairs],
                            switches=[[float(s.get("r0")), float(s.get("d0")), int(s.get("nn")), int(s.get("mm")),
                                       float(s.get("dmax"))] for s in cv.find("Switches")]))
        elif kind == RADIUS_OF_GYRATION:
            cvs.append(dict(type=kind, pbc=False, squared=cv.get("squared") == "1",
                            atoms=[int(p.get("index")) for p in cv.find("Particles")]))
        elif kind in (CENTROID_DISTANCE, PAIR_SUM):
            groups = [[int(p.get("index")) for p in cv.find(name)] for name in ("Group1", "Group2")]
            entry = dict(type=kind, pbc=cv.get("pbc") == "1", atoms=groups[0]+groups[1], groups=groups)
            if kind == CENTROID_DISTANCE:
                entry["weights"] = [[float(p.get("weight")) for p in cv.find(name)] for name in ("Group1", "Group2")]
            else:
                entry.update(expression=cv.get("expression"), cutoff=float(cv.get("cutoff")),
                             switching=float(cv.get("switchingDistance")),
                             exclusions=[(int(e.get("p1")), int(e.get("p2"))) for e in cv.find("Exclusions")])
            cvs.append(entry)
        elif kind == FRAME_CV:
            template = list(cv.find("Template"))
            point = list(cv.find("Point"))
            switch = cv.find("Switch")
            entry = dict(type=kind, pbc=cv.get("pbc") == "1", atoms=[int(p.get("index")) for p in cv.find("Particles")],
                         mode=int(cv.get("mode")), frame_pbc=cv.get("framePbc") == "1",
                         point_pbc=cv.get("pointPbc") == "1", expression=cv.get("expression"),
                         origin=[float(cv.get(k)) for k in ("ox", "oy", "oz")], frame_atoms=len(template),
                         frame_reference=[[float(a.get(k)) for k in "xyz"] for a in template],
                         frame_weights=[float(a.get("weight")) for a in template],
                         point_members=[int(m.get("index")) for m in point],
                         point_weights=[float(m.get("weight")) for m in point],
                         partners=[int(m.get("index")) for m in cv.find("Partners")])
            if switch.get("r0") is not None:
                entry["switch"] = [float(switch.get("r0")), float(switch.get("d0")), int(switch.get("nn")),
                                   int(switch.get("mm")), float(switch.get("dmax"))]
            cvs.append(entry)
        else:
            atoms = [int(cv.get(f"p{i}")) for i in range(1, 5) if cv.get(f"p{i}") is not None]
            cvs.append(dict(type=kind, pbc=cv.get("pbc") == "1", atoms=atoms))
    result = dict(name=root.get("name"), force_group=int(root.get("forceGroup")), stride=int(root.get("stride")),
                  update_from=float(root.get("updateFrom")),
                  update_until=float(root.get("updateUntil")) if root.get("bounded") == "1" else math.inf,
                  cvs=cvs, grid=None, expression=root.get("biasExpression"))
    if root.get("hasBiasGrid") == "1":
        grid = root.find("BiasGrid")
        axes = list(grid.find("Axes"))
        result["grid"] = dict(periodic=grid.get("periodic") == "1", sizes=[int(a.get("size")) for a in axes],
                              minima=[float(a.get("min")) for a in axes], maxima=[float(a.get("max")) for a in axes],
                              values=[float(v.get("v")) for v in grid.find("Values")])
    return result


def is_cv_bias_force(force):
    return bool(load().plummIsCVBiasForce(ctypes.c_void_p(int(force.this))))


# Layout of device-resident deposition (native/include/PlummDepositionLogic.inc).
P_TYPE, P_PACE, P_KT, P_BIAS_FACTOR, P_PREFACTOR, P_EPSILON, P_CUTOFF2, P_VALUE_AT_CUTOFF, P_THRESHOLD2, \
    P_ADAPTIVE_SIGMA, P_SIGMA_MODE, P_STRIDE, P_HEIGHT, P_STRETCH, P_NUM_EXCLUDED, P_SIGMA = range(16)
DEPOSITION_PARAMETERS = P_SIGMA+3
DEPOSIT_OPES, DEPOSIT_OPES_EXPLORE, DEPOSIT_METAD = 1, 2, 3
S_COUNT, S_SUM_WEIGHTS, S_SUM_WEIGHTS_SQ, S_REVISION, S_ZED, S_ADAPTIVE_INITIALIZED, S_HAS_MAX, S_MAX, S_UPDATES, \
    S_ERROR_BOUND, S_PROBABILITY_REVISION, S_ERROR, S_ERROR_INDEX, S_ERROR_VALUE, S_SKIP, S_OLD_NORMALIZATION, \
    S_NORMALIZATION, S_OLD_ZED, S_USE_DELTA, S_NEED_FULL, S_PENDING_BOUND, S_DELTA_SUM, S_SIGMA0 = range(23)
S_SIGMA_MIN, S_SIGMAS = S_SIGMA0+3, S_SIGMA0+6
DEPOSITION_STATE = S_SIGMA0+9
R_STATUS, R_VALUES, R_SIGMAS, R_AMPLITUDE, R_LOGWEIGHT = 0, 1, 4, 7, 8
DEPOSITION_RECORD = 9
E_WEIGHT, E_WARMUP, E_ADAPTIVE_SIGMA, E_BANDWIDTH, E_NORMALIZATION, E_DOMAIN = range(1, 7)

# Layout of the extended system (eABF; native/include/PlummExtendedLogic.inc).
X_MINIMUM, X_MAXIMUM, X_BINS, X_PERIODIC, X_KAPPA, X_MASS, X_C1, X_C2, X_MAX_FACTOR, X_WALL_LOWER, X_WALL_UPPER, \
    X_WALL_KAPPA, X_STRIDE = range(13)
X_FULL_SAMPLES, X_DT, X_NUM_CVS = 3*X_STRIDE, 3*X_STRIDE+1, 3*X_STRIDE+2
EXTENDED_PARAMETERS = X_NUM_CVS+1
XS_INITIALIZED, XS_LAMBDA, XS_LAMBDA_FORCE, XS_VELOCITY, XS_VELOCITY_LAST, XS_VELOCITY_REPORTED, XS_BIAS_FORCE, \
    XS_SPRING_FORCE, XS_ENERGY = 0, 1, 4, 7, 10, 13, 16, 19, 22
EXTENDED_STATE = XS_ENERGY+1


def expanded_force(forces, slots, kT, name):
    """An ExpandedEnergyForce holding clones of ``forces`` (OpenMM Forces), through OpenMM's serializer."""
    load()
    root = ElementTree.Element("Force", type="PlummExpandedEnergyForce", version="1", forceGroup="0", name=name,
                               slots=str(int(slots)), kT=_number(kT))
    children = ElementTree.SubElement(root, "Forces")
    for force in forces:
        children.append(ElementTree.fromstring(mm.XmlSerializer.serialize(force)))
    return mm.XmlSerializer.deserialize(ElementTree.tostring(root, encoding="unicode"))


def expanded_set_parameters(force, context, slopes, offsets):
    """d_k = beta_k-beta and f_k = DeltaF_k/kT of an ExpandedEnergyForce in a Context."""
    slopes = np.ascontiguousarray(slopes, dtype=float)
    offsets = np.ascontiguousarray(offsets, dtype=float)
    pointer = ctypes.POINTER(ctypes.c_double)
    _call(load().plummExpandedSetParameters(ctypes.c_void_p(int(force.this)), ctypes.c_void_p(int(context.this)),
                                            slopes.ctypes.data_as(pointer), offsets.ctypes.data_as(pointer),
                                            len(slopes)))


def expanded_energies(force, context):
    """[U, V, dV/dU] at the force's last evaluation in the Context."""
    out = np.zeros(3)
    _call(load().plummExpandedGetEnergies(ctypes.c_void_p(int(force.this)), ctypes.c_void_p(int(context.this)),
                                          out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
    return out


def _call(result):
    if result < 0:
        raise mm.OpenMMException(_lib.plummLastError().decode())
    return result


def _doubles(values):
    array = np.ascontiguousarray(values, dtype=np.float64)
    return array, array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class CVBiasForce:
    """Handle on a native CVBiasForce: ``.force`` is the OpenMM Force to add to the System.

    OpenMM Force methods (getForceGroup, setName, ...) are forwarded. The
    handle must outlive its use; the System owns the C++ object once added.
    """

    def __init__(self, system, variables, name, *, grid=None, tracking=None, extended=None, expression=None):
        check_supported(variables)
        self.size = len(variables)
        self.tracking = tracking is not None
        self.grid_size = 0 if grid is None else int(np.size(grid))
        spec = None
        if grid is not None:
            spec = ([v.grid_points for v in variables], [v.minimum for v in variables],
                    [v.maximum for v in variables], np.asarray(grid, dtype=float).ravel(), variables[0].periodic)
        self.force = mm.XmlSerializer.deserialize(force_xml(cv_specs(system, variables), name, grid=spec,
                                                            tracking=tracking, extended=extended,
                                                            expression=expression))
        self.extended_bins = None if extended is None else int(np.prod(extended[0]))

    def __getattr__(self, name):
        return getattr(self.force, name)

    def _pointers(self, context):
        return ctypes.c_void_p(int(self.force.this)), ctypes.c_void_p(int(context.this))

    def getCollectiveVariableValues(self, context):
        """Raw CV values at the Context's current coordinates (CustomCVForce-compatible name)."""
        out, pointer = _doubles(np.zeros(self.size))
        _call(_lib.plummGetCVValues(*self._pointers(context), pointer, self.size))
        return out.tolist()

    def updateBiasGridInContext(self, context, values):
        array, pointer = _doubles(values)
        _call(_lib.plummUpdateBiasGrid(*self._pointers(context), pointer, array.size))

    def updateBiasFromKernels(self, context, centers, sigmas, amplitudes, *, reset, clamp_negative, normalization,
                              prefactor_kT, epsilon, cutoff2, value_at_cutoff):
        """Device OPES kernel density and bias rebuild (see the C++ docs); returns max(P)."""
        centers, centers_pointer = _doubles(np.reshape(centers, (-1, self.size)))
        sigmas, sigmas_pointer = _doubles(np.reshape(sigmas, (-1, self.size)))
        amplitudes, amplitudes_pointer = _doubles(np.ravel(amplitudes))
        if centers.shape != sigmas.shape or centers.shape[0] != amplitudes.size:
            raise ValueError("Expected one center and width row per kernel amplitude")
        maximum = ctypes.c_double()
        _call(_lib.plummUpdateBiasFromKernels(*self._pointers(context), centers_pointer, sigmas_pointer,
                                              amplitudes_pointer, amplitudes.size, self.size, int(bool(reset)),
                                              int(bool(clamp_negative)), float(normalization), float(prefactor_kT),
                                              float(epsilon), float(cutoff2), float(value_at_cutoff),
                                              ctypes.byref(maximum)))
        return maximum.value

    def addHillToBiasGrid(self, context, center, sigma, height, *, cutoff, value_at_cutoff, stretch):
        """Add a stretched-Gaussian metadynamics hill to the Context's bias grid and rebuild its splines."""
        center, center_pointer = _doubles(center)
        sigma, sigma_pointer = _doubles(sigma)
        if center.size != self.size or sigma.size != self.size:
            raise ValueError("Expected one center and width per CV")
        _call(_lib.plummAddHill(*self._pointers(context), center_pointer, sigma_pointer, self.size, float(height),
                                float(cutoff), float(value_at_cutoff), float(stretch)))

    def getBiasGridInContext(self, context):
        out, pointer = _doubles(np.zeros(self.grid_size))
        _call(_lib.plummGetBiasGrid(*self._pointers(context), pointer, out.size))
        return out

    def depositKernel(self, context, center, sigma, amplitude, **options):
        """Add a kernel to the Context's OPES kernel set with compression and update Zed.

        Returns (Zed, number of kernels, number of deltas, sum of |delta amplitude|).
        """
        if np.size(center) != self.size or np.size(sigma) != self.size:
            raise ValueError("Expected one center and width per CV")
        return self.depositKernels(context, [[*np.ravel(center), *np.ravel(sigma), amplitude]], **options)

    def depositKernels(self, context, rows, *, threshold2, cutoff2, value_at_cutoff, old_normalization, normalization,
                       old_zed):
        """Add kernel rows [center, sigma, amplitude] in order with compression and update Zed once
        (multiple walkers: the deltas of the next updateBiasFromKernelSet are those of all rows)."""
        rows, rows_pointer = _doubles(rows)
        if rows.ndim != 2 or rows.shape[1] != 2*self.size+1 or len(rows) == 0:
            raise ValueError("Expected kernel rows [center, sigma, amplitude]")
        out, pointer = _doubles(np.zeros(4))
        _call(_lib.plummDepositKernels(*self._pointers(context), rows_pointer, len(rows), float(threshold2),
                                       float(cutoff2), float(value_at_cutoff), float(old_normalization),
                                       float(normalization), float(old_zed), pointer))
        return float(out[0]), int(out[1]), int(out[2]), float(out[3])

    def computeKernelNormalization(self, context, *, normalization, cutoff2, value_at_cutoff):
        """Zed of the Context's kernel set from the full double sum."""
        zed = ctypes.c_double()
        _call(_lib.plummComputeKernelNormalization(*self._pointers(context), float(normalization), float(cutoff2),
                                                   float(value_at_cutoff), ctypes.byref(zed)))
        return zed.value

    def updateBiasFromKernelSet(self, context, *, deltas, reset, clamp_negative, normalization, prefactor_kT,
                                epsilon, cutoff2, value_at_cutoff):
        """updateBiasFromKernels with the Context's kernel set (or its last deltas); returns max(P)."""
        maximum = ctypes.c_double()
        _call(_lib.plummUpdateBiasFromKernelSet(*self._pointers(context), int(bool(deltas)), int(bool(reset)),
                                                int(bool(clamp_negative)), float(normalization), float(prefactor_kT),
                                                float(epsilon), float(cutoff2), float(value_at_cutoff),
                                                ctypes.byref(maximum)))
        return maximum.value

    def getKernelSet(self, context, deltas=False):
        """Kernel rows [center, sigma, amplitude] of the Context's kernel set (or its last deltas)."""
        size = _call(_lib.plummGetKernelSet(*self._pointers(context), int(bool(deltas)), None, 0))
        out, pointer = _doubles(np.zeros(size))
        _call(_lib.plummGetKernelSet(*self._pointers(context), int(bool(deltas)), pointer, size))
        return out.reshape(-1, 2*self.size+1)

    def setKernelSet(self, context, rows):
        array, pointer = _doubles(np.ravel(rows))
        _call(_lib.plummSetKernelSet(*self._pointers(context), pointer, array.size))

    def configureDeposition(self, context, parameters, excluded, update_from, update_until):
        """Device-resident deposition (see the C++ docs and PlummDepositionLogic.inc)."""
        parameters, parameters_pointer = _doubles(parameters)
        excluded, excluded_pointer = _doubles(np.ravel(excluded) if len(excluded) else np.zeros(0))
        until = math.inf if update_until is None else float(update_until)
        _call(_lib.plummConfigureDeposition(*self._pointers(context), parameters_pointer, parameters.size,
                                            excluded_pointer, excluded.size, float(update_from), until))

    def setDepositionState(self, context, state, started):
        state, pointer = _doubles(state)
        _call(_lib.plummSetDepositionState(*self._pointers(context), pointer, state.size, int(bool(started))))

    def getDepositionState(self, context):
        """(state, [numKernels, numDeltas, size before the last deposition, started])."""
        out, pointer = _doubles(np.zeros(DEPOSITION_STATE+4))
        _call(_lib.plummGetDepositionState(*self._pointers(context), pointer, out.size))
        return out[:DEPOSITION_STATE], out[DEPOSITION_STATE:].astype(int)

    def getBiasEnergy(self, context):
        """The bias energy at the current coordinates, without processing the step."""
        energy = ctypes.c_double()
        _call(_lib.plummGetBiasEnergy(*self._pointers(context), ctypes.byref(energy)))
        return energy.value

    def configureExtendedSystem(self, context, parameters, seed):
        array, pointer = _doubles(parameters)
        _call(_lib.plummConfigureExtendedSystem(*self._pointers(context), pointer, array.size, int(seed)))

    def getExtendedState(self, context):
        out, pointer = _doubles(np.zeros(EXTENDED_STATE))
        _call(_lib.plummGetExtendedState(*self._pointers(context), pointer, out.size))
        return out

    def setExtendedState(self, context, state):
        array, pointer = _doubles(state)
        _call(_lib.plummSetExtendedState(*self._pointers(context), pointer, array.size))

    def getExtendedGrids(self, context):
        """(ABF counts, ABF sums (bins, CVs), CZAR counts, CZAR sums), bins in DRR address order."""
        n, d = self.extended_bins, self.size
        out, pointer = _doubles(np.zeros(2*n*(1+d)))
        _call(_lib.plummGetExtendedGrids(*self._pointers(context), pointer, out.size))
        return (out[:n], out[n:n+n*d].reshape(n, d), out[n+n*d:2*n+n*d], out[2*n+n*d:].reshape(n, d))

    def setExtendedGrids(self, context, abf_counts, abf_sums, czar_counts, czar_sums):
        array, pointer = _doubles(np.concatenate([np.ravel(abf_counts), np.ravel(abf_sums), np.ravel(czar_counts),
                                                  np.ravel(czar_sums)]))
        _call(_lib.plummSetExtendedGrids(*self._pointers(context), pointer, array.size))

    def processCurrentStep(self, context):
        _call(_lib.plummProcessCurrentStep(*self._pointers(context)))

    def getDepositionLog(self, context):
        """Rows [time, step, record...] of the depositions since the last call."""
        data, size = ctypes.POINTER(ctypes.c_double)(), ctypes.c_int()
        _call(_lib.plummGetDepositionLog(*self._pointers(context), ctypes.byref(data), ctypes.byref(size)))
        values = np.ctypeslib.as_array(data, shape=(size.value,)).copy() if size.value else np.zeros(0)
        return values.reshape(-1, 2+DEPOSITION_RECORD)

    def getProbabilityGrid(self, context, residual=False):
        """The probability grid P, or with residual=True the low part of its double-double value."""
        out, pointer = _doubles(np.zeros(self.grid_size))
        _call(_lib.plummGetProbabilityGrid(*self._pointers(context), pointer, out.size, int(bool(residual))))
        return out

    def setProbabilityGrid(self, context, values, residual=False):
        """Replace P (and zero its residual), or with residual=True only the residual."""
        array, pointer = _doubles(np.ravel(values))
        _call(_lib.plummSetProbabilityGrid(*self._pointers(context), pointer, array.size, int(bool(residual))))

    def setActive(self, context, active, include_current=False):
        _call(_lib.plummSetActive(*self._pointers(context), int(bool(active)), int(bool(include_current))))

    def getTrackerState(self, context):
        out, pointer = _doubles(np.zeros(3+3*self.size))
        _call(_lib.plummGetTrackerState(*self._pointers(context), pointer, out.size))
        return out.tolist()

    def setTrackerState(self, context, count, started, mean, m2):
        mean, mean_pointer = _doubles(mean)
        m2, m2_pointer = _doubles(m2)
        _call(_lib.plummSetTrackerState(*self._pointers(context), int(count), int(bool(started)),
                                        mean_pointer, m2_pointer, self.size))


class DeviceTracker:
    """Python view of adaptive-sigma tracking in a CVBiasForce.

    Without ``force``, installs a tracking-only CVBiasForce (no energy or
    force) in the bias force group, so it runs on every integration step that
    evaluates the bias. With ``force``, uses that device bias, which must have
    been created with tracking enabled.
    """

    def __init__(self, system, variables, stride, *, force_group=None, update_from=0.0, update_until=None,
                 force=None):
        if force is None:
            force = CVBiasForce(system, variables, "PLUMM CV tracker", tracking=(stride, update_from, update_until))
            force.setForceGroup(force_group)
            system.addForce(force.force)
        elif not force.tracking:
            raise ValueError("The device bias force was created without tracking")
        self.force = force
        self.size = len(variables)

    def activate(self, context, *, include_current=False):
        self.force.setActive(context, True, include_current)

    def deactivate(self, context):
        self.force.setActive(context, False, False)

    def pull(self, context):
        """Process the current step if pending and download statistics."""
        state = self.force.getTrackerState(context)
        n = self.size
        return dict(count=int(state[0]), started=bool(state[1]), started_step=int(state[2]),
                    mean=state[3:3+n], m2=state[3+n:3+2*n], values=state[3+2*n:3+3*n])

    def push(self, context, count, started, mean, m2):
        self.force.setTrackerState(context, count, started, mean, m2)
