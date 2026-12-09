"""PLUMED input files read as PLUMM objects.

read_plumed() parses a plumed.dat and builds the collective variables, walls and biases it defines, on an OpenMM
System. The actions that the OneOPES inputs use are translated (below); any other raises ValueError, rather than
being skipped, so that a translated input never differs silently from PLUMED's.

GROUP, CENTER, FIT_TO_TEMPLATE (TYPE=OPTIMAL), FIXEDATOM, DISTANCE (COMPONENTS, from a FIXEDATOM), MATHEVAL (of the
components of one DISTANCE), RMSD, GYRATION (TYPE=RADIUS), CONTACTMAP (components, with COMBINE), COORDINATION,
ENERGY, UPPER_WALLS, LOWER_WALLS, ECV_MULTITHERMAL, OPES_EXPANDED, OPES_METAD_EXPLORE. MOLINFO, WHOLEMOLECULES and
PRINT are accepted and ignored (OpenMM keeps molecules whole; PLUMM writes its own outputs); ANTIBETARMSD is
recorded in PlumedInput.skipped and left out.
"""

from dataclasses import dataclass, field
from pathlib import Path
import re

import cvpack

from .expanded import MultiThermal, OPESExpanded
from .frame import FittedFrame, FrameCoordination, FrameDistance
from .opes import OPESExplore
from .restraints import LowerWall, UpperWall, combine_walls
from .rmsd import RMSD
from .switching import Center, ContactMap, Coordination, RationalSwitch
from .variables import Variable

__all__ = ["PlumedInput", "read_plumed", "plumed_actions", "atom_list", "rational"]


class _Keywords(dict):
    """An action's keywords; a missing compulsory one raises ValueError naming the action."""

    def __init__(self, values, action):
        super().__init__(values)
        self.action = action

    def __missing__(self, key):
        raise ValueError(f"{self.action} needs {key}=")


def plumed_actions(path):
    """(name, label, keywords, flags) for each action of a PLUMED input: comments removed, "..." blocks joined,
    "label:" prefixes and LABEL= read, brace values ({RATIONAL ...}) kept whole."""
    text = re.sub(r"#.*", "", Path(path).read_text())
    lines, block = [], None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if block is not None:
            if line.startswith("..."):
                lines.append(block)
                block = None
            else:
                block += " "+line
        elif line.endswith("..."):
            block = line[:-3].strip()
        else:
            lines.append(line)
    actions = []
    for line in lines:
        words = re.findall(r"\S+=\{[^}]*\}|\{[^}]*\}|\S+", line)
        label = None
        if words[0].endswith(":"):
            label = words.pop(0)[:-1]
        name, keywords, flags = words[0], {}, set()
        for word in words[1:]:
            if "=" in word:
                key, value = word.split("=", 1)
                keywords[key] = value.strip("{}") if value.startswith("{") else value
            else:
                flags.add(word)
        label = keywords.pop("LABEL", label)
        actions.append((name, label, _Keywords(keywords, f"{label}: {name}" if label else name), flags))
    return actions


def atom_list(spec, groups):
    """PLUMED atom lists (from 1: "5", "1-166", "167-5885:3", group labels), as 0-based indices or Centers."""
    atoms = []
    for item in spec.split(","):
        if item in groups:
            value = groups[item]
            atoms.extend(value if isinstance(value, list) else [value])
            continue
        match = re.fullmatch(r"(\d+)(?:-(\d+)(?::(\d+))?)?", item)
        if not match:
            raise ValueError(f"unsupported atom specification {item!r}")
        first, last, step = int(match[1]), int(match[2] or match[1]), int(match[3] or 1)
        atoms.extend(range(first-1, last, step))
    return atoms


def rational(spec):
    """A RATIONAL switching function from PLUMED's keyword value."""
    words = spec.split()
    if words[0] != "RATIONAL":
        raise ValueError(f"only RATIONAL switching functions are supported: {spec}")
    values = dict(word.split("=") for word in words[1:])
    unknown = set(values)-{"R_0", "D_0", "NN", "MM", "D_MAX"}
    if unknown:
        raise ValueError(f"unsupported switching-function keywords {sorted(unknown)}")
    return RationalSwitch(float(values["R_0"]), float(values.get("D_0", 0)), int(values.get("NN", 6)),
                          int(values.get("MM", 0)), float(values["D_MAX"]) if "D_MAX" in values else None)


@dataclass
class PlumedInput:
    """What read_plumed() built: CVs by PLUMED label (a "." in the label becomes "_" in the CV's name), the biases in
    input order (for a BiasStack), the walls by label (already applied to the System) and the labels of the
    actions that were left out. Unpacks as (cvs, biases, walls)."""
    cvs: dict = field(default_factory=dict)
    biases: list = field(default_factory=list)
    walls: dict = field(default_factory=dict)
    skipped: list = field(default_factory=list)

    def __iter__(self):
        return iter((self.cvs, self.biases, self.walls))


# OPES keywords that only name files: PLUMM writes KERNELS/DELTAFS under the bias's output directory, and a
# state file is read only with RESTART (rejected), so a fresh PLUMM run starts as PLUMED's does.
_OUTPUT_KEYWORDS = ("FILE", "STATE_RFILE", "STATE_WFILE")

# kJ/mol: an OPES grid must reach past a wall on its CV to where the wall's energy is this large. OPES pushes walkers
# into walls (a hot multithermal replica can reach 40 kJ/mol into a wall, or 0.1 nm past a KAPPA=5000 one), and a
# CV outside its grid stops the run.
WALL_GRID_ENERGY = 200.0


def wall_reach(at, kappa, *, upper, exp=2.0, offset=0.0, eps=1.0, energy=WALL_GRID_ENERGY):
    """Where a PLUMED UPPER_WALLS (upper=True) or LOWER_WALLS reaches `energy`: kappa*((x - at + offset)/eps)**exp
    above at - offset, or kappa*((at - x + offset)/eps)**exp below at + offset."""
    depth = eps*(energy/kappa)**(1/exp)
    return at-offset+depth if upper else at+offset-depth


def _check_grids_cover_walls(walls, grids, used):
    """Raise unless every OPES grid reaches past each wall on its CV (see WALL_GRID_ENERGY)."""
    for label, (kind, arg, at, kappa, exp, offset, eps) in walls.items():
        if arg not in used:
            continue
        low, high, _ = grids[arg]
        upper = kind == "UPPER_WALLS"
        reach = wall_reach(at, kappa, upper=upper, exp=exp, offset=offset, eps=eps)
        if (high < reach) if upper else (low > reach):
            side = "max" if upper else "min"
            raise ValueError(f"{label}: the OPES grid of {arg} ({low:g} to {high:g}) must reach {reach:.4g} (where the "
                             f"{kind} energy is {WALL_GRID_ENERGY:g} kJ/mol), or a walker pushed into the wall leaves "
                             f"the grid; set its {side} to at least that")


def read_plumed(path, system, directory=None, *, temperature=None, grids=None, wall_bounds=None, report=None,
                backend="device", biases=True):
    """Translate the PLUMED input at `path` for an OpenMM System (or an inputs.Setup, whose system and temperature
    are used).

    directory   where the OPES biases write their files, one subdirectory per label (required with biases)
    temperature the biases' temperature in kelvin (from a Setup if not given)
    grids       {CV label: (min, max, points)} for the CVs that OPES_METAD_EXPLORE biases: PLUMED's OPES has no grid,
                PLUMM's does (a CV outside it stops the run). A grid must reach past each wall on its CV to where
                the wall's energy is WALL_GRID_ENERGY (wall_reach gives the bound); a wall on a function of
                several CVs (a funnel) is not checked
    wall_bounds {CV label: (min, max)} for the CVs of UPPER_WALLS and LOWER_WALLS, a range that holds its values
    report      {OPES label: stride} of the biases' reporting, for reweighting (default: 10000 steps for
                OPES_METAD_EXPLORE, PACE for OPES_EXPANDED)
    backend     "device" or "host" bias evaluation (OPESExplore, OPESExpanded, the walls)
    biases      False builds only the CVs and walls: no OPES (the walls are always added to the System)

    Files named by the input (REFERENCE=) are looked up next to it.
    """
    path = Path(path)
    if hasattr(system, "system"):
        temperature = temperature if temperature is not None else system.temperature
        system = system.system
    directory = Path(directory) if directory is not None else None
    grids, wall_bounds, report = grids or {}, wall_bounds or {}, report or {}
    if biases and directory is None:
        raise ValueError("directory is required to build biases")
    if biases and temperature is None:
        raise ValueError("temperature is required to build biases")
    groups, fixed, distances, terms, cvs, ecvs, out, walls = {}, {}, {}, {}, {}, {}, [], {}
    wall_terms, gridded = {}, set()
    contacts, skipped = {}, []
    frame, energy, printed = None, None, set()

    def cv_of(label):
        """The CV for a label: a CV action, or a DISTANCE component or MATHEVAL (a FrameDistance), made on use."""
        if label not in cvs:
            if label not in terms:
                raise ValueError(f"no collective variable {label!r} is defined before its use")
            distance, expression = terms[label]
            origin, point = distances[distance]
            cvs[label] = FrameDistance(frame, origin, point, expression, name=label.replace(".", "_"))
        return cvs[label]

    for name, label, keywords, flags in plumed_actions(path):
        if name == "PRINT":
            printed.update(keywords["ARG"].split(","))
        if name in ("MOLINFO", "WHOLEMOLECULES", "PRINT"):
            continue
        if name == "GROUP":
            groups[label] = atom_list(keywords["ATOMS"], groups)
        elif name == "CENTER":
            if set(keywords) != {"ATOMS"} or flags:
                raise ValueError(f"{label}: only a geometric CENTER is supported")
            groups[label] = Center(atom_list(keywords["ATOMS"], groups))
        elif name == "FIT_TO_TEMPLATE":
            if keywords.get("TYPE") != "OPTIMAL" or keywords.get("STRIDE", "1") != "1" or flags or frame:
                raise ValueError("only one FIT_TO_TEMPLATE STRIDE=1 TYPE=OPTIMAL is supported")
            frame = FittedFrame.from_pdb(path.parent/keywords["REFERENCE"])
        elif name == "FIXEDATOM":
            fixed[label] = [float(v) for v in keywords["AT"].split(",")]
        elif name == "DISTANCE":
            origin, point = keywords["ATOMS"].split(",")
            if "COMPONENTS" not in flags or origin not in fixed or point not in groups:
                raise ValueError(f"{label}: only DISTANCE COMPONENTS from a FIXEDATOM to an atom or a CENTER")
            distances[label] = (fixed[origin], groups[point] if isinstance(groups[point], Center) else groups[point][0])
            terms.update({f"{label}.{c}": (label, c) for c in "xyz"})
        elif name == "MATHEVAL":
            args = keywords["ARG"].split(",")
            variables = keywords["VAR"].split(",")
            if (keywords.get("PERIODIC") != "NO" or set(keywords)-{"ARG", "VAR", "FUNC", "PERIODIC"} or flags or
                    len(args) != len(variables) or any(a not in terms for a in args) or
                    len({terms[a][0] for a in args}) != 1):
                raise ValueError(f"{label}: only MATHEVAL of the components of one DISTANCE is supported")
            mapping = {v: f"({terms[a][1]})" for v, a in zip(variables, args)}
            terms[label] = (terms[args[0]][0], re.sub(r"\b[A-Za-z_]\w*\b", lambda m: mapping.get(m[0], m[0]),
                                                      keywords["FUNC"]))
        elif name == "RMSD":
            # TYPE=SIMPLE is PLUMED's default.
            cvs[label] = RMSD.from_pdb(path.parent/keywords["REFERENCE"], type=keywords.get("TYPE", "SIMPLE").lower(),
                                       squared="SQUARED" in flags, pbc="NOPBC" not in flags, name=label)
        elif name == "GYRATION":
            if keywords.get("TYPE", "RADIUS") != "RADIUS" or flags-{"NOPBC"}:
                raise ValueError(f"{label}: only GYRATION TYPE=RADIUS without weights is supported")
            cvs[label] = cvpack.RadiusOfGyration(atom_list(keywords["ATOMS"], groups), name=label)
        elif name == "CONTACTMAP":
            if flags-{"NOPBC"}:
                raise ValueError(f"{label}: only CONTACTMAP components are supported (combine them with COMBINE)")
            k = 1
            while f"ATOMS{k}" in keywords:
                if f"WEIGHT{k}" in keywords or f"REFERENCE{k}" in keywords:
                    raise ValueError(f"{label}: WEIGHT and REFERENCE only with SUM")
                contacts[f"{label}.contact-{k}"] = (atom_list(keywords[f"ATOMS{k}"], groups),
                                                    rational(keywords.get(f"SWITCH{k}", keywords.get("SWITCH"))),
                                                    "NOPBC" not in flags)
                k += 1
        elif name == "COMBINE":
            args = keywords["ARG"].split(",")
            coefficients = [float(c) for c in keywords.get("COEFFICIENTS", ",".join(["1"]*len(args))).split(",")]
            if (any(a not in contacts for a in args) or keywords.get("PERIODIC") != "NO" or
                    set(keywords)-{"ARG", "COEFFICIENTS", "PERIODIC"} or flags):
                raise ValueError(f"{label}: only a linear COMBINE of CONTACTMAP components is supported")
            pbc = {contacts[a][2] for a in args}
            if len(pbc) != 1:
                raise ValueError(f"{label}: contacts with and without NOPBC")
            cvs[label] = ContactMap([contacts[a][0] for a in args], [contacts[a][1] for a in args],
                                    weights=coefficients, pbc=pbc.pop(), name=label)
        elif name == "ENERGY":
            energy = label
        elif name == "COORDINATION":
            switch = rational(keywords["SWITCH"])
            if "NLIST" in flags and (switch.d_max is None or switch.d_max >= float(keywords["NL_CUTOFF"])):
                # PLUMED's neighbour list drops pairs beyond NL_CUTOFF; PLUMM sums them all.
                raise ValueError(f"{label}: NLIST without a D_MAX below NL_CUTOFF changes the CV")
            group_b = atom_list(keywords["GROUPB"], groups) if "GROUPB" in keywords else None
            if keywords["GROUPA"] in fixed:
                cvs[label] = FrameCoordination(frame, fixed[keywords["GROUPA"]], group_b, switch=switch, name=label)
            else:
                cvs[label] = Coordination(atom_list(keywords["GROUPA"], groups), group_b, switch=switch,
                                          pair="PAIR" in flags, pbc="NOPBC" not in flags, name=label)
        elif name == "ANTIBETARMSD":
            skipped.append(label)
        elif name in ("UPPER_WALLS", "LOWER_WALLS"):
            if set(keywords)-{"ARG", "AT", "KAPPA", "EXP", "OFFSET", "EPS"} or flags:
                raise ValueError(f"{label}: unsupported {name}")
            arg = keywords["ARG"]
            if "," in arg:
                raise ValueError(f"{label}: one ARG per {name} is supported; write one action per CV")
            if arg not in wall_bounds:
                raise ValueError(f"{label}: wall_bounds needs a range for {arg}")
            wall = UpperWall if name == "UPPER_WALLS" else LowerWall
            # Every wall into one force (combine_walls below): one evaluation of each CV, one set of kernels.
            walls[label] = wall(None, Variable(cv_of(arg), None, *wall_bounds[arg], 11), float(keywords["AT"]),
                                float(keywords["KAPPA"]), exp=float(keywords.get("EXP", 2)),
                                offset=float(keywords.get("OFFSET", 0)), eps=float(keywords.get("EPS", 1)),
                                label=label, backend=backend)
            wall_terms[label] = (name, arg, float(keywords["AT"]), float(keywords["KAPPA"]),
                                 float(keywords.get("EXP", 2)), float(keywords.get("OFFSET", 0)),
                                 float(keywords.get("EPS", 1)))
        elif name == "ECV_MULTITHERMAL":
            if keywords["ARG"] != energy or set(keywords)-{"ARG", "TEMP_MAX", "TEMP_MIN", "TEMP_STEPS"} or flags:
                raise ValueError(f"{label}: unsupported ECV_MULTITHERMAL")
            ecvs[label] = MultiThermal(float(keywords["TEMP_MAX"]),
                                       float(keywords["TEMP_MIN"]) if "TEMP_MIN" in keywords else None,
                                       temp_steps=int(keywords["TEMP_STEPS"]) if "TEMP_STEPS" in keywords else None)
        elif name == "OPES_EXPANDED":
            ecv = keywords["ARG"].removesuffix(".*")
            if ecv not in ecvs or set(keywords)-{"ARG", "PACE", *_OUTPUT_KEYWORDS} or flags-{"CALC_WORK"}:
                raise ValueError(f"{label}: unsupported OPES_EXPANDED")
            if biases:
                out.append(OPESExpanded(system, ecvs[ecv], temperature=temperature, pace=int(keywords["PACE"]),
                                        report_interval=report.get(label), output_dir=directory/label, label=label,
                                        backend=backend))
        elif name == "OPES_METAD_EXPLORE":
            args = keywords["ARG"].split(",")
            if keywords.get("SIGMA", "ADAPTIVE") == "ADAPTIVE":
                raise ValueError(f"{label}: SIGMA=ADAPTIVE (PLUMED's default) is not translated; give one SIGMA "
                                 "per ARG (or build OPESExplore with sigma_mode='adaptive')")
            sigmas = [float(s) for s in keywords["SIGMA"].split(",")]
            if (len(sigmas) != len(args) or set(keywords)-{"ARG", "SIGMA", "PACE", "BARRIER", *_OUTPUT_KEYWORDS}
                    or flags-{"CALC_WORK"}):
                raise ValueError(f"{label}: unsupported OPES_METAD_EXPLORE")
            if biases:
                missing = [a for a in args if a not in grids]
                if missing:
                    raise ValueError(f"{label}: grids needs (min, max, points) for {', '.join(missing)}")
                variables = [Variable(cv_of(a), s, *grids[a]) for a, s in zip(args, sigmas)]
                gridded.update(args)
                out.append(OPESExplore(system, variables, temperature=temperature,
                                       barrier=float(keywords["BARRIER"]), pace=int(keywords["PACE"]),
                                       report_interval=report.get(label, 10_000), output_dir=directory/label,
                                       label=label, backend=backend))
        else:
            raise ValueError(f"unsupported PLUMED action {name}")
    for label in printed:  # the CVs the input prints, for comparison with PLUMED's driver
        if label in terms:
            cv_of(label)
    _check_grids_cover_walls(wall_terms, grids, gridded)
    if walls:
        combine_walls(system, walls.values(), backend, name="PLUMM walls")
    return PlumedInput(cvs, out, walls, skipped)
