"""Replay a run's recorded history through PLUMED, an implementation that shares no code with PLUMM.

A bias is a function of what it was fed. An OPES bias follows from the centres it deposited, an expanded ensemble
from the energies at its PACE steps, and a run records both: KERNELS holds every centre at full precision, COLVAR
the energy. ``plumed driver`` is given those numbers (not the trajectory) and builds the bias again from nothing:

- an OPES or OPESExplore bias: PLUMED's sigma, height and logweight of every kernel against KERNELS, and its bias,
  c(t), Z, effective sample size and kernel count at every reported step against COLVAR;
- an OPESExpanded bias over MultiThermal: PLUMED's DeltaF_i and c(t) against DELTAFS, its bias against COLVAR.

The numbers compared are those the run itself computed where it ran (the compiled force on the GPU, through its
exchanges, checkpoints and restarts), so this finds a bias that stopped being the function of its own history:
a kernel set lost at a restore, a normalisation off by a kernel, a compression that merged differently. It does
not find a history that should not have been (a kernel deposited twice): plumm.doctor counts those.

``replay_run(directory)`` replays every bias of a run from the configurations in its checkpoint;
``replay_bias(folder, config)`` one bias. Not replayed, and reported as such: OPES with sigma_mode="adaptive"
(its widths follow every step's CV, which no table holds), with extra biases or excluded regions, biases shared
by multiple walkers, and the other methods.
"""

import functools
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
from openmm import unit

from .doctor import Finding, Report, _bias_metadata
from .io import read_table

_R = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
_PRINTED = 0.5e-6  # COLVAR holds six decimals
_READ = "{0}: READ FILE=frames VALUES={0} IGNORE_TIME IGNORE_FORCES\n"


class ReplayError(RuntimeError):
    """PLUMED could not replay a bias (its output is in the message)."""


class NotReplayable(ValueError):
    """The tables of a bias do not determine it, or PLUMED has no equivalent."""


def _driver(plumed, work, script):
    executable = shutil.which(str(plumed))
    if executable is None:
        raise FileNotFoundError(f"PLUMED executable not found: {plumed}")
    (work/"plumed.dat").write_text(script)
    done = subprocess.run([executable, "driver", "--noatoms", "--plumed", "plumed.dat", "--timestep", "1"],
                          cwd=work, capture_output=True, text=True)
    if done.returncode:
        raise ReplayError(f"plumed driver failed in {work}:\n{done.stdout[-2000:]}\n{done.stderr[-1000:]}")


@functools.lru_cache(maxsize=None)
def _boltzmann(plumed):
    """PLUMED's Boltzmann constant in kJ/mol/K, measured (it is not CODATA's, and a temperature that makes
    PLUMED's kT equal to PLUMM's needs all of its digits)."""
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work/"frames").write_text("#! FIELDS time cv0\n0 0\n")
        # Without kernels an OPES bias is kT (1-1/BIASFACTOR) log(EPSILON).
        _driver(plumed, work, _READ.format("cv0")+"opes: OPES_METAD ARG=cv0 TEMP=1 PACE=1 BARRIER=1 SIGMA=1 "
                "BIASFACTOR=2 EPSILON=0.5 KERNEL_CUTOFF=3 FILE=KERNELS\nPRINT ARG=opes.bias FILE=STATE FMT=%.17g\n")
        value = read_table(work/"STATE")[2][0, 1]/(0.5*math.log(0.5))
    if abs(value/_R-1) > 1e-4:
        raise ReplayError(f"Cannot measure PLUMED's Boltzmann constant (found {value})")
    return float(value)


def _timestep(times, stride):
    """The time step in ps of a table written every ``stride`` steps, from its commonest gap and its last row."""
    gaps = np.diff(times)
    gaps = gaps[gaps > 0]
    if not len(gaps):
        return None
    rows = round((times[-1]-times[0])/float(np.median(gaps)))
    return float(times[-1]-times[0])/(rows*stride)


def _steps(times, stride, timestep):
    """The step of every row of a table written every ``stride`` steps. Its time alone does not tell: OpenMM
    sums the time step by step, and after 10^8 steps of 2 fs the sum is 10^-4 ps from the product."""
    index = np.asarray(times)/(stride*timestep)
    if np.any(np.abs(index-np.round(index)) > 0.25):
        raise NotReplayable(f"times that are not multiples of {stride} steps of {timestep:g} ps")
    return np.round(index).astype(np.int64)*stride


class _Comparison:
    """Collects, per table, the largest deviations and a finding for each column that left its tolerance."""

    def __init__(self, where):
        self.where, self.findings, self.summary = where, [], {}

    def table(self, name, rows):
        self.summary[name] = dict(rows=int(rows), max_deviation={})
        return name

    def at(self, table):
        return f"{self.where}/{table}" if self.where else table

    def column(self, table, column, times, ours, theirs, allowed):
        if not len(ours):
            return
        deviation = np.abs(ours-theirs)
        self.summary[table]["max_deviation"][column] = float(deviation.max())
        bad = np.flatnonzero(~(deviation <= allowed))
        if len(bad):
            first = bad[0]
            self.findings.append(Finding(
                "error", "replay", self.at(table), f"{column} differs from PLUMED's in {len(bad)} of "
                f"{len(ours)} rows, first at {times[first]:g} ps: {ours[first]:.10g} against {theirs[first]:.10g}"))

    def rows(self, table, ours, theirs):
        if ours != theirs:
            self.findings.append(Finding("error", "replay", self.at(table),
                                         f"{ours} rows, PLUMED wrote {theirs} from the same history"))
        return min(ours, theirs)


def _opes(folder, config, timestep, plumed, work, rtol, atol, check):
    variables = config["variables"]
    n = len(variables)
    if config.get("sigma_mode", "specified") != "specified":
        raise NotReplayable("sigma_mode='adaptive' follows every step's CV, which no table holds")
    for key, reason in (("extra_bias_indices", "extra biases"), ("excluded_regions", "excluded regions")):
        if config.get(key):
            raise NotReplayable(f"an OPES bias with {reason} is not replayed")
    kT = _R*config["temperature"]
    fields, _, kernels = read_table(folder/"KERNELS")
    if len(fields) != 2*n+3:
        raise NotReplayable(f"KERNELS has {len(fields)} fields, {n} CVs need {2*n+3}")
    if timestep is None:
        timestep = _timestep(kernels[:, 0], config["pace"])
    reports = np.empty((0, n+6))
    if (folder/"COLVAR").is_file():
        report_fields, _, rows = read_table(folder/"COLVAR")
        label = config["label"]
        wanted = [v["name"] for v in variables]+[f"{label}.{name}" for name in ("bias", "rct", "zed", "neff", "nker")]
        if all(name in report_fields for name in wanted):
            reports = rows[:, [0]+[report_fields.index(name) for name in wanted]]
    if not len(kernels) and not len(reports):
        raise NotReplayable("no kernels and no reports yet")
    if timestep is None:
        timestep = _timestep(reports[:, 0], config["report_interval"])
    if timestep is None:
        raise NotReplayable("the tables are too short to tell the time step")
    kernel_steps = _steps(kernels[:, 0], config["pace"], timestep)
    if len(np.unique(kernel_steps)) != len(kernel_steps):
        raise NotReplayable("several kernels share a step (multiple walkers, or a step deposited twice: plumm check)")
    report_steps, rows = np.unique(_steps(reports[:, 0], config["report_interval"], timestep), return_index=True)
    reports = reports[rows]

    # One PLUMED step per recorded event, in time order. A step with a kernel has its centre (all digits) and the
    # deposit flag; a report elsewhere has COLVAR's six decimals, and two more steps per CV, half a last digit to
    # either side, tell how far that rounding can move the bias.
    centre_of = dict(zip(kernel_steps.tolist(), kernels[:, 1:1+n]))
    report_of = dict(zip(report_steps.tolist(), reports))
    first = kernels[0, 1:1+n] if len(kernels) else reports[0, 1:1+n]
    frames, kernel_frame, report_frame = [(first, 1)], {}, {}  # PLUMED's first update deposits nothing
    for key in sorted(set(centre_of) | set(report_of)):
        if key in centre_of:
            kernel_frame[key] = len(frames)
            frames.append((centre_of[key], 1))
        else:
            report_frame[key] = len(frames)
            values = report_of[key][1:1+n]
            frames.append((values, 0))
            for i in range(n):
                for sign in (1, -1):
                    shifted = values.copy()
                    shifted[i] += sign*_PRINTED
                    frames.append((shifted, 0))
    names = [f"cv{i}" for i in range(n)]
    with open(work/"frames", "w") as stream:
        stream.write("#! FIELDS time "+" ".join(names)+" deposit\n")
        for name, v in zip(names, variables):
            if v["periodic"]:
                stream.write(f"#! SET min_{name} {v['minimum']:.17g}\n#! SET max_{name} {v['maximum']:.17g}\n")
        for values, deposit in frames:
            stream.write("0 "+" ".join(f"{x:.17g}" for x in values)+f" {deposit}\n")

    def numbers(values):
        return ",".join(f"{x:.17g}" for x in values)

    options = [f"ARG={','.join(names)}", f"TEMP={config['temperature']*_R/_boltzmann(plumed):.17g}", "PACE=1",
               f"BARRIER={config['barrier']:.17g}", f"SIGMA={numbers(v['sigma'] for v in variables)}",
               f"BIASFACTOR={config['bias_factor'] if config['bias_factor'] == 'inf' else format(config['bias_factor'], '.17g')}",
               f"EPSILON={config['epsilon']:.17g}", f"KERNEL_CUTOFF={config['kernel_cutoff']:.17g}",
               f"COMPRESSION_THRESHOLD={config['compression_threshold']:.17g}", "FILE=KERNELS", "FMT=%.16g"]
    if not config["adaptive_sigma"]:
        options.append("FIXED_SIGMA")
    if any(x > 0 for x in config.get("sigma_min") or ()):
        options.append(f"SIGMA_MIN={numbers(config['sigma_min'])}")
    _driver(plumed, work, "".join(_READ.format(name) for name in names+["deposit"])
            + "UPDATE_IF ARG=deposit MORE_THAN=0.5\n"
            + f"opes: {config['algorithm']} {' '.join(options)}\n"
            + "UPDATE_IF ARG=deposit END\n"
            + "PRINT ARG=opes.bias,opes.rct,opes.zed,opes.neff,opes.nker FILE=STATE FMT=%.16g\n")

    reduced = atol/kT
    if len(kernels):
        theirs = read_table(work/"KERNELS")[2]
        rows = check.rows(check.table("KERNELS", len(kernels)), len(kernels), len(theirs))
        ours, theirs, times = kernels[:rows], theirs[:rows], kernels[:rows, 0]
        for i, v in enumerate(variables):
            check.column("KERNELS", "sigma_"+v["name"], times, ours[:, 1+n+i], theirs[:, 1+n+i],
                         rtol*np.abs(theirs[:, 1+n+i]))
        check.column("KERNELS", "height", times, ours[:, -2], theirs[:, -2], (rtol+reduced)*np.abs(theirs[:, -2]))
        check.column("KERNELS", "logweight", times, ours[:, -1], theirs[:, -1],
                     reduced+rtol*np.abs(theirs[:, -1]))
    if len(reports):
        state = read_table(work/"STATE")[2][:, 1:]
        if len(state) != len(frames):
            raise ReplayError(f"PLUMED printed {len(state)} of {len(frames)} steps in {work}")
        keys = report_steps.tolist()
        index = np.array([kernel_frame.get(key, report_frame.get(key)) for key in keys])
        theirs, times = state[index], reports[:, 0]
        # Where the report has only COLVAR's digits of the CVs, PLUMED's bias is an interval: what it gives at
        # the printed point, stretched by what half a last digit of each CV adds on either side. It is wide at
        # the edge of the kernels' support, where log(P+epsilon) of an exploring bias falls to its floor.
        low, high = theirs[:, 0].copy(), theirs[:, 0].copy()
        for row, key in enumerate(keys):
            if key in report_frame:
                at = report_frame[key]
                for i in range(n):
                    shifted = state[at+1+2*i:at+3+2*i, 0]
                    low[row] -= max(0.0, theirs[row, 0]-shifted.min())
                    high[row] += max(0.0, shifted.max()-theirs[row, 0])
        allowed = atol+rtol*np.abs(theirs[:, 0])+_PRINTED
        check.table("COLVAR", len(reports))
        check.summary["COLVAR"]["cv_rounding"] = dict(rows=int(np.count_nonzero(high-low > allowed)),
                                                      largest=float((high-low).max()))
        check.column("COLVAR", "bias", times, reports[:, n+1], np.clip(reports[:, n+1], low, high), allowed)
        check.column("COLVAR", "rct", times, reports[:, n+2], theirs[:, 1], atol+rtol*np.abs(theirs[:, 1])+_PRINTED)
        for column, name in ((3, "zed"), (4, "neff")):
            check.column("COLVAR", name, times, reports[:, n+column], theirs[:, column-1],
                         (rtol+reduced)*np.abs(theirs[:, column-1])+_PRINTED)
        check.column("COLVAR", "nker", times, reports[:, n+5], theirs[:, 4], 0.0)


def _expanded(folder, config, timestep, plumed, work, rtol, atol, check):
    ecv, pace, stride = config["ecv"], config["pace"], config["report_interval"]
    if pace % stride:
        raise NotReplayable(f"COLVAR (every {stride} steps) does not hold the energy of every PACE step ({pace})")
    fields, _, reports = read_table(folder/"COLVAR")
    wanted = [config["energy_name"], config["label"]+".bias"]
    if any(name not in fields for name in wanted):
        raise NotReplayable(f"COLVAR has no {' and '.join(wanted)}")
    reports = reports[:, [0]+[fields.index(name) for name in wanted]]
    if timestep is None:
        timestep = _timestep(reports[:, 0], stride)
    if timestep is None:
        raise NotReplayable("COLVAR is too short to tell the time step")
    steps, rows = np.unique(_steps(reports[:, 0], stride, timestep), return_index=True)
    reports = reports[rows]
    if np.any(steps != np.arange(len(steps))*stride):
        raise NotReplayable("COLVAR does not start at step 0 or misses rows")
    with open(work/"frames", "w") as stream:
        stream.write("#! FIELDS time ene\n")
        for energy in reports[:, 1]:
            stream.write(f"0 {energy:.17g}\n")
    scale = _R/_boltzmann(plumed)  # PLUMED's kelvin for PLUMM's kT: the ECVs are ratios of temperatures
    if ecv["temperatures"] is not None:
        options = ["TEMP_SET_ALL="+",".join(f"{t*scale:.17g}" for t in ecv["temperatures"])]
    else:
        options = [f"{key.upper()}={ecv[key]*scale:.17g}" for key in ("temp_min", "temp_max") if ecv[key] is not None]
        if ecv["temp_steps"] is not None:
            options.append(f"TEMP_STEPS={ecv['temp_steps']}")
        if not ecv["geometric"]:
            options.append("NO_GEOM_SPACING")
    _driver(plumed, work, _READ.format("ene")
            + f"ecv: ECV_MULTITHERMAL ARG=ene TEMP={config['temperature']*scale:.17g} {' '.join(options)}\n"
            + f"opes: OPES_EXPANDED ARG=ecv.* PACE={pace//stride} OBSERVATION_STEPS={config['observation_steps']} "
            + f"PRINT_STRIDE={config['print_stride']} FILE=DELTAFS FMT=%.16g\n"
            + "PRINT ARG=opes.bias FILE=STATE FMT=%.16g\n")

    bias = read_table(work/"STATE")[2][:, 1]
    rows = check.rows(check.table("COLVAR", len(reports)), len(reports), len(bias))
    # The energy has six decimals too, and the bias never changes faster than the energy.
    check.column("COLVAR", "bias", reports[:rows, 0], reports[:rows, 2], bias[:rows],
                 atol+rtol*np.abs(bias[:rows])+2*_PRINTED)
    if (folder/"DELTAFS").is_file():
        fields, _, ours = read_table(folder/"DELTAFS")
        theirs = read_table(work/"DELTAFS")[2] if (work/"DELTAFS").is_file() else np.empty((0, len(fields)))
        rows = check.rows(check.table("DELTAFS", len(ours)), len(ours), len(theirs))
        if rows and ours.shape[1] != theirs.shape[1]:
            check.findings.append(Finding("error", "replay", check.at("DELTAFS"), f"{ours.shape[1]-2} "
                                          f"temperatures, PLUMED chose {theirs.shape[1]-2} from the same energies"))
            return
        for column, name in enumerate(fields[1:], 1):
            check.column("DELTAFS", name, ours[:rows, 0], ours[:rows, column], theirs[:rows, column],
                         atol+rtol*np.abs(theirs[:rows, column]))


def replay_bias(folder, config, *, timestep=None, plumed="plumed", rtol=1e-6, atol=1e-4, keep=None, where=None):
    """Rebuild one bias with ``plumed driver`` from the tables in ``folder`` and compare.

    ``config``: the bias's configuration (a checkpoint's ``config`` record, or ``bias._config``); ``timestep``:
    the integrator's, in ps (default: from the times of the tables). A number of
    the run passes when it is within ``atol`` (kJ/mol; over kT for logweights and relative for heights, Z and the
    effective sample size) plus ``rtol`` times PLUMED's. The defaults suit the double-precision bias state of
    every platform; ``keep``: a directory for PLUMED's input and output (default: a temporary one, removed).

    Returns (summary, findings): per table the rows compared and the largest deviation of each column, and an
    error for each column that left its tolerance. An OPES bias reported between deposits is compared with the
    interval PLUMED's bias spans within the last printed digit of the CVs; ``cv_rounding`` counts the rows where
    that interval is wider than the tolerance, and gives the widest. Raises NotReplayable where the tables do not
    determine the bias, ReplayError where PLUMED fails.
    """
    folder = Path(folder)
    check = _Comparison(str(folder) if where is None else where)
    algorithm = config.get("algorithm")
    if algorithm in ("OPES_METAD", "OPES_METAD_EXPLORE"):
        replay = _opes
    elif algorithm == "OPES_EXPANDED":
        replay = _expanded
    else:
        raise NotReplayable(f"{algorithm or 'this bias'} is not replayed")
    try:
        if keep is None:
            with tempfile.TemporaryDirectory() as work:
                replay(folder, config, timestep, str(plumed), Path(work), rtol, atol, check)
        else:
            Path(keep).mkdir(parents=True, exist_ok=True)
            replay(folder, config, timestep, str(plumed), Path(keep), rtol, atol, check)
    except FileNotFoundError as error:
        if "PLUMED executable" in str(error):
            raise
        raise NotReplayable(f"missing table: {error.filename}") from error
    return check.summary, check.findings


def _folder_of(root, label):
    """The directory under ``root`` whose COLVAR reports ``label``.bias."""
    found = []
    for path in sorted(root.rglob("COLVAR")):
        with open(path) as stream:
            if f"{label}.bias" in stream.readline().split():
                found.append(path.parent)
    if len(found) != 1:
        raise NotReplayable(f"{len(found)} COLVAR tables under {root} report {label}.bias")
    return found[0]


def replay_run(directory, *, checkpoint=None, plumed="plumed", rtol=1e-6, atol=1e-4, keep=None):
    """Replay every bias of a run through PLUMED (see ``replay_bias``); returns a plumm.doctor.Report.

    The configurations come from ``checkpoint``: a directory of replica-N.zip archives for the replicas in
    ``directory``/N (default ``directory``/checkpoint, where plumm.production keeps them), or the archive of one
    simulation whose tables are under ``directory``. A bias is matched to the folder whose COLVAR reports it.
    """
    directory = Path(directory)
    checkpoint = directory/"checkpoint" if checkpoint is None else Path(checkpoint)
    if checkpoint.is_dir():
        archives = sorted(checkpoint.glob("replica-*.zip"), key=lambda p: int(p.stem.split("-")[1]))
        sources = [(directory/path.stem.split("-")[1], path) for path in archives]
    elif checkpoint.is_file():
        sources = [(directory, checkpoint)]
    else:
        sources = []
    if not sources:
        raise FileNotFoundError(f"No checkpoint archives at {checkpoint}")
    findings, tables = [], {}
    for root, archive in sources:
        for name, metadata in _bias_metadata(archive):
            config = metadata.get("config", {})
            label = config.get("label", name)
            where = f"{root.relative_to(directory)}/{label}" if root != directory else label
            try:
                folder = _folder_of(root, label)
                where = "" if folder == directory else str(folder.relative_to(directory))
                step_size = re.search(r'stepSize="([^"]+)"', metadata.get("integrator_xml", ""))
                summary, found = replay_bias(folder, config, plumed=plumed, rtol=rtol, atol=atol, where=where,
                                             timestep=float(step_size.group(1)) if step_size else None,
                                             keep=None if keep is None else Path(keep)/where)
            except NotReplayable as error:
                findings.append(Finding("info", "replay", where or label, f"not replayed: {error}"))
                continue
            except ReplayError as error:
                findings.append(Finding("error", "replay", where or label, str(error)))
                continue
            findings += found
            tables.update({f"{where}/{table}" if where else table: value for table, value in summary.items()})
    return Report(directory, findings, dict(tables=tables))
