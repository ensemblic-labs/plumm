"""Invariant checks on a run's output tables: what must hold whatever the system and whatever the answer.

A run can be wrong while every number in it looks plausible: a free energy that converges to the wrong value. The
checks here need no reference. They are properties of the algorithms themselves:

- a table's time only increases, at a constant stride, with no row missing or written twice;
- a bias deposits one kernel (or hill) per PACE, never two for one step;
- the kernel count of an OPES bias changes by merges and depositions, never collapses (a restart that lost them);
- exchange decisions follow their probabilities, REPLICA_INDEX follows the accepted exchanges, and for each pair
  of neighbours the uphill attempts carry as much acceptance as the downhill ones (an identity of two
  equilibrium ensembles, which a bias deposited inside an exchange breaks on the deposition steps);
- every replica's tables end at the same time, and the checkpoint agrees with the tables.

``check_run(directory)`` checks a directory once; ``Doctor`` keeps its place in every table and checks what was
appended since (plumm.production calls it at each checkpoint). ``replica_consistency`` reweights every replica
of a replica-exchange run with all of its own biases: they sample the same unbiased ensemble, so they must agree.
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from openmm import unit
from scipy.special import logsumexp

_REPORTS = ("COLVAR", "DELTAFS", "DeltaF", "ENERGY")
_KERNELS = ("KERNELS", "HILLS")
_LEVELS = ("error", "warning", "info")
_BALANCE_ATTEMPTS = 200  # fewer attempts of a pair are not judged


@dataclass
class Finding:
    level: str  # "error": the run broke an invariant; "warning": suspicious; "info": a number worth a look
    check: str
    where: str
    message: str

    def __str__(self):
        return f"{self.level.upper():7s} {self.check:18s} {self.where}: {self.message}"


class Report:
    """The findings of a check, and ``summary`` (per table: rows, time range; per pair: exchange statistics)."""

    def __init__(self, directory, findings, summary):
        self.directory, self.summary = Path(directory), summary
        self.findings = sorted(findings, key=lambda f: (_LEVELS.index(f.level), f.where, f.check))

    @property
    def errors(self):
        return [f for f in self.findings if f.level == "error"]

    @property
    def warnings(self):
        return [f for f in self.findings if f.level == "warning"]

    @property
    def ok(self):
        return not self.errors

    def to_dict(self):
        return dict(directory=str(self.directory), ok=self.ok, findings=[asdict(f) for f in self.findings],
                    summary=self.summary)

    def __str__(self):
        lines = [str(f) for f in self.findings]
        lines.append(f"{self.directory}: {len(self.errors)} errors, {len(self.warnings)} warnings"
                     f" in {len(self.summary.get('tables', {}))} tables")
        return "\n".join(lines)


class RunCheckError(RuntimeError):
    """A run broke an invariant (``report`` holds the findings)."""

    def __init__(self, report):
        super().__init__("\n".join(str(f) for f in report.errors))
        self.report = report


class _Tail:
    """The complete rows appended to a PLUMED table since the last read."""

    def __init__(self, path):
        self.path, self.offset, self.fields, self.malformed = Path(path), 0, None, 0

    def read(self):
        size = self.path.stat().st_size
        if size < self.offset:
            raise _RolledBack
        with open(self.path, "rb") as stream:
            stream.seek(self.offset)
            data = stream.read(size-self.offset)
        end = data.rfind(b"\n")+1  # a row being written stays for the next read
        self.offset += end
        rows = []
        for line in data[:end].decode(errors="replace").splitlines():
            if line.startswith("#!"):
                words = line.split()
                if words[1:2] == ["FIELDS"]:
                    self.fields = words[2:]
            elif line.strip() and not line.lstrip().startswith("#"):
                rows.append(line)
        width = len(self.fields or [])
        if not rows or not width:
            return np.zeros((0, width))
        try:
            values = np.loadtxt(rows, ndmin=2)
            if values.shape[1] == width:
                return values
        except ValueError:
            pass
        good = []
        for line in rows:  # a torn or foreign line: keep the rows that parse
            try:
                numbers = [float(word) for word in line.split()]
            except ValueError:
                numbers = []
            if len(numbers) == width:
                good.append(numbers)
            else:
                self.malformed += 1
        return np.asarray(good, dtype=float).reshape(-1, width)


class _RolledBack(Exception):
    """A table is shorter than at the last read: the run was restored from a checkpoint."""


class _Table:
    """Running checks of one table. ``multiplicity``: rows per deposition (the walkers of MultipleWalkers)."""

    def __init__(self, path, where, multiplicity=1):
        self.tail, self.where, self.name = _Tail(path), where, Path(path).name
        self.kernels = self.name in _KERNELS
        self.multiplicity = multiplicity if self.kernels else 1
        self.rows = 0
        self.first = self.last = None
        self.stride = None
        self.last_count = 0  # rows at the last time
        self.repeated = self.backward = self.gaps = self.nonfinite = 0
        self.first_repeat = self.first_backward = self.first_gap = None
        self.kernel_times = []  # of new rows, for the exchange checks; the caller empties it
        self.last_nker = None
        self.collapses = []

    def update(self):
        rows = self.tail.read()
        if not len(rows):
            return
        fields = self.tail.fields
        time = rows[:, 0]
        self.nonfinite += int(np.sum(~np.isfinite(rows).all(axis=1))) if self.name != "DeltaF" else 0
        previous = time[:1]-1 if self.last is None else np.array([self.last])
        spacing = np.diff(np.concatenate([previous, time]))
        if self.last is None:
            spacing[0] = np.nan
            self.first = float(time[0])
        positive = spacing[spacing > 0]
        if self.stride is None and len(positive):
            self.stride = float(np.median(positive))
        tolerance = 1e-3*(self.stride or 1.0)
        same, back = np.abs(spacing) <= tolerance, spacing < -tolerance
        if back.any():
            self.backward += int(back.sum())
            self.first_backward = self.first_backward if self.first_backward is not None else float(time[back][0])
        # Rows per time: more than the multiplicity is a step processed twice.
        starts = np.flatnonzero(~same)
        counts = np.diff(np.concatenate([starts, [len(time)]]))
        if len(starts) == 0 or starts[0] != 0:  # the first rows continue the last time of the previous read
            head = (starts[0] if len(starts) else len(time))+self.last_count
            counts, starts = np.concatenate([[head], counts]), np.concatenate([[0], starts])
        over = counts > self.multiplicity
        if over.any():
            self.repeated += int(np.sum(counts[over]-self.multiplicity))
            self.first_repeat = self.first_repeat if self.first_repeat is not None else float(time[starts[over][0]])
        self.last_count = int(counts[-1])
        if self.stride is not None and not self.kernels:
            gap = spacing > 1.5*self.stride
            if gap.any():
                self.gaps += int(np.sum(np.round(spacing[gap]/self.stride)-1))
                self.first_gap = self.first_gap if self.first_gap is not None else float(time[gap][0])
        if self.kernels:
            self.kernel_times.append(time.copy())
        nker = [i for i, name in enumerate(fields) if name.endswith(".nker")]
        if nker:
            count = rows[:, nker[0]]
            before = np.concatenate([[count[0] if self.last_nker is None else self.last_nker], count[:-1]])
            for i in np.flatnonzero((count < 0.5*before) & (before-count > 5)):
                self.collapses.append((float(time[i]), int(before[i]), int(count[i])))
            self.last_nker = float(count[-1])
        self.rows += len(rows)
        self.last = float(time[-1])

    def findings(self):
        found = []

        def add(level, check, message):
            found.append(Finding(level, check, self.where, message))
        if self.tail.malformed:
            add("error", "table-rows", f"{self.tail.malformed} rows do not match the FIELDS header")
        if self.nonfinite:
            add("error", "table-rows", f"{self.nonfinite} rows hold non-finite values")
        if self.backward:
            add("error", "time-order", f"time goes back {self.backward} times, first at {self.first_backward:g} ps "
                "(outputs not rolled back to the checkpoint a run restarted from?)")
        if self.repeated:
            what = ("kernels beyond one per deposition" if self.name == "KERNELS" else
                    "hills beyond one per deposition" if self.name == "HILLS" else "rows repeat a time")
            add("error", "one-per-pace" if self.kernels else "time-order",
                f"{self.repeated} {what}, first at {self.first_repeat:g} ps (a step processed twice)")
        if self.gaps:
            add("error", "time-stride", f"{self.gaps} rows missing at stride {self.stride:g} ps, "
                f"first before {self.first_gap:g} ps")
        for time, before, after in self.collapses[:3]:
            add("error", "kernel-count", f"kernel count fell from {before} to {after} at {time:g} ps "
                "(a restart that lost the kernels?)")
        if len(self.collapses) > 3:
            add("error", "kernel-count", f"{len(self.collapses)-3} more collapses of the kernel count")
        return found

    def summary(self):
        return dict(rows=self.rows, first=self.first, last=self.last, stride=self.stride)


class _Exchanges:
    """Running checks of EXCHANGES and REPLICA_INDEX."""

    def __init__(self, directory):
        self.exchanges, self.index = _Tail(Path(directory)/"EXCHANGES"), _Tail(Path(directory)/"REPLICA_INDEX")
        self.has_index = self.index.path.exists()
        self.pairs = {}
        self.accepted = {}  # step: accepted pairs, until REPLICA_INDEX is checked at it
        self.unchecked = []  # rows of REPLICA_INDEX that EXCHANGES has not passed yet
        self.permutation = None
        self.index_errors = []
        self.inconsistent = 0  # probability is not min(1, exp(-delta))
        self.step_time = None
        self.rows = 0
        self.last_step = None
        self.backward = 0
        self.visited = None

    def update(self, kernel_steps):
        """kernel_steps(replica) -> the set of steps at which that replica deposited: those attempts are judged
        apart, as a deposition that slips into an exchange only shows there."""
        rows = self.exchanges.read()
        if len(rows):
            time, step, a, b, delta, probability, accepted = rows.T[:7]
            step, a, b, accepted = step.astype(np.int64), a.astype(int), b.astype(int), accepted.astype(int)
            if self.step_time is None and step[0] > 0:
                self.step_time = float(time[0]/step[0])
            previous = step[:1] if self.last_step is None else np.array([self.last_step])
            self.backward += int(np.sum(np.diff(np.concatenate([previous, step])) < 0))
            self.last_step = int(step[-1])
            expected = np.where(delta <= 0, 1.0, np.where(delta > 100, 0.0, np.exp(-np.minimum(delta, 100))))
            self.inconsistent += int(np.sum(np.abs(expected-probability) > 1e-9))
            # The balance of an exchange: exp(-delta) over the uphill attempts minus the number of downhill ones.
            balance = np.where(delta > 0, np.exp(-np.clip(delta, 0, 700)), -(delta < 0).astype(float))
            for pair in sorted(set(zip(a.tolist(), b.tolist()))):
                mask = (a == pair[0]) & (b == pair[1])
                deposited = kernel_steps(pair[0]) | kernel_steps(pair[1])
                on_deposition = np.fromiter((s in deposited for s in step[mask].tolist()), dtype=bool,
                                            count=int(mask.sum()))
                stats = self.pairs.setdefault(pair, dict(attempts=0, accepted=0, probability=0.0, variance=0.0,
                                                         balance={True: [], False: []}))
                p = probability[mask]
                stats["attempts"] += int(mask.sum())
                stats["accepted"] += int(accepted[mask].sum())
                stats["probability"] += float(p.sum())
                stats["variance"] += float(np.sum(p*(1-p)))
                for kind in (True, False):
                    if (on_deposition == kind).any():
                        stats["balance"][kind].append(balance[mask][on_deposition == kind])
            for s, x, y in zip(step[accepted == 1].tolist(), a[accepted == 1].tolist(), b[accepted == 1].tolist()):
                self.accepted.setdefault(s, []).append((x, y))
            self.rows += len(rows)
        if self.has_index:
            self.unchecked.extend(self.index.read())
        # A row of REPLICA_INDEX is checked once EXCHANGES is past its step: a copy of a running directory may
        # hold more of one table than of the other, and the last attempt of EXCHANGES may be half written.
        checked = 0
        for row in self.unchecked:
            step, listed = int(row[1]), [int(x) for x in row[2:]]
            if self.last_step is None or step >= self.last_step:
                break
            checked += 1
            if self.permutation is None:
                self.permutation = listed
                self.visited = [{i} for i in range(len(listed))]
                if sorted(listed) != list(range(len(listed))):
                    self.index_errors.append(f"step {step}: not a permutation of the replicas")
                continue
            for x, y in self.accepted.pop(step, ()):
                self.permutation[x], self.permutation[y] = self.permutation[y], self.permutation[x]
            if listed != self.permutation:
                if len(self.index_errors) < 3:
                    self.index_errors.append(f"step {step}: {listed} is not the accepted exchanges applied to the "
                                             f"row before, {self.permutation}")
                self.permutation = listed
            for replica, configuration in enumerate(listed):
                if 0 <= configuration < len(self.visited):
                    self.visited[configuration].add(replica)
        del self.unchecked[:checked]

    @staticmethod
    def _balance(chunks):
        """(uphill weight, downhill fraction, z of their difference) of one class of attempts.

        delta and -delta of an exchange between two equilibrium ensembles are distributed as
        P(-delta) = exp(-delta) P(delta), so <exp(-delta); delta > 0> = P(delta < 0): the uphill attempts carry
        as much acceptance as the downhill ones. Unlike <exp(-delta)> = 1, every term is bounded by 1, so one
        attempt of the first picoseconds cannot carry the sum. z uses the scatter of contiguous blocks.

        An adaptive bias is not quite an equilibrium ensemble: a kernel just deposited sits under its own walker,
        which the neighbour's bias does not penalize, so the attempts that follow a deposition lean downhill
        (by up to about 15% of the acceptance in the picoseconds after one in protein OneOPES ladders, a few
        percent overall). The thresholds of findings() leave room for that; a deposition made twice at an exchange
        gives 65-75%.
        """
        values = np.concatenate(chunks)
        up, down = float(np.sum(values[values > 0])/len(values)), float(np.mean(values < 0))
        blocks = min(50, len(values)//20)
        means = np.array([part.mean() for part in np.array_split(values, blocks)])
        error = means.std(ddof=1)/math.sqrt(blocks)
        return up, down, len(values), float((up-down)/error) if error > 0 else 0.0

    def findings(self):
        found = []

        def add(level, check, where, message):
            found.append(Finding(level, check, where, message))
        if self.exchanges.malformed or self.index.malformed:
            add("error", "table-rows", "EXCHANGES", "rows do not match the FIELDS header")
        if self.backward:
            add("error", "time-order", "EXCHANGES", f"the step goes back {self.backward} times")
        if self.inconsistent:
            add("error", "exchange-rule", "EXCHANGES", f"{self.inconsistent} rows whose probability is not "
                "min(1, exp(-delta))")
        for message in self.index_errors:
            add("error", "replica-index", "REPLICA_INDEX", message)
        for (a, b), stats in sorted(self.pairs.items()):
            where = f"EXCHANGES pair {a}-{b}"
            if stats["variance"] > 0:
                z = (stats["accepted"]-stats["probability"])/math.sqrt(stats["variance"])
                if abs(z) > 6:
                    add("error", "exchange-rule", where, f"{stats['accepted']} of {stats['attempts']} attempts "
                        f"accepted, {stats['probability']:.1f} expected from their probabilities (z = {z:.1f})")
            for kind, chunks in stats["balance"].items():
                if sum(len(chunk) for chunk in chunks) < _BALANCE_ATTEMPTS:
                    continue
                up, down, count, z = self._balance(chunks)
                skew = abs(up-down)/max(up+down, 1e-300)
                steps = "attempts on deposition steps" if kind else "attempts"
                message = (f"downhill fraction {down:.4f}, uphill weight <exp(-delta); delta > 0> = {up:.4f} over "
                           f"{count} {steps} (equal for two equilibrium ensembles; z = {z:+.1f})")
                if abs(z) > 8 and skew > 0.5:
                    add("error", "exchange-balance", where, message)
                elif abs(z) > 5 and skew > 0.25:
                    add("warning", "exchange-balance", where, message)
        return found

    def summary(self):
        result = {}
        for (a, b), stats in sorted(self.pairs.items()):
            entry = dict(attempts=stats["attempts"], acceptance=stats["accepted"]/max(1, stats["attempts"]),
                         mean_probability=stats["probability"]/max(1, stats["attempts"]))
            for kind, name in ((True, "deposition_steps"), (False, "other_steps")):
                if sum(len(chunk) for chunk in stats["balance"][kind]) >= 40:
                    up, down, count, z = self._balance(stats["balance"][kind])
                    entry[name] = dict(attempts=count, uphill_weight=up, downhill_fraction=down, z=z)
            result[f"{a}-{b}"] = entry
        return result


def _table_paths(directory):
    """The tables of one replica (or of a single-replica run): its own and those of its biases' directories."""
    found = []
    for folder in [directory, *sorted(p for p in directory.iterdir() if p.is_dir())]:
        found.extend(folder/name for name in (*_REPORTS, *_KERNELS) if (folder/name).is_file())
    return found


class Doctor:
    """Check a run directory, then what is appended to it.

    ``directory`` is a bias's output directory, a BiasStack's (one directory per bias) or a replica-exchange
    run's (EXCHANGES, REPLICA_INDEX and one directory per replica named 0, 1, ..., each a bias's or a stack's).
    ``kernels_per_deposition`` is the number of walkers that share a bias (MultipleWalkers writes one kernel per
    walker at each deposition).
    """

    def __init__(self, directory, kernels_per_deposition=1):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"No run directory {self.directory}")
        self.multiplicity = int(kernels_per_deposition)
        self._reset()

    def _reset(self):
        root = self.directory
        self._tables = {}
        self._kernel_steps = {}
        self._exchanges = None
        self._discover()

    def _discover(self):
        """The tables present now: a run in progress makes its replica directories and files as it goes."""
        root = self.directory
        self._replicas = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()),
                                key=lambda p: int(p.name))
        for path in self._replicas:
            self._kernel_steps.setdefault(int(path.name), set())
        if self._exchanges is None and (root/"EXCHANGES").is_file():
            self._exchanges = _Exchanges(root)
        groups = [(int(p.name), p) for p in self._replicas] or [(None, self.directory)]
        for replica, folder in groups:
            for path in _table_paths(folder):
                if path not in self._tables:
                    where = str(path.relative_to(self.directory))
                    self._tables[path] = (replica, _Table(path, where, self.multiplicity))

    def update(self):
        """Read what was appended since the last call; return the report of everything read so far."""
        try:
            self._update()
        except _RolledBack:  # restored from a checkpoint: the tables were truncated to it
            self._reset()
            self._update()
        return self.report()

    def _update(self):
        self._discover()
        for replica, table in self._tables.values():
            table.update()
        if self._exchanges is not None:
            step_time = self._exchanges.step_time
            if step_time is None:  # time per step, from the first exchange row
                peek = _Tail(self._exchanges.exchanges.path).read()
                if len(peek) and peek[0, 1] > 0:
                    step_time = peek[0, 0]/peek[0, 1]
            if step_time:
                for replica, table in self._tables.values():
                    for times in table.kernel_times:
                        self._kernel_steps[replica].update(np.rint(times/step_time).astype(np.int64).tolist())
                    table.kernel_times.clear()
                self._exchanges.update(lambda replica: self._kernel_steps.get(replica, set()))
        for _, table in self._tables.values():
            table.kernel_times.clear()

    def report(self):
        findings = [f for _, table in self._tables.values() for f in table.findings()]
        summary = dict(tables={table.where: table.summary() for _, table in self._tables.values()})
        if not self._tables and self._exchanges is None:
            findings.append(Finding("error", "layout", ".", "no COLVAR, KERNELS, HILLS or DELTAFS tables found"))
        if self._exchanges is not None:
            findings.extend(self._exchanges.findings())
            summary["exchanges"] = self._exchanges.summary()
            if self._exchanges.visited:
                summary["replicas_visited"] = [len(v) for v in self._exchanges.visited]
        if self._replicas:
            findings.extend(self._replica_lengths())
        return Report(self.directory, findings, summary)

    def _replica_lengths(self):
        """Tables of the same name in every replica end at the same time (within two rows)."""
        ends = {}
        for path, (replica, table) in self._tables.items():
            if table.last is not None and not table.kernels and table.stride:
                key = str(path.relative_to(path.parents[len(path.relative_to(self.directory).parts)-2]))
                ends.setdefault((key.split("/", 1)[-1] if "/" in key else key, table.stride), []).append(
                    (table.last, table.where))
        found = []
        last = max((time for group in ends.values() for time, _ in group), default=None)
        for (name, stride), group in ends.items():
            short = [(time, where) for time, where in group if last-time > 2*stride+1e-9]
            if short:
                time, where = min(short)
                found.append(Finding("warning", "replica-length", where,
                                     f"ends at {time:g} ps, the run at {last:g} ps: {len(short)} {name} tables are "
                                     "behind (outputs copied mid-write, or a rank that stopped)"))
        return found


def check_run(directory, *, kernels_per_deposition=1, checkpoint=True):
    """Check a run directory's tables once and, with ``checkpoint``, its latest checkpoint against them."""
    doctor = Doctor(directory, kernels_per_deposition)
    report = doctor.update()
    extra = check_provenance(directory)
    if checkpoint:
        extra += check_checkpoint(directory, kernels_per_deposition=kernels_per_deposition)
    return Report(report.directory, report.findings+extra, report.summary)


def check_provenance(directory):
    """Findings from ``directory``/manifest.json (plumm.production.run): an error for each launch whose code
    lacked a result-affecting fix (plumm.provenance.FIXES). A directory without a manifest is not judged."""
    from .provenance import missing_fixes
    path = Path(directory)/"manifest.json"
    if not path.is_file():
        return []
    found = []
    try:
        for segment in json.loads(path.read_text())["segments"]:
            code = segment.get("code") or {}
            for fix in missing_fixes(code):
                found.append(Finding("error", "known-bad-code", "manifest.json",
                                     f"steps {segment['start_step']}-{segment['end_step']} were written by "
                                     f"{code.get('version')} ({str(code.get('commit'))[:7]}), without "
                                     f"{fix.name} (PLUMM {fix.version}): {fix.summary}"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        found.append(Finding("error", "known-bad-code", "manifest.json", f"unreadable: {error}"))
    return found


def _bias_metadata(source, prefix=""):
    """(name, metadata) of every bias in a checkpoint archive (a bias's, or a BiasStack's)."""
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if "stack.json" in names:
            import io
            count = json.loads(archive.read("stack.json"))["biases"]
            return [item for i in range(count)
                    for item in _bias_metadata(io.BytesIO(archive.read(f"bias{i}.zip")), f"{prefix}bias{i}")]
        if "metadata.json" not in names:
            return []
        return [(prefix or "bias", json.loads(archive.read("metadata.json")))]


def check_checkpoint(directory, *, kernels_per_deposition=1):
    """Findings from ``directory``/checkpoint (plumm.MPIReplicaExchange.save_bundle): the outputs it lists exist
    at their recorded length, and no bias holds more depositions than PACE multiples up to its step."""
    directory = Path(directory)
    bundle = directory/"checkpoint"
    if not (bundle/"run.json").is_file():
        return []
    found = []
    try:
        run = json.loads((bundle/"run.json").read_text())
        for name, size in run.get("sizes", {}).items():
            path = directory/name
            if not path.is_file() or path.stat().st_size < size:
                found.append(Finding("warning", "checkpoint", name, "shorter than the checkpoint recorded "
                                     f"({path.stat().st_size if path.is_file() else 0} < {size} bytes): the run "
                                     "cannot resume from these outputs (a copy taken mid-write?)"))
        for archive in sorted(bundle.glob("replica-*.zip")):
            if not zipfile.is_zipfile(archive):
                continue
            for name, metadata in _bias_metadata(archive):
                config, step = metadata.get("config", {}), metadata.get("step")
                pace = config.get("pace")
                state = metadata.get("adaptive_state") or {}
                count = state.get("deposition_count", metadata.get("hill_count"))
                where = f"checkpoint/{archive.name}:{config.get('label', name)}"
                if step != run.get("step"):
                    found.append(Finding("error", "checkpoint", where, f"at step {step}, the run at {run.get('step')}"))
                if isinstance(pace, int) and pace > 0 and isinstance(count, int) and isinstance(step, int):
                    if count > kernels_per_deposition*(step//pace):
                        found.append(Finding("error", "one-per-pace", where,
                                             f"{count} depositions in {step} steps at PACE {pace} "
                                             f"({step//pace} PACE multiples)"))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        found.append(Finding("error", "checkpoint", "checkpoint", f"unreadable: {error}"))
    return found


def _replica_samples(folder, cv):
    """(time, CV, total bias) of one replica: the sum of every *.bias column of its tables, on their common times."""
    from .io import read_table
    series, values = [], None
    for path in _table_paths(folder):
        if path.name != "COLVAR":
            continue
        fields, _, rows = read_table(path)
        columns = [i for i, name in enumerate(fields) if name.endswith(".bias")]
        if not columns or not len(rows):
            continue
        # Times in fs, as the tables print 6 decimals of ps; the first row of a time that a faulty run repeats.
        key, first = np.unique(np.rint(rows[:, 0]*1000).astype(np.int64), return_index=True)
        rows = rows[first]
        series.append((key, rows[:, columns].sum(axis=1)))
        if cv in fields and values is None:
            values = (key, rows[:, fields.index(cv)])
    if values is None:
        raise ValueError(f"No COLVAR in {folder} holds the column {cv}")
    common = values[0]
    for key, _ in series:
        common = np.intersect1d(common, key)
    bias = sum(energy[np.searchsorted(key, common)] for key, energy in series)
    return common/1000, values[1][np.searchsorted(values[0], common)], bias


def replica_consistency(directory, cv, basins, *, temperature, discard=0.0, blocks=5):
    """The free-energy difference F_B-F_A between two intervals of ``cv`` from every replica of a run, each
    reweighted with all of its own biases (their *.bias columns, summed where the tables share a time).

    Each replica samples a differently biased ensemble of the same system, so the estimates agree within their
    errors when the biases and the exchange are right; a replica that disagrees with the others shows which
    Hamiltonian is off, before any reference is needed. ``basins``: ((lower, upper), (lower, upper)) of A and B;
    ``discard``: ps of equilibration left out; errors are standard errors over ``blocks`` contiguous blocks.
    Returns (rows, findings): rows of dict(replica, delta_f, error, samples, effective_samples, and, where the
    replica has 20 effective samples or more, others (the error-weighted mean of the other replicas) and z).
    """
    directory = Path(directory)
    kT = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)*float(temperature)
    (a_low, a_high), (b_low, b_high) = basins
    replicas = sorted((p for p in directory.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    if not replicas:
        raise ValueError(f"No replica directories in {directory}")

    def delta_f(values, logw):
        in_a, in_b = (values >= a_low) & (values < a_high), (values >= b_low) & (values < b_high)
        if not in_a.any() or not in_b.any():
            return math.nan
        return float(-kT*(logsumexp(logw[in_b])-logsumexp(logw[in_a])))

    rows = []
    for folder in replicas:
        time, values, bias = _replica_samples(folder, cv)
        keep = time >= discard
        values, logw = values[keep], bias[keep]/kT
        if len(values) < 2*blocks:
            rows.append(dict(replica=int(folder.name), delta_f=math.nan, error=math.nan, samples=len(values),
                             effective_samples=0.0))
            continue
        parts = [delta_f(v, w) for v, w in zip(np.array_split(values, blocks), np.array_split(logw, blocks))]
        finite = [p for p in parts if math.isfinite(p)]
        error = float(np.std(finite, ddof=1)/math.sqrt(len(finite))) if len(finite) > 1 else math.nan
        rows.append(dict(replica=int(folder.name), delta_f=delta_f(values, logw), error=error, samples=len(values),
                         effective_samples=float(np.exp(2*logsumexp(logw)-logsumexp(2*logw))),
                         blocks_with_both_basins=len(finite)))
    # A replica whose weights rest on a handful of samples (a multithermal one of a large system) is not judged.
    findings = []
    usable = [r for r in rows if math.isfinite(r["delta_f"]) and math.isfinite(r["error"])
              and r["effective_samples"] >= 20]
    for r in usable:
        others = [o for o in usable if o is not r]
        if not others:
            break
        weights = np.array([1/max(o["error"], 1e-6)**2 for o in others])
        rest = float(np.sum(weights*[o["delta_f"] for o in others])/weights.sum())
        r["others"] = rest
        r["z"] = (r["delta_f"]-rest)/math.sqrt(r["error"]**2+1/weights.sum())
        if abs(r["z"]) > 4 and abs(r["delta_f"]-rest) > 0.5*kT:
            findings.append(Finding("warning", "replica-consistency", str(r["replica"]),
                                    f"dF = {r['delta_f']:.2f} +- {r['error']:.2f} kJ/mol, the other replicas "
                                    f"{rest:.2f} (z = {r['z']:+.1f})"))
    return rows, findings
