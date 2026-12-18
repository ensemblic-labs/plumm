# Checking a run

A free energy can converge smoothly to the wrong value: every table looks
plausible, the unit tests pass, and only the final number disagrees with a
reference, if there is one. This page describes the checks that name such
errors within minutes of a run, and how they are wired into the code. None of
them needs a reference value.

## The run doctor

```bash
plumm check outputs/run            # exit status 1 if an invariant is broken
plumm check outputs/run --json
```

```python
from plumm.doctor import Doctor, check_run

report = check_run("outputs/run")
print(report)                      # findings, errors first
report.ok, report.errors, report.warnings, report.summary

doctor = Doctor("outputs/run")     # for a run in progress
doctor.update()                    # reads what was appended since the last call
```

The directory is a bias's output directory, a `BiasStack`'s (one directory
per bias) or a replica-exchange run's (`EXCHANGES`, `REPLICA_INDEX` and one
directory per replica named `0`, `1`, …). The doctor reads `COLVAR`,
`KERNELS`, `HILLS`, `DELTAFS`, `DeltaF` and `ENERGY` tables and checks
properties of the algorithms, whatever the system:

| Check | Invariant | Level |
|---|---|---|
| `table-rows` | every row matches the `FIELDS` header and is finite | error |
| `time-order` | time only increases; no row is written twice | error |
| `time-stride` | report tables have a constant stride, with no rows missing | error |
| `one-per-pace` | `KERNELS`/`HILLS` hold one row per deposition time (`--walkers N`: N rows) | error |
| `kernel-count` | an OPES kernel count (`*.nker`) never falls by more than half | error |
| `exchange-rule` | each probability is min(1, exp(−Δ)); acceptances follow the probabilities (\|z\| ≤ 6) | error |
| `replica-index` | each `REPLICA_INDEX` row is the accepted exchanges applied to the row before | error |
| `exchange-balance` | per pair of neighbours, uphill and downhill attempts carry the same acceptance | error / warning |
| `replica-length` | the tables of every replica end at the same time | warning |
| `checkpoint` | the latest checkpoint is at one step, holds no more depositions than PACE multiples, and its outputs exist at their recorded length | error / warning |
| `known-bad-code` | no launch recorded in `manifest.json` ran code that lacks a fix listed in `plumm.provenance.FIXES` | error |

`time-stride` allows for the drift of a long run's printed times
(`69997.999997`). A row still being written is left for the next read, so the
doctor can run on a live directory; `replica-length` and the output lengths
of `checkpoint` are warnings because a copy of a running directory (rsync)
holds different amounts of each file.

### The exchange balance

For two replicas at equilibrium in their own Hamiltonians, an exchange and
its reverse are related by P(−Δ) = exp(−Δ) P(Δ), so

```text
<exp(-Δ); Δ > 0> = P(Δ < 0)
```

the uphill attempts carry as much acceptance as the downhill ones. The doctor
evaluates both sides for each pair, separately for the attempts that fall on
a deposition step of either replica (from their `KERNELS` times), with z from
the scatter of 50 contiguous blocks. Unlike the better known ⟨exp(−Δ)⟩ = 1,
every term is bounded by 1, whereas a single attempt with a large negative Δ
(the first picoseconds of a multithermal bias, for instance) can decide
⟨exp(−Δ)⟩ for a whole run.

An adaptive bias is not exactly an equilibrium ensemble: a kernel that was
just deposited sits under its own walker, and the neighbour's bias does not
penalize that configuration, so the attempts that follow a deposition lean
downhill. In correct OneOPES runs the imbalance (downhill − uphill)/(sum) is
14–17% two picoseconds after a main-bias deposition and a few percent
overall. The thresholds
(warning above 25% with \|z\| > 5, error above 50% with \|z\| > 8) leave room
for it.

A bias that deposits twice at one step, or loses its kernels at a restart,
shows as `one-per-pace` or `kernel-count` errors at the first deposition or
restart after it, and as an imbalance of the uphill and downhill acceptance
on deposition steps.

## Replicas must agree with each other

Every replica of a Hamiltonian-exchange run samples the same system under a
different, known bias. Reweighted with all of its own biases, each must give
the same free-energy difference:

```bash
plumm check outputs/run --cvs d1_z --basins 0.2 0.8 1.8 2.0 \
  --temperature 300 --discard-time 25000
```

```python
from plumm.doctor import replica_consistency

rows, findings = replica_consistency("outputs/run", "d1_z", ((0.2, 0.8), (1.8, 2.0)),
                                     temperature=300, discard=25000, blocks=5)
```

sums every `*.bias` column of a replica's tables on their common times,
computes F_B − F_A between the two intervals of the CV with block errors, and
warns when a replica with at least 20 effective samples differs from the
error-weighted mean of the others by more than 4 standard errors and kT/2.
A replica that disagrees points at its own Hamiltonian, before any reference
is consulted.

## State changes check themselves

The doctor reads what a run wrote. Two checks sit inside the code and stop
the run at the step where the state goes wrong.

**A step deposits once.** Every bias remembers the last step that deposited
(a hill, a kernel, an `OPESExpanded` update). A second deposition at that
step, or at an earlier one, raises `RuntimeError: opes: step 20000 deposits
twice …`. On the device, where the native force deposits by itself, the
steps of its deposition log are held to the same rule when the log is read,
and the adaptive-sigma tracker may not report more samples than steps. An
energy reporter that processes a held step which an exchange then processes
again fails here.

**A restored Context reproduces its checkpoint.** `save_checkpoint` records
the bias energy of the state it saves. `load_checkpoint` (of a bias or of a
`BiasStack`, after any rebuild of the Context for a barostat) evaluates the
same energy in the Context that will run and raises unless they agree to
0.01 kT and one part in 1e5; that is far above the rounding of a rebuilt
single-precision Context and far below any lost bias. A device OPES bias
also downloads the kernel set from the device and compares it with the
checkpoint's, kernel by kernel: a restore that leaves the kernels out of a
rebuilt Context fails with `the restored Context holds 0 kernels, the
checkpoint 627; the restore lost the kernel set`.

A checkpoint without the energy record loads without the energy comparison
(the kernel-set comparison needs no record). `ExtendedABF` checkpoints do not
carry the record.

## The production loop

A production run is a loop: launch or extend, integrate, checkpoint.
`plumm.production.run` is that loop, with the checks above inside it, and the
tests drive it:

```python
from plumm import production

def build(rank, append):      # this MPI rank's replica: (Simulation, bias)
    ...                       # outputs below the run directory; reporters append when asked

options = dict(temperature=300, exchange_interval=1000, seed=33000, bias_order="plumed")
production.rehearse(build, "run", checkpoint_interval=5_000, **options)
production.run(build, "run", steps=125_000_000, checkpoint_interval=1_000_000, **options)
```

Every rank makes the same calls (`mpirun -np 8 python script.py`).

- **Launch or resume.** A directory with a complete checkpoint is resumed,
  with its outputs rolled back to the checkpoint; any other directory must
  be new. The exchange settings (`temperature`, `exchange_interval`, `seed`,
  `bias_order`, and `trajectory_interval`) are recorded in `manifest.json`
  and may not change between launches. As in `MPIReplicaExchange`,
  `trajectory_interval=None` writes `{rank}/trajectory.xtc` for every replica
  at `exchange_interval` steps (skipping replicas with an existing
  `XTCReporter` or `DCDReporter`), a positive integer sets a custom stride,
  and `0`/`False` disables it; every rank's trajectory is included in
  checkpoint bundles and rolled back on restore.
- **The doctor is in the loop.** After every checkpoint rank 0 reads what
  was appended (`Doctor.update` and `check_checkpoint`); an error raises
  `RunCheckError` on every rank and warnings are logged. A resume checks the
  directory first and does not extend a broken run. `check=False` turns it
  off.
- **`manifest.json`** holds one record per launch: the steps it covered, the
  host and platform, and `plumm.provenance.code_identity()`: plumm's version
  and git commit, whether the package differed from the commit, the OpenMM
  version, and the names of the result-affecting fixes the code contains.
- **Known-bad code is refused.** `plumm.provenance.FIXES` lists the
  result-affecting fixes: changes to what a run computes from the same inputs,
  each with the first PLUMM version that contains it. A resume of data whose
  launches lack one raises `KnownBadCodeError` naming it, unless the caller
  passes `accept=[names]` because the run does not use what the fix touches;
  a directory without a manifest lacks them all on record. `plumm check`
  reports the same as `known-bad-code`. A release that corrects a wrong
  result adds its entry to `FIXES`, and every run written by code without it
  is then named as such wherever it is resumed or checked.

### Staged launches

`production.rehearse` is the first three checkpoints of the run with a kill
and a resume between them: it runs to the first checkpoint and half an
interval beyond it, drops the replicas there (the files are then what a
killed run leaves: rows beyond the checkpoint), and resumes in new Contexts
to the third checkpoint, with the doctor and the restore checks above at
every step of the way. The directory it leaves is a valid run, so the
production `run` continues from it: the rehearsal costs half a checkpoint
interval. Choose the interval to span a few depositions and exchanges of
every bias: errors that need a restart, or an exchange on a deposition step,
to show then appear within minutes.

On deterministic dynamics the tests hold the loop to an exact standard: a
rehearsed run, and a run extended in a second launch, write the same
`EXCHANGES`, `REPLICA_INDEX`, `KERNELS`, `COLVAR` and trajectory files as
the uninterrupted run, byte for byte.

## Features in combination

Errors that live between features (a `BiasStack`, a barostat and a restart on
the device; an energy reporter, a device bias and an exchange) escape the
tests of each feature. `tests/test_combinations.py` runs the product

```text
{OPES, OPESExplore + Metadynamics, OPES(adaptive) + OPESExplore + OPESExpanded}
  x {host, device} x {NVT, barostat} x {alone, replica exchange} x {Reference, CUDA}
```

on twelve Lennard-Jones particles for 80 steps, and holds each combination to
relations that need no reference value:

- one call, uneven chunks with an energy reporter, and (NVT) a checkpoint,
  new Contexts and a restore write the same files, byte for byte, and end at
  the same positions;
- with a barostat, where a rebuilt Context continues the state but not the
  random numbers, the restart keeps every row written before it, deposits as
  often as the uninterrupted run, and is itself invariant to chunking;
- the run doctor finds nothing in any directory;
- replica exchange with no attempt due is each replica alone; two replicas in
  the other order write the same tables; a rigid translation across the box
  boundary changes nothing.

The 60 cases take half a minute. A double deposition at an exchange (with or
without the one-deposition check above), or a restore that does not upload
the kernel set, fails all twelve device cases of the first relation.

One property of OpenMM matters here:
`MonteCarloBarostat` draws from one random stream per process, re-seeded
whenever a barostat Context is created. Replicas that share a process (the
threaded `ReplicaExchange`) interleave their draws, so their trajectories
depend on how the run is chunked between barostat moves, and a restart replays
the stream from its seed. Both are statistically harmless; MPI replicas, one
process each, are unaffected. The Reference platform's Langevin integrators
share a stream in the same way.

## Models with exact answers

The relations above say that a run is self-consistent, not that it is right.
`tests/test_exact_models.py` runs the methods of a OneOPES ladder on systems
whose free energies are one-dimensional integrals, in a minute and a half:

| Model | Exact | Run | Agreement required |
|---|---|---|---|
| Five particles on zero-length springs under a multithermal ladder, 300–600 K | Z(T) ∝ T⁶: ΔF_i = −6 kT ln(T_i/T); ⟨U⟩ of the ladder; ⟨U⟩ reweighted to 300 K | 1.2 ns, host and device | 0.3 kJ/mol of −10.37; 3% |
| Three harmonic wells along a distance, exchanging | acceptance of each pair (a two-dimensional integral); ⟨r⟩ and ⟨r²⟩ of each replica | 20,000 attempts | 0.02; 0.003 nm; 1.2% |
| A three-particle chain with a tilted double well along one bond (8 kT barrier): four replicas, OPES in all, OPESExplore on the other bond from the second, a multithermal ladder from the third; an energy reporter, chunks and a restart half way | F(outer) − F(inner) = 3.86 kJ/mol | 1 ns per replica; host, device, device with a barostat | every replica within 0.5 kJ/mol, their mean within 0.3; no `replica-consistency` finding; doctor clean |

The barostat version puts the chain in an ideal gas (the bond lengths do not
feel the box, so the answer is the same): it is the production path of a
OneOPES run (stack, device, barostat, exchange, restart in rebuilt Contexts)
on a system where the answer is known to the third digit. At 1 ns all four
replicas give 3.8–4.0 kJ/mol.

An exchange rule that accepts too often fails the second model on its
numbers. A bias that deposits twice at exchanges, with the one-deposition
check switched off as well, does *not* move the double well's free energy:
all replicas still give 3.8–4.0 kJ/mol, and it is the doctor (`one-per-pace`,
5000 kernels too many) that fails the test. A system this easy forgives a bias
that deposits twice; a protein–ligand system does not. So the layers are not
redundant: the number tests the
physics (energies consistent with forces, exchange and ladder in the right
ensemble), the invariants test the bookkeeping, and a bookkeeping bug can
leave the number of a small system intact.

## Replaying a run through PLUMED

The checks so far share PLUMM's own idea of what a bias is. The PLUMED tests
do not, but they compare short prescribed paths, and errors of a long run's
bookkeeping do not live on a short path. `plumm replay` puts the two together: it
takes a finished (or running) production directory and has PLUMED, which
shares no code with PLUMM, rebuild every bias from the run's own record.

```bash
plumm replay outputs/run                     # checkpoint archives in outputs/run/checkpoint
plumm replay outputs/run --checkpoint restart.zip --keep replayed --json
```

```python
from plumm.replay import replay_run, replay_bias
report = replay_run("outputs/run")           # a plumm.doctor.Report
summary, findings = replay_bias("outputs/run/0/opes", bias._config)
```

A bias is a function of what it was fed, and a run records what it was fed:
`KERNELS` holds every deposited centre at full precision, `COLVAR` the energy
at every step of an expanded ensemble. `plumed driver` reads those numbers
(no trajectory, no atoms) with the bias's configuration from the checkpoint,
and its output is compared with what the run computed where it ran, on the
GPU, through its exchanges and restarts:

| Bias | PLUMED is given | Compared |
|---|---|---|
| `OPES`, `OPESExplore` | the centres of `KERNELS`, one deposit each; the CVs of `COLVAR` between deposits | `KERNELS`: sigma, height, logweight of every kernel. `COLVAR`: bias, c(t), Z, effective sample size, kernel count of every row |
| `OPESExpanded` over `MultiThermal` | the energy column of `COLVAR` | `DELTAFS`: c(t) and every ΔF_i (and the temperatures PLUMED chooses itself). `COLVAR`: bias |

A number passes within `--atol` (10⁻⁴ kJ/mol) plus `--rtol` (10⁻⁶) of
PLUMED's, and the kernel count exactly. The bias state is double precision
on every platform, so a healthy device run agrees with PLUMED to the last
digits its tables hold; the host backend evaluates its bias on a grid and
replays to the grid's accuracy (up to 0.1 kJ/mol in the tests), which the
tolerances can be widened to admit.

Three details make this work on a real run:

- Rows are matched by step, not time: OpenMM sums its time step by step, and
  after 10⁸ steps of 2 fs the sum is 10⁻⁴ ps from the product, more than the
  digits a table prints.
- PLUMED's Boltzmann constant is measured from an empty bias rather than
  assumed, and the temperature it is given makes its kT equal to PLUMM's.
- A report between deposits has only `COLVAR`'s six decimals of the CVs.
  PLUMED evaluates the bias there and half a last digit to either side, and
  the run's value must lie in that interval. The interval is usually 10⁻⁶
  kJ/mol wide, but not always: an exploring bias with a small barrier falls
  to its floor within nanometres of the edge of its kernels' support. The
  report says how many rows this leaves open and by how much.

A 400 ns chignolin OneOPES run (8 replicas, with restarts) replays in three
minutes:

| Tables | Rows | Largest deviation from PLUMED |
|---|---|---|
| 26 `KERNELS` (the main OPES of every replica, up to three exploring biases) | 34,000 kernels | sigma 3·10⁻¹⁷, height 2·10⁻¹⁵, logweight 3·10⁻¹⁰ |
| 26 OPES `COLVAR` | 3.6 million | c(t), Z, effective sample size: the print precision, 5·10⁻⁷; kernel count: none; bias: 2·10⁻⁵ kJ/mol outside PLUMED's interval at worst |
| 4 `DELTAFS`, 4 expanded `COLVAR` | 8,000 and 800,000 | ΔF_i 5·10⁻⁸ kJ/mol, c(t) 10⁻⁹, bias 6·10⁻⁷ |

No error in 60 tables. The intervals were wider than the tolerance in 14% of
the main bias's rows (by at most 7·10⁻⁴ kJ/mol) and in 6–8% of the rows of
the exploring bias on the radius of gyration (barrier 3 kJ/mol, bias factor
1.06), where the widest was 1.5 kJ/mol: there the comparison is only as sharp
as the printed CV.

What it finds is a bias that stopped being the function of its history. The
tests (`tests/test_replay.py`, with `PLUMM_TEST_PLUMED=1`) replay the OneOPES
ladder in miniature and a periodic two-dimensional bias cleanly, and then
break them: a compression threshold, bias factor, epsilon, cutoff or width
other than the run's; a kernel missing from `KERNELS`; one reported bias off
by 0.01 kJ/mol; a kernel count one short; one ΔF_i off by 0.001 kJ/mol; and
the tables of a run whose kernel set was lost at a restart, which PLUMED
contradicts from the first kernel after it. Each is reported with its
table, column and first time.

What it cannot find is a history that should not have been. A kernel
deposited twice is a legitimate history to PLUMED: the replay
declines such tables and the doctor's `one-per-pace` names them. Nor does it
test the forces, or the CVs themselves; and it does not replay OPES with
`sigma_mode="adaptive"` (the widths follow every step), extra biases or
excluded regions, multiple walkers, or the other methods, which it lists as
not replayed.

## A production run in an hour: Na⁺Cl⁻ in water

The models above are exact but not molecular; a protein–ligand run is
molecular but takes days to say anything. A small solvated system sits between them:
one Na⁺ and one Cl⁻ (Joung–Cheatham) in 480 TIP3P waters, PME, NPT, CUDA
mixed precision, run the way a production run is run, and compared with two
references computed on the same Hamiltonian.

The OneOPES ladder has four replicas exchanging every 2 ps: OPES on the
Na–Cl distance d in all of them, OPESExplore on the water coordination of Na⁺
from the second, a multithermal ladder (to 315 and 330 K) from the third; the
device backend, a barostat, an upper wall on d at 1 nm (part of the
Hamiltonian in all three calculations), and `plumm.production`: a staged
launch with a kill and a resume, the doctor at every checkpoint, a manifest.
On a GTX 1650 Ti, all three calculations take an hour and a half (the four
replicas share the GPU at 169 ns/day each).

F(SSIP) − F(CIP), with the basins split at the barrier (CIP 0.20–0.355 nm,
SSIP 0.355–0.62 nm; the r² of the distance included):

| Calculation | ΔF (kJ/mol) | |
|---|---|---|
| Unbiased MD, 4 × 5 ns | −4.5 ± 1.0 | 85 barrier crossings; the runs give −3.4 to −7.8 |
| Umbrella sampling, 27 windows × 0.6 ns, MBAR | −5.55 ± 0.38 | the two halves: −5.92, −5.17 |
| OneOPES, replica 0 (OPES) | −5.19 ± 0.27 | |
| replica 1 (+ OPESExplore) | −5.00 ± 0.39 | |
| replica 2 (+ multithermal to 315 K) | −5.79 ± 0.29 | |
| replica 3 (+ multithermal to 330 K) | −4.99 ± 0.51 | |

Errors are over five blocks (OneOPES, after 0.5 ns) or the runs or halves.
All four replicas agree with each other (no `replica-consistency` finding) and
with both references; the doctor is clean at every checkpoint, and PLUMED
replays every bias of every replica. Replica 0's profile along d is the
unbiased one to 0.44 kJ/mol rms (the umbrella profile to 0.40, both after
aligning the constant, where the unbiased one is below 15 kJ/mol). All three
put the contact minimum at 0.275 nm, the barrier at 0.335–0.355 nm 9.6–9.8
kJ/mol (3.9 kT) above it, and the solvent-shared minimum at 0.505–0.515 nm.

Published profiles of this pair (Fennell et al., J. Phys. Chem. B 113, 6782
(2009); Timko et al., J. Chem. Phys. 132, 114510 (2010)) are for other water
models, ion parameters and cut-offs, and often remove the r² term; they put
the minima near 0.28 and 0.5 nm and the barrier near 0.36 nm, a few kT high,
as here. They are qualitative anchors only: the numbers this validation
tests come from the two references, on exactly the run's Hamiltonian.
