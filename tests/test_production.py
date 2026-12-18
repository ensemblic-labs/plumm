"""plumm.production: the production loop under mpirun with two ranks (tests/mpi/production_worker.py), and the
record of the code that wrote a run."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from plumm import production, provenance
from plumm.doctor import Doctor, check_run
from plumm.provenance import Fix, KnownBadCodeError, code_identity, missing_fixes
from test_mpi import _mpi_problem, mpirun as _hrex_mpirun  # noqa: F401
from test_self_checks import build

WORKER = Path(__file__).parent/"mpi"/"production_worker.py"
OUTPUTS = ("EXCHANGES", "REPLICA_INDEX", "0/KERNELS", "1/KERNELS", "0/COLVAR", "1/COLVAR", "trajectory-0.xtc",
           "trajectory-1.xtc")


RELEASED_FIXES = provenance.FIXES
# A result-affecting fix for these tests; the workers register the same one (tests/mpi/production_worker.py).
TEST_FIX = Fix("example-fix", "0.0.0", "an example result-affecting fix")


@pytest.fixture(autouse=True)
def fixes(monkeypatch):
    monkeypatch.setattr(provenance, "FIXES", (TEST_FIX,))
    return (TEST_FIX,)


@pytest.fixture
def mpirun(_hrex_mpirun):  # noqa: F811
    def run(*args):
        result = subprocess.run([shutil.which("mpirun"), "-np", "2", sys.executable, str(WORKER), *map(str, args)],
                                capture_output=True, text=True, timeout=600)
        assert result.returncode == 0 and f"PASS {args[0]}" in result.stdout, result.stdout+result.stderr
        return result.stdout
    return run


def segments(directory):
    return [(s["start_step"], s["end_step"]) for s in production.read_manifest(directory)["segments"]]


def test_a_killed_and_resumed_run_is_the_uninterrupted_one(mpirun, tmp_path):
    """rehearse (a checkpoint, 50 steps more, the replicas dropped, a resume in new Contexts) writes the files of
    a run that was never interrupted, byte for byte, and records both launches."""
    mpirun("straight", tmp_path/"straight")
    mpirun("staged", tmp_path/"staged")
    for name in OUTPUTS:
        assert (tmp_path/"staged"/name).read_bytes() == (tmp_path/"straight"/name).read_bytes(), name
    assert segments(tmp_path/"straight") == [(0, 300)]
    assert segments(tmp_path/"staged") == [(0, 100), (100, 300)]
    code = production.read_manifest(tmp_path/"staged")["segments"][0]["code"]
    assert code["fixes"] == ["example-fix"] and code["version"] == code_identity()["version"]


def test_a_run_extends_in_a_new_launch(mpirun, tmp_path):
    mpirun("extend", tmp_path/"whole", 500)
    mpirun("extend", tmp_path/"parts", 200)
    mpirun("extend", tmp_path/"parts", 500)
    for name in OUTPUTS:
        assert (tmp_path/"parts"/name).read_bytes() == (tmp_path/"whole"/name).read_bytes(), name
    assert segments(tmp_path/"parts") == [(0, 200), (200, 500)]
    assert production.known_bad(tmp_path/"parts") == []


def test_data_from_code_without_a_fix_is_not_extended(mpirun, tmp_path):
    """A directory whose manifest lacks a fix, or which has no manifest, resumes only when the fixes are accepted."""
    base = tmp_path/"run"
    mpirun("extend", base, 200)
    manifest = production.read_manifest(base)
    manifest["segments"][0]["code"]["fixes"].remove("example-fix")
    (base/"manifest.json").write_text(json.dumps(manifest))
    assert [fix.name for fix in production.known_bad(base)] == ["example-fix"]
    finding, = check_run(base).errors
    assert finding.check == "known-bad-code" and "steps 0-200" in finding.message and "PLUMM 0.0.0" in finding.message
    output = mpirun("refuse", base)
    assert output.count("KnownBadCodeError") == 2 and "example-fix (PLUMM 0.0.0)" in output
    (base/"manifest.json").unlink()
    assert production.known_bad(base) == [TEST_FIX]
    assert mpirun("refuse", base).count("KnownBadCodeError") == 2
    mpirun("accept", base, 300)
    assert segments(base) == [(200, 300)]  # what the manifest knows of; the accepted part has no record


def test_a_resume_keeps_the_settings(mpirun, tmp_path):
    mpirun("extend", tmp_path/"run", 200)
    assert mpirun("settings", tmp_path/"run").count("ValueError") == 2


def test_the_doctor_stops_the_run_at_the_checkpoint(mpirun, tmp_path):
    """A bias that deposits twice at step 150 stops every rank at the checkpoint of step 200, 200 steps before
    the end; the directory then does not resume."""
    base = tmp_path/"run"
    output = mpirun("corrupt", base)
    assert output.count("stopped") == 2 and "a step processed twice" in output
    assert segments(base) == [(0, 200)]
    assert mpirun("broken", base).count("RunCheckError") == 2


class Alone:
    """An MPI communicator of one rank, for what run() decides before it integrates."""

    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def bcast(self, value, root=0):
        return value


def test_a_directory_without_a_checkpoint_is_not_reused(tmp_path):
    (tmp_path/"EXCHANGES").write_text("#! FIELDS time step\n")
    options = dict(steps=100, checkpoint_interval=50, temperature=300, exchange_interval=10, seed=1, comm=Alone())
    with pytest.raises(FileExistsError, match="without a complete checkpoint"):
        production.run(None, tmp_path, **options)
    with pytest.raises(ValueError, match="steps must be a positive integer"):
        production.run(None, tmp_path/"new", **dict(options, steps=0))
    with pytest.raises(ValueError, match="trajectory_interval"):
        production.run(None, tmp_path/"new", **dict(options, trajectory_interval=True))


def test_code_identity_names_the_fixes():
    identity = code_identity()
    assert identity["fixes"] == ["example-fix"]
    assert missing_fixes(identity) == [] and missing_fixes(None) == [TEST_FIX]
    assert missing_fixes(dict(identity, fixes=[])) == [TEST_FIX]
    assert "example-fix (PLUMM 0.0.0)" in str(KnownBadCodeError("run", [TEST_FIX]))
    if identity["commit"] is not None:
        assert len(identity["commit"]) == 40 and identity["modified"] in (True, False)


def test_the_released_fixes_have_distinct_names():
    assert len({fix.name for fix in RELEASED_FIXES}) == len(RELEASED_FIXES)


def test_the_doctor_follows_a_directory_from_its_start(tmp_path):
    """A Doctor made before the run has written anything finds the tables (and replica directories) made later."""
    (tmp_path/"run").mkdir()
    doctor = Doctor(tmp_path/"run")
    sim, bias = build("opes", tmp_path/"run"/"0")
    bias.step(sim, 40)
    report = doctor.update()
    assert report.ok and sorted(report.summary["tables"]) == ["0/COLVAR", "0/KERNELS"]
    bias.close()
