import sqlite3

import pytest

from plumm.trace_analysis import summarize


@pytest.fixture
def trace(tmp_path):
    path = tmp_path/"trace.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, globalTid INTEGER, text TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME
                (start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (start INTEGER, end INTEGER, globalPid INTEGER, correlationId INTEGER, shortName INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY
                (start INTEGER, end INTEGER, globalPid INTEGER, correlationId INTEGER, copyKind INTEGER, bytes INTEGER);
            INSERT INTO StringIds VALUES (1, 'cuLaunchKernel'), (2, 'cvKernel'), (3, 'cuMemcpyDtoDAsync_v2');
        """)
        for pid, name in ((1, "integration"), (2, "cv_read")):
            db.execute("INSERT INTO NVTX_EVENTS VALUES (0, 100, ?, ?)",
                       ((pid << 24)+1, "plumm."+name))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (10, 20, ?, 7, 1)", ((pid << 24)+1,))
            # GPU work finishes after its host range. The processes reuse a correlation ID.
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (200, 300, ?, 7, 2)", (pid << 24,))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (30, 40, ?, 8, 3)", ((2 << 24)+1,))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (400, 500, ?, 8, 8, 4096)", (2 << 24,))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (600, 700, ?, 99, 2)", (2 << 24,))
    return path


def test_correlation_attribution_handles_async_work_and_processes(trace):
    categories = summarize(trace)["categories"]
    assert categories["integration"]["kernels"] == {"cvKernel": 1}
    assert categories["cv_read"]["kernels"] == {"cvKernel": 1}
    assert categories["unattributed"]["kernels"] == {"cvKernel": 1}
    assert categories["integration"]["copies"] == {}
    assert categories["cv_read"]["copies"]["device_to_device"] == {
        "calls": 1, "bytes": 4096, "seconds": pytest.approx(1e-7)}
    assert sum(sum(c["kernels"].values()) for c in categories.values()) == 3


def test_overlapping_ranges_fail_instead_of_double_counting(trace):
    with sqlite3.connect(trace) as db:
        db.execute("INSERT INTO NVTX_EVENTS VALUES (0, 100, ?, 'plumm.cv_read')", ((1 << 24)+1,))
    with pytest.raises(ValueError, match="overlap"):
        summarize(trace)


def test_missing_trace_is_not_created(tmp_path):
    path = tmp_path/"missing.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        summarize(path)
    assert not path.exists()
