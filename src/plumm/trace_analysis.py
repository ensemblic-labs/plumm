"""Attribute Nsight CUDA work to PLUMM host ranges via correlation IDs.

Usage: python -m plumm.trace_analysis trace.sqlite --output summary.json
Export SQLite with ``nsys export --type sqlite trace.nsys-rep`` first.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3


RANGES = ("integration", "cv_read", "cv_derivative_read", "bias_energy_read", "boundary_sync")
COPY_KINDS = {1: "host_to_device", 2: "device_to_host", 8: "device_to_device"}


def summarize(path):
    """Support the Nsight schema that stores driver API events in RUNTIME.

    NVTX ranges must be disjoint. GPU work can finish outside its launching
    host range; correlation IDs preserve that attribution. Sum durations within
    each category only: API and GPU durations can overlap.
    """
    records = defaultdict(lambda: dict(api_calls=Counter(), api_seconds=0.0,
                                      kernels=Counter(), kernel_seconds=0.0, copies={}))
    with sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_RUNTIME", "StringIds",
                    "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY"}
        if not required <= tables or "CUPTI_ACTIVITY_KIND_DRIVER" in tables:
            raise ValueError("Unsupported Nsight schema: expected CUDA API events in RUNTIME only")
        ranges = tuple("plumm."+name for name in RANGES)
        placeholders = ",".join("?" for _ in ranges)
        query = f"""
            SELECT r.rowid AS api_id, r.start, r.end, r.correlationId, r.globalTid,
                   s.value AS api, n.text AS category
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId
            JOIN NVTX_EVENTS n ON n.globalTid=r.globalTid
                AND r.start>=n.start AND r.end<=n.end
            WHERE n.text IN ({placeholders})
        """
        seen, categories = set(), {}
        for row in db.execute(query, ranges):
            if row["api_id"] in seen:
                raise ValueError("Selected NVTX ranges overlap; attribution would double count")
            seen.add(row["api_id"])
            category = row["category"].removeprefix("plumm.")
            record = records[category]
            record["api_calls"][row["api"]] += 1
            record["api_seconds"] += (row["end"]-row["start"])*1e-9
            # Nsight packs the process above the low 24 bits of globalTid/Pid.
            key = (row["globalTid"] >> 24, row["correlationId"])
            if key in categories:
                raise ValueError("Ambiguous CUDA API correlation ID")
            categories[key] = category
        if not seen:
            raise ValueError("No CUDA API events inside the selected PLUMM NVTX ranges")
        for row in db.execute("""SELECT k.*, s.value AS kernel FROM CUPTI_ACTIVITY_KIND_KERNEL k
                                  JOIN StringIds s ON s.id=k.shortName"""):
            category = categories.get((row["globalPid"] >> 24, row["correlationId"]), "unattributed")
            records[category]["kernels"][row["kernel"]] += 1
            records[category]["kernel_seconds"] += (row["end"]-row["start"])*1e-9
        for row in db.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
            category = categories.get((row["globalPid"] >> 24, row["correlationId"]), "unattributed")
            kind = COPY_KINDS.get(row["copyKind"], f"kind_{row['copyKind']}")
            copy = records[category]["copies"].setdefault(kind, dict(calls=0, bytes=0, seconds=0.0))
            copy["calls"] += 1
            copy["bytes"] += row["bytes"]
            copy["seconds"] += (row["end"]-row["start"])*1e-9
    return dict(trace=str(path), attribution="CUDA API correlation ID and process, inside disjoint host NVTX ranges",
                categories=dict(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.trace)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print("| Host range | Kernel launches | Synchronous DtoH calls | DtoD MB |")
    print("| --- | ---: | ---: | ---: |")
    for name, record in result["categories"].items():
        copies = record["copies"].get("device_to_device", {}).get("bytes", 0)/1e6
        sync = record["api_calls"].get("cuMemcpyDtoH_v2", 0)
        print(f"| {name} | {sum(record['kernels'].values())} | {sync} | {copies:.3f} |")


if __name__ == "__main__":
    main()
