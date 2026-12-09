"""Hamiltonian replica exchange against GROMACS 2024.3 + PLUMED (mdrun -replex -hrex).

Builds alanine dipeptide in water with GROMACS, runs a short 4-replica HREX in
which every replica has its own topology (an extra phi dihedral) and its own
plumed.dat (RESTRAINT on phi, UPPER_WALLS on psi), then replays every exchange
attempt in plumm.ReplicaExchange from GROMACS's frames: delta must match the
logged dE_Term to its printed precision. Needs GMX (patched gmx_mpi, see
scripts/build/build_gromacs_plumed_hrex.sh), PLUMED_KERNEL and mpirun.
"""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(os.getenv("PLUMM_TEST_GROMACS") != "1",
                                reason="Set PLUMM_TEST_GROMACS=1 (and GMX, PLUMED_KERNEL) for the GROMACS oracle")

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"/"validation"))


def test_exchange_attempts_match_gromacs(tmp_path):
    import validate_hrex_gromacs as oracle
    out = tmp_path/"hrex"
    args = SimpleNamespace(output=str(out), replex=50, steps=2000, platform="Reference")
    oracle.prepare(args)
    oracle.run_gromacs(args)
    oracle.compare(args)
    summary = json.loads((out/"compare.json").read_text())["summary"]
    # 39 attempts (steps 50-1950): 20 odd (pairs 0-1, 2-3) and 19 even (1-2), each logged by both replicas.
    assert summary["attempts"] == 59 and summary["gromacs_values"] == 118
    # dE_Term is printed with 4 significant digits (%10.3e) from mixed-precision GROMACS.
    assert summary["max_abs_delta_difference"] < 5e-3
    assert summary["max_probability_difference"] < 5e-3
    low, high = summary["delta_range"]
    assert low < 0 < high and high-low > 1
