# AGENTS.md

Guidance for coding agents and contributors working in this repository.

## Setup

```bash
conda env create -f environment.yml && conda activate plumm
git lfs install && git lfs pull
pip install --no-build-isolation -e .   # builds the native CUDA/CPU backend
```

Rebuild after any change under `native/`. A stale `src/plumm/_native` from an earlier build shadows the one pip
builds; delete it if behaviour does not match the source.

## Tests

```bash
pytest -q                                                          # CPU; GPU, native and PLUMED tests skip
PLUMM_TEST_CUDA=1 PLUMM_TEST_NATIVE=1 PLUMM_TEST_PLUMED=1 pytest -q   # require them instead
```

A feature is finished when it has tests and, where PLUMED implements the same thing, agrees with PLUMED (energies,
forces, CVs, `COLVAR`/`HILLS`/`KERNELS` output) to stated tolerances. If PLUMM deviates from PLUMED on purpose,
document the reason.

## Conventions

- Inputs and outputs follow PLUMED's conventions and units. Keep file formats readable by PLUMED's own tools.
- Anything that changes the meaning of a checkpoint or grid must break loudly, never silently.
- MPI: set GPU and CUDA MPS environment variables before importing `mpi4py` (MPICH initialises CUDA on import).
- Keep the Python (Reference) and native (device) paths in agreement; test both.

## Documentation and code style

The repository reads as finished reference material, not a development log:

- No dates, version histories, commit hashes, "now/previously/fixed/new" wording, before/after comparisons, or
  accounts of how something was found or built.
- Describe what the code does and how to use it. State measured numbers with the hardware and settings they came from.
- Reference only files that exist in the repository.
- Update the relevant page in `docs/` in the same change as the code.

## Commits

Commits written with a coding agent end with a co-author line naming the agent and model, for example:

```
Co-Authored-By: <agent and model name> <agent contact address>
```

## Scope

- Do not commit one-off benchmark, validation or plotting scripts, or their outputs.
- Do not commit credentials, API keys or machine-specific paths.
- Large structures and topologies go through Git LFS (see `.gitattributes`).
