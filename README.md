<p align="center"><img src="docs/figures/logo.png" alt="PLUMM" width="280"></p>

# PLUMM

Enhanced sampling for [OpenMM](https://openmm.org), built from OpenMM's own forces and a compiled CUDA plugin.
Collective variables come from [CVPack](https://github.com/RedesignScience/cvpack); inputs and outputs follow
[PLUMED](https://www.plumed.org)'s conventions, without PLUMED at run time.

- **Biases:** OPES (`OPES_METAD`, `OPES_METAD_EXPLORE`, `OPES_EXPANDED` multithermal), well-tempered and standard
  metadynamics, extended-system ABF with CZAR, restraints, walls and steered restraints. Several can act on one
  simulation together.
- **Sampling schemes:** multiple walkers sharing one bias, Hamiltonian replica exchange (in one process, or one MPI
  rank per replica), and OneOPES.
- **Collective variables:** any CVPack CV, plus PLUMED-style RMSD, coordination numbers, contact maps and CVs in a
  fitted frame.
- **Inputs:** GROMACS and Amber files, a bare PDB (with SDF ligands), and PLUMED input files.
- **On the GPU:** the compiled backend keeps CVs, the bias, its forces and kernel deposition on the device.
- **Analysis:** reweighting, umbrella sampling (MBAR, WHAM) and free-energy surfaces, PLUMED-format `COLVAR`, `HILLS`
  and `KERNELS` tables, exact restarts, and a checker for finished runs.

Forces and energies are checked against PLUMED, and free energies against published references
([validation](docs/validation.md)).

## Install

```bash
git lfs install && git lfs pull        # structures and topologies are stored with Git LFS
conda env create -f environment.yml    # OpenMM 8.6.1, CUDA 13.1, CVPack
conda activate plumm
pip install --no-build-isolation -e .  # also builds the native CUDA/CPU backend
```

Or in a container: `docker build -t plumm .` (see the [Dockerfile](Dockerfile) for GPU hosts). Without the CUDA
toolkit, only the CPU kernels are built; see [the native backend](docs/native.md#build).
[`Dockerfile.cupotential`](Dockerfile.cupotential) adds NVIDIA cuPotential's OpenMM plugin; see
[the native backend](docs/native.md#with-nvidia-cupotential).

## Quick start

```python
import cvpack, plumm
from openmm import LangevinMiddleIntegrator, app, unit

topology, system, positions = ...         # any OpenMM system, e.g. from plumm.from_gromacs(...)
phi = plumm.Variable(cvpack.Torsion(4, 6, 8, 14, name="phi"), sigma=0.35, minimum=-3.1416, maximum=3.1416,
                     grid_points=129)
bias = plumm.OPES(system, [phi], temperature=300, barrier=40, pace=500, output_dir="opes")  # before the Simulation
simulation = app.Simulation(topology, system, LangevinMiddleIntegrator(300, 1, 0.004))
simulation.context.setPositions(positions)
bias.step(simulation, 500_000)            # writes opes/COLVAR and opes/KERNELS
```

## Examples

Each directory in [`examples/`](examples/README.md) is a complete run with its own input files:

| Example | Shows |
| --- | --- |
| [`opes_python`](examples/opes_python) | OPES from Python, then a reweighted free energy |
| [`gromacs_plumed`](examples/gromacs_plumed) | GROMACS `top`/`gro`/`mdp` files with a `plumed.dat`, translated and run in OpenMM |
| [`amber_umbrella`](examples/amber_umbrella) | Amber `prmtop`/`inpcrd`, umbrella windows, MBAR |
| [`pdb_to_opes`](examples/pdb_to_opes) | A bare PDB prepared, solvated and biased |
| [`replica_exchange`](examples/replica_exchange) | A OneOPES replica-exchange ladder |
| [`eabf`](examples/eabf) | Extended-system ABF with the CZAR estimator |

## Command line

```bash
plumm run --system alanine --method opes --steps 500000 --output out   # built-in test systems
plumm reweight --colvar out/COLVAR --cvs phi --grid-min -3.141592653589793 --grid-max 3.141592653589793 \
  --bins 36 --output fes
plumm umbrella --cvs phi --window w00/COLVAR -3.14 300 ... --output umbrella
plumm check out                                                        # consistency checks of a finished run
```

## Documentation

- [User guide](docs/guide.md): the Python API, output files, restarts and limits
- Methods: [OPES](docs/opes.md), [stacked and multithermal OPES](docs/expanded.md), [eABF](docs/abf.md),
  [restraints and umbrella sampling](docs/restraints.md), [multiple walkers](docs/walkers.md),
  [replica exchange](docs/replica_exchange.md)
- CVs: [RMSD](docs/rmsd.md), [coordination and contact maps](docs/switching.md), [fitted frames](docs/frame.md)
- Inputs: [GROMACS, Amber and PLUMED files](docs/inputs.md), [from a PDB](docs/prepare.md)
- Analysis: [reweighting](docs/reweighting.md), [checking a run](docs/reliability.md)
- Performance: [the native backend](docs/native.md), [benchmarks](docs/performance.md)
- [Validation](docs/validation.md) and [provenance of the test inputs](docs/provenance.md)

## Tests

```bash
pytest -q                                   # CPU; GPU and PLUMED tests skip when unavailable
PLUMM_TEST_CUDA=1 PLUMM_TEST_PLUMED=1 pytest -q   # require them instead
```

## Citation

If you use PLUMM, please cite:

> D. Lukauskis, PLUMM: GPU-resident enhanced sampling for OpenMM with PLUMED-compatible inputs and outputs, *ChemRxiv*, 2026. https://doi.org/10.26434/chemrxiv.15013706/v1

The inputs, outputs and analysis for the preprint are on Zenodo: https://doi.org/10.5281/zenodo.25010420

## Authors

PLUMM is developed by Dominykas Lukauskis at Ensemblic Labs.

## License

MIT; see [LICENSE](LICENSE).
