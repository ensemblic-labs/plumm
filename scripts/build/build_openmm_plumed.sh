#!/usr/bin/env bash
# Build openmm-plumed (the PLUMED reference in docs/validation.md) against an
# existing PLUMED installation, for the active Python environment's OpenMM.
#
#   scripts/build/build_openmm_plumed.sh WORKDIR PLUMED_PREFIX [TAG]
#
# Then, to use the plugin:
#   export PYTHONPATH=WORKDIR/install/python
#   export LD_LIBRARY_PATH=WORKDIR/install/lib:PLUMED_PREFIX/lib:$LD_LIBRARY_PATH
#   export PLUMED_KERNEL=PLUMED_PREFIX/lib/libplumedKernel.so
set -euo pipefail
work=$(realpath -m "$1")
plumed=$(realpath "$2")
tag=${3:-v2.1}
prefix=$(python -c "import openmm.version as v, os; print(os.path.dirname(os.path.normpath(v.openmm_library_path)))")
mkdir -p "$work"
cd "$work"
[ -d openmm-plumed ] || git clone -q https://github.com/openmm/openmm-plumed.git
git -C openmm-plumed checkout -q "$tag"
# v2.1 declares an old CMake minimum that current CMake rejects without a policy floor.
cmake -S openmm-plumed -B build -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
    -DOPENMM_DIR="$prefix" -DPLUMED_LIBRARY_DIR="$plumed/lib" -DPLUMED_INCLUDE_DIR="$plumed/include/plumed" \
    -DCMAKE_INSTALL_PREFIX="$work/install" -DPYTHON_EXECUTABLE="$(command -v python)" \
    -DSWIG_EXECUTABLE="$(command -v swig)" > cmake.log
cmake --build build -j"$(nproc)" > build.log
cmake --install build > install.log
# The Python wrapper target does not generate its SWIG source; generate it and install the module directly.
cd build/python
swig -python -c++ -o PlumedPluginWrapper.cpp -I"$prefix/include" "$work/openmm-plumed/python/plumedplugin.i"
pip install -q --no-deps --no-build-isolation --target "$work/install/python" .
echo "openmm-plumed $tag installed in $work/install"
