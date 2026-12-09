#!/usr/bin/env bash
# Build GROMACS 2024.3 patched with PLUMED (runtime mode) for the HREX oracle.
#
#   scripts/build/build_gromacs_plumed_hrex.sh WORKDIR PLUMED_PREFIX [MPI_LINK_DIR]
#
# PLUMED 2.10's patches add mdrun -hrex (Hamiltonian replica exchange with
# PLUMED's partial_tempering and per-replica plumed.dat) only for GROMACS
# 2022.5, 2023.5 and 2024.3; the 2025/2026 patches dropped it. This builds a
# CPU-only MPI GROMACS (2024 predates CUDA 13), linked to PLUMED at runtime:
# set PLUMED_KERNEL=PLUMED_PREFIX/lib/libplumedKernel.so when running. The
# PLUMED must itself be built with MPI. MPI_LINK_DIR optionally holds
# libmpich.so/libmpichcxx.so links for systems whose MPICH ships only
# versioned shared libraries.
set -euo pipefail

work=$(realpath "$1")
plumed_prefix=$(realpath "$2")
mpi_link=${3:-}
version=2024.3
md5=2eb4cd478cc5178fc9f67d66fcf48ed6
source_dir="${work}/gromacs-${version}_plumed"

export PATH="${plumed_prefix}/bin:${PATH}"
mkdir -p "${work}"
cd "${work}"
[ -f "gromacs-${version}.tar.gz" ] || curl -sSLO "https://ftp.gromacs.org/gromacs/gromacs-${version}.tar.gz"
echo "${md5}  gromacs-${version}.tar.gz" | md5sum -c -
if [ ! -d "${source_dir}" ]; then
    mkdir "${source_dir}"
    tar -xzf "gromacs-${version}.tar.gz" -C "${source_dir}" --strip-components=1
    (cd "${source_dir}" && plumed patch -p -e "gromacs-${version}" -m runtime)
fi

if [ -n "${mpi_link}" ]; then
    export CMAKE_PREFIX_PATH="${mpi_link}"
    export CMAKE_LIBRARY_PATH="${mpi_link}/lib"
    export LDFLAGS="-L${mpi_link}/lib"
fi
cmake -S "${source_dir}" -B "${source_dir}/build" \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
    -DMPI_C_COMPILER=mpicc -DMPI_CXX_COMPILER=mpicxx \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${source_dir}/install" \
    -DGMX_BUILD_OWN_FFTW=ON -DGMX_GPU=OFF \
    -DGMX_MPI=ON -DGMX_THREAD_MPI=OFF -DGMX_OPENMP=ON \
    -DGMXAPI=OFF -DGMX_INSTALL_NBLIB_API=OFF  # Not needed; their links pull a static MPICH on some systems.
cmake --build "${source_dir}/build" --parallel "$(nproc)"
cmake --install "${source_dir}/build"
echo "Run with: PLUMED_KERNEL=${plumed_prefix}/lib/libplumedKernel.so ${source_dir}/install/bin/gmx_mpi mdrun -hrex ..."
