# syntax=docker/dockerfile:1
#
# PLUMM with its CUDA native backend, for GPU jobs in a container (optionally run by Claude Code).
#
#   docker build -t plumm:cuda13.1 .
#   docker build -t plumm:cuda13.1 --build-arg INSTALL_CLAUDE_CODE=0 .   # without Claude Code
#   docker build -t plumm:cuda13.1 --build-arg INSTALL_PREPARE=0 .       # without the plumm.from_pdb dependencies
#   docker run --rm -it --gpus all -v "$PWD/outputs":/workspace/outputs plumm:cuda13.1
#
# The host needs an NVIDIA driver supporting CUDA 13.1 (nvidia-smi reports CUDA >= 13.1) and the NVIDIA Container
# Toolkit, which mounts the driver library into the container at run time. With Docker >= 28, --gpus goes through
# CDI: after installing the toolkit, generate its spec once (sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml).
# Inside, check with: nvidia-smi; python -c "import openmm; print(openmm.Platform.getPlatformByName('CUDA').getName())" The environment is environment.yml's
# (OpenMM 8.6.1 built for CUDA 13.1, Python 3.12), plus the CUDA headers and compilers the native build needs.
# OpenMM compiles its GPU kernels at run time with NVRTC, which the environment provides.
#
# PLUMM is installed (non-editable) from the build context. To work on a checkout instead, mount it and reinstall:
#   docker run --rm -it --gpus all -v "$PWD":/workspace/plumm plumm:cuda13.1 \
#       bash -lc 'cd /workspace/plumm && pip install --no-build-isolation --no-deps -e . && pytest -q'

FROM mambaorg/micromamba:2.0.5

ARG INSTALL_CLAUDE_CODE=1
# MPICH and mpi4py from conda-forge (built against each other) for MPIReplicaExchange: mpirun -np N python ...
ARG INSTALL_MPI=1
# What plumm.from_pdb needs: PDBFixer, openmmforcefields, the OpenFF toolkit with NAGL charges, RDKit and PROPKA.
ARG INSTALL_PREPARE=1
# Activate the base environment (and its compiler activation scripts) in every RUN.
ARG MAMBA_DOCKERFILE_ACTIVATE=1

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git less procps \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /workspace && chown "$MAMBA_USER:$MAMBA_USER" /workspace \
    && echo 'export PATH="/opt/conda/bin:$PATH"' > /etc/profile.d/conda-path.sh  # login shells reset PATH
USER $MAMBA_USER

COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
# Keep environment.yml's CUDA version: unpinned, the build tools pull a newer CUDA whose NVRTC emits PTX that older
# drivers reject (CUDA_ERROR_UNSUPPORTED_PTX_VERSION when OpenMM creates a CUDA Context).
RUN micromamba install -y -n base -f /tmp/environment.yml \
    && micromamba install -y -n base -c conda-forge \
        "cuda-version=$(sed -n 's/^ *- cuda-version=//p' /tmp/environment.yml)" \
        cuda-nvcc cuda-cudart-dev cxx-compiler make \
        $( [ "$INSTALL_CLAUDE_CODE" = 1 ] && echo nodejs=22 ) \
        $( [ "$INSTALL_MPI" = 1 ] && echo mpich "mpi4py>=4" ) \
        $( [ "$INSTALL_PREPARE" = 1 ] && echo pdbfixer openmmforcefields openff-toolkit-base openff-nagl rdkit propka ) \
    && micromamba clean -a -y

COPY --chown=$MAMBA_USER:$MAMBA_USER . /opt/plumm
WORKDIR /opt/plumm
RUN pip install --no-build-isolation --no-deps . -Cbuild-dir=/tmp/plumm-build \
    && rm -rf /tmp/plumm-build \
    && python - <<'EOF'
# Fail the build if the native backend or its CUDA kernels were not built (CMake only warns).
from plumm import native
directory = native._library_directory()
missing = [n for n in ("libPlummNative.so", "libPlummNativeReference.so", "libPlummNativeCUDA.so")
           if not (directory/n).exists()]
assert not missing, f"native libraries missing from {directory}: {missing}"
print("PLUMM native backend:", directory)
EOF

RUN if [ "$INSTALL_CLAUDE_CODE" = 1 ]; then npm install -g @anthropic-ai/claude-code && npm cache clean --force; fi

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1
WORKDIR /workspace
CMD ["/bin/bash"]
