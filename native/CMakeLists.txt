cmake_minimum_required(VERSION 3.21)
project(PlummNative LANGUAGES CXX)
if(POLICY CMP0177)
    cmake_policy(SET CMP0177 NEW)
endif()

# The optional compiled backend. Built by `pip install` through scikit-build-core
# (see pyproject.toml), or directly with CMake, which installs into
# src/plumm/_native for development. OpenMM is located from the Python that
# will import it; the build is skipped with a warning if OpenMM is not found.
option(PLUMM_NATIVE "Build the compiled CV/bias backend" ON)
option(PLUMM_BUILD_CUDA "Build the CUDA kernels (needs the CUDA toolkit headers)" ON)
if(SKBUILD)
    set(PLUMM_DEFAULT_INSTALL_DIR "plumm/_native")
else()
    set(PLUMM_DEFAULT_INSTALL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src/plumm/_native")
endif()
# STRING, not PATH: a relative destination must stay relative to the install prefix (the wheel).
set(PLUMM_NATIVE_INSTALL_DIR "${PLUMM_DEFAULT_INSTALL_DIR}" CACHE STRING "Install location of the native libraries")

if(NOT PLUMM_NATIVE)
    message(STATUS "PLUMM native backend disabled (PLUMM_NATIVE=OFF)")
    return()
endif()

if(NOT OPENMM_DIR)
    # The interpreter that will import plumm: scikit-build-core's, else the first on PATH.
    if(DEFINED Python_EXECUTABLE)
        set(PLUMM_PYTHON "${Python_EXECUTABLE}")
    elseif(DEFINED Python3_EXECUTABLE)
        set(PLUMM_PYTHON "${Python3_EXECUTABLE}")
    else()
        find_program(PLUMM_PYTHON NAMES python python3 NO_CACHE)
    endif()
    if(PLUMM_PYTHON)
        execute_process(COMMAND "${PLUMM_PYTHON}" -c
            "import os, openmm.version as v; print(os.path.dirname(os.path.normpath(v.openmm_library_path)))"
            OUTPUT_VARIABLE OPENMM_FROM_PYTHON OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE OPENMM_PYTHON_RESULT
            ERROR_QUIET)
        if(OPENMM_PYTHON_RESULT EQUAL 0)
            set(OPENMM_DIR "${OPENMM_FROM_PYTHON}")
        endif()
    endif()
    if(NOT OPENMM_DIR AND DEFINED ENV{CONDA_PREFIX})
        set(OPENMM_DIR "$ENV{CONDA_PREFIX}")
    endif()
endif()
find_path(OPENMM_INCLUDE OpenMM.h PATHS "${OPENMM_DIR}/include" NO_DEFAULT_PATH NO_CACHE)
find_library(OPENMM_LIB OpenMM PATHS "${OPENMM_DIR}/lib" NO_DEFAULT_PATH NO_CACHE)
if(NOT OPENMM_INCLUDE OR NOT OPENMM_LIB)
    message(WARNING "OpenMM headers/library not found (OPENMM_DIR='${OPENMM_DIR}'); skipping the PLUMM native "
                    "backend. Build in the environment that provides OpenMM, e.g. "
                    "`pip install --no-build-isolation .`, or pass -DOPENMM_DIR=...")
    return()
endif()
message(STATUS "PLUMM native backend: OpenMM at ${OPENMM_DIR}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
# Libraries find each other next to themselves and OpenMM at its build-time prefix.
set(INSTALL_RPATH "$ORIGIN;${OPENMM_DIR}/lib")
set(CMAKE_BUILD_RPATH "${INSTALL_RPATH}")
set(CMAKE_INSTALL_RPATH "${INSTALL_RPATH}")

add_library(PlummNative SHARED src/PlummCVBias.cpp src/PlummCVBiasProxy.cpp src/PlummCAPI.cpp
            src/PlummExpandedEnergy.cpp)
target_include_directories(PlummNative PUBLIC include "${OPENMM_INCLUDE}")
target_link_libraries(PlummNative PUBLIC "${OPENMM_LIB}")

add_library(PlummNativeReference SHARED platforms/reference/ReferencePlummCVBiasKernels.cpp)
target_include_directories(PlummNativeReference PRIVATE "${OPENMM_INCLUDE}/openmm/reference")
target_link_libraries(PlummNativeReference PRIVATE PlummNative)
set(PLUMM_TARGETS PlummNative PlummNativeReference)

if(PLUMM_BUILD_CUDA)
    find_package(CUDAToolkit)
    find_library(OPENMM_CUDA_LIB OpenMMCUDA PATHS "${OPENMM_DIR}/lib" NO_DEFAULT_PATH NO_CACHE)
    if(CUDAToolkit_FOUND AND OPENMM_CUDA_LIB)
        add_library(PlummNativeCUDA SHARED platforms/common/CommonPlummCVBiasKernels.cpp
                    platforms/common/CommonPlummExpandedKernel.cpp platforms/cuda/CudaPlummCVBiasKernelFactory.cpp)
        target_include_directories(PlummNativeCUDA PRIVATE platforms/common "${OPENMM_INCLUDE}/openmm/cuda"
                                   "${OPENMM_INCLUDE}/openmm/common" ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(PlummNativeCUDA PRIVATE PlummNative "${OPENMM_CUDA_LIB}")
        # The side queue's priority stream (cuStreamCreateWithPriority); without the driver's stub library the
        # symbols resolve at load time through OpenMMCUDA, which links the driver.
        if(TARGET CUDA::cuda_driver)
            target_link_libraries(PlummNativeCUDA PRIVATE CUDA::cuda_driver)
        endif()
        # OpenMM's CudaContext.h uses vector types deprecated by newer CUDA headers.
        target_compile_options(PlummNativeCUDA PRIVATE -Wno-deprecated-declarations)
        list(APPEND PLUMM_TARGETS PlummNativeCUDA)
    else()
        message(WARNING "CUDA toolkit headers or OpenMM's CUDA platform not found; building Reference/CPU "
                        "kernels only (set CUDAToolkit_ROOT, or PLUMM_BUILD_CUDA=OFF to silence)")
    endif()
endif()

install(TARGETS ${PLUMM_TARGETS} LIBRARY DESTINATION "${PLUMM_NATIVE_INSTALL_DIR}")
