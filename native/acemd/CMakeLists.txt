cmake_minimum_required(VERSION 3.21)
project(PlummAcemd LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
endif()

add_library(plumm_acemd SHARED PlummAcemdBias.cu)
target_include_directories(plumm_acemd PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_compile_options(plumm_acemd PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

set(PLUMM_ACEMD_INSTALL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../src/plumm/_acemd" CACHE PATH
    "Install directory for libplumm_acemd.so")
install(TARGETS plumm_acemd LIBRARY DESTINATION "${PLUMM_ACEMD_INSTALL_DIR}")
