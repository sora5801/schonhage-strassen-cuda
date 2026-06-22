# ===========================================================================
#  CMakeLists.txt
# ===========================================================================
#  Cross-platform build for schonhage-strassen-cuda. This is an alternative to
#  the Visual Studio solution in vs/ and the nvcc scripts in scripts/. It builds
#  the same three things:
#       ssa_core   - a static library with the NTT + SSA implementation
#       ssa_demo   - the guided demonstration executable
#       ssa_tests  - the correctness test suite (registered with CTest)
#
#  Typical use (from the repository root):
#       cmake -S . -B build-cmake -DCMAKE_CUDA_ARCHITECTURES=75
#       cmake --build build-cmake --config Release
#       ctest --test-dir build-cmake -C Release
#
#  CMAKE_CUDA_ARCHITECTURES selects the GPU target; 75 is the RTX 2080 (Turing).
# ===========================================================================
cmake_minimum_required(VERSION 3.24)

project(schonhage_strassen_cuda
        VERSION 1.0
        DESCRIPTION "Schoenhage-Strassen and NTT big-integer multiplication on CUDA"
        LANGUAGES CXX CUDA)

# Language standards: C++17 for both the host and the CUDA compiler.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default GPU architecture if the user did not pass one. 75 = Turing (RTX 20xx).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

# ---- The reusable core (NTT + SSA + BigInt). --------------------------------
# Mixed CUDA (.cu) and C++ (.cpp); CMake compiles each with the right compiler.
add_library(ssa_core STATIC
    src/ntt/ntt.cu
    src/ntt/ntt_multiply.cu
    src/ssa/ssa_multiply.cu
    src/util/ssa_bigint.cpp)
target_include_directories(ssa_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---- The demo executable. ---------------------------------------------------
add_executable(ssa_demo demo/demo.cu)
target_link_libraries(ssa_demo PRIVATE ssa_core)

# ---- The test executable + CTest registration. ------------------------------
add_executable(ssa_tests tests/tests.cu)
target_link_libraries(ssa_tests PRIVATE ssa_core)

enable_testing()
add_test(NAME ssa_tests COMMAND ssa_tests)
