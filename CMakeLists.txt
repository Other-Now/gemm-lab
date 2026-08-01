cmake_minimum_required(VERSION 3.20)
project(gemm_bench CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(gemm_bench bench/main.cpp src/gemm.cpp)
target_include_directories(gemm_bench PRIVATE include)

# Stretch: mini autograd framework built on gemm::mm.
add_executable(autograd_demo autograd/demo.cpp src/gemm.cpp)
target_include_directories(autograd_demo PRIVATE include autograd)

# --- Optimization / ISA flags (per compiler) --------------------------------
if(MSVC)
    target_compile_options(gemm_bench PRIVATE /O2 /arch:AVX2 /fp:fast)
else()
    target_compile_options(gemm_bench PRIVATE -O3 -funroll-loops)
    # Tune to the build host. Apple/ARM clang wants -mcpu=native; x86 wants
    # -march=native. Probe which the compiler accepts.
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
    check_cxx_compiler_flag("-mcpu=native"  HAS_MCPU_NATIVE)
    if(APPLE AND HAS_MCPU_NATIVE)
        target_compile_options(gemm_bench PRIVATE -mcpu=native)
    elseif(HAS_MARCH_NATIVE)
        target_compile_options(gemm_bench PRIVATE -march=native)
    elseif(HAS_MCPU_NATIVE)
        target_compile_options(gemm_bench PRIVATE -mcpu=native)
    endif()
endif()

# --- Threads ----------------------------------------------------------------
find_package(Threads REQUIRED)
target_link_libraries(gemm_bench PRIVATE Threads::Threads)

# --- Optional BLAS baseline -------------------------------------------------
if(APPLE)
    find_library(ACCELERATE_LIB Accelerate)
    if(ACCELERATE_LIB)
        target_compile_definitions(gemm_bench PRIVATE GEMM_USE_ACCELERATE ACCELERATE_NEW_LAPACK)
        target_link_libraries(gemm_bench PRIVATE ${ACCELERATE_LIB})
        message(STATUS "BLAS baseline: Apple Accelerate")
    endif()
else()
    # Elsewhere: use OpenBLAS if the system provides it, otherwise skip the
    # baseline (the staged kernels still build and benchmark fine).
    find_package(BLAS QUIET)
    find_path(CBLAS_INCLUDE_DIR cblas.h
        PATHS /usr/include /usr/local/include /opt/homebrew/include
              /usr/include/openblas /usr/local/opt/openblas/include)
    if(BLAS_FOUND AND CBLAS_INCLUDE_DIR)
        target_compile_definitions(gemm_bench PRIVATE GEMM_USE_CBLAS)
        target_include_directories(gemm_bench PRIVATE ${CBLAS_INCLUDE_DIR})
        target_link_libraries(gemm_bench PRIVATE ${BLAS_LIBRARIES})
        message(STATUS "BLAS baseline: ${BLAS_LIBRARIES}")
    else()
        message(STATUS "BLAS baseline: none found (kernels still benchmark)")
    endif()
endif()
