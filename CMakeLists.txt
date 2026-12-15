cmake_minimum_required(VERSION 3.22)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architecture for the measured RTX 5070 Laptop")
endif()

project(CUDA_GEMM_Optimization LANGUAGES CXX CUDA)

find_package(CUDAToolkit 12.8 REQUIRED)
include(CTest)

add_library(gemm STATIC
    src/kernels/v0_naive.cu
    src/kernels/v1_coalesced.cu
    src/kernels/v2_shared_memory.cu
    src/kernels/v3_register_tiling.cu
    src/kernels/v4_vectorized.cu
    src/kernels/v5_double_buffer.cu
    src/kernels/v6_tensor_core.cu
    src/kernels/v7_fused_epilogue.cu
    src/cublas_baseline.cu
    src/reference.cpp
    src/benchmark.cu
)
target_include_directories(gemm PUBLIC include)
target_compile_features(gemm PUBLIC cxx_std_17 cuda_std_17)
target_compile_options(gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(gemm PUBLIC CUDA::cudart CUDA::cublas)

add_executable(gemm_bench src/main.cpp)
target_link_libraries(gemm_bench PRIVATE gemm)

if(BUILD_TESTING)
    add_executable(correctness_test tests/correctness_test.cpp)
    target_link_libraries(correctness_test PRIVATE gemm)
    add_test(NAME gemm_correctness COMMAND correctness_test)
endif()
