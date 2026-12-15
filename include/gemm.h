#pragma once

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

struct Shape {
    int m;
    int n;
    int k;
};

enum class InputType { fp32, fp16, bf16 };

// A, B and C are contiguous row-major matrices on the device.
void launch_naive(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream);
void launch_coalesced(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream);
void launch_tiled(Shape shape, const float* a, const float* b, float* c, int tile, cudaStream_t stream);
void launch_register_tiled(Shape shape, const float* a, const float* b, float* c, int thread_rows,
                           cudaStream_t stream);
void launch_vectorized(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream);
void launch_double_buffered(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream);
void launch_async_serial(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream);
void launch_wmma(Shape shape, const void* a, const void* b, float* c, InputType input_type, cudaStream_t stream);
void launch_vectorized_fused(Shape shape, const float* a, const float* b, const float* bias, float* c,
                              cudaStream_t stream);
void launch_separate_epilogue(Shape shape, const float* a, const float* b, const float* bias, float* c,
                              cudaStream_t stream);
void launch_cublas(Shape shape, const float* a, const float* b, float* c, cublasHandle_t handle);
void launch_cublas_mixed(Shape shape, const void* a, const void* b, float* c, InputType input_type,
                         cublasHandle_t handle);
