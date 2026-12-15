#include "gemm.h"
#include "utils.h"

void launch_cublas(Shape shape, const float* a, const float* b, float* c, cublasHandle_t handle) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // Interpret row-major C as column-major C^T and compute B^T A^T in place.
    check(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, shape.n, shape.m, shape.k,
                       &alpha, b, CUDA_R_32F, shape.n, a, CUDA_R_32F, shape.k,
                       &beta, c, CUDA_R_32F, shape.n, CUBLAS_COMPUTE_32F_PEDANTIC,
                       CUBLAS_GEMM_DEFAULT),
          "cublasGemmEx (FP32 pedantic)");
}

void launch_cublas_mixed(Shape shape, const void* a, const void* b, float* c, InputType input_type,
                         cublasHandle_t handle) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType dtype = input_type == InputType::fp16 ? CUDA_R_16F : CUDA_R_16BF;
    check(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, shape.n, shape.m, shape.k,
                       &alpha, b, dtype, shape.n, a, dtype, shape.k, &beta, c, CUDA_R_32F, shape.n,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
          "cublasGemmEx (16-bit inputs and FP32 accumulation)");
}
