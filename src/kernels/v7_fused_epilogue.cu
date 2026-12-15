#include "epilogue.cuh"
#include "gemm.h"
#include "utils.h"

#include <algorithm>

namespace {

constexpr int threads = 256;

__global__ void bias_kernel(float* c, const float* bias, int columns, std::size_t count) {
    for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += gridDim.x * blockDim.x) {
        c[index] += bias[index % columns];
    }
}

__global__ void silu_kernel(float* c, std::size_t count) {
    for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += gridDim.x * blockDim.x) {
        c[index] = silu(c[index]);
    }
}

}  // namespace

void launch_separate_epilogue(Shape shape, const float* a, const float* b, const float* bias, float* c,
                              cudaStream_t stream) {
    launch_vectorized(shape, a, b, c, stream);
    const std::size_t count = elements(shape.m, shape.n);
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / threads, 65535));
    bias_kernel<<<blocks, threads, 0, stream>>>(c, bias, shape.n, count);
    check(cudaGetLastError(), "launch bias epilogue");
    silu_kernel<<<blocks, threads, 0, stream>>>(c, count);
    check(cudaGetLastError(), "launch SiLU epilogue");
}
