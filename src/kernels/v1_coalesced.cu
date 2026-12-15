#include "gemm.h"
#include "utils.h"

#include <cuda_runtime.h>

namespace {

constexpr int block_side = 16;

__global__ void coalesced_gemm_kernel(Shape shape, const float* a, const float* b, float* c) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= shape.m || col >= shape.n) {
        return;
    }

    const std::size_t a_offset = static_cast<std::size_t>(row) * shape.k;
    float sum = 0.0f;
    for (int k = 0; k < shape.k; ++k) {
        sum = fmaf(a[a_offset + k], b[static_cast<std::size_t>(k) * shape.n + col], sum);
    }
    c[static_cast<std::size_t>(row) * shape.n + col] = sum;
}

}  // namespace

void launch_coalesced(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream) {
    const dim3 block(block_side, block_side);
    const dim3 grid(1 + (shape.n - 1) / block_side, 1 + (shape.m - 1) / block_side);
    coalesced_gemm_kernel<<<grid, block, 0, stream>>>(shape, a, b, c);
    check(cudaGetLastError(), "launch coalesced GEMM");
}
