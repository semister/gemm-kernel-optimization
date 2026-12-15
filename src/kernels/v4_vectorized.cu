#include "epilogue.cuh"
#include "register_tile.cuh"
#include "utils.h"

namespace {

using namespace register_tile;

template <bool FuseBiasSilu>
__global__ void vectorized_gemm_kernel(Shape shape, const float* a, const float* b, const float* bias, float* c) {
    __shared__ SharedTile<4> tile;
    const int block_row = blockIdx.y * tile.rows;
    const int block_col = blockIdx.x * block_columns;
    const int row = threadIdx.y * 4;
    const int col = threadIdx.x * thread_columns;
    const int thread = threadIdx.y * block_side + threadIdx.x;
    float sums[4][thread_columns] = {};

    for (int block_k = 0; block_k < 1 + (shape.k - 1) / depth; ++block_k) {
        load_vectorized(tile, shape, a, b, block_row, block_col, block_k * depth, thread);
        __syncthreads();
        multiply(tile, sums, row, col);
        __syncthreads();
    }
    if constexpr (FuseBiasSilu) {
        #pragma unroll
        for (int j = 0; j < thread_columns; ++j) {
            const int global_col = block_col + col + j;
            if (global_col < shape.n) {
                const float column_bias = bias[global_col];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (block_row + row + i < shape.m) {
                        sums[i][j] = silu(sums[i][j] + column_bias);
                    }
                }
            }
        }
    }
    store_vectorized(shape, c, sums, block_row + row, block_col + col);
}

}  // namespace

void launch_vectorized(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream) {
    const dim3 block(block_side, block_side);
    vectorized_gemm_kernel<false><<<grid_for<4>(shape), block, 0, stream>>>(shape, a, b, nullptr, c);
    check(cudaGetLastError(), "launch vectorized GEMM");
}

void launch_vectorized_fused(Shape shape, const float* a, const float* b, const float* bias, float* c,
                              cudaStream_t stream) {
    const dim3 block(block_side, block_side);
    vectorized_gemm_kernel<true><<<grid_for<4>(shape), block, 0, stream>>>(shape, a, b, bias, c);
    check(cudaGetLastError(), "launch vectorized GEMM with bias and SiLU");
}
