#include "register_tile.cuh"
#include "utils.h"

namespace {

using namespace register_tile;

template <int ThreadRows>
__global__ void register_gemm_kernel(Shape shape, const float* a, const float* b, float* c) {
    __shared__ SharedTile<ThreadRows> tile;
    const int block_row = blockIdx.y * tile.rows;
    const int block_col = blockIdx.x * block_columns;
    const int row = threadIdx.y * ThreadRows;
    const int col = threadIdx.x * thread_columns;
    const int thread = threadIdx.y * block_side + threadIdx.x;
    float sums[ThreadRows][thread_columns] = {};

    for (int block_k = 0; block_k < 1 + (shape.k - 1) / depth; ++block_k) {
        load_scalar(tile, shape, a, b, block_row, block_col, block_k * depth, thread);
        __syncthreads();
        multiply(tile, sums, row, col);
        __syncthreads();
    }
    store_scalar(shape, c, sums, block_row + row, block_col + col);
}

}  // namespace

void launch_register_tiled(Shape shape, const float* a, const float* b, float* c, int thread_rows,
                           cudaStream_t stream) {
    const dim3 block(block_side, block_side);
    if (thread_rows == 2) {
        register_gemm_kernel<2><<<grid_for<2>(shape), block, 0, stream>>>(shape, a, b, c);
    } else if (thread_rows == 4) {
        register_gemm_kernel<4><<<grid_for<4>(shape), block, 0, stream>>>(shape, a, b, c);
    } else {
        throw std::invalid_argument("register tile must have 2 or 4 rows per thread");
    }
    check(cudaGetLastError(), "launch register-tiled GEMM");
}
