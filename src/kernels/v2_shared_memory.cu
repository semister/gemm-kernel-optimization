#include "gemm.h"
#include "utils.h"

#include <cuda_runtime.h>

namespace {

template <int Tile>
__global__ void shared_gemm_kernel(Shape shape, const float* a, const float* b, float* c) {
    __shared__ float a_tile[Tile][Tile];
    __shared__ float b_tile[Tile][Tile];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int col = blockIdx.x * Tile + x;
    const int row = blockIdx.y * Tile + y;
    float sum = 0.0f;

    for (int block_k = 0; block_k < 1 + (shape.k - 1) / Tile; ++block_k) {
        const int a_k = block_k * Tile + x;
        const int b_k = block_k * Tile + y;
        a_tile[y][x] = row < shape.m && a_k < shape.k
                           ? a[static_cast<std::size_t>(row) * shape.k + a_k] : 0.0f;
        b_tile[y][x] = b_k < shape.k && col < shape.n
                           ? b[static_cast<std::size_t>(b_k) * shape.n + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < Tile; ++k) {
            sum = fmaf(a_tile[y][k], b_tile[k][x], sum);
        }
        __syncthreads();
    }

    if (row < shape.m && col < shape.n) {
        c[static_cast<std::size_t>(row) * shape.n + col] = sum;
    }
}

template <int Tile>
void launch_tile(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream) {
    const dim3 block(Tile, Tile);
    const dim3 grid(1 + (shape.n - 1) / Tile, 1 + (shape.m - 1) / Tile);
    shared_gemm_kernel<Tile><<<grid, block, 0, stream>>>(shape, a, b, c);
}

}  // namespace

void launch_tiled(Shape shape, const float* a, const float* b, float* c, int tile, cudaStream_t stream) {
    switch (tile) {
        case 8: launch_tile<8>(shape, a, b, c, stream); break;
        case 16: launch_tile<16>(shape, a, b, c, stream); break;
        case 32: launch_tile<32>(shape, a, b, c, stream); break;
        default: throw std::invalid_argument("shared-memory tile must be 8, 16 or 32");
    }
    check(cudaGetLastError(), "launch shared-memory GEMM");
}
