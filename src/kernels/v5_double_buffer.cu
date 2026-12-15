#include "register_tile.cuh"
#include "utils.h"

namespace {

using namespace register_tile;

__device__ __forceinline__ void copy_async(float* destination, const float* source, bool valid) {
#if __CUDA_ARCH__ >= 800
    const auto shared_address = static_cast<unsigned>(__cvta_generic_to_shared(destination));
    const int bytes = valid ? 16 : 0;
    // A source size of zero fills the full destination vector with zeroes.
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"(shared_address), "l"(source), "r"(bytes) : "memory");
#else
    *reinterpret_cast<float4*>(destination) = valid ? *reinterpret_cast<const float4*>(source)
                                                     : make_float4(0, 0, 0, 0);
#endif
}

__device__ void prefetch(SharedTile<4>& tile, Shape shape, const float* a, const float* b,
                         int block_row, int block_col, int block_k, int thread) {
    constexpr int a_vectors = SharedTile<4>::rows * depth / 4;
    if (thread < a_vectors) {
        const int row = thread / (depth / 4);
        const int col = (thread % (depth / 4)) * 4;
        const int global_row = block_row + row;
        const int global_col = block_k + col;
        const bool valid = global_row < shape.m && global_col < shape.k;
        const float* source = valid ? a + static_cast<std::size_t>(global_row) * shape.k + global_col : a;
        copy_async(&tile.a[row][col], source, valid);
    }
    constexpr int b_vectors = depth * block_columns / 4;
    if (thread < b_vectors) {
        const int row = thread / (block_columns / 4);
        const int col = (thread % (block_columns / 4)) * 4;
        const int global_row = block_k + row;
        const int global_col = block_col + col;
        const bool valid = global_row < shape.k && global_col < shape.n;
        const float* source = valid ? b + static_cast<std::size_t>(global_row) * shape.n + global_col : b;
        copy_async(&tile.b[row][col], source, valid);
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <bool Overlap>
__global__ void double_buffer_gemm_kernel(Shape shape, const float* a, const float* b, float* c) {
    __shared__ SharedTile<4> tiles[2];
    const int block_row = blockIdx.y * tiles[0].rows;
    const int block_col = blockIdx.x * block_columns;
    const int row = threadIdx.y * 4;
    const int col = threadIdx.x * thread_columns;
    const int thread = threadIdx.y * block_side + threadIdx.x;
    const int tile_count = 1 + (shape.k - 1) / depth;
    float sums[4][thread_columns] = {};

    prefetch(tiles[0], shape, a, b, block_row, block_col, 0, thread);
    for (int k = 0; k < tile_count; ++k) {
        const int stage = k % 2;
        const bool next = k + 1 < tile_count;
        if (Overlap && next) {
            prefetch(tiles[1 - stage], shape, a, b, block_row, block_col, (k + 1) * depth, thread);
        }
#if __CUDA_ARCH__ >= 800
        if (Overlap && next) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
#endif
        // Every producer completes the current tile before any consumer uses it.
        __syncthreads();
        multiply(tiles[stage], sums, row, col);
        // The current storage becomes the prefetch target on the next iteration.
        __syncthreads();
        if (!Overlap && next) {
            prefetch(tiles[1 - stage], shape, a, b, block_row, block_col, (k + 1) * depth, thread);
        }
    }
    store_vectorized(shape, c, sums, block_row + row, block_col + col);
}

template <bool Overlap>
void launch_async(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream) {
    if (shape.k % 4 != 0 || shape.n % 4 != 0 || !aligned16(a) || !aligned16(b)) {
        launch_vectorized(shape, a, b, c, stream);
        return;
    }
    const dim3 block(block_side, block_side);
    double_buffer_gemm_kernel<Overlap><<<grid_for<4>(shape), block, 0, stream>>>(shape, a, b, c);
    check(cudaGetLastError(), "launch double-buffered GEMM");
}

}  // namespace

void launch_double_buffered(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream) {
    launch_async<true>(shape, a, b, c, stream);
}

void launch_async_serial(Shape shape, const float* a, const float* b, float* c, cudaStream_t stream) {
    launch_async<false>(shape, a, b, c, stream);
}
