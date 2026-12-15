#include "gemm.h"
#include "utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

namespace {

constexpr int warp_size = 32;
constexpr int fragment_size = 16;
constexpr int block_size = 2 * fragment_size;
constexpr int threads = 4 * warp_size;

template <class T>
__global__ void wmma_gemm_kernel(Shape shape, const T* a, const T* b, float* c) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda::wmma;
    __shared__ __align__(32) T a_tile[block_size][fragment_size];
    __shared__ __align__(32) T b_tile[fragment_size][block_size];
    __shared__ __align__(32) float output[block_size][block_size];

    const int block_row = blockIdx.y * block_size;
    const int block_col = blockIdx.x * block_size;
    const int warp = threadIdx.x / warp_size;
    const int warp_row = (warp / 2) * fragment_size;
    const int warp_col = (warp % 2) * fragment_size;

    fragment<accumulator, fragment_size, fragment_size, fragment_size, float> sum;
    fill_fragment(sum, 0.0f);
    for (int tile_k = 0; tile_k < 1 + (shape.k - 1) / fragment_size; ++tile_k) {
        const int base_k = tile_k * fragment_size;
        for (int i = threadIdx.x; i < block_size * fragment_size; i += threads) {
            const int a_row = block_row + i / fragment_size;
            const int a_col = base_k + i % fragment_size;
            a_tile[i / fragment_size][i % fragment_size] =
                a_row < shape.m && a_col < shape.k ? a[static_cast<std::size_t>(a_row) * shape.k + a_col] : T(0.0f);

            const int b_row = base_k + i / block_size;
            const int b_col = block_col + i % block_size;
            b_tile[i / block_size][i % block_size] =
                b_row < shape.k && b_col < shape.n ? b[static_cast<std::size_t>(b_row) * shape.n + b_col] : T(0.0f);
        }
        __syncthreads();
        fragment<matrix_a, fragment_size, fragment_size, fragment_size, T, row_major> a_fragment;
        fragment<matrix_b, fragment_size, fragment_size, fragment_size, T, row_major> b_fragment;
        load_matrix_sync(a_fragment, &a_tile[warp_row][0], fragment_size);
        load_matrix_sync(b_fragment, &b_tile[0][warp_col], block_size);
        mma_sync(sum, a_fragment, b_fragment, sum);
        __syncthreads();
    }

    // Store fragments into aligned shared memory before masking arbitrary output tails.
    store_matrix_sync(&output[warp_row][warp_col], sum, block_size, mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < block_size * block_size; i += threads) {
        const int row = block_row + i / block_size;
        const int col = block_col + i % block_size;
        if (row < shape.m && col < shape.n) {
            c[static_cast<std::size_t>(row) * shape.n + col] = output[i / block_size][i % block_size];
        }
    }
#endif
}

}  // namespace

void launch_wmma(Shape shape, const void* a, const void* b, float* c, InputType input_type, cudaStream_t stream) {
    const dim3 grid(1 + (shape.n - 1) / block_size, 1 + (shape.m - 1) / block_size);
    if (input_type == InputType::fp16) {
        wmma_gemm_kernel<<<grid, threads, 0, stream>>>(shape, static_cast<const __half*>(a),
                                                     static_cast<const __half*>(b), c);
    } else if (input_type == InputType::bf16) {
        wmma_gemm_kernel<<<grid, threads, 0, stream>>>(shape, static_cast<const __nv_bfloat16*>(a),
                                                     static_cast<const __nv_bfloat16*>(b), c);
    } else {
        throw std::invalid_argument("WMMA input must be FP16 or BF16");
    }
    check(cudaGetLastError(), "launch WMMA GEMM");
}
