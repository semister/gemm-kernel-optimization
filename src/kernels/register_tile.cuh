#pragma once

#include "gemm.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace register_tile {

constexpr int block_side = 16;
constexpr int thread_count = block_side * block_side;
constexpr int thread_columns = 4;
constexpr int block_columns = block_side * thread_columns;
constexpr int depth = 8;

template <int ThreadRows>
struct __align__(16) SharedTile {
    static constexpr int rows = block_side * ThreadRows;
    float a[rows][depth];
    float b[depth][block_columns];
};

inline __device__ float load_or_zero(const float* values, int row, int col, int rows, int cols) {
    return row < rows && col < cols ? values[static_cast<std::size_t>(row) * cols + col] : 0.0f;
}

template <int ThreadRows>
__device__ void load_scalar(SharedTile<ThreadRows>& tile, Shape shape, const float* a, const float* b,
                            int block_row, int block_col, int block_k, int thread) {
    for (int index = thread; index < tile.rows * depth; index += thread_count) {
        const int row = index / depth;
        const int col = index % depth;
        tile.a[row][col] = load_or_zero(a, block_row + row, block_k + col, shape.m, shape.k);
    }
    for (int index = thread; index < depth * block_columns; index += thread_count) {
        const int row = index / block_columns;
        const int col = index % block_columns;
        tile.b[row][col] = load_or_zero(b, block_k + row, block_col + col, shape.k, shape.n);
    }
}

template <int ThreadRows>
__device__ void multiply(const SharedTile<ThreadRows>& tile, float (&sums)[ThreadRows][thread_columns],
                         int row, int col) {
    #pragma unroll
    for (int k = 0; k < depth; ++k) {
        float b_values[thread_columns];
        #pragma unroll
        for (int j = 0; j < thread_columns; ++j) {
            b_values[j] = tile.b[k][col + j];
        }
        #pragma unroll
        for (int i = 0; i < ThreadRows; ++i) {
            const float a_value = tile.a[row + i][k];
            #pragma unroll
            for (int j = 0; j < thread_columns; ++j) {
                sums[i][j] = fmaf(a_value, b_values[j], sums[i][j]);
            }
        }
    }
}

template <int ThreadRows>
__device__ void store_scalar(Shape shape, float* c, const float (&sums)[ThreadRows][thread_columns],
                             int row, int col) {
    #pragma unroll
    for (int i = 0; i < ThreadRows; ++i) {
        #pragma unroll
        for (int j = 0; j < thread_columns; ++j) {
            if (row + i < shape.m && col + j < shape.n) {
                c[static_cast<std::size_t>(row + i) * shape.n + col + j] = sums[i][j];
            }
        }
    }
}

template <int ThreadRows>
dim3 grid_for(Shape shape) {
    return {static_cast<unsigned>(1 + (shape.n - 1) / block_columns),
            static_cast<unsigned>(1 + (shape.m - 1) / SharedTile<ThreadRows>::rows)};
}

inline __host__ __device__ bool aligned16(const void* ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr) % alignof(float4) == 0;
}

inline __device__ float4 load_vector_or_zero(const float* values, int row, int col, int rows, int cols) {
    if (row >= rows || col >= cols) {
        return make_float4(0, 0, 0, 0);
    }
    const float* src = values + static_cast<std::size_t>(row) * cols + col;
    if (cols - col >= 4 && aligned16(src)) {
        return *reinterpret_cast<const float4*>(src);
    }
    const int remaining = cols - col;
    return make_float4(src[0], remaining > 1 ? src[1] : 0.0f,
                       remaining > 2 ? src[2] : 0.0f, remaining > 3 ? src[3] : 0.0f);
}

inline __device__ void load_vectorized(SharedTile<4>& tile, Shape shape, const float* a, const float* b,
                                      int block_row, int block_col, int block_k, int thread) {
    constexpr int a_vectors = SharedTile<4>::rows * depth / 4;
    if (thread < a_vectors) {
        const int row = thread / (depth / 4);
        const int col = (thread % (depth / 4)) * 4;
        *reinterpret_cast<float4*>(&tile.a[row][col]) =
            load_vector_or_zero(a, block_row + row, block_k + col, shape.m, shape.k);
    }
    constexpr int b_vectors = depth * block_columns / 4;
    if (thread < b_vectors) {
        const int row = thread / (block_columns / 4);
        const int col = (thread % (block_columns / 4)) * 4;
        *reinterpret_cast<float4*>(&tile.b[row][col]) =
            load_vector_or_zero(b, block_k + row, block_col + col, shape.k, shape.n);
    }
}

inline __device__ void store_vectorized(Shape shape, float* c, const float (&sums)[4][thread_columns],
                                       int row, int col) {
    if (col >= shape.n) {
        return;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (row + i >= shape.m) {
            continue;
        }
        float* dst = c + static_cast<std::size_t>(row + i) * shape.n + col;
        if (shape.n - col >= 4 && aligned16(dst)) {
            *reinterpret_cast<float4*>(dst) = make_float4(sums[i][0], sums[i][1], sums[i][2], sums[i][3]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < shape.n - col) {
                    dst[j] = sums[i][j];
                }
            }
        }
    }
}

}  // namespace register_tile
