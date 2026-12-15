#pragma once

#include <cuda_runtime.h>

inline __device__ float silu(float value) {
    return value / (1.0f + expf(-value));
}
