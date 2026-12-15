#pragma once

#include "gemm.h"

#include <cstddef>
#include <stdexcept>
#include <string>

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
    }
}

inline std::size_t elements(int rows, int columns) {
    return static_cast<std::size_t>(rows) * columns;
}
