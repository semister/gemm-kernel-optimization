#pragma once

#include "gemm.h"

#include <iosfwd>
#include <string_view>
#include <vector>

enum class Algorithm {
    naive, cublas, coalesced, tile8, tile16, tile32, reg2x4, reg4x4, vectorized, double_buffered, async_serial,
    wmma_fp16, cublas_fp16, wmma_bf16, cublas_bf16, split_epilogue, fused_epilogue
};

std::vector<Algorithm> parse_algorithms(std::string_view selection);
void print_algorithm_options(std::ostream& out);

struct BenchmarkOptions {
    int warmup = 3;
    int iterations = 10;
    int batches = 5;
    std::vector<Algorithm> algorithms = {Algorithm::naive, Algorithm::cublas};
};

void run_benchmark(Shape shape, const BenchmarkOptions& options, std::ostream& csv);
void validate_gemm(Shape shape);
void print_device_info(std::ostream& out);
void run_roofline_calibration(std::ostream& csv);
