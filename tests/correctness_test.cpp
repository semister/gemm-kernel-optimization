#include "benchmark.h"

#include <exception>
#include <iostream>

int main() {
    const Shape cases[] = {
        {1, 1, 1}, {1, 65, 37}, {9, 1, 33}, {7, 11, 1}, {5, 7, 3},
        {15, 16, 17}, {16, 16, 16}, {17, 31, 19}, {31, 35, 23}, {3, 7, 4096},
        {65, 68, 12}, {33, 4, 4},
    };
    try {
        for (const Shape shape : cases) {
            validate_gemm(shape);
            std::cout << "PASS all configured kernels " << shape.m << 'x' << shape.n << 'x' << shape.k << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
