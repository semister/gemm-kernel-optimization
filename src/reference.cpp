#include "reference.h"
#include "utils.h"

#include <algorithm>
#include <random>

void fill_inputs(std::vector<float>& a, std::vector<float>& b) {
    std::mt19937 rng(42);
    for (auto* matrix : {&a, &b}) {
        for (float& value : *matrix) {
            value = static_cast<float>(rng() >> 8) * 0x1.0p-23f - 1.0f;
        }
    }
}

std::vector<ReferenceElement> cpu_reference(Shape shape, const std::vector<float>& a,
                                            const std::vector<float>& b, bool exhaustive) {
    const std::size_t output_size = elements(shape.m, shape.n);
    const std::size_t count = exhaustive ? output_size : std::min<std::size_t>(output_size, 128);
    std::vector<ReferenceElement> reference;
    reference.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        // For sampled checks, space indices across the output, including both corners.
        std::size_t index = i;
        if (count < output_size) {
            const std::size_t last = output_size - 1;
            const std::size_t steps = count - 1;
            index = i * (last / steps) + (i * (last % steps)) / steps;
        }
        const std::size_t row = index / shape.n;
        const std::size_t col = index % shape.n;
        double sum = 0.0;
        for (int k = 0; k < shape.k; ++k) {
            sum += static_cast<double>(a[row * shape.k + k]) * b[k * static_cast<std::size_t>(shape.n) + col];
        }
        reference.push_back({index, sum});
    }
    return reference;
}
