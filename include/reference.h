#pragma once

#include "gemm.h"

#include <cstddef>
#include <vector>

struct ReferenceElement {
    std::size_t index;
    double value;
};

void fill_inputs(std::vector<float>& a, std::vector<float>& b);
std::vector<ReferenceElement> cpu_reference(Shape shape, const std::vector<float>& a,
                                            const std::vector<float>& b, bool exhaustive);
