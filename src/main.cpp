#include "benchmark.h"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

void usage(std::ostream& out) {
    out << "Usage: gemm_bench --shape M N K [--algorithm LIST]\n"
           "                  [--warmup N] [--iterations N] [--batches N]\n"
           "       gemm_bench --info | --roofline-calibration\n";
    print_algorithm_options(out);
}

int read_int(std::string_view argument, int minimum) {
    int result = 0;
    const char* end = argument.data() + argument.size();
    const auto parsed = std::from_chars(argument.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || result < minimum) {
        throw std::invalid_argument("invalid integer argument: " + std::string(argument));
    }
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            usage(std::cout);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--info") {
            print_device_info(std::cout);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--roofline-calibration") {
            run_roofline_calibration(std::cout);
            return 0;
        }

        if (argc < 5 || std::string_view(argv[1]) != "--shape" || (argc - 5) % 2 != 0) {
            throw std::invalid_argument("expected a shape and option/value pairs");
        }
        const Shape shape{read_int(argv[2], 1), read_int(argv[3], 1), read_int(argv[4], 1)};
        BenchmarkOptions options;
        for (int i = 5; i < argc; i += 2) {
            const std::string_view option = argv[i];
            const std::string_view value = argv[i + 1];
            if (option == "--warmup") {
                options.warmup = read_int(value, 0);
            } else if (option == "--iterations") {
                options.iterations = read_int(value, 1);
            } else if (option == "--batches") {
                options.batches = read_int(value, 1);
            } else if (option == "--algorithm") {
                options.algorithms = parse_algorithms(value);
            } else {
                throw std::invalid_argument("invalid option or value: " + std::string(option) + " " + std::string(value));
            }
        }
        run_benchmark(shape, options, std::cout);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        usage(std::cerr);
        return 1;
    }
}
