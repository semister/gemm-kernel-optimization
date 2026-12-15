#include "benchmark.h"
#include "reference.h"
#include "utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <optional>
#include <ostream>
#include <sstream>

namespace {

class Stream {
public:
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create CUDA stream"); }
    ~Stream() { cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t value = nullptr;
};

class Event {
public:
    Event() { check(cudaEventCreate(&value), "create CUDA event"); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t value = nullptr;
};

template <class Launch>
double measure_batch(cudaStream_t stream, int iterations, const Event& start, const Event& stop, Launch launch) {
    check(cudaEventRecord(start.value, stream), "record start event");
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    check(cudaEventRecord(stop.value, stream), "record stop event");
    check(cudaEventSynchronize(stop.value), "wait for timing batch");
    float milliseconds = 0.0f;
    check(cudaEventElapsedTime(&milliseconds, start.value, stop.value), "read timing batch");
    if (milliseconds <= 0.0f) {
        throw std::runtime_error("timing batch was too short; increase --iterations");
    }
    return milliseconds;
}

class CublasHandle {
public:
    CublasHandle() { check(cublasCreate(&value), "create cuBLAS handle"); }
    ~CublasHandle() { cublasDestroy(value); }
    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;
    cublasHandle_t value = nullptr;
};

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t size, std::size_t element_size = sizeof(float))
        : bytes(size * element_size) {
        check(cudaMalloc(&data, bytes), "allocate device buffer");
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    float* fp32() const { return static_cast<float*>(data); }
    const std::size_t bytes;
    void* data = nullptr;
};

struct ErrorMetrics {
    double max_abs = 0.0;
    double max_normalized = 0.0;
};

struct AlgorithmInfo {
    Algorithm algorithm;
    std::string_view option;
    const char* name;
    InputType input_type = InputType::fp32;
    bool bias_silu = false;
};

constexpr AlgorithmInfo algorithm_info[] = {
    {Algorithm::naive, "naive", "v0_naive"},
    {Algorithm::cublas, "cublas", "cublas_fp32_pedantic"},
    {Algorithm::coalesced, "v1", "v1_coalesced"},
    {Algorithm::tile8, "v2-8", "v2_tile8"},
    {Algorithm::tile16, "v2-16", "v2_tile16"},
    {Algorithm::tile32, "v2-32", "v2_tile32"},
    {Algorithm::reg2x4, "v3-2x4", "v3_reg2x4"},
    {Algorithm::reg4x4, "v3-4x4", "v3_reg4x4"},
    {Algorithm::vectorized, "v4", "v4_vectorized"},
    {Algorithm::double_buffered, "v5", "v5_double_buffered"},
    {Algorithm::async_serial, "v5-serial", "v5_async_serial"},
    {Algorithm::wmma_fp16, "v6-fp16", "v6_wmma_fp16", InputType::fp16},
    {Algorithm::cublas_fp16, "cublas-fp16", "cublas_fp16_acc32", InputType::fp16},
    {Algorithm::wmma_bf16, "v6-bf16", "v6_wmma_bf16", InputType::bf16},
    {Algorithm::cublas_bf16, "cublas-bf16", "cublas_bf16_acc32", InputType::bf16},
    {Algorithm::split_epilogue, "v7-split", "v7_separate_bias_silu", InputType::fp32, true},
    {Algorithm::fused_epilogue, "v7-fused", "v7_fused_bias_silu", InputType::fp32, true},
};

const char* name(Algorithm algorithm) {
    return algorithm_info[static_cast<std::size_t>(algorithm)].name;
}

InputType checked_input_type(const std::vector<Algorithm>& algorithms) {
    if (algorithms.empty()) {
        throw std::invalid_argument("at least one algorithm is required");
    }
    const auto type = algorithm_info[static_cast<std::size_t>(algorithms.front())].input_type;
    for (auto algorithm : algorithms) {
        if (algorithm_info[static_cast<std::size_t>(algorithm)].input_type != type) {
            throw std::invalid_argument("benchmark comparisons require matching input types");
        }
    }
    if (type != InputType::fp32) {
        int device = 0;
        int major = 0;
        check(cudaGetDevice(&device), "get CUDA device");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "get device capability");
        if (major < 8) {
            throw std::invalid_argument("V6 requires compute capability 8.0 or newer");
        }
    }
    return type;
}

std::size_t element_size(InputType type) {
    return type == InputType::fp32 ? sizeof(float) : sizeof(__half);
}

bool checked_epilogue(const std::vector<Algorithm>& algorithms) {
    const bool bias_silu = algorithm_info[static_cast<std::size_t>(algorithms.front())].bias_silu;
    for (auto algorithm : algorithms) {
        if (algorithm_info[static_cast<std::size_t>(algorithm)].bias_silu != bias_silu) {
            throw std::invalid_argument("benchmark comparisons require the same output operation");
        }
    }
    return bias_silu;
}

Shape checked_shape(Shape shape, const std::vector<Algorithm>& algorithms) {
    if (shape.m <= 0 || shape.n <= 0 || shape.k <= 0) {
        throw std::invalid_argument("M, N and K must be positive");
    }
    // V0 uses grid.y for columns, with 16 columns per block.
    if (shape.n > 16 * 65535 &&
        std::find(algorithms.begin(), algorithms.end(), Algorithm::naive) != algorithms.end()) {
        throw std::invalid_argument("N exceeds the V0 limit for the CUDA grid y dimension");
    }
    return shape;
}

class GemmCase {
public:
    GemmCase(Shape shape, const std::vector<Algorithm>& algorithms, bool exhaustive)
        : shape_(checked_shape(shape, algorithms)), input_type_(checked_input_type(algorithms)),
          a_(elements(shape_.m, shape_.k), element_size(input_type_)),
          b_(elements(shape_.k, shape_.n), element_size(input_type_)), c_(elements(shape_.m, shape_.n)) {
        check(cublasSetStream(handle_.value, stream_.value), "bind cuBLAS to benchmark stream");

        std::vector<float> a(elements(shape_.m, shape_.k));
        std::vector<float> b(elements(shape_.k, shape_.n));
        fill_inputs(a, b);
        switch (input_type_) {
            case InputType::fp32: upload(a.data(), b.data()); break;
            case InputType::fp16: upload_quantized<__half>(a, b); break;
            case InputType::bf16: upload_quantized<__nv_bfloat16>(a, b); break;
        }
        reference_ = cpu_reference(shape_, a, b, exhaustive);
        if (checked_epilogue(algorithms)) {
            std::vector<float> bias(shape_.n);
            for (int col = 0; col < shape_.n; ++col) {
                bias[col] = (col % 17 - 8) * 0.125f;
            }
            bias_.emplace(bias.size());
            check(cudaMemcpyAsync(bias_->data, bias.data(), bias_->bytes, cudaMemcpyHostToDevice, stream_.value),
                  "upload bias");
            synchronize();
            for (auto& element : reference_) {
                const double biased = element.value + bias[element.index % shape_.n];
                element.value = biased / (1.0 + std::exp(-biased));
            }
        }
    }

    ErrorMetrics verify(Algorithm algorithm) {
        // Start with NaNs so that missing writes cannot pass by reusing the preceding result.
        check(cudaMemsetAsync(c_.data, 0xff, c_.bytes, stream_.value), "initialize output for verification");
        launch(algorithm);
        synchronize();
        std::vector<float> output(elements(shape_.m, shape_.n));
        check(cudaMemcpy(output.data(), c_.data, c_.bytes, cudaMemcpyDeviceToHost), "download output");

        const double abs_tol = 3e-6 * std::sqrt(static_cast<double>(shape_.k));
        constexpr double rel_tol = 2e-5;
        ErrorMetrics metrics;
        for (const auto& element : reference_) {
            const float actual = output[element.index];
            const double error = std::abs(static_cast<double>(actual) - element.value);
            const double normalized = error / (abs_tol + rel_tol * std::abs(element.value));
            if (!std::isfinite(actual) || normalized > 1.0) {
                std::ostringstream message;
                message << name(algorithm) << " failed at output index " << element.index
                        << " (" << shape_.m << 'x' << shape_.n << 'x' << shape_.k << ")"
                        << ": expected " << element.value << ", got " << actual
                        << ", normalized error " << normalized;
                throw std::runtime_error(message.str());
            }
            metrics.max_abs = std::max(metrics.max_abs, error);
            metrics.max_normalized = std::max(metrics.max_normalized, normalized);
        }
        return metrics;
    }

    std::size_t checked_elements() const { return reference_.size(); }

    void warmup(Algorithm algorithm, int count) {
        for (int i = 0; i < count; ++i) {
            launch(algorithm);
        }
        synchronize();
    }

    double measure(Algorithm algorithm, int iterations, const Event& start, const Event& stop) {
        return measure_batch(stream_.value, iterations, start, stop, [&] { launch(algorithm); });
    }

private:
    void upload(const void* a, const void* b) {
        // Complete both copies before their host storage leaves scope.
        const auto a_status = cudaMemcpyAsync(a_.data, a, a_.bytes, cudaMemcpyHostToDevice, stream_.value);
        const auto b_status = cudaMemcpyAsync(b_.data, b, b_.bytes, cudaMemcpyHostToDevice, stream_.value);
        const auto sync_status = cudaStreamSynchronize(stream_.value);
        check(a_status, "upload A");
        check(b_status, "upload B");
        check(sync_status, "finish input uploads");
    }

    template <class T>
    static std::vector<T> quantize(std::vector<float>& values) {
        std::vector<T> converted(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            converted[i] = T(values[i]);
            values[i] = static_cast<float>(converted[i]);
        }
        return converted;
    }

    template <class T>
    void upload_quantized(std::vector<float>& a, std::vector<float>& b) {
        const auto a16 = quantize<T>(a);
        const auto b16 = quantize<T>(b);
        upload(a16.data(), b16.data());
    }

    void launch(Algorithm algorithm) {
        const float* a = a_.fp32();
        const float* b = b_.fp32();
        float* c = c_.fp32();
        const auto stream = stream_.value;
        switch (algorithm) {
            case Algorithm::naive: launch_naive(shape_, a, b, c, stream); break;
            case Algorithm::cublas: launch_cublas(shape_, a, b, c, handle_.value); break;
            case Algorithm::coalesced: launch_coalesced(shape_, a, b, c, stream); break;
            case Algorithm::tile8: launch_tiled(shape_, a, b, c, 8, stream); break;
            case Algorithm::tile16: launch_tiled(shape_, a, b, c, 16, stream); break;
            case Algorithm::tile32: launch_tiled(shape_, a, b, c, 32, stream); break;
            case Algorithm::reg2x4: launch_register_tiled(shape_, a, b, c, 2, stream); break;
            case Algorithm::reg4x4: launch_register_tiled(shape_, a, b, c, 4, stream); break;
            case Algorithm::vectorized: launch_vectorized(shape_, a, b, c, stream); break;
            case Algorithm::double_buffered: launch_double_buffered(shape_, a, b, c, stream); break;
            case Algorithm::wmma_fp16:
            case Algorithm::wmma_bf16:
                launch_wmma(shape_, a_.data, b_.data, c, input_type_, stream);
                break;
            case Algorithm::cublas_fp16:
            case Algorithm::cublas_bf16:
                launch_cublas_mixed(shape_, a_.data, b_.data, c, input_type_, handle_.value);
                break;
            case Algorithm::split_epilogue:
                launch_separate_epilogue(shape_, a, b, bias_->fp32(), c, stream);
                break;
            case Algorithm::fused_epilogue:
                launch_vectorized_fused(shape_, a, b, bias_->fp32(), c, stream);
                break;
            case Algorithm::async_serial: launch_async_serial(shape_, a, b, c, stream); break;
        }
    }

    void synchronize() { check(cudaStreamSynchronize(stream_.value), "synchronize GEMM stream"); }

    Shape shape_;
    InputType input_type_;
    Stream stream_;
    CublasHandle handle_;
    DeviceBuffer a_;
    DeviceBuffer b_;
    DeviceBuffer c_;
    std::optional<DeviceBuffer> bias_;
    std::vector<ReferenceElement> reference_;
};

constexpr int calibration_threads = 256;
constexpr int stream_blocks = 512;
constexpr int fma_blocks = 1152;
constexpr int fma_steps = 512;
constexpr int fma_chains = 8;

__global__ void init_copy_input(unsigned* values, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        values[i] = static_cast<unsigned>(i) * 2654435761u;
    }
}

__global__ void streaming_copy(const float4* src, float4* dst, int vectors) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors; i += blockDim.x * gridDim.x) {
        dst[i] = src[i];
    }
}

__global__ void independent_fp32_fma(float* dst) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const float seed = 1e-6f * (thread + 1);
    float sums[fma_chains];
    #pragma unroll
    for (int j = 0; j < fma_chains; ++j) {
        sums[j] = seed + j;
    }
    #pragma unroll 16
    for (int i = 0; i < fma_steps; ++i) {
        #pragma unroll
        for (int j = 0; j < fma_chains; ++j) {
            sums[j] = fmaf(sums[j], 1.0001f, seed + 0.01f * j);
        }
    }
    float output = 0.0f;
    #pragma unroll
    for (int j = 0; j < fma_chains; ++j) {
        output += sums[j];
    }
    dst[thread] = output;
}

}  // namespace

std::vector<Algorithm> parse_algorithms(std::string_view selection) {
    if (selection == "both") {
        return {Algorithm::naive, Algorithm::cublas};
    }
    std::vector<Algorithm> algorithms;
    while (true) {
        const auto separator = selection.find(',');
        const auto option = selection.substr(0, separator);
        const auto entry = std::find_if(std::begin(algorithm_info), std::end(algorithm_info),
                                        [option](const auto& item) { return item.option == option; });
        if (entry == std::end(algorithm_info)) {
            throw std::invalid_argument("unknown algorithm: " + std::string(option));
        }
        if (std::find(algorithms.begin(), algorithms.end(), entry->algorithm) != algorithms.end()) {
            throw std::invalid_argument("duplicate algorithm: " + std::string(option));
        }
        algorithms.push_back(entry->algorithm);
        if (separator == std::string_view::npos) {
            return algorithms;
        }
        selection.remove_prefix(separator + 1);
    }
}

void print_algorithm_options(std::ostream& out) {
    out << "Algorithms (comma-separated):";
    for (const auto& entry : algorithm_info) {
        out << ' ' << entry.option;
    }
    out << '\n';
}

void run_benchmark(Shape shape, const BenchmarkOptions& options, std::ostream& csv) {
    GemmCase gemm(shape, options.algorithms, false);
    std::vector<ErrorMetrics> errors;
    for (Algorithm algorithm : options.algorithms) {
        errors.push_back(gemm.verify(algorithm));
    }
    const Event start;
    const Event stop;
    for (Algorithm algorithm : options.algorithms) {
        gemm.warmup(algorithm, options.warmup);
    }

    csv << "algorithm,m,n,k,batch,warmup,iterations,elapsed_ms,latency_ms,tflops,"
           "checked_elements,max_abs_error,max_normalized_error\n" << std::setprecision(10);
    const double operations = 2.0 * shape.m * shape.n * shape.k;
    for (int batch = 0; batch < options.batches; ++batch) {
        for (std::size_t i = 0; i < options.algorithms.size(); ++i) {
            const auto index = batch % 2 == 0 ? i : options.algorithms.size() - 1 - i;
            const Algorithm algorithm = options.algorithms[index];
            const double elapsed = gemm.measure(algorithm, options.iterations, start, stop);
            const double latency = elapsed / options.iterations;
            csv << name(algorithm) << ',' << shape.m << ',' << shape.n << ',' << shape.k << ','
                << batch + 1 << ',' << options.warmup << ',' << options.iterations << ','
                << elapsed << ',' << latency << ',' << operations / (latency * 1e9) << ','
                << gemm.checked_elements() << ',' << errors[index].max_abs << ','
                << errors[index].max_normalized << '\n';
        }
    }
}

void validate_gemm(Shape shape) {
    struct Comparison { InputType type; bool bias_silu; };
    const Comparison cases[] = {
        {InputType::fp32, false}, {InputType::fp16, false}, {InputType::bf16, false}, {InputType::fp32, true},
    };
    for (const auto comparison : cases) {
        std::vector<Algorithm> algorithms;
        for (const auto& entry : algorithm_info) {
            if (entry.input_type == comparison.type && entry.bias_silu == comparison.bias_silu) {
                algorithms.push_back(entry.algorithm);
            }
        }
        GemmCase gemm(shape, algorithms, true);
        for (Algorithm algorithm : algorithms) {
            gemm.verify(algorithm);
        }
    }
}

void print_device_info(std::ostream& out) {
    int device = 0;
    int driver = 0;
    int runtime = 0;
    int cublas = 0;
    cudaDeviceProp properties{};
    check(cudaGetDevice(&device), "get CUDA device");
    check(cudaGetDeviceProperties(&properties, device), "get CUDA device properties");
    check(cudaDriverGetVersion(&driver), "get CUDA driver API version");
    check(cudaRuntimeGetVersion(&runtime), "get CUDA runtime version");
    const CublasHandle handle;
    check(cublasGetVersion(handle.value, &cublas), "get cuBLAS version");
    out << "GPU: " << properties.name << '\n'
        << "Memory (MiB): " << properties.totalGlobalMem / (1024 * 1024) << '\n'
        << "Compute capability: " << properties.major << '.' << properties.minor << '\n'
        << "SM count: " << properties.multiProcessorCount << '\n'
        << "L2 cache (bytes): " << properties.l2CacheSize << '\n'
        << "CUDA driver API version: " << driver << '\n'
        << "CUDA runtime version: " << runtime << '\n'
        << "cuBLAS version: " << cublas << '\n';
}

void run_roofline_calibration(std::ostream& csv) {
    constexpr int elements = 128 * 1024 * 1024 / sizeof(float);
    constexpr int iterations = 10;
    const Stream stream;
    const Event start;
    const Event stop;
    const DeviceBuffer source(elements);
    const DeviceBuffer output(elements);
    init_copy_input<<<stream_blocks, calibration_threads, 0, stream.value>>>(
        static_cast<unsigned*>(source.data), elements);
    check(cudaGetLastError(), "initialize bandwidth input");
    const auto copy = [&] {
        streaming_copy<<<stream_blocks, calibration_threads, 0, stream.value>>>(
            static_cast<const float4*>(source.data), static_cast<float4*>(output.data), elements / 4);
        check(cudaGetLastError(), "launch streaming copy");
    };
    const auto fma = [&] {
        independent_fp32_fma<<<fma_blocks, calibration_threads, 0, stream.value>>>(output.fp32());
        check(cudaGetLastError(), "launch independent FMA chains");
    };
    csv << "metric,batch,iterations,elapsed_ms,value,unit\n" << std::setprecision(10);
    const auto measure = [&](const char* metric, double work, double scale, const char* unit, auto launch) {
        for (int i = 0; i < 3; ++i) {
            launch();
        }
        check(cudaStreamSynchronize(stream.value), "calibration warmup");
        for (int batch = 1; batch <= 7; ++batch) {
            const double elapsed = measure_batch(stream.value, iterations, start, stop, launch);
            csv << metric << ',' << batch << ',' << iterations << ',' << elapsed << ','
                << work * iterations / (elapsed * scale) << ',' << unit << '\n';
        }
    };
    measure("streaming_copy", 2.0 * source.bytes, 1e6, "GB/s", copy);
    measure("fp32_fma", 2.0 * fma_blocks * calibration_threads * fma_steps * fma_chains, 1e9, "TFLOP/s", fma);
}
