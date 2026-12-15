# GEMM Kernel Optimization

在 RTX 5070 Laptop 上比较八个 CUDA GEMM 版本，覆盖方阵与小 M 推理形状。V0–V7 的实现与测试由 Codex 完成，见[项目来源](HISTORY.md)。矩阵按行主序存储，A 为 M×K，B 为 K×N，C 为 M×N。

12 月 7 日的[三轮独立计时](results/cublas-resume-20261207-081527/per-invocation-summary.json)每轮、每个算法采集 100 次单次调用。按每轮耗时中位数计算 V5 与严格 FP32 cuBLAS 的吞吐比，再取三轮中位数。

| M × N × K | V5 相对 cuBLAS 的吞吐量 | 三轮范围 |
| --- | ---: | ---: |
| 1024 × 1024 × 1024 | 78.62% | 78.34%–78.67% |
| 8 × 4096 × 4096 | 94.09% | 66.82%–97.76% |

小 M 的波动较大。此次复测和[早期批量计时](docs/experiment_report.md)采用不同采样方式，结果分开报告。可运行 `python scripts/verify_repeats.py` 从 CSV 复算两种形状和三轮融合算子对照，详见[版本来源](HISTORY.md)。

## 内核实现

| 版本 | 改动 | 实验变量 |
| --- | --- | --- |
| V0 | 每线程一个输出 | FP32 基线 |
| V1 | 合并访存 | 交换线程坐标到行列的映射 |
| V2 | 共享内存分块 | 8×8、16×16、32×32 |
| V3 | 寄存器分块 | 每线程 2×4 或 4×4 输出 |
| V4 | float4 向量化 | 对齐的 128-bit 读写与标量尾部 |
| V5 | 异步双缓冲 | 串行 cp.async 与加载–计算流水 |
| V6 | Tensor Core WMMA | FP16/BF16 输入、FP32 累加和输出 |
| V7 | Bias + SiLU | 同一 FP32 GEMM 的分离和融合 epilogue |

[V2 共享内存分块](src/kernels/v2_shared_memory.cu) · [V5 双缓冲](src/kernels/v5_double_buffer.cu) · [V6 Tensor Core](src/kernels/v6_tensor_core.cu) · [V7 融合](src/kernels/v7_fused_epilogue.cu)

## 开发环境

首选现有的 WSL2 Ubuntu 22.04。GPU 的 Compute Capability 为 12.0，默认生成 `sm_120` 代码。环境和复现细节见 [环境记录](docs/environment.md)。

## 编译与运行

在 WSL 中进入项目目录，使用 CMake 3.22 或更高版本、CUDA Toolkit 12.8 或更高版本，以及 Toolkit 支持的 C++ 编译器。V6 的 BF16 WMMA 路径要求 Compute Capability 8.0 或更高。可以在 CMake 配置时通过 `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` 指定本机的 nvcc。

本机通过 `export PATH="/opt/unicache-20261118/venv/bin:/usr/local/cuda/bin:$PATH"` 在当前 shell 中调用已有的 CMake 与 CUDA 工具。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure --verbose
./build/gemm_bench --info
./build/gemm_bench --help
./build/gemm_bench --shape 1024 1024 1024 --algorithm naive,v1,v5,cublas
python3 scripts/run_full_suite.py --out-dir results/raw/reproduction
python3 scripts/plot_comparisons.py --suite results/raw/reproduction --out-dir results/figures/reproduction
```

`gemm_bench` 默认比较 V0 和 cuBLAS strict FP32。批量脚本覆盖 5 种方阵和 6 种推理形状，保存逐批数据、汇总、GPU 软件版本和 Roofline 校准。命令行可比较相同输入精度和输出操作的版本。绘图依赖 Matplotlib 3.6 或更高版本。

```bash
python3 scripts/run_profiling.py --tool systems --shape 256 256 256 --algorithm v7-fused \
  --tool-path .tools/nsight/opt/nvidia/nsight-systems/2026.1.3/bin/nsys
python3 scripts/run_ncu_suite.py \
  --ncu-root .tools/nsight/opt/nvidia/nsight-compute/2026.2.1 \
  --out-dir results/profiling/counters-reproduction
python3 scripts/plot_comparisons.py \
  --counters results/profiling/counters-reproduction/metrics.csv \
  --out-dir results/figures/reproduction
```

Nsight Systems 2026.1.3 采集 kernel 轨迹。NCU 脚本在 WSL 的本地 ASCII 临时目录中运行 profiler 和测试程序，采集结果写回项目目录。重复采集时为 `--out-dir` 指定新目录，若中断可用 `--resume` 从已有有效日志继续。[环境记录](docs/environment.md)

## 实验结果

当前 17 个实现与对照配置通过 12 种形状的逐元素验证，以及 11 个性能形状的 CPU 抽样校验。结果包含 [FP32 汇总](results/raw/full/fp32/summary.csv)、[FP16 汇总](results/raw/full/fp16/summary.csv)、[BF16 汇总](results/raw/full/bf16/summary.csv)、[融合汇总](results/raw/full/fusion/summary.csv) 和 [实验报告](docs/experiment_report.md)。每个目录内的 batches.csv 保存每批实测。

全量 1024³ 上，V5 的延迟由 V0 的 6.790 ms 降到 0.279 ms，达到严格 FP32 cuBLAS 吞吐的 77.8%。在 4096³ 的预热 CUDA Event 对照中，V4 的中位数更低。小 M 的分块排序随形状变化。[对照结果](docs/experiment_report.md)

[FP32 版本](results/figures/full/fp32-versions.png) · [Tile 对比](results/figures/full/tiles.png) · [混合精度](results/figures/full/mixed-precision.png) · [融合](results/figures/full/fusion.png) · [实测 DRAM Roofline](results/figures/full/roofline-ncu.png)

Nsight Systems 记录 kernel 延迟和启动次数。Nsight Compute 为 V0–V7 的代表性形状补测了 DRAM 字节数、SM 吞吐、achieved occupancy、全局访存 sectors、shared-memory bank conflicts 与 Tensor 管线活跃度。[计数器 CSV](results/profiling/counters-gb206/metrics.csv)

## 工程模块

| 目录或文件 | 职责 |
| --- | --- |
| `src/kernels/` | V0–V7 的 CUDA kernel、tile 和 epilogue |
| `src/cublas_baseline.cu` | 行主序缓冲区的 FP32、FP16、BF16 cuBLAS 对照 |
| `src/reference.cpp` | 固定输入种子和 CPU double 累加参考 |
| `src/benchmark.cu`、`src/main.cpp` | 缓冲区、验证、CUDA Event 计时和 CLI |
| `tests/` | 覆盖边界、矩形和长 K 的逐元素验证 |
| `scripts/`、`results/` | 批量运行、分析和绘图脚本及实验产物 |
| `docs/` | [学习笔记](docs/learning_notes.md)、[优化记录](docs/optimization_log.md)、[实验报告](docs/experiment_report.md) |

## 参考资料

- [Simon Boehm 的 SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA) 和 [CUDA 矩阵乘法优化记录](https://siboehm.com/articles/22/CUDA-MMM)。
- [NVIDIA CUDA C++ Programming Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-c-programming-guide/index.html)。
- [NVIDIA cuBLAS 12.8](https://docs.nvidia.com/cuda/archive/12.8.2/cublas/index.html)。
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)。
- [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。

## 从课程练习到投影形状

- 2025-05-30 · [从二维线程坐标到一个输出元素](docs/research/2025-05-30-thread-coordinates.md)
- 2026-10-14 · [三维输入怎样与二维投影权重相乘？](docs/research/2026-10-14-projection-shapes.md)

两份早期材料于 2026 年 12 月 15 日按课程报告和学习记录整理。V0–V7 的开发与测量日期见[版本来源](HISTORY.md)。
