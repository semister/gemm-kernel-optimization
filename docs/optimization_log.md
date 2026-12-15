# 优化记录

## Phase 0 · 环境与工程初始化

- Windows 和 WSL 均识别出 RTX 5070 Laptop，Compute Capability 12.0。
- 复用 WSL2 Ubuntu 22.04 的 GCC 11.4、CMake 3.31.6 和 CUDA Toolkit 12.8.93，CMake 验证 `sm_120` 编译配置。实跑 `cublasGetVersion` 确认 cuBLAS 12.8.5。
- Nsight Compute 与 Nsight Systems 的 CLI 均可启动。GPU 采集结果在 Phase 1 验证。[环境记录](environment.md)

## Phase 1 · V0 FP32 基线

- 机制。每个线程独立计算 C 的一个元素，按 K 维顺序做 FP32 FMA。建立 CPU double 参考、cuBLAS 同精度对照和 CUDA Event 计时。[Kernel 实现](../src/kernels/v0_naive.cu) · [计时实现](../src/benchmark.cu)
- 观测。全部 11 组基准通过数值校验。`1024³` 中 V0 为 5.979 ms，达到 cuBLAS 的 3.00% 吞吐。`M=1, N=K=4096` 时 V0 为 0.6184 ms，吞吐 0.054 TFLOP/s。编译后寄存器用量为 38 个/线程。[实验结果](experiment_report.md)
- 瓶颈假设。warp 跨行访问让 A 读和 C 写分散。小 M 形状中的 V0 有效 lane 比例低。计数器库初始化失败，当前证据支持地址分析和延迟观测。访存开销占比有待测量。[失败日志](../results/profiling/)
- 对照设计。V1 首先只改线程坐标到行列的映射，固定 block 形状、点积计算和计时。测延迟、吞吐、load/store sectors 与 requests。明确该改动的收益后，再对小 M 单独调整 block 形状。

## V1 · 合并访存

保持 V0 的 16×16 block 和 FP32 点积，只交换 x/y 到列/行的映射。相邻 x lane 读连续 B 并写连续 C，A 在半个 warp 内读相同的地址。冒烟测试四组形状全部通过，1024³ 从 6.317 ms 降到 1.457 ms（4.34×），M=8 的形状从 0.940 ms 降到 0.497 ms（1.89×）。每个线程继续独立发出 A、B 的读取，V2 用 block 内的显式复用检验剩余差距。[V1 逐批数据](../results/raw/v1/batches.csv)

## V2 · 共享内存分块

每个 block 协作把 A、B 分块装入 shared memory，每个加载值可被当前 block 的多个输出复用。用两次 block barrier 隔开载入、消费和重用，边界以零填充，所有线程都参与同步。1024³ 的最佳 16×16 为 1.346 ms，V1 同轮为 1.725 ms。M=8 时 8×8 的 0.328 ms 快于 32×32 的 0.835 ms，M=512 时 32×32 的 16.42 ms 快于 8×8 的 26.54 ms。每个线程仍只持有一个部分和，V3 进一步复用 shared memory 取出的值。[V2 逐批数据](../results/raw/v2/batches.csv)

## V3 · 寄存器分块

每线程计算 2×4 或 4×4 输出，读入的 A、B 在多个 FMA 间复用。相同的 256 线程块分别覆盖 32×64、64×64 输出，K tile 均为 8。1024³ 上 4×4 为 0.428 ms，同轮最快的 V2 为 1.324 ms。M=8 时 4×4 为 0.774 ms，V2 8×8 为 0.328 ms。较大的输出 tile 在小 M 和小方阵上容易浪费计算或减少并行 block。V4 保持 4×4 输出布局，对比标量和向量化搬运。[V3 逐批数据](../results/raw/v3/batches.csv)

## V4 · float4 向量化

保持 V3 4×4 的输出分块和 FMA 顺序。全局读写满足 16 字节对齐且有 4 个元素时使用 float4，短尾和错对齐逐元素处理。1024³ 从 0.418 ms 降到 0.319 ms，M=512 从 4.642 ms 降到 3.010 ms。向量化减少发出同样载荷所需的指令数，实际内存 transaction 与地址分布和缓存行为仍有关。V5 用相同的向量宽度尝试把加载移到当前计算窗口内。[V4 逐批数据](../results/raw/v4/batches.csv)

## V5 · 异步双缓冲

保留 4×4 的每线程输出布局，用 cp.async 搬运 A、B 到两份 shared tile。流水版先发起下一块加载，再等当前块完成并计算。串行对照用相同搬运，算完当前块才加载下一块。K、N 或地址不满足 16 字节边界时走 V4。1024³ 的 V4、串行异步与流水版分别为 0.302、0.281、0.261 ms，M=8 分别为 0.514、0.379、0.252 ms。耗时支持预取顺序带来的收益，流水版还引入了额外 shared memory 与同步约束。V6 单独建立低精度对照。[V5 初测](../results/raw/v5/batches.csv) · [串行与流水对照](../results/raw/v5-pipeline/batches.csv)

## V6 · Tensor Core

四个 warp 协作覆盖 32×32 输出，每个 warp 计算一个 16×16×16 WMMA fragment。FP16/BF16 在主机端转换，WMMA 和 cuBLAS 读取同样的量化输入并以 FP32 累加、输出，CPU double 参考也读取量化后的值。1024³ 上 FP16 WMMA 达到同精度 cuBLAS 吞吐的 29.33%，BF16 为 24.39%。M=8 时两个实现的相对吞吐都约为 22%。大矩阵还有 tile 复用和加载流水的空间，小 M 会少用部分 warp 输出行。[FP16 初测](../results/raw/v6-fp16/batches.csv) · [BF16 初测](../results/raw/v6-bf16/batches.csv)

## V7 · Bias 与 SiLU 融合

两条路径共用 FP32 V4 的矩阵乘法主体。分离版在 GEMM 后依次启动 bias 和 SiLU；融合版直接修改寄存器中的结果再写回。256³ 初测从 0.0556 ms 降到 0.0327 ms，M=8 两者基本持平，M=512 从 3.173 ms 变为 3.214 ms。融合少两次 launch 和两轮逻辑输出读写，仍须比对不同形状的总延迟。[V7 逐批数据](../results/raw/v7/batches.csv)

## 全量复测

1024³ 上 V5 相比 V0 加速 24.33×，达到严格 FP32 cuBLAS 吞吐的 77.8%。4096³ 中 V5 比 V4 慢，9 批定向复测重复了这个方向。V7 在 256³ 上比同轮分离版快 1.30×，Nsight Systems 验证每个操作由三次启动减为一次。M=512 的融合在全量轮仍有小幅退化。[全量实验](experiment_report.md) · [V5 退化复测](../results/raw/full/fp32-4096-recheck.csv)

## NCU 硬件计数器补测

37 组采集直接测量 DRAM 字节数、SM 吞吐、achieved occupancy、global sectors、shared bank conflicts 和 Tensor 管线活跃度。V1 在 1024³ 将每个全局 load request 的 sectors 从 8.5 降至 2.0。V4 对同样的总 load sectors 发出的 request 数为 V3 4×4 的四分之一。V5 流水在 M=8 提高 DRAM 吞吐，在 4096³ 冷缓存采集中也增加了实际 DRAM 读写量。重启后预热 Event 的 4096³ 复测中，V4 仍快于 V5。V6 FP16 的 Tensor 管线活跃度为 14.22%，同精度 cuBLAS 为 94.80%。V7 在 M=512 减少约 2.67% 的实测 DRAM 字节，此形状总延迟仍有小幅退化。[补测报告](experiment_report.md#2026-12-02-nsight-compute-补测) · [计数器 CSV](../results/profiling/counters-gb206/metrics.csv)
