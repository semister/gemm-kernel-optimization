# CUDA GEMM 实验报告

## V0–V7 全量验证

在同一 RTX 5070 Laptop 上实测 5 个方阵和 6 个推理形状，共 187 个算法配置与形状组合。每个组合预热 3 次，计时 7 批，每批 5 次，共保存 1,309 条批次记录。CUDA Event 覆盖同一 stream 上的设备时间窗口，包含融合对照各自完整的 GEMM、Bias、SiLU 操作。输入驻留显存，上传、分配和 CPU 校验在计时窗口外。FP32、FP16、BF16 与融合各自运行同口径对照。[FP32 数据](../results/raw/full/fp32/) · [FP16 数据](../results/raw/full/fp16/) · [BF16 数据](../results/raw/full/bf16/) · [融合数据](../results/raw/full/fusion/)

CTest 对 17 个实现与对照配置在 12 种边界形状上逐元素验证，包含 M/N/K=1、非整齐矩形、长 K、向量尾部与跨 block 的 cp.async 边界。全量 benchmark 独立抽查每个组合的 128 个输出。FP32、FP16、BF16、融合的最大绝对误差依次为 1.401e-4、4.350e-4、3.313e-4 和 1.382e-4，最大误差占各自容差的比例为 0.259、0.612、0.455、0.268。低精度 CPU 参考以已转换的输入做 double 累加。报告保留短轮初测和全量复测，性能会随运行状态变化。

## FP32 测量

| 1024³ 同轮比较 | 延迟中位数 (ms) | TFLOP/s | 相对 V0 | 同口径 cuBLAS 吞吐 |
| --- | ---: | ---: | ---: | ---: |
| V0 | 6.7904 | 0.316 | 1.00× | 3.2% |
| V1 | 1.5042 | 1.428 | 4.51× | 14.4% |
| V2 16×16 | 1.2460 | 1.723 | 5.45× | 17.4% |
| V3 4×4 | 0.4273 | 5.026 | 15.89× | 50.8% |
| V4 | 0.3194 | 6.723 | 21.26× | 68.0% |
| V5 串行异步 | 0.2992 | 7.176 | 22.69× | 72.6% |
| V5 流水 | 0.2791 | 7.693 | 24.33× | 77.8% |
| cuBLAS strict FP32 | 0.2171 | 9.892 | 31.28× | 100% |

- V2 的 8×8、16×16、32×32 分别在 M=8、1024³、M=512 的各自对照中最快。M=8 时 8×8 为 0.320 ms，32×32 为 0.833 ms。M=512 时 32×32 为 15.677 ms，8×8 为 41.918 ms。
- V3 4×4 在 1024³ 约为 V2 16×16 的 2.92×；M=8 时 V3 4×4 为 0.737 ms，V2 8×8 为 0.320 ms。大 tile 对小 M 的有效工作比例和并行 block 数不利。
- M=8 时 V5 串行异步为 0.418 ms，流水为 0.265 ms，达到 cuBLAS 的 98.0% 吞吐。同轮 M=1 的 V5 为 0.282 ms，cuBLAS 为 0.190 ms。M=512 的 V5 为 3.655 ms，达到 cuBLAS 的 73.1%。[FP32 汇总](../results/raw/full/fp32/summary.csv)
- 全量 4096³ 上 V5 流水为 29.273 ms，V4 为 27.766 ms，V5 慢 5.4%。异步路径的收益需要与资源占用和同步成本一起衡量，V5 的编译资源为 66 个寄存器/线程与 9,216 B shared，V4 为 61 个与 5,120 B。[Tile 对比](../results/figures/full/tiles.png) · [FP32 性能图](../results/figures/full/fp32-versions.png)

第一轮 4096³ 定向复测按每批 10 次、9 批计算中位数。V4、V5 串行、V5 流水分别为 27.480、34.893、30.247 ms。批均值范围有交叠，Nsight Systems 的 kernel 计时也有较大波动。后续 NCU 补测和重启后复测见下文。[第一轮复测 CSV](../results/raw/full/fp32-4096-recheck.csv) · [复测轨迹](../results/profiling/final/systems-4096x4096x4096-v4_v5-serial_v5.txt)

## V6 与 V7 的同口径测量

| 设置 | 形状 | 实现延迟 | 对照延迟 | 相对结果 |
| --- | --- | ---: | ---: | ---: |
| FP16 WMMA / cuBLAS | 1024³ | 0.2181 ms | 0.0632 ms | cuBLAS 吞吐的 29.0% |
| BF16 WMMA / cuBLAS | 1024³ | 0.2397 ms | 0.0587 ms | cuBLAS 吞吐的 24.5% |
| FP16 WMMA / cuBLAS | 8×4096×4096 | 0.2588 ms | 0.0586 ms | cuBLAS 吞吐的 22.6% |
| BF16 WMMA / cuBLAS | 8×4096×4096 | 0.2661 ms | 0.0571 ms | cuBLAS 吞吐的 21.4% |
| Bias + SiLU 融合 / 分离 | 256³ | 0.0238 ms | 0.0309 ms | 1.30× |
| Bias + SiLU 融合 / 分离 | 1024³ | 0.2567 ms | 0.2799 ms | 1.09× |
| Bias + SiLU 融合 / 分离 | 512×4096×4096 | 3.4503 ms | 3.3693 ms | 0.977× |

V6 的两种精度都用同一量化输入的 CPU 参考值校验。当前 WMMA block 覆盖 32 行，M=8 只有四分之一的输出行有效，还有搬运、同步和写回的成本。V7 减少两次 kernel launch，以及 C 的两次全局读写轮次。256³ 的轨迹实际捕获 11 次 GEMM 调用，对应分离版 33 个计算 kernel、融合版 11 个。M=512 的融合在短轮和全量运行中均略慢，编译器为融合与原 V4 都报告 61 个寄存器/线程。[混合精度图](../results/figures/full/mixed-precision.png) · [融合图](../results/figures/full/fusion.png) · [分离轨迹](../results/profiling/final/systems-256x256x256-v7-split.txt) · [融合轨迹](../results/profiling/final/systems-256x256x256-v7-fused.txt)

## 编译资源与运行时证据

| kernel / 配置 | 寄存器/线程 | cuobjdump SHARED (B) |
| --- | ---: | ---: |
| V0、V1 | 38 / 38 | 0 / 0 |
| V2 8×8、16×16、32×32 | 40 / 40 / 38 | 1,536 / 3,072 / 9,216 |
| V3 2×4、4×4 | 48 / 56 | 4,096 / 5,120 |
| V4 | 61 | 5,120 |
| V5 串行、流水 | 66 / 66 | 9,216 / 9,216 |
| V6 FP16、BF16 | 38 / 42 | 7,168 / 7,168 |
| V7 融合 | 61 | 5,120 |

以上编译产物的 STACK 和 LOCAL 均为 0。SASS 包含 V4 的 128-bit 读写、V5 的异步 global-to-shared 加载及 V6 的 HMMA。Nsight Systems 采集了代表性形状上各阶段的 kernel 轨迹。运行时寄存器及共享内存分配、DRAM/SM 吞吐、achieved occupancy、bank conflicts 和 Tensor 管线活跃度见 NCU 补测。[编译资源](../results/profiling/portable/resources-full.txt) · [SASS 节选](../results/profiling/portable/sass-excerpts.txt) · [轨迹](../results/profiling/final/) · [计数器 CSV](../results/profiling/counters-gb206/metrics.csv)

## Roofline

128 MiB 流式拷贝实测 263.10 GB/s，独立 FP32 FMA 链实测 21.38 TFLOP/s。用这两个实测中位数标定参考线。图中的横坐标用 A、B 各读一次、C 写一次的最小矩阵数据模型，纵坐标来自同轮实测。重复执行的 GEMM 可能命中 32 MiB L2，而且 copy 同时读写，和小 M 下以读 B 为主的模式不同，因此部分实测点会高于参考斜线。定量定位 DRAM 瓶颈时应以实际 DRAM 计数替代矩阵流量估计。[校准 CSV](../results/raw/full/roofline-calibration.csv) · [Roofline 图](../results/figures/full/roofline.png)

实测版 Roofline 使用每个 NCU kernel 的 `2MNK / (DRAM read bytes + DRAM write bytes)` 及相同 kernel 的 `2MNK / kernel duration`。参考线沿用前面的微基准校准，点值和参考线来自各自的测量。1024³ 的输出在 kernel 计数窗口内观察到零 DRAM 写入，因此实测版横轴与最小矩阵数据模型有差异。[实测 DRAM Roofline](../results/figures/full/roofline-ncu.png)

## 2026-12-02 Nsight Compute 补测

此前 Windows 报 Code 43，普通 CUDA 也无法启动。Windows 重启后，RTX 5070 和硬件计数器枚举恢复。直接在 Windows 挂载路径运行 NCU 仍遇到 LOP 库路径错误。将 NCU 2026.2.1 和 GEMM 二进制一起暂存到 WSL 本地 ASCII 路径后，完成 37 组采集，共 43 条 kernel 记录。分析使用 NCU 的 kernel duration，前面的 CUDA Event 重复计时另作性能对照。[早期失败日志](../results/profiling/counters-smoke/compute-1024x1024x1024-naive.txt) · [复现环境](environment.md) · [原始采集与 CSV](../results/profiling/counters-gb206/)

普通 GEMM 使用 kernel replay，NCU 在采集前清空缓存。V7 的两条路径均用 application replay 并保留缓存，采集一次校验和一次预热之后的计算。DRAM 字节使用 GB206 的 `dram__bytes_op_read.sum` / `dram__bytes_op_write.sum`。Achieved occupancy 是 active SM cycles 上的驻留 warp 比例。SM 吞吐百分比是 Nsight 的管线指标，可结合实际时长、访存指标和算力一起解读。[NVIDIA Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

### 合并访存、分块与向量化

| 1024³ 配置 | NCU kernel 延迟 | Global load sectors/request | Global store sectors/request | Achieved occupancy |
| --- | ---: | ---: | ---: | ---: |
| V0 | 5.731 ms | 8.50 | 16.00 | 98.04% |
| V1 | 1.426 ms | 2.00 | 4.00 | 97.85% |
| V2 16×16 | 1.092 ms | 4.00 | 4.00 | 97.96% |
| V3 4×4 | 0.447 ms | 4.00 | 16.00 | 58.04% |
| V4 | 0.293 ms | 16.00 | 16.00 | 59.58% |
| V5 串行异步 | 0.279 ms | 16.00 | 16.00 | 42.62% |
| V5 流水 | 0.250 ms | 16.00 | 16.00 | 44.62% |

- V0 与 V1 各发出 6,711 万次 global load requests，V1 把总 load sectors 从 5.704 亿降到 1.342 亿。两者实际读 DRAM 均约 8 MiB。这个对照验证了合并访存降低 L1 请求处理的 sector 数，且此形状的 DRAM 流量变化很小。
- V2 16×16 的全局 load requests 降到 419 万。V2 32×32 的 occupancy 为 66.55%，并记录了 625,619 次 shared store bank conflicts。V3 4×4 用 56 个寄存器/线程，occupancy 低于 V2 16×16，同时依靠寄存器复用缩短 kernel 时长。
- V3 4×4 和 V4 的总 load sectors 均为 4,194,304。V4 把请求从 1,048,576 降到 262,144，每个向量请求包含更多字节，因此单请求的 sector 数上升。[计数器 CSV](../results/profiling/counters-gb206/metrics.csv)

### Decode、流水与 Tensor Core

M=8、N=K=4096 时，V5 串行与流水从 DRAM 都读取约 64.1 MiB。流水把 DRAM 吞吐从 61.29% 提到 92.66%，时长从 0.388 ms 降到 0.257 ms。针对 4096³ 的冷缓存 NCU 采集，V4 与 V5 流水的 DRAM 总流量分别为 2.104 GB 和 4.340 GB，DRAM 吞吐分别为 37.04% 和 94.19%。这一轮 NCU 时长为 19.740 ms 和 16.011 ms，排序与第一轮预热 CUDA Event 不同。两种观测口径的缓存、profiling 和运行状态均有变化。[M=8 流水原始日志](../results/profiling/counters-gb206/8x4096x4096-v5.txt) · [4096³ 流水原始日志](../results/profiling/counters-gb206/4096x4096x4096-v5.txt)

在重启后的同一台机器上，另用无 profiler 的 CUDA Event 做 4096³ 复测。V4、V5 串行、V5 流水的 9 批中位数分别为 28.83、35.61、31.40 ms，再次观察到预热条件下 V4 较快。冷缓存计数显示 V5 同时提高了 DRAM 吞吐和实际 DRAM 流量。此处的缓存状态、profiling 与时钟变化尚未被独立控制，保留两套观测。[重启后 CUDA Event 复测](../results/profiling/counters-gb206/4096-event-recheck.csv)

1024³ 上，FP16 WMMA 与同精度 cuBLAS 的 Tensor 管线活跃度为 14.22% 和 94.80%，BF16 为 13.31% 和 88.70%。FP16 下前者的 occupancy 为 79.61%，后者为 15.86%。WMMA 的 FP16 shared load bank conflicts 约为 425 万次，同精度 cuBLAS 约 1.14 万次。较多驻留 warp 与较低 Tensor 管线活跃度同时出现，后续调优可据此优先检查共享内存布局、搬运和实际可发射的 MMA 指令。[FP16 WMMA 原始日志](../results/profiling/counters-gb206/1024x1024x1024-v6-fp16.txt) · [FP16 cuBLAS 原始日志](../results/profiling/counters-gb206/1024x1024x1024-cublas-fp16.txt)

### 融合的实际 DRAM 读写

预热后的 256³、1024³ 中，分离与融合均测到 0 字节 DRAM 流量。中间结果可以在缓存中复用，减少 kernel launch 和逻辑读写仍可降低小矩阵开销。M=512、N=K=4096 时，分离版三 kernel 的 DRAM 总字节为 295,947,008，融合版为 288,032,256，下降 2.67%。三段 kernel 时长相加为 2.280 ms，融合 kernel 为 2.481 ms，方向与此前 CUDA Event 的轻微退化一致。[分离原始日志](../results/profiling/counters-gb206/512x4096x4096-v7-split.txt) · [融合原始日志](../results/profiling/counters-gb206/512x4096x4096-v7-fused.txt)

## Phase 1 历史基线

### 实验口径

- 2026-12-01 在 RTX 5070 Laptop 上运行，WSL2 Ubuntu 22.04，CUDA Toolkit 12.8，编译目标 `sm_120`，Release 构建。[环境记录](environment.md)
- V0 使用 `16×16` block，每个线程执行一条长度为 K 的 FP32 FMA 累加链。cuBLAS 使用 `cublasGemmEx` 和 `CUBLAS_COMPUTE_32F_PEDANTIC`，两种实现的输入、累加、输出均采用 FP32。
- 输入固定种子并常驻显存，单一 CUDA stream 顺序运行。每种实现预热 3 次，计时 7 批，每批 10 次，奇偶批交换先后顺序。下表为单次调用的 7 个批均值的中位数。计算吞吐按 `2MNK / t` 计算，V0 相对吞吐按 `cuBLAS 延迟 / V0 延迟` 计算。
- 计时范围是同一 stream 上两个 CUDA Event 之间的 GEMM 批次。分配、上传、下载和校验均在计时窗口外。短调用的测量可能包含 host 提交造成的 GPU 空闲间隙。每组重复使用同一输入，缓存状态由实际执行决定。[原始数据与命令](../results/raw/phase1/)

### 正确性

CTest 通过。两种 GPU 实现分别通过 10 种形状的逐元素校验，覆盖 `M/N/K=1`、矩形、block 边界及 `K=4096`。每个正式基准形状另各抽取 128 个输出对照 CPU double 累加。误差限为 `3e-6 × sqrt(K) + 2e-5 × |参考值|`。整个基准中两种实现的最大观测绝对误差均为 `1.4007e-4`，出现在 `4096³`。误差与该位置容差的比值最大为 V0 的 0.259 和 cuBLAS 的 0.179。[汇总 CSV](../results/raw/phase1/summary.csv)

### 性能

| 场景 | M×N×K | V0 延迟 (ms) | cuBLAS 延迟 (ms) | V0 TFLOP/s | V0 / cuBLAS 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 方阵 | 256×256×256 | 0.1073 | 0.01855 | 0.313 | 17.28% |
| 方阵 | 512×512×512 | 0.7441 | 0.03777 | 0.361 | 5.08% |
| 方阵 | 1024×1024×1024 | 5.979 | 0.1793 | 0.359 | 3.00% |
| 方阵 | 2048×2048×2048 | 52.57 | 1.291 | 0.327 | 2.46% |
| 方阵 | 4096×4096×4096 | 496.2 | 17.32 | 0.277 | 3.49% |
| Decode 形状 | 1×4096×4096 | 0.6184 | 0.2409 | 0.054 | 38.95% |
| Decode 形状 | 8×4096×4096 | 1.039 | 0.2578 | 0.258 | 24.82% |
| Decode 形状 | 32×4096×4096 | 3.346 | 0.2551 | 0.321 | 7.62% |
| Chunked Prefill 形状 | 128×4096×4096 | 12.64 | 0.3489 | 0.340 | 2.76% |
| Prefill 形状 | 512×4096×4096 | 54.82 | 1.616 | 0.313 | 2.95% |
| Prefill 形状 | 1024×4096×4096 | 105.7 | 2.955 | 0.325 | 2.80% |

![方阵与推理形状的基线](../results/figures/phase1.png)

方阵从 `512³` 增至 `4096³` 时，V0 吞吐在约 0.28–0.36 TFLOP/s，cuBLAS 在 7.11–13.31 TFLOP/s。`1024³` 的 7 批观测中，V0 为 5.918–6.164 ms，cuBLAS 为 0.1745–0.1859 ms。`M=512` 的 cuBLAS 批均值跨 1.439–3.420 ms，报告采用中位数，同时保留波动。本表是同一设备的一次完整基准，比较对象为模拟线性层形状的独立 GEMM。[逐批 CSV](../results/raw/phase1/batches.csv)

固定 `N=K=4096` 时，`M=1` 的 V0 仅 0.054 TFLOP/s，显著低于 `M=512` 的 0.313 TFLOP/s。前者的 cuBLAS 也从 10.63 降到 0.139 TFLOP/s，所以前者的相对比例反而更高。观察小 M 时，应同时报告绝对延迟、计算吞吐和同口径对照。

### 已观测的资源用量与待检验的瓶颈

`cuobjdump --dump-resource-usage` 显示编译后的 V0 每线程使用 38 个寄存器，静态 shared memory 和 local memory 均为 0。[资源用量记录](../results/profiling/v0-resource-usage.txt)

Nsight Compute 在连接进程后报 `LibraryNotLoaded`。Nsight Systems 生成了报告文件，SQLite 中缺少 CUDA kernel 事件。显式指定 WSL 驱动库复测，现象相同。Compute Sanitizer 则无法初始化 WDDM debugger interface。DRAM 吞吐、sector 计数、achieved occupancy 和 memcheck 结果仍待采集。NVIDIA 文档列出 WSL 的 profiler 支持和 Windows 主机侧性能计数器访问要求，当前日志不足以把故障归到权限。[采集日志](../results/profiling/) · [CUDA on WSL](https://docs.nvidia.com/cuda/archive/12.8.2/wsl-user-guide/index.html) · [Nsight Compute Release Notes](https://docs.nvidia.com/nsight-compute/ReleaseNotes/)

从代码可以推导出可验证的性能假设。V0 一个 warp 的相邻 x lane 跨行，固定 K 迭代时 A 读取地址相隔 `4K` 字节，C 写回地址相隔 `4N` 字节。每个线程还会独立发出读取，同一 block 中多个点积可共享输入的潜力留给了硬件缓存。`M=1` 时一个 warp 只有两个有效 lane，且理论最低数据量被 64 MiB 的 B 主导。这些机制可解释部分性能差异，实际 DRAM 流量以及它和计算指令对耗时的相对贡献仍需计数器验证。

### 当时的下一轮实验计划

保持 `16×16` block、同一 FMA 循环和 benchmark，只交换线程坐标对应的行列，建立 V1。在 `1024³`、`M=8`、`M=512` 上首先比较延迟、中位吞吐和内存请求的 sector 数，再验证全部 11 种形状。对 `M=1` 补测时先分析每个 warp 的有效 lane 分布，再评估小 M 专用 block 形状。按实际 GPU 指标决定何时推进共享内存分块。
