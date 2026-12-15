# CUDA GEMM 学习笔记

## 从一行代码到一次 GPU 计算

对于行主序矩阵，`C[row*N + col]` 是 A 第 `row` 行与 B 第 `col` 列的点积。Kernel 入口接收 M、N、K 和三个显存指针。每个线程计算一个 `(row, col)`，在寄存器里用 FP32 `fmaf` 累加 K 次，最后写一次 C。它也负责检查 `row < M` 和 `col < N`，因此尾块能覆盖 `17×31×19` 等非整齐形状。

V0 使用 `16×16` 的 block。`blockIdx.x` 选择输出行块，`blockIdx.y` 选择输出列块。CUDA 把 `threadIdx.x` 作为变化最快的维度。一个 32 线程的 warp 包含 16 行与 2 列。Grid 由这些 block 组成，GPU 将 block 分配给 SM。同一个 block 的 warp 在所属 SM 上执行。以 `17×31` 输出为例，grid 为 `2×2`，分配了 1,024 个线程位置，其中 527 个负责有效输出。

## 从 warp 看访存

同一次 `k` 迭代里，warp 的 16 个不同行号让 A 的访问相隔 `K` 个 float，B 只访问相邻两列，C 写回则跨 16 行。`M=1` 时，V0 的每个 warp 只有两个有效 lane。在分析内存合并时，要看同一条指令在各 lane 上形成的地址集合。单个线程沿 A 的 K 维连续访问，只能说明该线程的地址顺序。[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-c-programming-guide/index.html)

A、B、C 初始驻留全局显存。硬件缓存可复用部分读取。V0 的数据复用没有显式用 shared memory 来组织，同一个 A 或 B 元素仍可能被多个线程重复发出加载。shared memory 的容量和 bank 布局会在分块阶段影响吞吐。寄存器承载当前线程的累加和及临时量，每线程用量会和每个 block 的线程数共同影响 SM 上同时驻留的 warp 数。

## CPU 参考和 cuBLAS 对照

CPU 对相同的 FP32 输入用 double 做乘加，减少参考值自身的舍入误差。分别校验 V0 和 cuBLAS。小形状逐元素比较，大形状均匀抽取 128 个输出，计算每个点积的全部 K 项。检验失败会返回非零退出码。

cuBLAS 用列主序解释同一片显存，行主序的 B 对应列主序的 `Bᵀ`，A 对应 `Aᵀ`。因此把 B 放在第一个输入，A 放在第二个输入，把 `Cᵀ = Bᵀ Aᵀ` 写到 C 的缓冲区。传给 cuBLAS 的输出维度顺序为 N、M，`lda=N`、`ldb=K`、`ldc=N`。`CUBLAS_COMPUTE_32F_PEDANTIC` 让它与 V0 在 FP32 计算口径下比较。[cuBLAS API](https://docs.nvidia.com/cuda/archive/12.8.2/cublas/index.html)

## 从形状推导性能假设

一次 GEMM 通常计 `2MNK` 次浮点操作。如果 A、B 各从显存读取一次，C 写一次，最低数据量是 `4(MK+KN+MN)` 字节。固定 `N=K=4096`，这个理想模型下 `M=1` 约为 0.50 FLOP/byte，`M=512` 是 102.4 FLOP/byte。模型说明增大 M 可以摊薄 B 的读取成本。实际 Roofline 要结合内核实测 DRAM 字节、可达带宽和当前精度下的可达峰值计算。

CUDA Event 记录同一 stream 上的两个时间戳。两次记录之间放入一批同一算法的调用，批耗时除以调用次数。计时包含这段设备时间内的执行与可能的提交间隙。输入生成、分配、拷贝和参考校验另在计时区间外完成。[CUDA Event API](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-runtime-api/group__CUDART__EVENT.html)

## V1 和 V2 · 从地址合并到 block 内复用

V1 把 x lane 映射到列。同一轮 A 变成两个半 warp 内的广播，B 读和 C 写变为相邻列。可以分别写出一个 warp 的 32 个地址，数落入多少对齐 sector。V2 再让整个 block 协作加载 A 和 B，用第一个 barrier 等待所有加载，用第二个 barrier 防止过早覆写。边界线程写零到 shared memory 并继续参与 barrier，最后才跳过无效输出。

shared memory 的 bank conflict 看同一 warp 的某次 shared 访存指令。多个 lane 取同一地址时可以广播，多个不同地址落在同一个 bank 则可能需要多次处理。可以手算 V2 的 `a_tile[y][k]`、`b_tile[k][x]`，再与 V3 中间隔 4 列的 B 访问比较。热点需要用实际 shared bank conflict 指标确认。[NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-c-programming-guide/index.html)

## V3 和 V4 · 多个累加器与对齐

V3 在每个 lane 中维护 8 或 16 个独立的部分和。同一 A 读值可用于四列，同一 B 读值可用于多个输出行，增加寄存器复用和独立 FMA。寄存器或静态 shared memory 用量会影响可驻留 warp 数，实际 active warp 比例还受网格大小、等待和调度影响。可以先看 cuobjdump 的 REG、SHARED、STACK、LOCAL，再用 Nsight Compute 测 achieved occupancy。

V4 让对齐的读写每条指令覆盖四个 float。每个地址都要满足 16 字节对齐、剩余元素要足够。以 N=31 为例，前一行末尾不足四个元素，而且第二行起始地址也未必对齐，因此分别检查边界和实际指针。

## V5 · 两个缓冲区的生命周期

V5 先发出 tile 0 的异步加载。第 k 轮先把 tile k+1 发往另一份缓冲区，然后等待 tile k 的 copy group 并做块级同步，开始计算 tile k。所有读取结束后同步，下一轮才复用相同的存储。最后一轮用 `wait_group 0` 扫尾。串行对照把下一次预取放到本轮计算后，可以量化预取顺序带来的差别。[PTX ISA](https://docs.nvidia.com/cuda/archive/12.8.2/parallel-thread-execution/index.html)

## V6 和 V7 · 用同口径对照检验收益

V6 的一个 warp 通过 WMMA 计算一块 16×16 输出。线程共同加载 fragment 和执行 MMA。四个 warp 共享对齐的输入 tile，先把 accumulator 写到 shared memory，再做带边界掩码的全局写回。FP16 和 BF16 分开与相同输入及 FP32 累加的 cuBLAS 比较，CPU double 参考读取转换后的输入。

V7 的对照两边都计算 `SiLU(A×B+bias)`。分离版把 GEMM 和 bias 的中间结果写回，再由下一 kernel 读取。融合版在写 C 前将 bias 和 SiLU 应用到寄存器里的结果。输出轮次和 launch 数由代码与轨迹验证，实际 DRAM 流量还取决于缓存。融合总延迟包括额外的寄存器需求和 epilogue 指令。[实验报告](experiment_report.md)
