# 代码与实验来源

本地基线为 `6f9c88ed3a4c6650468639ea2dd796154f445078`。V0–V7 的代码实现、测试与性能采集由 Codex 完成，原始 11 条提交保存在本地备份中。公开仓库以一次导入保留这些代码与基准结果。

| 原始日期 | 原始提交 | 内容 |
| --- | --- | --- |
| 2026-12-01 | `6ff33df` | Initialize CUDA GEMM project and record toolchain |
| 2026-12-01 | `e602c63` | Implement and measure FP32 GEMM baselines |
| 2026-12-01 | `8adb5a6` | V1 coalesce row-major GEMM accesses |
| 2026-12-01 | `f1f2e42` | V2 compare three shared-memory tile sizes |
| 2026-12-01 | `fe18865` | V3 measure two register tile configurations |
| 2026-12-01 | `0031fd0` | V4 vectorize aligned global loads and stores |
| 2026-12-01 | `70c2f19` | V5 pipeline async copies with a serial control |
| 2026-12-01 | `586ef9e` | V6 implement FP16 and BF16 Tensor Core GEMM |
| 2026-12-01 | `76f0ece` | V7 compare fused and separate bias and SiLU epilogues |
| 2026-12-01 | `311073a` | Publish full GEMM benchmarks and profiling analysis |
| 2026-12-02 | `6f9c88e` | Capture GB206 kernel counters and measured Roofline |

## 公开仓库的提交记录

`semister` 在 2026 年 12 月 15 日使用 Codex 整理并导入[基线](https://github.com/semister/gemm-kernel-optimization/commit/6d673822e38f7533c8a8fb0afce0e942c0db7598)。导入提交标识归档者，原始实现的来源如上。后续 `Archive:` 提交沿用本地归档的作者日期。日期依据快照时间或该批文件中最晚的修改时间，只表示材料留存时间。提交者时间记录本次导入。

| 材料时间（UTC+8） | 归档提交 | 内容 | 日期依据 |
| --- | --- | --- | --- |
| 2026-12-07 16:20 | [`9714caeed`](https://github.com/semister/gemm-kernel-optimization/commit/9714caeed2097d361bd2660354d039e76d40f8f2) | 补充三轮 cuBLAS 对照、融合算子基准和原始计时 | `results/cublas-resume-20261207-081527/small-m-single-3.csv` |

## 核查范围

已将实验记录中的本机目录替换为通用路径。历史记录中的模型、原始语料和主机控制程序未随仓库分发。README 中的离线核验命令只检查已保存的数据。复跑性能实验需要相应的硬件与软件环境。
