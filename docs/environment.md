# 环境记录

| 项目 | 2026-12-01 检查结果 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU |
| 显存 | 12,231 MiB（`nvidia-smi`） |
| Compute Capability | 12.0，目标 `sm_120` |
| Windows 驱动 | 617.71，WDDM |
| 构建环境 | WSL2 Ubuntu 22.04，GPU 可见 |
| CUDA Toolkit / nvcc | `/usr/local/cuda`，12.8.93 |
| cuBLAS | NVIDIA 包 `libcublas-dev-12-8` 12.8.5.5-1，头文件及链接库已找到 |
| GCC C++ | 11.4.0 |
| CMake | 3.31.6，复用 WSL 已有的可执行文件 |
| Python | 3.10.12 |
| Nsight Systems | 2024.6.2 |
| Nsight Compute | CLI 2025.1.1，启动时计数器库初始化失败 |

`nvidia-smi` 报告的 CUDA 13.4 是驱动支持级别。项目实际使用 WSL 中 `nvcc --version` 确认的 Toolkit 12.8。[CUDA 12.8 Release Notes](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-toolkit-release-notes/index.html)

在本机 WSL 中，CMake 现有路径为 `/opt/unicache-20261118/venv/bin/cmake`。本项目只调用该程序，使用独立的构建目录。配置命令已成功完成 CUDA 编译器检测，并找到 cuBLAS 所属 Toolkit。

本机可在当前 shell 中运行 `export PATH="/opt/unicache-20261118/venv/bin:/usr/local/cuda/bin:$PATH"`，让 CMake、Matplotlib 和 CUDA 工具可见。`gemm_bench --info` 实跑确认 CUDA runtime 12.8、cuBLAS 12.8.5、36 个 SM，CUDA 设备 API 返回的显存为 12,203 MiB。报告的 12,231 MiB 采用上表所示的 `nvidia-smi` 口径。

在 WSL 中将 `/usr/local/cuda/bin` 加入当前 shell 的 `PATH`，再从本仓库根目录运行 CMake。使用其他 GPU 时，通过 `-DCMAKE_CUDA_ARCHITECTURES=<计算能力数字>` 指定目标。使用其他 Toolkit 路径时，同时指定 `-DCMAKE_CUDA_COMPILER=<nvcc 路径>` 和 `-DCUDAToolkit_ROOT=<Toolkit 根目录>`，并使用新的构建目录。

## 全量实验的工具

V1–V7 使用相同 CUDA Toolkit 和驱动。两个新版 Nsight 官方包从已配置的 NVIDIA WSL 软件源下载并解包到项目的 `.tools/nsight` 下。

| 工具 | 项目目录相对路径 | 结果 |
| --- | --- | --- |
| Nsight Systems 2026.1.3 | `.tools/nsight/opt/nvidia/nsight-systems/2026.1.3/bin/nsys` | GPU kernel 轨迹及 GB20x 设备采样 |
| Nsight Compute 2026.2.1 | `.tools/nsight/opt/nvidia/nsight-compute/2026.2.1` | 在 WSL 本地临时目录采集 kernel 硬件计数器 |

从仓库根目录重建独立工具目录的命令如下。

```bash
mkdir -p .tools/nsight
cd .tools/nsight
apt-get download nsight-compute-2026.2.1 nsight-systems-2026.1.3
dpkg-deb -x nsight-compute-2026.2.1_*.deb .
dpkg-deb -x nsight-systems-2026.1.3_*.deb .
```

早期检查中，Nsight Systems 对 RTX 5070 返回 `Insufficient privilege`。Windows NVIDIA App 开放 GPU Performance Counters 并重启 Windows 后，CUDA 和硬件计数器枚举均恢复。[早期权限诊断](../results/profiling/portable/gpu-metrics-access.txt) · [NVIDIA GPU Performance Counters](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

直接从含中文的 Windows 挂载路径运行 NCU 仍报 `LibraryNotLoaded`，库加载跟踪记录了 `Invalid path to LOP library`。采集脚本将 NCU 的 Linux 目标组件、section 文件和同一个 GEMM 二进制一起暂存到 WSL 本地 `/tmp` 的 ASCII 路径中运行。这一组合在 RTX 5070 上通过验证，输出直接保存到项目中。[重启后直接运行失败日志](../results/profiling/counters-after-reboot/compute-1024x1024x1024-naive.txt) · [临时路径验证](../results/profiling/counters-after-reboot/ncu-native-wsl-path-with-sections.txt) · [采集脚本](../scripts/run_ncu_suite.py)
