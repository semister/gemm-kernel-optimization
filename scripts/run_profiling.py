import argparse
import shlex
import shutil
import sqlite3
import subprocess
from pathlib import Path


METRICS = (
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_op_read.sum",
    "dram__bytes_op_write.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_allocated",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
)

KERNEL_NAMES = {
    "naive": "naive_gemm_kernel",
    "v1": "coalesced_gemm_kernel",
    "v2-8": "shared_gemm_kernel",
    "v2-16": "shared_gemm_kernel",
    "v2-32": "shared_gemm_kernel",
    "v3-2x4": "register_gemm_kernel",
    "v3-4x4": "register_gemm_kernel",
    "v4": "vectorized_gemm_kernel",
    "v5": "double_buffer_gemm_kernel",
    "v5-serial": "double_buffer_gemm_kernel",
    "v6-fp16": "wmma_gemm_kernel",
    "v6-bf16": "wmma_gemm_kernel",
    "v7-fused": "vectorized_gemm_kernel",
    "v7-split": "vectorized_gemm_kernel",
}


def has_gpu_kernel_data(path):
    if not path.is_file():
        return False
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as database:
        tables = database.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name IN ('CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL')"
        ).fetchall()
        return any(database.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone() for (name,) in tables)


def main():
    parser = argparse.ArgumentParser(description="Capture a GEMM CUDA trace or per-kernel hardware counters.")
    parser.add_argument("--tool", choices=("compute", "systems"), required=True)
    parser.add_argument("--tool-path")
    parser.add_argument("--binary", type=Path, default=Path("build/gemm_bench"))
    parser.add_argument("--shape", type=int, nargs=3, required=True, metavar=("M", "N", "K"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/profiling"))
    parser.add_argument("--algorithm", help="A GEMM algorithm, or a comma-separated list for Nsight Systems.")
    parser.add_argument("--kernel-regex", help="Override the kernel filter for Nsight Compute.")
    parser.add_argument("--cuda-trace", choices=("cuda", "cuda-sw"), default="cuda",
                        help="Use cuda-sw to request software tracing on supported Nsight Systems versions.")
    args = parser.parse_args()
    if min(args.shape) <= 0:
        parser.error("M, N and K must be positive")

    algorithm = args.algorithm or ("naive" if args.tool == "compute" else "both")
    kernel = args.kernel_regex or KERNEL_NAMES.get(algorithm)
    if args.tool == "compute" and ("," in algorithm or not kernel):
        parser.error("Nsight Compute requires one algorithm and a known kernel or --kernel-regex")
    if any(not name.replace("-", "").isalnum() for name in algorithm.split(",")):
        parser.error("invalid algorithm names")
    binary = args.binary.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = args.tool + "-" + "x".join(map(str, args.shape))
    stem = args.out_dir / (f"{name}-{algorithm.replace(',', '_')}" if args.algorithm else name)
    gemm = [str(binary), "--shape", *map(str, args.shape), "--warmup", "2", "--batches", "1", "--algorithm", algorithm]
    if args.tool == "compute":
        tool = args.tool_path or shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
        command = [
            tool, "--kernel-name", f"regex:{kernel}", "--launch-skip", "1", "--launch-count", "1",
            "--clock-control", "none", "--metrics", ",".join(METRICS), "--csv",
            *gemm, "--iterations", "1",
        ]
    else:
        tool = args.tool_path or shutil.which("nsys") or "/usr/local/cuda/bin/nsys"
        command = [
            tool, "profile", f"--trace={args.cuda_trace}", "--sample=none", "--cpuctxsw=none", "--stats=true",
            "--output", str(stem), *gemm, "--iterations", "8",
        ]

    with stem.with_suffix(".txt").open("x", encoding="utf-8") as log:
        log.write(shlex.join(command) + "\n\n")
        log.flush()
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if args.tool == "systems" and completed.returncode == 0 and not has_gpu_kernel_data(stem.with_suffix(".sqlite")):
            log.write("\nValidation failed: Nsight Systems produced no CUDA GPU kernel events.\n")
            print(f"No CUDA GPU kernel events. Log: {log.name}")
            return 1
    print(f"Profiler exit code {completed.returncode}. Log: {log.name}")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
