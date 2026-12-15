"""Collect GB206 kernel counters from the GEMM benchmark on WSL."""

import argparse
import csv
import math
import shlex
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from run_profiling import KERNEL_NAMES, METRICS


FIELDS = (
    "duration_ns", "sm_throughput_pct", "dram_throughput_pct", "dram_read_bytes", "dram_write_bytes",
    "achieved_occupancy_pct", "registers_per_thread", "shared_allocated_bytes",
    "global_load_sectors", "global_load_requests", "global_store_sectors", "global_store_requests",
    "shared_load_bank_conflicts", "shared_store_bank_conflicts", "tensor_active_pct",
)
SQUARE = (1024, 1024, 1024)
DECODE = (8, 4096, 4096)
PREFILL = (512, 4096, 4096)
CASES = (
    (SQUARE, ("naive", "v1", "v2-8", "v2-16", "v2-32", "v3-2x4", "v3-4x4", "v4",
              "v5-serial", "v5", "cublas", "v6-fp16", "cublas-fp16", "v6-bf16",
              "cublas-bf16", "v7-split", "v7-fused")),
    (DECODE, ("naive", "v1", "v2-8", "v2-32", "v5-serial", "v5", "cublas",
              "v6-fp16", "cublas-fp16")),
    ((4096, 4096, 4096), ("v4", "v5-serial", "v5", "cublas")),
    (PREFILL, ("v4", "v5", "cublas", "v7-split", "v7-fused")),
    ((256, 256, 256), ("v7-split", "v7-fused")),
)


def stage_tool(root, binary, scratch):
    # Moving both the target profiler and application out of /mnt/d avoids the LOP path error.
    target = Path("target/linux-desktop-glibc_2_11_3-x64")
    shutil.copytree(root / target, scratch / target, symlinks=True)
    shutil.copytree(root / "sections", scratch / "sections", symlinks=True)
    executable = scratch / "gemm_bench"
    shutil.copy2(binary, executable)
    return scratch / target / "ncu", executable


def read_metrics(log):
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = list(csv.reader(line for line in lines if line.startswith('"')))
    if len(rows) < 3:
        raise ValueError(f"{log.name}: NCU produced no kernel metrics; inspect the capture log")
    header, units, *values = rows
    positions = [header.index(metric) for metric in METRICS]
    for field, unit in (("duration_ns", "ns"), ("dram_read_bytes", "byte"), ("dram_write_bytes", "byte")):
        if units[positions[FIELDS.index(field)]] != unit:
            raise ValueError(f"{log.name}: unexpected unit for {field}")

    for row in values:
        if not row or not row[0].isdecimal():
            continue
        counters = {name: float(row[index]) for name, index in zip(FIELDS, positions, strict=True)}
        if not all(math.isfinite(value) and value >= 0 for value in counters.values()):
            raise ValueError(f"{log.name}: invalid hardware counter value")
        yield {"kernel_id": int(row[0]), "kernel": row[header.index("Kernel Name")], **counters}


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else ""


def profile_case(tool, executable, shape, algorithm, out, resume):
    fusion = algorithm.startswith("v7-")
    split = algorithm == "v7-split"
    count = 3 if split else 1
    kernel = KERNEL_NAMES.get(algorithm, "gemm|gemv|Gemm|Gemv")
    if split:
        kernel += "|bias_kernel|silu_kernel"
    replay, cache = ("application", "none") if fusion else ("kernel", "all")
    name = f"{'x'.join(map(str, shape))}-{algorithm}"
    report = out / name
    command = [
        str(tool), "--kernel-name-base", "demangled", "--kernel-name", f"regex:{kernel}",
        "--launch-skip", str(2 * count),
        "--launch-count", str(count), "--clock-control", "none", "--replay-mode", replay,
        "--cache-control", cache, "--metrics", ",".join(METRICS), "--csv", "--page", "raw",
        "--export", str(report), str(executable), "--shape", *map(str, shape), "--algorithm",
        algorithm, "--warmup", "1", "--iterations", "1", "--batches", "1",
    ]
    log_path = report.with_suffix(".txt")
    if not (resume and log_path.is_file()):
        with log_path.open("x", encoding="utf-8") as log:
            log.write(shlex.join(command) + "\n\n")
            log.flush()
            subprocess.run(command, cwd=executable.parent, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=100)
    result = list(read_metrics(log_path))
    if len(result) != count:
        raise ValueError(f"{name}: expected {count} kernel records, found {len(result)}")
    if split and any(k not in row["kernel"] for k, row in zip(
            ("vectorized_gemm_kernel", "bias_kernel", "silu_kernel"), result, strict=True)):
        raise ValueError(f"{name}: unexpected split epilogue launch order")
    return replay, cache, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncu-root", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("build/gemm_bench"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse existing kernel logs and rebuild metrics.csv.")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    out = args.out_dir.resolve()
    fields = ("m", "n", "k", "algorithm", "replay", "cache", "kernel_id", "kernel", *FIELDS,
              "global_load_sectors_per_request", "global_store_sectors_per_request")

    with tempfile.TemporaryDirectory(prefix="gemm-ncu-", dir="/tmp") as temporary:
        tool, executable = stage_tool(args.ncu_root.resolve(), binary, Path(temporary))
        version = subprocess.check_output([tool, "--version"], text=True)
        device = subprocess.check_output([executable, "--info"], text=True)
        environment = out / "environment.txt"
        if not environment.exists():
            environment.write_text(f"Started (UTC): {datetime.now(timezone.utc).isoformat()}\n{version}{device}",
                                   encoding="utf-8")
        with (out / "metrics.csv").open("w" if args.resume else "x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            for shape, algorithms in CASES:
                for algorithm in algorithms:
                    replay, cache, rows = profile_case(tool, executable, shape, algorithm, out, args.resume)
                    m, n, k = shape
                    for row in rows:
                        writer.writerow({
                            "m": m, "n": n, "k": k, "algorithm": algorithm, "replay": replay, "cache": cache,
                            **row,
                            "global_load_sectors_per_request": ratio(row["global_load_sectors"],
                                                                      row["global_load_requests"]),
                            "global_store_sectors_per_request": ratio(row["global_store_sectors"],
                                                                       row["global_store_requests"]),
                        })
                    stream.flush()
                    print(f"{shape} {algorithm}: {len(rows)} kernel record(s)", flush=True)


if __name__ == "__main__":
    main()
