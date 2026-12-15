import argparse
import csv
import io
import shlex
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path


SQUARE = [(size, size, size) for size in (256, 512, 1024, 2048, 4096)]
INFERENCE = [(m, 4096, 4096) for m in (1, 8, 32, 128, 512, 1024)]
RAW_FIELDS = (
    "group", "algorithm", "m", "n", "k", "batch", "warmup", "iterations", "elapsed_ms",
    "latency_ms", "tflops", "checked_elements", "max_abs_error", "max_normalized_error",
)

PREVIOUS = {
    "v1_coalesced": ("v0_naive",),
    "v2_tile8": ("v1_coalesced",),
    "v2_tile16": ("v1_coalesced",),
    "v2_tile32": ("v1_coalesced",),
    "v3_reg2x4": ("v2_tile8", "v2_tile16", "v2_tile32"),
    "v3_reg4x4": ("v2_tile8", "v2_tile16", "v2_tile32"),
    "v4_vectorized": ("v3_reg4x4",),
    "v5_async_serial": ("v4_vectorized",),
    "v5_double_buffered": ("v4_vectorized",),
    "v7_fused_bias_silu": ("v7_separate_bias_silu",),
}


def summarize(group, shape, rows):
    by_algorithm = {}
    for row in rows:
        by_algorithm.setdefault(row["algorithm"], []).append(row)
    medians = {algorithm: statistics.median(float(row["latency_ms"]) for row in samples)
               for algorithm, samples in by_algorithm.items()}
    cublas_ms = next((value for key, value in medians.items() if key.startswith("cublas_")), None)
    for algorithm, samples in by_algorithm.items():
        latencies = [float(row["latency_ms"]) for row in samples]
        median_ms = medians[algorithm]
        previous = min((key for key in PREVIOUS.get(algorithm, ()) if key in medians),
                       key=medians.get, default="")
        m, n, k = shape
        yield {
            "group": group, "m": m, "n": n, "k": k, "algorithm": algorithm,
            "median_ms": f"{median_ms:.9g}", "min_ms": f"{min(latencies):.9g}", "max_ms": f"{max(latencies):.9g}",
            "median_tflops": f"{2 * m * n * k / (median_ms * 1e9):.9g}",
            "pct_of_cublas": f"{100 * cublas_ms / median_ms:.9g}" if cublas_ms is not None else "",
            "speedup_vs_v0": f"{medians['v0_naive'] / median_ms:.9g}" if "v0_naive" in medians else "",
            "previous_algorithm": previous,
            "speedup_vs_previous": f"{medians[previous] / median_ms:.9g}" if previous else "",
            "checked_elements": samples[0]["checked_elements"],
            "max_abs_error": samples[0]["max_abs_error"],
            "max_normalized_error": samples[0]["max_normalized_error"],
        }


def main():
    parser = argparse.ArgumentParser(description="Run GEMM comparisons and retain per-batch timing.")
    parser.add_argument("--binary", type=Path, default=Path("build/gemm_bench"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--batches", type=int, default=7)
    parser.add_argument("--algorithms", default="both", help="Comma-separated algorithms from gemm_bench --help")
    parser.add_argument("--suite", choices=("full", "smoke"), default="full")
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1 or args.batches < 1:
        parser.error("warmup must be nonnegative and iterations and batches must be positive")

    binary = args.binary.resolve()
    now = datetime.now(timezone.utc)
    out = args.out_dir or Path("results/raw") / now.strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    info = subprocess.check_output([binary, "--info"], text=True)
    options = ["--warmup", str(args.warmup), "--iterations", str(args.iterations), "--batches", str(args.batches),
               "--algorithm", args.algorithms]
    (out / "environment.txt").write_text(
        f"Started (UTC): {now.isoformat()}\n"
        f"Suite: {args.suite}\n"
        f"Command template: {shlex.quote(args.binary.as_posix())} --shape M N K {shlex.join(options)}\n{info}",
        encoding="utf-8",
    )

    summary = []
    with (out / "batches.csv").open("w", encoding="utf-8", newline="") as raw_file:
        writer = csv.DictWriter(raw_file, fieldnames=RAW_FIELDS, lineterminator="\n")
        writer.writeheader()
        suites = (("square", SQUARE), ("inference", INFERENCE))
        if args.suite == "smoke":
            suites = (("square", (SQUARE[0], SQUARE[2])), ("inference", (INFERENCE[1], INFERENCE[4])))
        for group, shapes in suites:
            for shape in shapes:
                command = [binary, "--shape", *map(str, shape), *options]
                output = subprocess.check_output(command, text=True)
                rows = list(csv.DictReader(io.StringIO(output)))
                writer.writerows({"group": group, **row} for row in rows)
                raw_file.flush()
                summary.extend(summarize(group, shape, rows))
                print(f"Measured {group} {shape} ({len(rows)} batches)", flush=True)

    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
