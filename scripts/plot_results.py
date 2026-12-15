import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Plot Phase 1 latency and throughput from the measured summary CSV.")
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.summary.open(encoding="utf-8", newline="") as data_file:
        rows = list(csv.DictReader(data_file))

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex="col")
    series = (("v0_naive", "V0 naive", "#2365A5", "o"),
              ("cublas_fp32_pedantic", "cuBLAS strict FP32", "#BD4D30", "s"))
    for column, group in enumerate(("square", "inference")):
        for algorithm, label, color, marker in series:
            selected = [row for row in rows if row["group"] == group and row["algorithm"] == algorithm]
            x = [int(row["m"]) for row in selected]
            axes[0, column].plot(x, [float(row["median_ms"]) for row in selected],
                                 label=label, color=color, marker=marker)
            axes[1, column].plot(x, [float(row["median_tflops"]) for row in selected],
                                 color=color, marker=marker)
        axes[0, column].set_title("Square (M = N = K)" if column == 0 else "Inference shapes (N = K = 4096)")
        axes[1, column].set_xlabel("M")
        for axis in axes[:, column]:
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
            axis.set_xticks(x, [str(value) for value in x])
            axis.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Median latency (ms)")
    axes[1, 0].set_ylabel("Effective throughput (TFLOP/s)")
    axes[0, 0].legend()
    metadata = args.summary.with_name("environment.txt")
    gpu = ""
    if metadata.is_file():
        gpu = next((line.removeprefix("GPU: ") for line in metadata.read_text(encoding="utf-8").splitlines()
                    if line.startswith("GPU: ")), "")
    figure.suptitle(f"FP32 GEMM baselines | {gpu}" if gpu else "FP32 GEMM baselines")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
