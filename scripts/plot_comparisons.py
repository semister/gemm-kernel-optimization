import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


FP32 = {
    "v0_naive": ("V0 Naive", "#738095"),
    "v1_coalesced": ("V1 Coalesced", "#9D5AA3"),
    "v2_tile16": ("V2 Shared 16×16", "#BD7823"),
    "v3_reg4x4": ("V3 Registers 4×4", "#3679A8"),
    "v4_vectorized": ("V4 float4", "#258675"),
    "v5_double_buffered": ("V5 Async pipeline", "#173D89"),
    "cublas_fp32_pedantic": ("cuBLAS strict FP32", "#CA4633"),
}
TILES = (
    {
        "v2_tile8": ("8×8", "#BD7823"),
        "v2_tile16": ("16×16", "#3679A8"),
        "v2_tile32": ("32×32", "#258675"),
    },
    {"v3_reg2x4": ("2×4", "#BD7823"), "v3_reg4x4": ("4×4", "#3679A8")},
)
GROUPS = ("square", "inference")
HEADERS = ("Square (M = N = K)", "Inference shapes (N = K = 4096)")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as data:
        return list(csv.DictReader(data))


def lines(axis, rows, group, series, field):
    for name, (label, color) in series.items():
        selected = sorted((row for row in rows if row["group"] == group and row["algorithm"] == name),
                          key=lambda row: int(row["m"]))
        x = [int(row["m"]) for row in selected]
        y = [float(row[field]) for row in selected]
        axis.plot(x, y, "o-", color=color, label=label, linewidth=1.6, markersize=4)
    axis.set_xscale("log", base=2)
    axis.set_xticks(x, [str(m) for m in x])
    axis.set_yscale("log")
    axis.grid(axis="y", alpha=0.24)


def save(figure, out, name):
    figure.savefig(out / name, dpi=180, facecolor="white")
    plt.close(figure)


def plot_fp32(rows, out):
    figure, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained", sharex="col")
    metrics = (
        ("median_ms", "Median latency (ms)"),
        ("median_tflops", "Effective TFLOP/s"),
        ("pct_of_cublas", "cuBLAS throughput (%)"),
    )
    for column, group in enumerate(GROUPS):
        axes[0, column].set_title(HEADERS[column])
        axes[2, column].set_xlabel("M")
        for row, (metric, label) in enumerate(metrics):
            lines(axes[row, column], rows, group, FP32, metric)
            if column == 0:
                axes[row, column].set_ylabel(label)
    axes[0, 1].legend(loc="upper left", fontsize=8, ncol=2, framealpha=0.9)
    figure.suptitle("FP32 GEMM progression on RTX 5070 Laptop")
    save(figure, out, "fp32-versions.png")


def plot_tiles(rows, out):
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained", sharex="col")
    for column, group in enumerate(GROUPS):
        axes[0, column].set_title(HEADERS[column])
        axes[1, column].set_xlabel("M")
        for row, series in enumerate(TILES):
            lines(axes[row, column], rows, group, series, "median_ms")
            axes[row, column].legend()
    axes[0, 0].set_ylabel("Shared tile (ms)")
    axes[1, 0].set_ylabel("Register tile (ms)")
    figure.suptitle("Tile sizes behave differently across shapes")
    save(figure, out, "tiles.png")


def plot_mixed(root, out):
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained", sharex="col")
    for column, group in enumerate(GROUPS):
        axes[0, column].set_title(HEADERS[column])
        axes[1, column].set_xlabel("M")
        for row, dtype in enumerate(("fp16", "bf16")):
            series = {f"v6_wmma_{dtype}": ("V6 WMMA", "#173D89"),
                      f"cublas_{dtype}_acc32": ("cuBLAS", "#CA4633")}
            lines(axes[row, column], read_csv(root / dtype / "summary.csv"), group, series, "median_tflops")
            axes[row, column].legend()
            if column == 0:
                axes[row, column].set_ylabel(f"{dtype.upper()} TFLOP/s")
    figure.suptitle("Tensor Core GEMM with matching FP32 accumulation")
    save(figure, out, "mixed-precision.png")


def plot_fusion(rows, out):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    series = {
        "v7_separate_bias_silu": ("GEMM + bias + SiLU (3 launches)", "#CA4633"),
        "v7_fused_bias_silu": ("Fused (1 launch)", "#173D89"),
    }
    for column, group in enumerate(GROUPS):
        axis = axes[column]
        lines(axis, rows, group, series, "median_ms")
        axis.set_title(HEADERS[column])
        axis.set_xlabel("M")
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Median latency (ms)")
    figure.suptitle("V7 end-of-GEMM bias and SiLU fusion")
    save(figure, out, "fusion.png")


def plot_roofline(rows, calibration, out):
    measured = {metric: statistics.median(float(row["value"]) for row in calibration if row["metric"] == metric)
                for metric in ("streaming_copy", "fp32_fma")}
    bandwidth = measured["streaming_copy"]
    compute = measured["fp32_fma"]
    intensity = np.geomspace(0.3, 900, 200)
    figure, axis = plt.subplots(figsize=(9, 5.5), layout="constrained")
    axis.plot(intensity, np.minimum(intensity * bandwidth / 1000, compute), color="#333E50", linestyle="--",
              label=f"Calibrated FP32 roof ({bandwidth:.0f} GB/s, {compute:.2f} TFLOP/s)")
    for name in ("v0_naive", "v1_coalesced", "v5_double_buffered", "cublas_fp32_pedantic"):
        label, color = FP32[name]
        xs, ys = [], []
        for row in rows:
            if row["algorithm"] != name:
                continue
            m, n, k = (int(row[key]) for key in ("m", "n", "k"))
            xs.append(2 * m * n * k / (4 * (m * k + k * n + m * n)))
            ys.append(float(row["median_tflops"]))
        axis.scatter(xs, ys, color=color, s=26, label=label)
    axis.set(xscale="log", yscale="log", xlabel="Arithmetic intensity at minimum matrix traffic (FLOP/byte)",
             ylabel="Measured effective TFLOP/s", title="FP32 Roofline with modelled arithmetic intensity")
    axis.grid(axis="y", alpha=0.24)
    axis.legend(fontsize=8)
    save(figure, out, "roofline.png")


def plot_ncu_roofline(rows, calibration, out):
    series = {
        "naive": FP32["v0_naive"],
        "v1": FP32["v1_coalesced"],
        "v3-4x4": FP32["v3_reg4x4"],
        "v4": FP32["v4_vectorized"],
        "v5": FP32["v5_double_buffered"],
        "cublas": FP32["cublas_fp32_pedantic"],
    }
    markers = {1024: ("o", "1024³"), 4096: ("s", "4096³"),
               8: ("^", "8×4096×4096"), 512: ("D", "512×4096×4096")}
    measured = {metric: statistics.median(float(row["value"]) for row in calibration if row["metric"] == metric)
                for metric in ("streaming_copy", "fp32_fma")}
    bandwidth = measured["streaming_copy"]
    compute = measured["fp32_fma"]
    points = []
    for row in rows:
        if row["algorithm"] not in series or row["cache"] != "all":
            continue
        traffic = float(row["dram_read_bytes"]) + float(row["dram_write_bytes"])
        if traffic > 0:
            m, n, k = (int(row[key]) for key in ("m", "n", "k"))
            operations = 2 * m * n * k
            points.append((row["algorithm"], m, operations / traffic,
                           operations / (1000 * float(row["duration_ns"]))))

    figure, axis = plt.subplots(figsize=(9, 5.5), layout="constrained")
    intensities = [point[2] for point in points]
    intensity = np.geomspace(min(intensities) * 0.65, max(intensities) * 1.5, 200)
    roof, = axis.plot(intensity, np.minimum(intensity * bandwidth / 1000, compute),
                     color="#333E50", linestyle="--",
                     label=f"FP32 calibration ({bandwidth:.0f} GB/s, {compute:.2f} TFLOP/s)")
    for algorithm, m, x, y in points:
        color = series[algorithm][1]
        hollow = algorithm == "cublas"
        axis.scatter(x, y, facecolors="none" if hollow else color, edgecolors=color,
                     marker=markers[m][0], s=68 if hollow else 48, zorder=4 if hollow else 3)
    algorithms = [Line2D([], [], linestyle="none", marker="o", color=color, label=label,
                         markerfacecolor="none" if name == "cublas" else color)
                  for name, (label, color) in series.items()]
    shapes = [Line2D([], [], linestyle="none", marker=marker, color="#414D5C", label=label)
              for marker, label in markers.values()]
    axis.add_artist(axis.legend(handles=[roof, *algorithms], loc="upper left", fontsize=8))
    axis.legend(handles=shapes, title="M × N × K", loc="lower center", fontsize=8, title_fontsize=8, ncol=2)
    axis.set(xscale="log", yscale="log", xlabel="Measured DRAM arithmetic intensity (FLOP/byte)",
             ylabel="Effective TFLOP/s (NCU kernel duration)", title="FP32 Roofline on RTX 5070 Laptop")
    axis.grid(axis="y", alpha=0.24)
    save(figure, out, "roofline-ncu.png")


def main():
    parser = argparse.ArgumentParser(description="Plot comparisons from the full benchmark and calibration CSVs.")
    parser.add_argument("--suite", type=Path, default=Path("results/raw/full"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures/full"))
    parser.add_argument("--counters", type=Path, help="Optional NCU counters CSV for a measured DRAM Roofline.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp32 = read_csv(args.suite / "fp32" / "summary.csv")
    plot_fp32(fp32, args.out_dir)
    plot_tiles(fp32, args.out_dir)
    plot_mixed(args.suite, args.out_dir)
    plot_fusion(read_csv(args.suite / "fusion" / "summary.csv"), args.out_dir)
    calibration = read_csv(args.suite / "roofline-calibration.csv")
    plot_roofline(fp32, calibration, args.out_dir)
    if args.counters:
        plot_ncu_roofline(read_csv(args.counters), calibration, args.out_dir)


if __name__ == "__main__":
    main()
