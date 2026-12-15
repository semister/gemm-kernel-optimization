"""Recalculate the December repeat measurements using the standard library."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "results/cublas-resume-20261207-081527"


def check(actual, expected, field):
    if not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(f"{field}: measured {actual}, stored {expected}")


def main():
    summary = json.loads((DATA / "per-invocation-summary.json").read_bytes())
    for name in ("square", "small-m"):
        ratios = []
        for i, result in enumerate(summary[name]["rounds"], start=1):
            timings = defaultdict(list)
            with (DATA / f"{name}-single-{i}.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    timings[row["algorithm"]].append(float(row["latency_ms"]))
            if len(timings) != 3 or any(len(times) != 100 for times in timings.values()):
                raise ValueError(f"Incomplete round: {name} {i}")
            for algo, times in timings.items():
                check(median(times), result[algo]["median_ms"], algo)
            ratio = 100 * median(timings["cublas_fp32_pedantic"]) / median(timings["v5_double_buffered"])
            check(ratio, result["v5_cublas_pct"], f"{name} round {i}")
            ratios.append(ratio)
        if len(ratios) != 3:
            raise ValueError("Expected three rounds")
        check(median(ratios), summary[name]["v5_cublas_pct_median"], name)
        print(f"{name}: V5 / strict cuBLAS throughput {median(ratios):.2f}%")
    expected = json.loads((DATA / "fusion-summary.json").read_bytes())
    fusion = defaultdict(list)
    with (DATA / "fusion.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            fusion[f"{row['round']}/{row['algorithm']}"].append(float(row["ms"]))
    if fusion.keys() != expected.keys() or len(fusion) != 6:
        raise ValueError("Missing fusion measurements")
    for key, rows in fusion.items():
        check(median(rows), expected[key]["median_ms"], key)
    print("Verified all three fusion comparisons.")


if __name__ == "__main__":
    main()
