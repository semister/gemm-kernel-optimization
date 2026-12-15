import argparse
import subprocess
import sys
from pathlib import Path


COMPARISONS = {
    "fp32": "naive,v1,v2-8,v2-16,v2-32,v3-2x4,v3-4x4,v4,v5-serial,v5,cublas",
    "fp16": "v6-fp16,cublas-fp16",
    "bf16": "v6-bf16,cublas-bf16",
    "fusion": "v7-split,v7-fused",
}


def main():
    parser = argparse.ArgumentParser(description="Measure all versions with matching precision and output operations.")
    parser.add_argument("--binary", type=Path, default=Path("build/gemm_bench"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/raw/full"))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--batches", type=int, default=7)
    args = parser.parse_args()
    if min(args.iterations, args.batches) < 1:
        parser.error("iterations and batches must be positive")

    args.out_dir.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).with_name("run_benchmark.py")
    for name, algorithms in COMPARISONS.items():
        print(f"Measuring {name}", flush=True)
        subprocess.run(
            [sys.executable, script, "--binary", args.binary, "--out-dir", args.out_dir / name,
             "--algorithms", algorithms, "--iterations", str(args.iterations), "--batches", str(args.batches)],
            check=True,
        )
    with (args.out_dir / "roofline-calibration.csv").open("x", encoding="utf-8") as result:
        subprocess.run([args.binary.resolve(), "--roofline-calibration"], stdout=result, check=True)


if __name__ == "__main__":
    main()
