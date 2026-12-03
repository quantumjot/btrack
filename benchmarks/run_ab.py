#!/usr/bin/env python3
"""Orchestrate A/B benchmarks comparing C++ (main) vs Rust (rust-port) on CTC datasets."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_DATASETS = [
    "Fluo-N2DH-SIM+",
    "Fluo-N2DL-HeLa",
    "DIC-C2DH-HeLa",
    "Fluo-N3DH-SIM+",
]

DEFAULT_SEQUENCES = ["01", "02"]


def find_seg_dir(dataset_dir: Path, seq: str, seg_source: str) -> Path | None:
    """Resolve the segmentation mask directory for a CTC sequence."""
    candidates = []
    if seg_source == "ST":
        candidates.append(dataset_dir / f"{seq}_ST" / "SEG")
        candidates.append(dataset_dir / f"{seq}_GT" / "TRA")
    elif seg_source == "GT_TRA":
        candidates.append(dataset_dir / f"{seq}_GT" / "TRA")
    elif seg_source == "GT_SEG":
        candidates.append(dataset_dir / f"{seq}_GT" / "SEG")
    else:
        candidates.append(dataset_dir / seg_source)

    for c in candidates:
        if c.exists() and (any(c.glob("*.tif")) or any(c.glob("*.tiff"))):
            return c
    return None


def run_arm(
    python_exe: Path,
    runner_script: Path,
    seg_dir: Path,
    img_dir: Path | None,
    config_path: Path,
    out_dir: Path,
    update_method: str,
    features: str = "",
    shuffle_seed: int | None = None,
) -> None:
    """Invoke `run_btrack.py` in the specified Python environment."""
    cmd = [
        str(python_exe),
        str(runner_script),
        "--seg-dir",
        str(seg_dir),
        "--config",
        str(config_path),
        "--out-dir",
        str(out_dir),
        "--update-method",
        update_method,
    ]
    if img_dir is not None and img_dir.exists():
        cmd.extend(["--img-dir", str(img_dir)])
    if features:
        cmd.extend(["--features", features])
    if shuffle_seed is not None:
        cmd.extend(["--shuffle-seed", str(shuffle_seed)])

    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    runner_script = Path(__file__).resolve().parent / "run_btrack.py"
    eval_script = Path(__file__).resolve().parent / "evaluate.py"

    parser = argparse.ArgumentParser(description="Run C++ vs Rust btrack A/B benchmark on CTC data.")
    parser.add_argument("--datasets-dir", type=Path, required=True, help="Root directory with CTC datasets")
    parser.add_argument("--out-dir", type=Path, default=Path("benchmark_results"), help="Output directory")
    parser.add_argument(
        "--cpp-python",
        type=Path,
        default=None,
        help="Path to Python executable in the C++ (main) virtualenv (skip Arm A if omitted)",
    )
    parser.add_argument(
        "--rust-python",
        type=Path,
        default=Path(sys.executable),
        help="Path to Python executable in the Rust (rust-port) virtualenv",
    )
    parser.add_argument(
        "--eval-python",
        type=Path,
        default=Path(sys.executable),
        help="Path to Python executable with traccuracy installed",
    )
    parser.add_argument(
        "--legacy-config",
        type=Path,
        required=True,
        help="Path to legacy cell_config.json (used for Arm A and Arm B)",
    )
    parser.add_argument(
        "--new-config",
        type=Path,
        default=repo_root / "btrack" / "configs" / "cell_config.json",
        help="Path to new bundled cell_config.json (used for Arm C and Arm D)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="List of CTC dataset folder names to benchmark",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=DEFAULT_SEQUENCES,
        help="CTC sequence IDs to run (default: 01 02)",
    )
    parser.add_argument(
        "--seg-source",
        choices=["ST", "GT_TRA", "GT_SEG"],
        default="ST",
        help="Which CTC mask directory to use as input (default: ST, falls back to GT_TRA)",
    )
    parser.add_argument(
        "--update-method",
        choices=["exact", "approximate"],
        default="exact",
        help="Bayesian update mode",
    )
    parser.add_argument(
        "--visual-features",
        type=str,
        default="",
        help="Optional comma-separated regionprops features to enable Arm D (Rust + visual)",
    )
    parser.add_argument(
        "--check-permutation",
        action="store_true",
        help="Also run shuffled-input arms (seed=42) to test permutation invariance",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip running evaluate.py at the end",
    )
    args = parser.parse_args()

    for dataset in args.datasets:
        dataset_dir = args.datasets_dir / dataset
        if not dataset_dir.exists():
            print(f"[run_ab] Dataset not found, skipping: {dataset_dir}")
            continue

        for seq in args.sequences:
            seg_dir = find_seg_dir(dataset_dir, seq, args.seg_source)
            if seg_dir is None:
                print(f"[run_ab] No masks found for {dataset}/{seq} (source={args.seg_source}), skipping")
                continue
            img_dir = dataset_dir / seq

            base_out = args.out_dir / dataset / seq

            # Arm A: C++ (main) + legacy config
            if args.cpp_python is not None:
                run_arm(
                    args.cpp_python,
                    runner_script,
                    seg_dir,
                    None,
                    args.legacy_config,
                    base_out / "A_cpp_legacy",
                    args.update_method,
                )
                if args.check_permutation:
                    run_arm(
                        args.cpp_python,
                        runner_script,
                        seg_dir,
                        None,
                        args.legacy_config,
                        base_out / "A_cpp_legacy_shuffled",
                        args.update_method,
                        shuffle_seed=42,
                    )

            # Arm B: Rust (rust-port) + legacy config (isolates engine/solver changes)
            run_arm(
                args.rust_python,
                runner_script,
                seg_dir,
                None,
                args.legacy_config,
                base_out / "B_rust_legacy",
                args.update_method,
            )

            # Arm C: Rust (rust-port) + new default config
            run_arm(
                args.rust_python,
                runner_script,
                seg_dir,
                None,
                args.new_config,
                base_out / "C_rust_new",
                args.update_method,
            )
            if args.check_permutation:
                run_arm(
                    args.rust_python,
                    runner_script,
                    seg_dir,
                    None,
                    args.new_config,
                    base_out / "C_rust_new_shuffled",
                    args.update_method,
                    shuffle_seed=42,
                )

            # Optional Arm D: Rust + new config + visual features
            if args.visual_features:
                run_arm(
                    args.rust_python,
                    runner_script,
                    seg_dir,
                    img_dir,
                    args.new_config,
                    base_out / "D_rust_visual",
                    args.update_method,
                    features=args.visual_features,
                )

    if not args.skip_eval:
        eval_cmd = [
            str(args.eval_python),
            str(eval_script),
            "--datasets-dir",
            str(args.datasets_dir),
            "--results-dir",
            str(args.out_dir),
        ]
        print(f"\n>>> Evaluating: {' '.join(eval_cmd)}")
        subprocess.run(eval_cmd, check=True)


if __name__ == "__main__":
    main()
