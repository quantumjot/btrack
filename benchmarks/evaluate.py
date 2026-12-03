#!/usr/bin/env python3
"""Evaluate btrack A/B benchmark CTC outputs against CTC Ground Truth using traccuracy."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _extract_metric(results: list[dict[str, Any]], metric_name: str, key: str) -> Any:
    """Safely extract a metric value from traccuracy's `run_metrics` output list."""
    for entry in results:
        name = entry.get("metric", {}).get("name", "")
        if metric_name.lower() in name.lower():
            res = entry.get("results", {})
            if key in res:
                return res[key]
            # Handle DivisionMetrics nested by frame buffer (e.g. "Frame Buffer 1")
            for sub in res.values():
                if isinstance(sub, dict) and key in sub:
                    return sub[key]
    return None


def evaluate_run(gt_dir: Path, pred_dir: Path, max_frame_buffer: int = 1) -> dict[str, Any]:
    """Run traccuracy CTCMatcher + CTCMetrics + DivisionMetrics on one prediction directory."""
    try:
        from traccuracy import run_metrics
        from traccuracy.loaders import load_ctc_data
        from traccuracy.matchers import CTCMatcher
        from traccuracy.metrics import BasicMetrics, CTCMetrics, DivisionMetrics
    except ImportError as exc:
        raise RuntimeError(
            "traccuracy is required for evaluation. Install with `pip install traccuracy`."
        ) from exc

    gt_data = load_ctc_data(str(gt_dir), str(gt_dir / "man_track.txt"), run_checks=False)
    pred_data = load_ctc_data(str(pred_dir), str(pred_dir / "res_track.txt"), run_checks=False)

    results, _ = run_metrics(
        gt_data=gt_data,
        pred_data=pred_data,
        matcher=CTCMatcher(),
        metrics=[
            CTCMetrics(),
            DivisionMetrics(max_frame_buffer=max_frame_buffer),
            BasicMetrics(),
        ],
    )

    telemetry_path = pred_dir / "telemetry.json"
    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8")) if telemetry_path.exists() else {}

    return {
        "TRA": _extract_metric(results, "CTCMetrics", "TRA"),
        "DET": _extract_metric(results, "CTCMetrics", "DET"),
        "AOGM": _extract_metric(results, "CTCMetrics", "AOGM"),
        "fp_edges": _extract_metric(results, "CTCMetrics", "fp_edges"),
        "fn_edges": _extract_metric(results, "CTCMetrics", "fn_edges"),
        "ws_edges": _extract_metric(results, "CTCMetrics", "ws_edges"),
        "ns_nodes": _extract_metric(results, "CTCMetrics", "ns_nodes"),
        "div_f1": _extract_metric(results, "DivisionMetrics", "Division F1"),
        "div_mbc": _extract_metric(results, "DivisionMetrics", "Mitotic Branching Correctness"),
        "div_prec": _extract_metric(results, "DivisionMetrics", "Division Precision"),
        "div_rec": _extract_metric(results, "DivisionMetrics", "Division Recall"),
        "n_stage1": telemetry.get("n_stage1_tracks"),
        "n_final": telemetry.get("n_final_tracks"),
        "t_track_s": telemetry.get("t_track_s"),
        "t_opt_s": telemetry.get("t_optimise_s"),
        "t_total_s": telemetry.get("t_total_s"),
        "peak_rss_mb": telemetry.get("peak_rss_mb"),
    }


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def render_markdown(rows: list[dict[str, Any]]) -> str:
    """Format evaluation rows as a GitHub-flavored Markdown comparison table."""
    headers = [
        "Dataset",
        "Seq",
        "Arm",
        "TRA",
        "DET",
        "Div F1",
        "MBC",
        "FP_e",
        "FN_e",
        "WS_e",
        "Stage1",
        "Final",
        "Track(s)",
        "Opt(s)",
        "Total(s)",
        "RSS(MB)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * 3 + ["---:"] * (len(headers) - 3)) + " |",
    ]
    for r in rows:
        cols = [
            str(r["dataset"]),
            str(r["sequence"]),
            str(r["arm"]),
            _fmt(r.get("TRA"), 4),
            _fmt(r.get("DET"), 4),
            _fmt(r.get("div_f1"), 4),
            _fmt(r.get("div_mbc"), 4),
            _fmt(r.get("fp_edges"), 0),
            _fmt(r.get("fn_edges"), 0),
            _fmt(r.get("ws_edges"), 0),
            _fmt(r.get("n_stage1"), 0),
            _fmt(r.get("n_final"), 0),
            _fmt(r.get("t_track_s"), 3),
            _fmt(r.get("t_opt_s"), 3),
            _fmt(r.get("t_total_s"), 3),
            _fmt(r.get("peak_rss_mb"), 1),
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate btrack CTC A/B runs with traccuracy.")
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        required=True,
        help="Root directory containing CTC dataset folders (e.g. Fluo-N2DH-SIM+/01_GT/TRA)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Output directory produced by run_ab.py (structured as <dataset>/<seq>/<arm>)",
    )
    parser.add_argument(
        "--max-frame-buffer",
        type=int,
        default=1,
        help="Frame buffer tolerance for DivisionMetrics (default: 1)",
    )
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for res_track_file in sorted(args.results_dir.glob("*/*/*/res_track.txt")):
        arm_dir = res_track_file.parent
        arm = arm_dir.name
        seq = arm_dir.parent.name
        dataset = arm_dir.parent.parent.name

        gt_dir = args.datasets_dir / dataset / f"{seq}_GT" / "TRA"
        if not (gt_dir / "man_track.txt").exists():
            print(f"[evaluate] Skipping {dataset}/{seq}/{arm}: missing GT at {gt_dir}")
            continue

        print(f"[evaluate] Evaluating {dataset}/{seq} [{arm}]...")
        metrics = evaluate_run(gt_dir, arm_dir, max_frame_buffer=args.max_frame_buffer)
        rows.append({"dataset": dataset, "sequence": seq, "arm": arm, **metrics})

    if not rows:
        print("[evaluate] No completed runs found to evaluate.")
        return

    md = render_markdown(rows)
    (args.results_dir / "results.md").write_text(md, encoding="utf-8")

    csv_path = args.results_dir / "results.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + md)
    print(f"[evaluate] Wrote {args.results_dir / 'results.md'} and {csv_path}")


if __name__ == "__main__":
    main()
