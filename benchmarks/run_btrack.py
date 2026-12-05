#!/usr/bin/env python3
"""Standalone btrack runner that ingests CTC segmentation masks and exports CTC tracking results.

Designed to be invoked inside isolated virtual environments (e.g., `venv-cpp` for `main`
and `venv-rust` for `rust-port`) so both implementations can be A/B tested without
cross-contamination.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

import btrack
from btrack.constants import BayesianUpdateFeatures, BayesianUpdates


def load_ctc_masks(seg_dir: Path) -> np.ndarray:
    """Load sorted CTC mask TIFs from a directory into a (T, [Z,] Y, X) uint16/int32 array."""
    tif_files = sorted(seg_dir.glob("*.tif")) + sorted(seg_dir.glob("*.tiff"))
    if not tif_files:
        raise FileNotFoundError(f"No .tif/.tiff mask files found in {seg_dir}")
    frames = [tifffile.imread(f) for f in tif_files]
    return np.stack(frames, axis=0)


def load_ctc_images(img_dir: Path, max_frames: int | None = None) -> np.ndarray:
    """Load sorted CTC raw intensity TIFs from a directory into a (T, [Z,] Y, X) array."""
    tif_files = sorted(img_dir.glob("*.tif")) + sorted(img_dir.glob("*.tiff"))
    if not tif_files:
        raise FileNotFoundError(f"No .tif/.tiff image files found in {img_dir}")
    if max_frames is not None:
        tif_files = tif_files[:max_frames]
    frames = [tifffile.imread(f) for f in tif_files]
    return np.stack(frames, axis=0)


def relabel_ctc_masks(
    segmentation: np.ndarray,
    tracks: list,
    scale: tuple[float, ...] | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Relabel segmentation masks with btrack track IDs and build CTC `res_track.txt` rows.

    Returns
    -------
    relabeled : np.ndarray
        uint16 array of the same shape as `segmentation` labeled by final track ID.
    ctc_rows : list[tuple[int, int, int, int]]
        List of `(track_id, start_frame, end_frame, parent_id)` rows conforming to the
        Cell Tracking Challenge specification (only tracks present in masks are emitted,
        and `parent_id = 0` for root tracks or parents absent from the exported set).
    """
    n_frames = segmentation.shape[0]
    ndim = segmentation.ndim - 1  # 2 for (T, Y, X), 3 for (T, Z, Y, X)
    relabeled = np.zeros(segmentation.shape, dtype=np.uint16)

    # Map (frame, orig_seg_label) -> track_id using non-dummy centroid lookups
    track_meta: dict[int, int] = {}  # track_id -> raw parent_id
    frame_label_map: list[dict[int, int]] = [{} for _ in range(n_frames)]

    for trk in tracks:
        tid = int(trk.ID)
        if tid <= 0 or tid > 65535:
            continue
        parent = int(trk.parent)
        track_meta[tid] = 0 if parent == tid else parent

        for i in range(len(trk)):
            if trk.dummy[i]:
                continue
            t = int(trk.t[i])
            if t < 0 or t >= n_frames:
                continue
            if ndim == 2:
                sy, sx = scale if scale is not None else (1.0, 1.0)
                y = int(np.clip(round(float(trk.y[i]) / sy), 0, segmentation.shape[1] - 1))
                x = int(np.clip(round(float(trk.x[i]) / sx), 0, segmentation.shape[2] - 1))
                orig_lbl = int(segmentation[t, y, x])
            else:
                sz, sy, sx = scale if scale is not None else (1.0, 1.0, 1.0)
                z = int(np.clip(round(float(trk.z[i]) / sz), 0, segmentation.shape[1] - 1))
                y = int(np.clip(round(float(trk.y[i]) / sy), 0, segmentation.shape[2] - 1))
                x = int(np.clip(round(float(trk.x[i]) / sx), 0, segmentation.shape[3] - 1))
                orig_lbl = int(segmentation[t, z, y, x])

            if orig_lbl > 0:
                frame_label_map[t][orig_lbl] = tid

    # Apply remapping per frame and record exact frame presence for CTC validity.
    # CTC format requires every track ID in res_track.txt to be present in every
    # consecutive frame [start, end] with no missing frames; tracks with gaps
    # (e.g. from dummy gap-closing) are split into contiguous segments linked via parent_id.
    track_frames: dict[int, list[int]] = {}
    for t in range(n_frames):
        mapping = frame_label_map[t]
        if not mapping:
            continue
        frame_in = segmentation[t]
        max_lbl = int(frame_in.max())
        if max_lbl == 0:
            continue
        lut = np.zeros(max_lbl + 1, dtype=np.uint16)
        for src_lbl, dst_tid in mapping.items():
            if src_lbl <= max_lbl:
                lut[src_lbl] = dst_tid
        frame_out = lut[frame_in]
        relabeled[t] = frame_out

        present = np.unique(frame_out)
        for tid in present:
            tid_int = int(tid)
            if tid_int == 0:
                continue
            track_frames.setdefault(tid_int, []).append(t)

    # Split any gapped track into contiguous CTC segments
    next_id = (max(track_frames.keys()) + 1) if track_frames else 1
    # segment_info[seg_id] = (b_frame, e_frame, raw_parent_orig_or_seg, parent_is_seg_id)
    segment_info: dict[int, tuple[int, int, int, bool]] = {}
    last_seg_of_orig: dict[int, int] = {}

    for orig_tid in sorted(track_frames.keys()):
        frames = track_frames[orig_tid]
        runs: list[tuple[int, int]] = []
        run_start = frames[0]
        prev_t = frames[0]
        for t in frames[1:]:
            if t == prev_t + 1:
                prev_t = t
            else:
                runs.append((run_start, prev_t))
                run_start = t
                prev_t = t
        runs.append((run_start, prev_t))

        prev_seg_id: int | None = None
        for idx, (b_f, e_f) in enumerate(runs):
            if idx == 0:
                seg_id = orig_tid
                segment_info[seg_id] = (b_f, e_f, track_meta.get(orig_tid, 0), False)
            else:
                if next_id > 65535:
                    # Cannot allocate uint16 label; drop remaining tail of this gapped track
                    for t in range(b_f, e_f + 1):
                        relabeled[t][relabeled[t] == orig_tid] = 0
                    break
                seg_id = next_id
                next_id += 1
                for t in range(b_f, e_f + 1):
                    frame = relabeled[t]
                    frame[frame == orig_tid] = seg_id
                assert prev_seg_id is not None
                segment_info[seg_id] = (b_f, e_f, prev_seg_id, True)
            prev_seg_id = seg_id

        assert prev_seg_id is not None
        last_seg_of_orig[orig_tid] = prev_seg_id

    ctc_rows: list[tuple[int, int, int, int]] = []
    for seg_id in sorted(segment_info.keys()):
        b_frame, e_frame, raw_parent, is_seg = segment_info[seg_id]
        if raw_parent == 0:
            parent = 0
        elif is_seg:
            parent = raw_parent
        else:
            parent = last_seg_of_orig.get(raw_parent, 0)

        if parent == seg_id or parent not in segment_info:
            parent = 0
        else:
            # CTC requires parent end frame < child start frame
            parent_end = segment_info[parent][1]
            if parent_end >= b_frame:
                parent = 0
        ctc_rows.append((seg_id, b_frame, e_frame, parent))

    return relabeled, ctc_rows


def write_ctc_output(
    out_dir: Path,
    relabeled: np.ndarray,
    ctc_rows: list[tuple[int, int, int, int]],
) -> None:
    """Write CTC-formatted `maskTTT.tif` files and `res_track.txt`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames = relabeled.shape[0]
    digits = max(3, len(str(n_frames - 1)))
    for t in range(n_frames):
        tifffile.imwrite(
            out_dir / f"mask{t:0{digits}d}.tif",
            relabeled[t],
            compression="zlib",
        )
    with open(out_dir / "res_track.txt", "w", encoding="utf-8") as fh:
        for tid, b_frame, e_frame, parent in ctc_rows:
            fh.write(f"{tid} {b_frame} {e_frame} {parent}\n")


def get_peak_rss_mb() -> float:
    """Return peak resident set size in MiB (macOS reports bytes, Linux reports KiB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run btrack on CTC masks and export CTC results.")
    parser.add_argument("--seg-dir", type=Path, required=True, help="Directory of input CTC mask TIFs")
    parser.add_argument("--img-dir", type=Path, default=None, help="Optional directory of intensity TIFs")
    parser.add_argument("--config", type=Path, required=True, help="Path to btrack JSON config")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for CTC results")
    parser.add_argument(
        "--update-method",
        choices=["exact", "approximate"],
        default="exact",
        help="Bayesian update mode",
    )
    parser.add_argument(
        "--features",
        type=str,
        default="",
        help="Comma-separated regionprops features to enable visual tracking (e.g. area,eccentricity)",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=None,
        help="Optional RNG seed to shuffle detection order within each frame (permutation-invariance check)",
    )
    parser.add_argument(
        "--max-search-radius",
        type=float,
        default=None,
        help="Optional override for max_search_radius",
    )
    parser.add_argument(
        "--scale",
        type=str,
        default="",
        help="Optional comma-separated spatial scale in (Z,Y,X) or (Y,X) order for anisotropic data (e.g. 11.11,1.0,1.0)",
    )
    parser.add_argument(
        "--auto-config",
        action="store_true",
        help="Adapt config spatial/motion scales automatically from detections via btrack.config.estimate_config",
    )
    parser.add_argument(
        "--standardize-features",
        action="store_true",
        help="Z-score standardize visual features across objects before vMF cosine similarity",
    )
    parser.add_argument(
        "--feature-concentration",
        type=float,
        default=None,
        help="Optional override for vMF feature_concentration (kappa)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    segmentation = load_ctc_masks(args.seg_dir)
    intensity = (
        load_ctc_images(args.img_dir, max_frames=segmentation.shape[0])
        if args.img_dir
        else None
    )

    scale_tuple: tuple[float, ...] | None = None
    if args.scale.strip():
        scale_tuple = tuple(float(s.strip()) for s in args.scale.split(",") if s.strip())

    feature_list = [f.strip() for f in args.features.split(",") if f.strip()]
    objects = btrack.utils.segmentation_to_objects(
        segmentation,
        intensity_image=intensity,
        properties=tuple(feature_list),
        scale=scale_tuple,
        use_weighted_centroid=False,
    )

    if args.standardize_features and feature_list and objects:
        for feat in feature_list:
            vals = np.array([float(o.properties[feat]) for o in objects], dtype=np.float64)
            finite = np.isfinite(vals)
            mean = float(np.mean(vals[finite])) if np.any(finite) else 0.0
            vals = np.where(finite, vals, mean)
            std = float(np.std(vals))
            inv_std = (1.0 / std) if std > 1e-9 else 1.0
            for o, v in zip(objects, vals):
                o.properties[feat] = float((v - mean) * inv_std)

    if args.shuffle_seed is not None:
        rng = np.random.default_rng(args.shuffle_seed)
        by_frame: dict[int, list] = {}
        for obj in objects:
            by_frame.setdefault(int(obj.t), []).append(obj)
        shuffled = []
        for frame_t in sorted(by_frame.keys()):
            frame_objs = by_frame[frame_t]
            idx = rng.permutation(len(frame_objs))
            shuffled.extend(frame_objs[i] for i in idx)
        objects = shuffled

    t_ingest = time.perf_counter() - t0

    # Derive volume from segmentation shape: (T, [Z,] Y, X) -> [(0, X), (0, Y), (0, Z)]
    if segmentation.ndim == 3:
        sy, sx = scale_tuple if scale_tuple is not None else (1.0, 1.0)
        volume = ((0, segmentation.shape[2] * sx), (0, segmentation.shape[1] * sy))
    else:
        sz, sy, sx = scale_tuple if scale_tuple is not None else (1.0, 1.0, 1.0)
        volume = (
            (0, segmentation.shape[3] * sx),
            (0, segmentation.shape[2] * sy),
            (0, segmentation.shape[1] * sz),
        )

    with btrack.BayesianTracker(verbose=False) as tracker:
        cfg = btrack.config.load_config(str(args.config))
        if args.auto_config and hasattr(btrack.config, "estimate_config"):
            cfg = btrack.config.estimate_config(objects, base_config=cfg, scale=scale_tuple)
        elif scale_tuple is not None and hasattr(btrack.config, "scale_config"):
            cfg = btrack.config.scale_config(cfg, scale_tuple)
        tracker.configure(cfg)
        tracker.volume = volume
        tracker.update_method = (
            BayesianUpdates.APPROXIMATE
            if args.update_method == "approximate"
            else BayesianUpdates.EXACT
        )
        if args.max_search_radius is not None:
            tracker.max_search_radius = args.max_search_radius
        if feature_list:
            tracker.features = feature_list
            if args.feature_concentration is not None:
                tracker.feature_concentration = args.feature_concentration
            tracker.tracking_updates = [
                BayesianUpdateFeatures.MOTION,
                BayesianUpdateFeatures.VISUAL,
            ]

        tracker.append(objects)

        t_track_start = time.perf_counter()
        tracker.track()
        t_track = time.perf_counter() - t_track_start
        n_stage1_tracks = tracker.n_tracks

        t_opt_start = time.perf_counter()
        tracker.optimise()
        t_opt = time.perf_counter() - t_opt_start

        tracks = tracker.tracks
        n_final_tracks = len(tracks)

    relabeled, ctc_rows = relabel_ctc_masks(segmentation, tracks, scale=scale_tuple)
    write_ctc_output(args.out_dir, relabeled, ctc_rows)

    telemetry = {
        "btrack_version": getattr(btrack, "__version__", "unknown"),
        "config": str(args.config),
        "update_method": args.update_method,
        "features": feature_list,
        "shuffle_seed": args.shuffle_seed,
        "n_frames": int(segmentation.shape[0]),
        "n_objects": len(objects),
        "n_stage1_tracks": int(n_stage1_tracks),
        "n_final_tracks": int(n_final_tracks),
        "n_ctc_exported_tracks": len(ctc_rows),
        "t_ingest_s": round(t_ingest, 4),
        "t_track_s": round(t_track, 4),
        "t_optimise_s": round(t_opt, 4),
        "t_total_s": round(t_track + t_opt, 4),
        "peak_rss_mb": round(get_peak_rss_mb(), 2),
    }
    with open(args.out_dir / "telemetry.json", "w", encoding="utf-8") as fh:
        json.dump(telemetry, fh, indent=2)

    print(
        f"[run_btrack] Done -> {args.out_dir} | "
        f"stage1={n_stage1_tracks}, final={n_final_tracks}, "
        f"track={t_track:.3f}s, opt={t_opt:.3f}s, rss={telemetry['peak_rss_mb']:.1f}MB"
    )


if __name__ == "__main__":
    main()
