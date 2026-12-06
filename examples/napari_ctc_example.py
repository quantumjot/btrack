#!/usr/bin/env python3
"""Load a Cell Tracking Challenge (CTC) dataset + GT tracks in napari with btrack.

Examples
--------
    # Default: Fluo-N2DH-SIM+ sequence 01
    python examples/napari_ctc_example.py

    # 3D anisotropic dataset (Fluo-N3DH-SIM+)
    python examples/napari_ctc_example.py benchmarks/ctc_data/Fluo-N3DH-SIM+ \\
        --seq 01 --scale 1.61,1.0,1.0

    # 3D C. elegans dataset with ST/SEG input masks
    python examples/napari_ctc_example.py benchmarks/ctc_data/Fluo-N3DH-CE \\
        --seq 01 --scale 11.11,1.0,1.0
"""

from __future__ import annotations

import napari

import argparse
import logging
from pathlib import Path

import numpy as np
import tifffile
from skimage.measure import regionprops

logger = logging.getLogger(__name__)
MIN_TRACK_COLUMNS = 4


def load_tif_stack(directory: Path, max_frames: int | None = None) -> np.ndarray:
    """Load sorted .tif/.tiff files from `directory` into a (T, [Z,] Y, X) array."""
    tif_files = sorted(directory.glob("*.tif")) + sorted(directory.glob("*.tiff"))
    if not tif_files:
        raise FileNotFoundError(f"No .tif/.tiff files found in {directory}")
    if max_frames is not None:
        tif_files = tif_files[:max_frames]
    return np.stack([tifffile.imread(f) for f in tif_files], axis=0)


def load_ctc_gt_tracks(
    gt_tra_dir: Path,
) -> tuple[np.ndarray, dict[int, list[int]]]:
    """Build napari `(ID, t, [z,] y, x)` tracks and lineage `graph` from CTC GT/TRA."""
    tra_masks = load_tif_stack(gt_tra_dir)
    man_track_path = gt_tra_dir / "man_track.txt"
    if not man_track_path.exists():
        raise FileNotFoundError(f"Missing CTC ground-truth file: {man_track_path}")

    # Parse man_track.txt: `track_id start_frame end_frame parent_id`
    graph: dict[int, list[int]] = {}
    valid_ids: set[int] = set()
    with open(man_track_path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < MIN_TRACK_COLUMNS:
                continue
            tid, _b, _e, parent = (int(p) for p in parts[:MIN_TRACK_COLUMNS])
            valid_ids.add(tid)
            if parent > 0 and parent != tid:
                graph[tid] = [parent]

    # Extract per-frame centroids from GT/TRA label masks
    rows: list[list[float]] = []
    for t in range(tra_masks.shape[0]):
        for prop in regionprops(tra_masks[t]):
            tid = int(prop.label)
            if tid in valid_ids:
                rows.append([float(tid), float(t), *(float(c) for c in prop.centroid)])

    if not rows:
        ndim = tra_masks.ndim - 1
        return np.empty((0, 2 + ndim), dtype=np.float64), {}

    tracks_data = np.asarray(rows, dtype=np.float64)
    # Sort by (track_id, t) as required by napari Tracks layer
    order = np.lexsort((tracks_data[:, 1], tracks_data[:, 0]))
    tracks_data = tracks_data[order]

    # Filter graph to IDs actually present in the mask centroids
    present_ids = set(tracks_data[:, 0].astype(int).tolist())
    graph = {
        child: [p for p in parents if p in present_ids]
        for child, parents in graph.items()
        if child in present_ids and any(p in present_ids for p in parents)
    }

    return tracks_data, graph


def resolve_seg_dir(dataset_dir: Path, seq: str, seg_source: str) -> Path:
    """Resolve segmentation directory (`ST` prefers `<seq>_ST/SEG`, else `GT/TRA`)."""
    candidates = []
    if seg_source == "ST":
        candidates.append(dataset_dir / f"{seq}_ST" / "SEG")
        candidates.append(dataset_dir / f"{seq}_GT" / "TRA")
    elif seg_source == "GT_TRA":
        candidates.append(dataset_dir / f"{seq}_GT" / "TRA")
    else:
        candidates.append(dataset_dir / seg_source)

    for candidate in candidates:
        if candidate.exists() and (
            any(candidate.glob("*.tif")) or any(candidate.glob("*.tiff"))
        ):
            return candidate
    raise FileNotFoundError(
        f"Could not find segmentation masks for {dataset_dir}/{seq} "
        f"(tried {candidates})"
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Open a CTC dataset (images, seg, GT tracks) in napari with btrack."
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        nargs="?",
        default=Path("benchmarks/ctc_data/Fluo-N2DH-SIM+"),
        help="Path to a CTC dataset directory.",
    )
    parser.add_argument(
        "--seq",
        type=str,
        default="01",
        help="Sequence ID (default: 01)",
    )
    parser.add_argument(
        "--seg-source",
        choices=["ST", "GT_TRA"],
        default="ST",
        help="Input segmentation source: ST or GT_TRA (default: ST)",
    )
    parser.add_argument(
        "--scale",
        type=str,
        default="",
        help="Optional comma-separated voxel scale (Z,Y,X) or (Y,X), e.g. 1.61,1.0,1.0",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    seq = args.seq
    seg_dir = resolve_seg_dir(dataset_dir, seq, args.seg_source)
    gt_tra_dir = dataset_dir / f"{seq}_GT" / "TRA"
    img_dir = dataset_dir / seq

    logger.info("Loading segmentation from %s...", seg_dir)
    segmentation = load_tif_stack(seg_dir)
    n_frames = segmentation.shape[0]
    ndim = segmentation.ndim - 1  # 2 for (T, Y, X), 3 for (T, Z, Y, X)

    layer_scale: tuple[float, ...] = (1.0,) * segmentation.ndim
    if args.scale.strip():
        spatial_scale = tuple(
            float(s.strip()) for s in args.scale.split(",") if s.strip()
        )
        if len(spatial_scale) != ndim:
            raise ValueError(
                f"Expected {ndim} spatial scale values for {ndim}D data, "
                f"got {spatial_scale}"
            )
        layer_scale = (1.0, *spatial_scale)

    images = None
    if img_dir.exists() and (any(img_dir.glob("*.tif")) or any(img_dir.glob("*.tiff"))):
        logger.info("Loading raw images from %s...", img_dir)
        images = load_tif_stack(img_dir, max_frames=n_frames)

    gt_tracks, gt_graph = None, {}
    if (gt_tra_dir / "man_track.txt").exists():
        logger.info("Loading GT tracks from %s...", gt_tra_dir)
        gt_tracks, gt_graph = load_ctc_gt_tracks(gt_tra_dir)
        logger.info(
            "Loaded %d GT tracks (%d parent-child links).",
            len(np.unique(gt_tracks[:, 0])),
            len(gt_graph),
        )

    viewer = napari.Viewer(title=f"btrack CTC: {dataset_dir.name} ({seq})")

    if images is not None:
        viewer.add_image(
            images,
            name=f"{dataset_dir.name}_{seq}_image",
            scale=layer_scale,
        )

    seg_layer = viewer.add_labels(
        segmentation,
        name=f"{dataset_dir.name}_{seq}_seg",
        scale=layer_scale,
        opacity=0.4,
    )

    if gt_tracks is not None and len(gt_tracks) > 0:
        viewer.add_tracks(
            gt_tracks,
            graph=gt_graph,
            name=f"{dataset_dir.name}_{seq}_GT_tracks",
            scale=layer_scale,
            tail_length=25,
        )

    _, btrack_widget = viewer.window.add_plugin_dock_widget(
        plugin_name="btrack", widget_name="Track"
    )
    btrack_widget.segmentation.setCurrentText(seg_layer.name)

    napari.run()


if __name__ == "__main__":
    main()
