"""Tests for the 2-mode CV+RW Interacting Multiple Model (IMM) Kalman filter."""

from __future__ import annotations

import btrack
from btrack.btypes import PyTrackObject
from btrack.config import estimate_config, load_config


def _make_reversal_objects() -> list[PyTrackObject]:
    """Single cell moving +5 px/frame then abruptly reversing -5 px/frame."""
    xs = [10, 15, 20, 25, 30, 35, 30, 25, 20, 15]
    return [
        PyTrackObject().from_dict({"ID": t, "t": t, "x": float(x), "y": 50.0, "z": 0.0})
        for t, x in enumerate(xs)
    ]


def test_legacy_config_disables_imm_by_default():
    """Bundled cell_config.json preserves standard CV filtering (imm_p_switch=0)."""
    cfg = load_config(btrack.datasets.cell_config())
    assert cfg.motion_model is not None
    assert cfg.motion_model.imm_p_switch == 0.0


def test_estimate_config_imm_flag():
    """estimate_config enables IMM by default and respects enable_imm=False."""
    objs = _make_reversal_objects()

    cfg_on = estimate_config(objs)
    assert cfg_on.motion_model is not None
    assert cfg_on.motion_model.imm_p_switch == 0.15  # noqa: PLR2004

    cfg_off = estimate_config(objs, enable_imm=False)
    assert cfg_off.motion_model is not None
    assert cfg_off.motion_model.imm_p_switch == 0.0


def test_imm_tracks_abrupt_direction_reversal():
    """IMM-enabled tracker maintains a single unbroken track across a sharp reversal."""
    objs = _make_reversal_objects()
    cfg = estimate_config(objs, enable_imm=True, imm_p_switch=0.15)

    with btrack.BayesianTracker(verbose=False) as tracker:
        tracker.configure(cfg)
        tracker.volume = ((0, 100), (0, 100))
        tracker.append(objs)
        tracker.track()
        tracker.optimise()

        assert len(tracker.tracks) == 1
        assert len(tracker.tracks[0]) == len(objs)
