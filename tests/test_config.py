import btrack

from ._utils import CONFIG_FILE, RANDOM_SEED

from pathlib import Path
from typing import Union

import numpy as np
import pytest
from pydantic import BaseModel


def _random_config() -> dict:
    rng = np.random.default_rng(seed=RANDOM_SEED)
    return {
        "max_search_radius": rng.uniform(1, 100),
        "update_method": rng.choice(list(btrack.constants.BayesianUpdates)),
        "return_kalman": bool(rng.uniform(0, 2)),
        "store_candidate_graph": bool(rng.uniform(0, 2)),
        "verbose": bool(rng.uniform(0, 2)),
        "volume": tuple((0, rng.uniform(1, 100)) for _ in range(3)),
        "feature_concentration": float(rng.uniform(0.1, 10.0)),
    }


def _validate_config(cfg: Union[btrack.BayesianTracker, BaseModel], options: dict):
    for key, value in options.items():
        cfg_value = getattr(cfg, key)
        # takes care of recursive model definintions (i.e. MotionModel inside
        # TrackerConfig).
        if isinstance(cfg_value, BaseModel):
            _validate_config(cfg_value, value)
        else:
            np.testing.assert_equal(cfg_value, value)


def test_config():
    """Test creation of a TrackerConfig object."""
    options = _random_config()
    cfg = btrack.config.TrackerConfig(**options)
    assert isinstance(cfg, btrack.config.TrackerConfig)

    for key, value in options.items():
        np.testing.assert_equal(getattr(cfg, key), value)


def test_export_config(tmp_path):
    """Test exporting the config."""
    options = _random_config()
    cfg = btrack.config.TrackerConfig(**options)

    # export it
    tmp_cfg_file = Path(tmp_path) / "config.json"
    btrack.config.save_config(tmp_cfg_file, cfg)
    assert tmp_cfg_file.exists()


def test_import_config():
    """Test loading a config from a file."""
    cfg = btrack.config.load_config(CONFIG_FILE)
    assert isinstance(cfg, btrack.config.TrackerConfig)


def test_config_to_json():
    """Test that a config can be converted to json format without raising an error"""
    cfg = btrack.config.load_config(CONFIG_FILE)
    cfg.json()


def test_config_tracker_setters():
    """Test configuring the tracker using setters."""
    options = _random_config()
    with btrack.BayesianTracker() as tracker:
        # use the setters to apply the comfiguration
        for key, value in options.items():
            setattr(tracker, key, value)

        # use the getters or the config
        _validate_config(tracker, options)
        _validate_config(tracker.configuration, options)


def _cfg_dict() -> tuple[dict, dict]:
    cfg_raw = btrack.config.load_config(CONFIG_FILE)
    cfg = _random_config()
    cfg.update(cfg_raw.dict())
    assert isinstance(cfg, dict)
    return cfg, cfg


def _cfg_file() -> tuple[str, dict]:
    filename = CONFIG_FILE
    assert isinstance(filename, str)
    cfg = btrack.config.load_config(filename)
    return filename, cfg.dict()


def _cfg_pydantic() -> tuple[btrack.config.TrackerConfig, dict]:
    cfg = btrack.config.load_config(CONFIG_FILE)
    options = _random_config()
    for key, value in options.items():
        setattr(cfg, key, value)
    assert isinstance(cfg, btrack.config.TrackerConfig)
    return cfg, cfg.dict()


@pytest.mark.parametrize("get_cfg", [_cfg_file, _cfg_dict, _cfg_pydantic])
def test_config_tracker(get_cfg):
    """Test configuring the tracker from a file, dictionary or `TrackerConfig`."""
    cfg, cfg_dict = get_cfg()

    with btrack.BayesianTracker() as tracker:
        tracker.configure(cfg)
        _validate_config(tracker, cfg_dict)


def test_scale_config_anisotropic_z():
    """Test that scale_config increases Z measurement noise for anisotropic 3D data
    without mutating the original config or isotropic XY axes."""
    base = btrack.config.load_config(CONFIG_FILE)
    orig_r = base.motion_model.R.copy()

    scaled = btrack.config.scale_config(base, (11.11, 1.0, 1.0))

    # Original config must not be mutated
    np.testing.assert_array_equal(base.motion_model.R, orig_r)
    # XY axes remain untouched
    assert scaled.motion_model.R[0, 0] == orig_r[0, 0]
    assert scaled.motion_model.R[1, 1] == orig_r[1, 1]
    # Z axis reflects (0.5 * 11.11)^2 quantization variance
    expected_rz = (0.5 * 11.11) ** 2
    assert np.isclose(scaled.motion_model.R[2, 2], expected_rz)
    assert scaled.motion_model.P[2, 2] >= expected_rz


def test_estimate_config_scales_with_motility():
    """Test that estimate_config scales motion & hypothesis parameters proportionally
    for fast-moving objects without mutating base_config."""
    base = btrack.config.load_config(CONFIG_FILE)
    orig_dist_thresh = base.hypothesis_model.dist_thresh
    orig_acc = base.motion_model.accuracy

    # Synthetic fast-moving cells: 24 px/frame (3x reference 8 px/frame), well-separated (150 px)
    objs = []
    oid = 0
    for t in range(10):
        for cell_idx in range(4):
            obj = btrack.btypes.PyTrackObject()
            obj.ID = oid
            obj.x = 100.0 + cell_idx * 150.0 + t * 24.0
            obj.y = 100.0 + cell_idx * 150.0
            obj.z = 0.0
            obj.t = t
            objs.append(obj)
            oid += 1

    est = btrack.config.estimate_config(objs, base_config=base)
    assert base.hypothesis_model.dist_thresh == orig_dist_thresh
    assert base.motion_model.accuracy == orig_acc
    assert est.motion_model.accuracy > 2.5 * orig_acc
    assert est.hypothesis_model.dist_thresh > 2.5 * orig_dist_thresh
    assert est.motion_model.Q[0, 0] > 6.0 * base.motion_model.Q[0, 0]
