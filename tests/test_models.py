from btrack import models, utils

from ._utils import CONFIG_FILE

import json

import numpy as np
import pytest


def test_read_motion_model():
    """Test reading the motion model."""

    with open(CONFIG_FILE, "r") as config_file:
        config = json.load(config_file)["TrackerConfig"]

    model = utils.read_motion_model(config)
    assert isinstance(model, models.MotionModel)


def test_incorrect_reshape_motion_model():
    """Test that specifying the wrong matrix dimensions raise a `ValueError`."""

    with open(CONFIG_FILE, "r") as config_file:
        config = json.load(config_file)["TrackerConfig"]

    m = config["MotionModel"]["measurements"]
    s = config["MotionModel"]["states"]

    with pytest.raises(ValueError):
        config["MotionModel"]["measurements"] = m + 1  # mess up shape
        _ = utils.read_motion_model(config)

    with pytest.raises(ValueError):
        config["MotionModel"]["measurements"] = m  # mess up shape
        config["MotionModel"]["states"] = s + 1  # mess up shape
        _ = utils.read_motion_model(config)


def test_read_hypothesis_model():
    """Test reading the hypothesis model."""

    with open(CONFIG_FILE, "r") as config_file:
        config = json.load(config_file)["TrackerConfig"]

    model = utils.read_hypothesis_model(config)
    assert isinstance(model, models.HypothesisModel)


def test_missing_process_covariance_motion_model():
    """Test missing process covariance in motion model."""
    with open(CONFIG_FILE, "r") as config_file:
        config = json.load(config_file)["TrackerConfig"]

    # delete both G and Q matrices if present
    config["MotionModel"].pop("G", None)
    config["MotionModel"].pop("Q", None)

    with pytest.raises(ValueError):
        _ = utils.read_motion_model(config)


def test_specifying_process_covariance_Q_motion_model():
    """Test specifying process covariance in motion model using Q vs G."""
    with open(CONFIG_FILE, "r") as config_file:
        config = json.load(config_file)["TrackerConfig"]

    assert "Q" in config["MotionModel"]
    model_q = utils.read_motion_model(config)
    assert model_q.Q is not None
    assert model_q.Q.shape == (model_q.states, model_q.states)

    # Also verify specifying G computes Q = G.T @ G
    test_config = dict(config)
    test_config["MotionModel"] = dict(config["MotionModel"])
    test_config["MotionModel"].pop("Q", None)
    test_config["MotionModel"]["G"] = {
        "sigma": 15.0,
        "matrix": [0.5, 0.5, 0.5, 1, 1, 1],
    }

    model_g = utils.read_motion_model(test_config)
    expected_g = np.asarray([[0.5, 0.5, 0.5, 1.0, 1.0, 1.0]]) * 15.0
    np.testing.assert_equal(model_g.Q, expected_g.T @ expected_g)
