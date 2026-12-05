from btrack import _version

from . import constants
from .btypes import ImagingVolume
from .models import HypothesisModel, MotionModel, ObjectModel
from .utils import read_hypothesis_model, read_motion_model, read_object_model

import json
import logging
import os
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, field_validator

# get the logger instance
logger = logging.getLogger(__name__)


class TrackerConfig(BaseModel):
    """Configuration for `BayesianTracker`.

    Parameters
    ----------
    name : str
        A name identifier for the model.
    version : str
        A string representing the version of `btrack` used.
    verbose : bool
        A flag to set the verbosity level while logging the output.
    motion_model : Optional[MotionModel]
        The `btrack` motion model. See `models.MotionModel` for more details.
    object_model : Optional[ObjectModel]
        The `btrack` object model. See `models.ObjectModel` for more details.
    hypothesis_model : Optional[HypothesisModel]
        The `btrack` hypothesis model. See `models.HypothesisModel` for more
        details.
    max_search_radius : float
        The maximum search radius of the algorithm in isotropic units of the
        data. Should be greater than zero.
    return_kalman : bool
        Flag to request the Kalman debug info when returning tracks.
    volume : Optional[ImagingVolume]
        The imaging volume as [(xlo, xhi), ..., (zlo, zhi)]. See
        :py:meth:`btrack.btypes.ImagingVolume` for more details.
    update_method : constants.BayesianUpdates
        The method to perform the bayesian updates during tracklet linking.

            * BayesianUpdates.EXACT
                Use the exact closed-form categorical Bayesian update across all
                candidate objects. Order-invariant and normalized.
            * BayesianUpdates.APPROXIMATE
                Use the approximate Bayesian update method restricted to local
                spatial neighborhood bins. Useful for crowded fields with many objects.
            * BayesianUpdates.CUDA
                Use the CUDA implementation of the Bayesian update method. Not
                currently implemented.
    optimizer_options: dict
        Additional options to pass to the optimizer.
    features : list
        A list of feature names to be used during tracking updates. These must
        correspond to named features found in the properties of each
        `:py:class:btrack.btypes.PyTrackObject` in the dataset.
    feature_concentration : float, default = 3.0
        The concentration parameter (kappa) for directional von Mises-Fisher (vMF)
        feature likelihood during visual tracking updates. Controls feature tolerance.
    tracking_updates : list
        A list of feature modalities to be used for tracking, such as MOTION
        (Kalman filter spatial prediction) or VISUAL (directional appearance similarity).
        Must have at least one entry.
    enable_optimisation
        A flag which, if `False`, will report a warning to the user if they then
        subsequently run the `BayesianTracker.optimise()` step.

    Notes
    -----
    TODO(arl): add more validation to parameters.
    """

    name: str = "Default"
    version: str = _version.version
    verbose: bool = False
    motion_model: MotionModel | None = None
    object_model: ObjectModel | None = None
    hypothesis_model: HypothesisModel | None = None
    max_search_radius: float = constants.MAX_SEARCH_RADIUS
    return_kalman: bool = False
    store_candidate_graph: bool = False
    volume: ImagingVolume | None = None
    update_method: constants.BayesianUpdates = constants.BayesianUpdates.EXACT
    optimizer_options: dict = constants.GLPK_OPTIONS
    features: list[str] = []
    feature_concentration: float = constants.DEFAULT_FEATURE_CONCENTRATION
    tracking_updates: list[constants.BayesianUpdateFeatures] = Field(
        default=[constants.BayesianUpdateFeatures.MOTION],
        min_length=1,
        max_length=len(constants.BayesianUpdateFeatures),
    )
    enable_optimisation: bool = True

    @field_validator("volume", mode="before")
    @classmethod
    def _parse_volume(cls, v):
        return ImagingVolume(*v) if isinstance(v, tuple) else v

    @field_validator("tracking_updates", mode="before")
    @classmethod
    def _parse_tracking_updates(cls, v):
        _tracking_updates = v
        if all(isinstance(k, str) for k in _tracking_updates):
            _tracking_updates = [
                constants.BayesianUpdateFeatures[k.upper()] for k in _tracking_updates
            ]
        _tracking_updates = list(set(_tracking_updates))
        return _tracking_updates

    model_config = {
        "arbitrary_types_allowed": True,
        "validate_assignment": True,
        "json_encoders": {
            np.ndarray: lambda x: x.ravel().tolist(),
        },
    }


def load_config(filename: os.PathLike) -> TrackerConfig:
    """Load a tracker configuration from a file.

    Parameters
    ----------
    filename : os.PathLike
        The filename to load the file.

    Returns
    -------
    cfg : TrackerConfig
        The tracker configuration.
    """
    logger.info(f"Loading configuration file: {filename}")
    filename = Path(filename)

    with open(filename, "r") as json_file:
        json_data = json.load(json_file)

    if "TrackerConfig" in json_data:
        cfg = _load_legacy_config(json_data)
    else:
        cfg = _load_config(json_data)

    assert cfg.motion_model is not None
    return cfg


def _load_legacy_config(json_data: dict) -> TrackerConfig:
    """Load a legacy config file."""
    config = json_data["TrackerConfig"]

    t_config = {
        "motion_model": read_motion_model(config),
        "object_model": read_object_model(config),
        "hypothesis_model": read_hypothesis_model(config),
    }

    return TrackerConfig(**t_config)


def _load_config(json_data: dict) -> TrackerConfig:
    """Load a new style config from a JSON file."""
    return TrackerConfig(**json_data)


def save_config(filename: os.PathLike, cfg: TrackerConfig) -> None:
    """Save the config to a JSON file.

    Parameters
    ----------
    filename : os.PathLike
        The filename to save the configuration file.
    cfg : TrackerConfig
        The tracker configuration to save.
    """

    with open(filename, "w") as json_file:
        json_data = json.loads(cfg.json())
        json.dump(json_data, json_file, indent=2, separators=(",", ": "))


def scale_config(
    cfg: TrackerConfig,
    scale: tuple[float, ...],
) -> TrackerConfig:
    """Return a copy of `cfg` with anisotropic measurement noise `R` and initial
    covariance `P` calibrated for voxel-scaled coordinates.

    When anisotropic 3D (or 2D) segmentations are scaled via
    `segmentation_to_objects(..., scale=(sz, sy, sx))`, discrete slice quantization
    along coarsely sampled axes (e.g. thick Z-slices) scales proportionally with
    `scale`. Adjusting `R[axis, axis]` to at least `(0.5 * s_axis) ** 2` prevents
    1-slice quantization jitter from falsely breaking Stage-1 Kalman tracks while
    preserving isotropic axes untouched.

    Parameters
    ----------
    cfg : TrackerConfig
        Base tracker configuration (not mutated in-place).
    scale : tuple[float, ...]
        Spatial scale in `(Z, Y, X)` order for 3D or `(Y, X)` order for 2D,
        matching `btrack.utils.segmentation_to_objects(scale=...)`.

    Returns
    -------
    scaled_cfg : TrackerConfig
        Deep-copied configuration with calibrated `motion_model.R` and `P`.
    """
    import copy

    scaled = copy.deepcopy(cfg)
    if scaled.motion_model is None or not scale:
        return scaled

    # Convert (Z, Y, X) or (Y, X) to (X, Y[, Z]) to match MotionModel matrix axes
    xyz_scale = list(scale[::-1])
    R = np.array(scaled.motion_model.R, dtype=np.float64, copy=True)
    P = np.array(scaled.motion_model.P, dtype=np.float64, copy=True)

    for axis, s_val in enumerate(xyz_scale[: R.shape[0]]):
        if s_val > 0.0:
            quant_var = (0.5 * float(s_val)) ** 2
            if R[axis, axis] < quant_var:
                R[axis, axis] = quant_var
            if axis < P.shape[0] and P[axis, axis] < R[axis, axis]:
                P[axis, axis] = R[axis, axis]

    scaled.motion_model.R = R
    scaled.motion_model.P = P
    return scaled
