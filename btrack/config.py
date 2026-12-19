from btrack import _version

from . import constants
from .btypes import ImagingVolume
from .models import HypothesisModel, MotionModel, ObjectModel
from .utils import read_hypothesis_model, read_motion_model, read_object_model

import copy
import json
import logging
import os
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, field_validator
from scipy.spatial import cKDTree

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
        The concentration parameter (kappa) for the heavy-tailed Gaussian visual
        feature Bayes factor `exp(kappa * (1.0 - 2*mse / (1.0 + mse)))` during
        visual tracking updates. Controls visual feature selectivity (for z-scored
        scalar features, values around `0.5`-`1.0` work well).
    tracking_updates : list
        A list of feature modalities to be used for tracking, such as MOTION
        (Kalman filter spatial prediction) or VISUAL (Gaussian appearance similarity).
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
        json_data = json.loads(cfg.model_dump_json())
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
            R[axis, axis] = max(R[axis, axis], quant_var)
            if axis < P.shape[0] and P[axis, axis] < R[axis, axis]:
                P[axis, axis] = R[axis, axis]

    scaled.motion_model.R = R
    scaled.motion_model.P = P
    return scaled


def estimate_config(  # noqa: PLR0912, PLR0913, PLR0915
    objects: list,
    base_config: TrackerConfig | None = None,
    scale: tuple[float, ...] | None = None,
    max_frame_pairs: int = 60,
    *,
    enable_imm: bool = True,
    imm_p_switch: float = 0.15,
) -> TrackerConfig:
    """Estimate a scale-adapted `TrackerConfig` directly from object localizations.

    Uses mutual nearest-neighbor inter-frame displacements (`t -> t+1`) to measure
    characteristic cell motility (`d_step_90`) and intra-frame nearest-neighbor
    distances (`d_nn`) to measure crowding / cell size, then scales the Kalman
    covariances (`P`, `Q`, `R`), `accuracy`, `max_search_radius`, and hypothesis
    spatial scales (`dist_thresh`, `lambda_link`, `lambda_branch`, `theta_dist`,
    `lambda_dist`) proportionally.

    Parameters
    ----------
    objects : list[PyTrackObject]
        Localized detections (e.g. from `segmentation_to_objects`).
    base_config : TrackerConfig, optional
        Base configuration to adapt. Defaults to the bundled `cell_config()`.
    scale : tuple[float, ...], optional
        Optional voxel scale `(Z, Y, X)` or `(Y, X)` passed to
        `segmentation_to_objects`. If provided, anisotropic quantization noise
        is also applied via `scale_config`.
    max_frame_pairs : int, default=60
        Maximum number of consecutive frame pairs sampled for speed on long movies.
    enable_imm : bool, default=True
        Enable the 2-mode CV+RW Interacting Multiple Model (IMM) Kalman filter
        to adapt between persistent migration and diffusive/arrested motion.
    imm_p_switch : float, default=0.15
        Symmetric CV <-> RW mode-switching probability when ``enable_imm=True``.

    Returns
    -------
    estimated_cfg : TrackerConfig
        A new, inspectable `TrackerConfig` adapted to the spatial and motion
        scale of `objects`.
    """
    if base_config is None:
        from btrack import datasets  # noqa: PLC0415

        cfg = load_config(datasets.cell_config())
    else:
        cfg = copy.deepcopy(base_config)

    if not objects:
        return scale_config(cfg, scale) if scale is not None else cfg

    by_frame: dict[int, list[tuple[float, float, float]]] = {}
    for obj in objects:
        by_frame.setdefault(int(obj.t), []).append(
            (float(obj.x), float(obj.y), float(obj.z))
        )

    min_samples = 2
    z_eps = 1e-6

    frames = sorted(by_frame.keys())
    if len(frames) < min_samples:
        return scale_config(cfg, scale) if scale is not None else cfg

    # Detect 2D vs 3D from z spread
    all_z = [p[2] for pts in by_frame.values() for p in pts]
    is_3d = (max(all_z) - min(all_z)) > z_eps

    consec_pairs = [
        (frames[i], frames[i + 1])
        for i in range(len(frames) - 1)
        if frames[i + 1] == frames[i] + 1
    ]
    if not consec_pairs:
        return scale_config(cfg, scale) if scale is not None else cfg

    if len(consec_pairs) > max_frame_pairs:
        idx = np.linspace(0, len(consec_pairs) - 1, max_frame_pairs, dtype=int)
        consec_pairs = [consec_pairs[i] for i in idx]

    step_dists: list[float] = []
    nn_dists: list[float] = []

    for t0, t1 in consec_pairs:
        pts0 = np.asarray(by_frame[t0], dtype=np.float64)
        pts1 = np.asarray(by_frame[t1], dtype=np.float64)
        if not is_3d:
            pts0 = pts0[:, :2]
            pts1 = pts1[:, :2]

        tree0 = cKDTree(pts0)
        tree1 = cKDTree(pts1)

        if len(pts0) >= min_samples:
            d_intra, _ = tree0.query(pts0, k=2)
            nn_dists.extend(d_intra[:, 1].tolist())

        # Mutual nearest neighbors between t0 and t1 reject appearing/disappearing cells
        d_fwd, idx_fwd = tree1.query(pts0, k=1)
        _, idx_bwd = tree0.query(pts1, k=1)
        for i, j in enumerate(idx_fwd):
            if idx_bwd[j] == i:
                step_dists.append(float(d_fwd[i]))

    if not step_dists:
        return scale_config(cfg, scale) if scale is not None else cfg

    d_step_95 = float(np.percentile(step_dists, 95))
    d_nn = float(np.median(nn_dists)) if nn_dists else float("inf")

    # Reference default cell_config assumes ~8 px p95 step and ~45 px cell spacing.
    # Floor s_motion by a fraction of intra-frame spacing d_nn so slow-moving dense
    # cells never collapse Q/accuracy below jitter scale (remaining unit-invariant).
    s_step = d_step_95 / 8.0
    if np.isfinite(d_nn) and d_nn > 0.0:
        s_floor = (
            min(0.25 * d_nn / 6.0, 2.0 * s_step) if s_step > 0.0 else 0.25 * d_nn / 6.0
        )
        s_motion = max(s_step, s_floor, 1e-4)
        # Allow larger division/linking reach for large whole cells (e.g. DIC) without
        # exceeding intra-frame spacing on sparse fast datasets
        s_div = max(s_motion, min(d_nn / 45.0, 2.5 * s_motion))
        max_acc = 0.35 * d_nn
    else:
        s_motion = max(s_step, 1e-4)
        s_div = s_motion
        max_acc = float("inf")

    if cfg.motion_model is not None:
        mm = cfg.motion_model
        mm.accuracy = float(min(mm.accuracy * s_motion, max_acc))
        s2 = s_motion * s_motion
        mm.Q = np.array(mm.Q, dtype=np.float64) * s2
        mm.P = np.array(mm.P, dtype=np.float64) * s2
        mm.R = np.array(mm.R, dtype=np.float64) * s2
        mm.imm_p_switch = float(imm_p_switch) if enable_imm else 0.0

    if cfg.hypothesis_model is not None:
        hm = cfg.hypothesis_model
        hm.dist_thresh = float(hm.dist_thresh * s_div)
        hm.lambda_link = float(hm.lambda_link * s_motion)
        hm.lambda_branch = float(hm.lambda_branch * s_div)
        hm.theta_dist = float(hm.theta_dist * s_div)
        hm.lambda_dist = float(hm.lambda_dist * s_div)

    dist_t = cfg.hypothesis_model.dist_thresh if cfg.hypothesis_model else 40.0 * s_div
    cfg.max_search_radius = float(max(cfg.max_search_radius * s_motion, 2.5 * dist_t))

    if scale is not None:
        cfg = scale_config(cfg, scale)

    return cfg
