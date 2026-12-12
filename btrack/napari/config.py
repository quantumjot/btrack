from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from btrack.config import TrackerConfig

import btrack
import btrack.datasets

import copy
import os
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "create_default_configs",
]


@dataclass
class Sigmas:
    """Values to scale TrackerConfig MotionModel matrices by.

    Args:
        P: Scaling factor for the matrix ``P`` - the error in initial estimates.
        G: Scaling factor for the matrix ``G`` - the error in the MotionModel process.
        R: Scaling factor for the matrix ``R`` - the error in the measurements.

    """

    P: float
    G: float
    R: float

    def __getitem__(self, matrix_name):
        return self.__dict__[matrix_name]

    def __setitem__(self, matrix_name, sigma):
        if matrix_name not in self.__dict__:
            _msg = f"Unknown matrix name '{matrix_name}'"
            raise ValueError(_msg)
        self.__dict__[matrix_name] = sigma

    def __iter__(self):
        yield from self.__dict__.keys()


@dataclass
class UnscaledTrackerConfig:
    """Convert TrackerConfig MotionModel matrices from scaled to unscaled.

    This is needed because TrackerConfig stores "scaled" matrices, i.e. it
    doesn't store sigma and the "unscaled" MotionModel matrices separately.

    Args:
        filename: name of the json file containing the TrackerConfig to load.

    Attributes:
        tracker_config: unscaled configuration based on the config in ``filename``.
        sigmas: scaling factors to apply to the unscaled MotionModel matrices of
            ``tracker_config``.

    """

    filename: os.PathLike
    tracker_config: TrackerConfig = field(init=False)
    sigmas: Sigmas = field(init=False)

    def __post_init__(self):
        """Create the TrackerConfig and un-scale the MotionModel indices"""

        config = btrack.config.load_config(self.filename)
        self.tracker_config, self.sigmas = self._unscale_config(config)

    def _unscale_config(self, config: TrackerConfig) -> tuple[TrackerConfig, Sigmas]:
        """Convert the matrices of a scaled TrackerConfig MotionModel to unscaled."""

        assert config.motion_model is not None
        P_sigma = np.max(config.motion_model.P)
        config.motion_model.P /= P_sigma

        R_sigma = np.max(config.motion_model.R)
        config.motion_model.R /= R_sigma

        # Preserve decoupled/block-diagonal Q matrices when G is not specified
        # (instead of reconstructing a rank-1 G.T @ G).
        if config.motion_model.G is not None:
            G_sigma = float(np.max(config.motion_model.G))
            if G_sigma > 0:
                config.motion_model.G /= G_sigma
        else:
            assert config.motion_model.Q is not None
            G_sigma = float(np.max(config.motion_model.Q) ** 0.5)
            if G_sigma > 0:
                config.motion_model.Q /= G_sigma**2

        sigmas = Sigmas(
            P=P_sigma,
            G=G_sigma,
            R=R_sigma,
        )

        return config, sigmas

    def scale_config(self) -> TrackerConfig:
        """Create a new TrackerConfig with scaled MotionModel matrices"""

        # Create a copy so that config values stay in sync with widget values
        scaled_config = copy.deepcopy(self.tracker_config)
        assert scaled_config.motion_model is not None
        scaled_config.motion_model.P *= self.sigmas.P
        scaled_config.motion_model.R *= self.sigmas.R
        if scaled_config.motion_model.G is not None:
            scaled_config.motion_model.G *= self.sigmas.G
            scaled_config.motion_model.Q = (
                scaled_config.motion_model.G.T @ scaled_config.motion_model.G
            )
        else:
            assert scaled_config.motion_model.Q is not None
            scaled_config.motion_model.Q *= self.sigmas.G**2

        return scaled_config


@dataclass
class TrackerConfigs:
    """Store all loaded TrackerConfig configurations.

    Will load ``btrack``'s default 'cell' and 'particle' configurations on
    initialisation.

    Attributes:
        configs: dictionary of loaded configurations. The name of the config (
            TrackerConfig.name) is used as the key.
        current_config: the currently-selected configuration.

    """

    configs: dict[str, UnscaledTrackerConfig] = field(default_factory=dict)
    current_config: str = field(init=False)

    def __post_init__(self):
        """Add the default cell and particle configs."""

        self.add_config(
            filename=btrack.datasets.cell_config(),
            name="cell",
            overwrite=False,
        )
        self.add_config(
            filename=btrack.datasets.particle_config(),
            name="particle",
            overwrite=False,
        )

        self.current_config = "cell"

    def __getitem__(self, config_name):
        return self.configs[config_name]

    def add_config(
        self,
        filename,
        overwrite,
        name=None,
        *,
        rename_on_conflict: bool = False,
    ) -> str:
        """Load a TrackerConfig and add it to the store.

        With ``rename_on_conflict``, use an available numbered name if the
        requested name is already taken and ``overwrite`` is false.
        """

        config = UnscaledTrackerConfig(filename)
        config_name = config.tracker_config.name if name is None else name
        if config_name in self.configs and not overwrite:
            if not rename_on_conflict:
                _msg = (
                    f"Config '{config_name}' already exists - "
                    "config names must be unique."
                )
                raise ValueError(_msg)

            base_name = config_name
            suffix = 2
            while config_name in self.configs:
                config_name = f"{base_name} ({suffix})"
                suffix += 1

        config.tracker_config.name = config_name
        self.configs[config_name] = config

        return config_name


def create_default_configs() -> TrackerConfigs:
    """Create a set of default configurations."""

    # TrackerConfigs automatically loads default cell and particle configs
    return TrackerConfigs()
