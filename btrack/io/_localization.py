from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Generator
from multiprocessing.pool import Pool
from typing import Union

import numpy as np
import numpy.typing as npt
from skimage.measure import label, regionprops, regionprops_table

try:
    from napari.utils import progress as tqdm
except ImportError:
    from tqdm import tqdm

from btrack import btypes
from btrack.constants import Dimensionality

from .utils import localizations_to_objects

# get the logger instance
logger = logging.getLogger(__name__)


def _ensure_labeled(x: npt.NDArray) -> tuple[npt.NDArray, bool]:
    """Return `(labeled_array, already_unique)` without redundant labeling passes.

    * Boolean masks are always binary and require `skimage.measure.label`.
    * Integer masks with `>= 2` distinct non-zero values are already instance-labeled
      (e.g. CTC, Cellpose, StarDist); passing them directly preserves multi-part
      instance labels (avoiding detached-pixel shattering) and skips `label()`.
    * Integer masks with a single non-zero value (e.g. `{0, 1}` or `{0, 255}`
      binary masks, or a single labeled instance) run `label(x, return_num=True)`
      once: if `num <= 1` the mask is already unique; if `num > 1` the
      connected-component relabeling is returned directly.
    """
    if x.dtype == bool:
        return label(x), False

    nz = x[x != 0]
    if nz.size == 0:
        return x, True

    if nz.min() != nz.max():
        return x, True

    relabeled, num_components = label(x, return_num=True)
    if num_components <= 1 and int(nz[0]) == 1:
        return x, True
    return relabeled, False


def _is_unique(x: npt.NDArray) -> bool:
    """Check whether a segmentation is already uniquely instance-labeled."""
    _, is_unique = _ensure_labeled(x)
    return is_unique


def _concat_nodes(
    nodes: dict[str, npt.NDArray], new_nodes: dict[str, npt.NDArray]
) -> dict[str, npt.NDArray]:
    """Concatentate centroid dictionaries."""
    for key, values in new_nodes.items():
        nodes[key] = np.concatenate([nodes[key], values]) if key in nodes else values
    return nodes


@dataclasses.dataclass
class SegmentationContainer:
    """Container for segmentation data."""

    segmentation: Union[Generator, npt.NDArray]
    intensity_image: Union[Generator, npt.NDArray] | None = None

    def __post_init__(self) -> None:
        self._is_generator = isinstance(self.segmentation, Generator)
        self._next = self._next_generator if self._is_generator else self._next_array

    def _next_generator(self) -> tuple[npt.NDArray, npt.NDArray | None]:
        """__next__ method for a generator input."""
        seg = next(self.segmentation)
        intens = (
            next(self.intensity_image) if self.intensity_image is not None else None
        )
        return seg, intens

    def _next_array(self) -> tuple[npt.NDArray, npt.NDArray | None]:
        """__next__ method for an array-like input."""
        if self._iter >= len(self):
            raise StopIteration
        seg = np.asarray(self.segmentation[self._iter, ...])
        intens = (
            np.asarray(self.intensity_image[self._iter, ...])
            if self.intensity_image is not None
            else None
        )
        return seg, intens

    def __iter__(self) -> SegmentationContainer:
        self._iter = 0
        return self

    def __next__(self) -> tuple[int, npt.NDArray, npt.NDArray | None]:
        seg, intens = self._next()
        data = (self._iter, seg, intens)
        self._iter += 1
        return data

    def __len__(self) -> int:
        return 0 if self._is_generator else self.segmentation.shape[0]


@dataclasses.dataclass
class NodeProcessor:
    """Processor to extract nodes from a segmentation image."""

    properties: tuple[str, ...]
    centroid_type: str = "centroid"
    intensity_image: npt.NDArray | None = None
    scale: tuple[float] | None = None
    assign_class_ID: bool = False  # noqa: N815
    extra_properties: tuple[Callable] | None = None

    @property
    def img_props(self) -> tuple[str, ...]:
        # need to infer the name of the function provided
        return self.properties + (
            tuple(str(fn.__name__) for fn in self.extra_properties)
            if self.extra_properties
            else ()
        )

    def __call__(self, data: tuple[int, npt.NDArray, npt.NDArray | None]) -> dict:
        """Return the object centroids from a numpy array representing the
        image data."""

        frame, segmentation, intensity_image = data

        if np.sum(segmentation) == 0:
            return {}

        if segmentation.ndim not in (Dimensionality.TWO, Dimensionality.THREE):
            raise ValueError("Segmentation array must have 3 or 4 dims.")

        labeled, _ = _ensure_labeled(segmentation)
        props = regionprops(
            labeled,
            intensity_image=intensity_image,
            extra_properties=self.extra_properties,
        )
        num_nodes = len(props)
        scale = tuple([1.0] * segmentation.ndim) if self.scale is None else self.scale

        if len(scale) != segmentation.ndim:
            raise ValueError(f"Scale dimensions do not match segmentation: {scale}.")

        raw_centroids = []
        for idx in range(num_nodes):
            c = getattr(props[idx], self.centroid_type)
            if self.centroid_type == "weighted_centroid" and not np.all(np.isfinite(c)):
                c = props[idx].centroid
            raw_centroids.append(c)
        centroids = list(zip(*raw_centroids))[::-1]
        centroid_dims = ["x", "y", "z"][: segmentation.ndim]

        coords = {
            centroid_dims[dim]: np.asarray(centroids[dim]) * scale[::-1][dim]
            for dim in range(len(centroids))
        }

        nodes = {"t": [frame] * num_nodes} | coords
        for img_prop in self.img_props:
            nodes[img_prop] = [
                getattr(props[idx], img_prop) for idx in range(num_nodes)
            ]

        if self.assign_class_ID:
            _class_id = regionprops_table(
                labeled,
                intensity_image=segmentation,
                properties=("intensity_max",),
            )
            nodes["class_id"] = _class_id["intensity_max"]

        return nodes


def segmentation_to_objects(  # noqa: PLR0913
    segmentation: Union[npt.NDArray, Generator],
    *,
    intensity_image: Union[npt.NDArray, Generator] | None = None,
    properties: tuple[str, ...] = (),
    extra_properties: tuple[Callable] | None = None,
    scale: tuple[float] | None = None,
    use_weighted_centroid: bool = True,
    assign_class_ID: bool = False,
    num_workers: int = 1,
) -> list[btypes.PyTrackObject]:
    """Convert segmentation to a set of trackable objects.

    Parameters
    ----------
    segmentation : npt.NDArray, dask.array.core.Array or Generator
        Segmentation can be provided in several different formats. Arrays should
        be ordered as T(Z)YX.
    intensity_image : npt.NDArray, dask.array.core.Array or Generator, optional
        Intensity image with same size as segmentation, to be used to calculate
        additional properties. See `skimage.measure.regionprops` for more info.
    properties : tuple of str, optional
        Properties passed to scikit-image regionprops. These additional
        properties are added as metadata to the btrack objects.
        See `skimage.measure.regionprops` for more info.
    extra_properties : tuple of callable, optional
        Callable functions to calculate additional properties from the
        segmentation and intensity image data. See `skimage.measure.regionprops`
        for more info.
    scale : tuple, optional
        A scale for each spatial dimension of the input segmentation. Defaults
        to one for all axes, and allows scaling for anisotropic imaging data.
    use_weighted_centroid : bool, default True
        If an intensity image has been provided, default to calculating the
        weighted centroid. See `skimage.measure.regionprops` for more info.
        Note: if measuring additional properties from a multichannel image
        then use_weighted_centroid needs to be set to False, otherwise the
        _props_to_dict function fails to write the output.
    assign_class_ID : bool, default False
        If specified, assign a class label for each individual object based on
        the pixel intensity found in the mask. Requires semantic segmentation,
        i.e. object type 1 will have pixel value 1.
    num_workers : int
        Number of workers to use while processing the image data.

    Returns
    -------
    objects : list
        A list of :py:meth:`btrack.btypes.PyTrackObject` trackable objects.


    Notes
    -----
    If `tqdm` is installed, a progress bar will be provided.

    Examples
    --------
    >>> objects = btrack.utils.segmentation_to_objects(
    ...   segmentation,
    ...   properties=('area', ),
    ...   scale=(1., 1.),
    ...   assign_class_ID=True,
    ...   num_workers=4,
    ... )

    It's also possible to provide custom analysis functions :

    >>> def foo(_mask: npt.NDArray) -> float:
    ...     return np.sum(_mask)

    that can be passed to :py:func:`btrack.utils.segmentation_to_objects` :

    >>> objects = btrack.utils.segmentation_to_objects(
    ...   segmentation,
    ...   extra_properties=(foo, ),
    ...   num_workers=1,
    ... )

    """

    nodes: dict = {}
    logger.info("Localizing objects from segmentation...")

    # Check if intensity image has more dimensions than segmentation
    if intensity_image is not None and intensity_image.ndim > segmentation.ndim:
        logger.warning(
            "Multichannel intensity image detected, using unweighted centroid."
        )
        centroid_type = "centroid"
    else:
        centroid_type = (
            "centroid_weighted"
            if (use_weighted_centroid and intensity_image is not None)
            else "centroid"
        )

    # we need to remove 'label' since this is a protected keyword for btrack
    # objects
    if "label" in properties:
        logger.warning("Cannot use `scikit-image` `label` as a property.")
        properties_set = set(properties)
        properties_set.remove("label")
        properties = tuple(properties_set)

    processor = NodeProcessor(
        properties=properties,
        scale=scale,
        centroid_type=centroid_type,
        assign_class_ID=assign_class_ID,
        extra_properties=extra_properties,
    )

    container = SegmentationContainer(segmentation, intensity_image)

    if extra_properties:
        logger.warning(
            "Cannot use multiprocessing when `extra_properties` are defined."
        )
        num_workers = 1

    if num_workers <= 1:
        for data in tqdm(container, total=len(container), position=0):
            _nodes = processor(data)
            nodes = _concat_nodes(nodes, _nodes)
    else:
        logger.info(f"Processing using {num_workers} workers.")
        with Pool(processes=num_workers) as pool:
            result = list(
                tqdm(
                    pool.imap(processor, container),
                    total=len(container),
                    position=0,
                )
            )

        for _nodes in result:
            nodes = _concat_nodes(nodes, _nodes)

    if not nodes:
        logger.warning("...Found no objects.")
        return []

    # now create the btrack objects
    objects = localizations_to_objects(nodes)
    n_frames = int(max(nodes["t"]) + 1)

    logger.info(f"...Found {len(objects)} objects in {n_frames} frames.")

    return objects
