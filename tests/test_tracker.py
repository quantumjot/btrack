import btrack
import btrack.datasets

from ._utils import (
    TEST_DATA_PATH,
    full_tracker_example,
    simple_tracker_example,
)

import json

import numpy as np
import pytest


def _gt_object_hook(d):
    """JSON stores keys as strings, convert these to integers."""
    return {int(k): v for k, v in d.items()}


def _load_ground_truth():
    with open(TEST_DATA_PATH / "test_ground_truth.json", "r") as file:
        ground_truth = json.load(file, object_hook=_gt_object_hook)
    return ground_truth


def _load_ground_truth_graph() -> dict:
    with open(TEST_DATA_PATH / "test_graph.json", "r") as file:
        ground_truth_graph = json.load(file, object_hook=_gt_object_hook)

    return ground_truth_graph


def _get_tracklet(tracks: dict, idx: int) -> list:
    """Get a tracklet by the first object ID"""
    if target := [t for t in tracks.values() if t[0] == idx]:
        return target[0]
    else:
        raise ValueError("Object ID not found.")


def test_tracker(test_real_objects):
    """Test the tracks output of the tracker, using the default config and known
    data."""
    ground_truth = _load_ground_truth()

    tracker = full_tracker_example(test_real_objects)
    tracks = tracker.tracks

    # iterate over the tracks and check that the object references match
    for track in tracks:
        gt_refs = _get_tracklet(ground_truth, track.refs[0])
        np.testing.assert_equal(track.refs, gt_refs)


def test_tracker_kalman(test_real_objects):
    """Test the Kalman filter output of the tracker."""
    tracker = full_tracker_example(
        test_real_objects,
    )
    tracker.return_kalman = True
    assert tracker.return_kalman

    tracks = tracker.tracks

    for track in tracks:
        assert track.kalman.shape[0] == len(track)
        assert track.mu(0).shape == (3, 1)
        assert track.covar(0).shape == (3, 3)
        assert track.predicted(0).shape == (3, 1)

        np.testing.assert_equal(
            np.array([track.x[0], track.y[0], track.z[0]]),
            np.squeeze(track.mu(0)),
        )


def test_tracker_graph(test_real_objects):
    """Test the graph output of the tracker, using the default config and known
    data."""

    ground_truth_graph = _load_ground_truth_graph()

    # run the tracking
    tracker = full_tracker_example(test_real_objects)
    _, _, graph = tracker.to_napari(ndim=2)

    assert ground_truth_graph == graph


def test_tracker_frames():
    """Test to make sure all frames are accounted for."""

    tracker, objects = simple_tracker_example()
    tracks = tracker.tracks

    assert len(tracks) == 1
    track = tracks[0]
    np.testing.assert_equal(track.t, objects["t"])


@pytest.mark.parametrize("store_graph", [False, True])
def test_tracker_candidate_graph(test_real_objects, store_graph):
    """Check that a candidate graph is returned if we set the flag to store it."""
    tracker = full_tracker_example(
        test_real_objects,
        store_candidate_graph=store_graph,
    )
    assert tracker.store_candidate_graph == store_graph
    edges = tracker.candidate_graph_edges()

    # graph should contain edges
    assert bool(edges) == store_graph, f"Found {len(edges)} edges in candidate graph."


def test_optimize_signature_matches_optimise(test_real_objects):
    """Test that `optimize()` accepts `options=` and positional `options` (#432)."""
    with btrack.BayesianTracker(verbose=False) as tracker:
        tracker.configure(btrack.datasets.cell_config())
        tracker.append(test_real_objects)
        tracker.track()
        res_kw = tracker.optimize(options={"tm_lim": 60_000})
        assert len(res_kw) > 0

    with btrack.BayesianTracker(verbose=False) as tracker:
        tracker.configure(btrack.datasets.cell_config())
        tracker.append(test_real_objects)
        tracker.track()
        res_pos = tracker.optimize({"tm_lim": 60_000})
        assert len(res_pos) == len(res_kw)
