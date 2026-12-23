"""The map node reads the drivers' messages as they are laid out."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy"))
from map_node import in_our_clock, read_cloud  # noqa: E402

# livox_ros_driver2 with xfer_format 0: packed, 26 bytes a point, time in nanoseconds.
POINT = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("tag", "u1"), ("line", "u1"),
     ("timestamp", "<f8")]
)  # fmt: skip


def _message(points: np.ndarray, without: str = "") -> SimpleNamespace:
    kinds = {"<f4": 7, "|u1": 2, "<f8": 8}
    fields = [
        SimpleNamespace(name=n, offset=POINT.fields[n][1], datatype=kinds[POINT.fields[n][0].str])
        for n in POINT.names
        if n != without
    ]
    return SimpleNamespace(fields=fields, point_step=POINT.itemsize, data=points.tobytes())


def test_a_livox_cloud_is_read_with_the_time_of_every_point():
    assert POINT.itemsize == 26
    points = np.zeros(100, POINT)
    points["x"], points["y"], points["z"] = np.random.default_rng(0).normal(size=(3, 100))
    points["timestamp"] = 1.75e18 + 1e6 * np.arange(100)
    xyz, when = read_cloud(_message(points))
    assert np.allclose(xyz, np.stack([points[k] for k in "xyz"], -1))
    assert np.allclose(when - when[0], 1e-3 * np.arange(100), atol=1e-6)
    with pytest.raises(RuntimeError, match="xfer_format 0"):
        read_cloud(_message(points, without="timestamp"))


def test_a_sensor_with_another_clock_is_moved_to_ours():
    now = time.time()
    ours = now - 0.1 + np.linspace(0, 0.09, 10)
    assert np.array_equal(in_our_clock(ours, 0.005), ours)
    since_power_on = 1234.0 + np.linspace(0, 0.09, 10)
    moved = in_our_clock(since_power_on, 0.005)
    assert moved[-1] == pytest.approx(now - 0.005, abs=0.05)
    assert np.allclose(np.diff(moved), 0.01, atol=1e-6)
