"""Makes maps from the robot's LiDAR and depth camera for sole_ctrl, ten times a second.

Usage, on the robot with ROS 2:
    python3 map_node.py MODEL_DIR [--lidar /livox/lidar] [--camera /camera/camera/depth]

Listens to the LiDAR (PointCloud2 with a time for every point: run livox_ros_driver2 with
xfer_format 0 and publish_freq 10) and to image_rect_raw and camera_info of the depth camera.
Talks to sole_ctrl over UDP on this computer (deploy/controller/link.hpp).
"""

from __future__ import annotations

import argparse
import socket
import struct
import time
from collections import deque

import numpy as np
from mapper import Mapper, State, pick_depth

HERE = "127.0.0.1"
STATE_PORT, MAP_PORT = 5101, 5102
MAGIC = 0x454C4F53
STATE = struct.Struct("<II5d33f4x")
MAP = struct.Struct("<IId")


class MapServer:
    """Answers every sweep with a map. Knows nothing about ROS."""

    def __init__(self, folder: str, **options):
        self.mapper = Mapper(folder, **options)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind((HERE, STATE_PORT))
        self.images: deque = deque(maxlen=8)
        self.resets, self.newest = None, -np.inf
        self.seconds: list[float] = []  # that the last maps took
        self.pictures, self.points = 0, []  # that came in since the last report
        self.values: np.ndarray | None = None

    def on_depth(self, depth: np.ndarray, taken: float) -> None:
        """A depth picture (40, 64) in metres along the trained rays, and its time."""
        self.images.append((taken, depth))
        self.pictures += 1

    def on_cloud(self, points: np.ndarray, when: np.ndarray) -> bool:
        """The points (m, 3) of one sweep in the LiDAR's frame, and their times (m,)."""
        end = float(when.max())
        self.points.append(len(points))
        self.listen(end)
        start = time.perf_counter()
        if self.newest < end - 0.1:
            return False  # sole_ctrl is not running
        taken, depth = end, np.zeros(self.mapper.robot["depth_image"])
        for t, image in self.images:
            if end - 0.25 < t <= self.newest:
                taken, depth = t, image
        self.values = self.mapper.map(end, points, when, depth, taken)
        self.seconds.append(time.perf_counter() - start)
        packet = MAP.pack(MAGIC, self.resets, end) + self.values.astype("<f4").tobytes()
        self.socket.sendto(packet, (HERE, MAP_PORT))
        return True

    def listen(self, until: float, patience: float = 0.03) -> None:
        """Take in the robot's states until one is as new as ``until``."""
        deadline = time.perf_counter() + patience
        while True:
            waiting = 0.0 if self.newest >= until else max(deadline - time.perf_counter(), 0.0)
            self.socket.settimeout(waiting)
            try:
                data = self.socket.recv(4096)
            except (BlockingIOError, socket.timeout):
                return
            if len(data) != STATE.size:
                continue
            magic, resets, now, *rest = STATE.unpack(data)
            if magic != MAGIC:
                continue
            if resets != self.resets:
                self.resets = resets
                self.mapper.reset()
            moved, quat, q = rest[:4], rest[4:8], rest[8:]
            self.mapper.feel(State(now, np.array(quat), np.array(q), np.array(moved)))
            self.newest = now

    def report(self) -> str:
        """One line for the operator. On a flat floor all heights must be within 2 cm of zero.

        ``under`` is the highest place under the robot: more than 5 cm means that something the
        robot wears, such as a hand or a cable, is taken for ground (see MARGIN in mapper.py).
        """
        points, pictures = self.points, self.pictures
        ms, self.seconds = 1e3 * np.array(self.seconds), []
        self.points, self.pictures = [], 0
        if not points:
            return "NO MAPS: nothing comes from the LiDAR"
        if not len(ms):
            return "NO MAPS: sole_ctrl does not run or hangs back"
        camera = f"{pictures} pictures" if pictures else "NO PICTURES FROM THE CAMERA"
        height, sigma = self.values[0, 0], self.values[0, 1]
        spots = {
            "front": height[35:45, 11:21],
            "left": height[12:22, 24:],
            "right": height[12:22, :8],
        }
        ground = "  ".join(f"{k} {np.median(v):+.3f}" for k, v in spots.items())
        ground += f"  under {height[10:20, 10:22].max():+.3f}"
        return (
            f"{len(ms)} maps, {np.median(ms):.0f} ms each ({ms.max():.0f} at most), from "
            f"{np.median(points):.0f} points and {camera}; "
            f"ground (m): {ground}; uncertainty {np.median(sigma):.3f} m"
        )


def in_our_clock(when, delay: float):
    """Times of a sensor; if its clock is not this computer's, the newest was ``delay`` ago."""
    now, newest = time.time(), float(np.max(when))
    return when if -0.01 < now - newest < 0.3 else when + (now - delay - newest)


def read_cloud(msg) -> tuple[np.ndarray, np.ndarray]:
    """Points and their times (s) from a PointCloud2 of livox_ros_driver2."""
    kinds = {7: "<f4", 8: "<f8"}
    offset = {f.name: (f.offset, kinds.get(f.datatype)) for f in msg.fields}
    names = ("x", "y", "z", "timestamp")
    if any(n not in offset for n in names):
        raise RuntimeError(f"the cloud lacks {names}: run livox_ros_driver2 with xfer_format 0")
    layout = np.dtype(
        {"names": names, "formats": [offset[n][1] for n in names],
         "offsets": [offset[n][0] for n in names], "itemsize": msg.point_step}
    )  # fmt: skip
    p = np.frombuffer(msg.data, layout)
    return np.stack([p["x"], p["y"], p["z"]], -1).astype(np.float64), 1e-9 * p["timestamp"]


def main() -> None:
    import onnxruntime as ort
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2

    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--lidar", default="/livox/lidar")
    p.add_argument("--camera", default="/camera/camera/depth")
    a, _ = p.parse_known_args()
    rclpy.init()
    node = Node("sole_map")
    fast = [p for p in ("CUDAExecutionProvider",) if p in ort.get_available_providers()]
    server = MapServer(a.folder, providers=(*fast, "CPUExecutionProvider"))
    lens: dict = {}

    def cloud(msg) -> None:
        points, when = read_cloud(msg)
        if len(points):
            server.on_cloud(points, in_our_clock(when, 0.005))

    def info(msg) -> None:
        lens["k"] = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def image(msg) -> None:
        if "k" not in lens:
            return
        if msg.encoding not in ("16UC1", "mono16"):
            raise RuntimeError(f"depth pictures come as {msg.encoding}, not in millimetres")
        z = np.frombuffer(msg.data, "<u2").reshape(msg.height, msg.step // 2)[:, : msg.width]
        taken = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        depth = pick_depth(0.001 * z, *lens["k"], server.mapper.robot)
        server.on_depth(depth, float(in_our_clock(taken, 0.04)))

    qos = qos_profile_sensor_data
    node.create_subscription(PointCloud2, a.lidar, cloud, qos)
    node.create_subscription(CameraInfo, f"{a.camera}/camera_info", info, qos)
    node.create_subscription(Image, f"{a.camera}/image_rect_raw", image, qos)
    node.create_timer(2.0, lambda: print(server.report(), flush=True))
    print("map maker on", server.mapper.encoder.get_providers()[0], flush=True)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
