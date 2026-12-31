"""The 34 terrain kinds of the SOLE benchmark (paper, Table 11 and Fig. 13).

A tile is 8 m x 8 m at 2.5 cm. The robot starts on a flat platform at its centre,
at height 0, and walks outward. ``difficulty`` runs from 0 to 1 and every
parameter moves linearly from the easiest to the hardest value of Table 11.

The paper does not give every dimension. Choices made here, not taken from it:
the platform (1.5 m), the pit depth (0.8 to 1.2 m), object footprints in
``obstacles`` and ``scatter``, boulder coverage, and the ring radii of
``consecutive``. They follow the proportions of Fig. 13.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CELL = 0.025
"""Grid spacing of the simulated terrain in metres (paper, Sec. D)."""
TILE = 8.0
N = int(round(TILE / CELL))
PLATFORM = 0.75
"""Half side of the flat start platform in metres."""

_axis = (np.arange(N) - N // 2) * CELL
X, Y = np.meshgrid(_axis, _axis, indexing="ij")
R = np.maximum(np.abs(X), np.abs(Y))
"""Distance from the centre in the square metric: rings of equal R are squares."""
RHO = np.hypot(X, Y)
START = R <= PLATFORM

Rng = np.random.Generator
Tile = Callable[[float, Rng], np.ndarray]


def _lerp(easy: float, hard: float, d: float) -> float:
    return easy + (hard - easy) * d


def _span(easy: tuple[float, float], hard: tuple[float, float], d: float) -> tuple[float, float]:
    return _lerp(easy[0], hard[0], d), _lerp(easy[1], hard[1], d)


def _pit(rng: Rng) -> float:
    return -rng.uniform(0.8, 1.2)


def _blocks(rng: Rng, amplitude: float, side: float = 0.1) -> np.ndarray:
    """Uniform noise that is constant on square blocks."""
    k = int(round(side / CELL))
    n = -(-N // k)
    return np.kron(rng.uniform(-amplitude, amplitude, (n, n)), np.ones((k, k)))[:N, :N]


def _undulation(rng: Rng, slope_deg: float, wavelength: float = 4.0) -> np.ndarray:
    """Smooth hills whose steepest slope is ``slope_deg``."""
    if slope_deg <= 0:
        return np.zeros((N, N))
    h = np.zeros((N, N))
    for _ in range(4):
        a = rng.uniform(0, 2 * np.pi)
        k = 2 * np.pi / (wavelength * rng.uniform(0.7, 1.3))
        h += np.sin(k * (X * np.cos(a) + Y * np.sin(a)) + rng.uniform(0, 2 * np.pi)) / k
    gx, gy = np.gradient(h, CELL)
    return h * np.tan(np.radians(slope_deg)) / np.hypot(gx, gy).max()


def _settle(h: np.ndarray, width: float = 0.5) -> np.ndarray:
    """Blend a smooth height field to 0 on the start platform."""
    t = np.clip((R - PLATFORM) / width, 0, 1)
    return (h - h[N // 2, N // 2]) * t * t * (3 - 2 * t)


def _rect(cx, cy, yaw, lx, ly) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray, np.ndarray]:
    """A rotated rectangle: its window in the tile, its mask and its local coordinates."""
    reach = np.hypot(lx, ly) / 2 + CELL
    i0, i1 = (int(np.clip((cx + s * reach) / CELL + N // 2, 0, N)) for s in (-1, 1))
    j0, j1 = (int(np.clip((cy + s * reach) / CELL + N // 2, 0, N)) for s in (-1, 1))
    window = (slice(i0, i1 + 1), slice(j0, j1 + 1))
    dx, dy = X[window] - cx, Y[window] - cy
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = c * dx + s * dy, -s * dx + c * dy
    return window, (np.abs(u) <= lx / 2) & (np.abs(v) <= ly / 2), u, v


def _on_top(h: np.ndarray, window, mask: np.ndarray, top: np.ndarray | float) -> None:
    h[window] = np.where(mask, np.maximum(h[window], top), h[window])


def _voronoi(rng: Rng, count: int) -> np.ndarray:
    seeds = rng.uniform(-TILE / 2, TILE / 2, (count, 2))
    d = (X[..., None] - seeds[:, 0]) ** 2 + (Y[..., None] - seeds[:, 1]) ** 2
    return d.argmin(-1)


def _ring_edges(rng: Rng, start: float, first, second) -> list[tuple[float, float, int]]:
    """Alternate two band widths outward from ``start``: (inner, outer, 0 or 1)."""
    out, r = [], start
    while r < TILE / 2:
        for kind, width in ((0, first), (1, second)):
            w = width()
            out.append((r, r + w, kind))
            r += w
    return out


# --- Rough ---------------------------------------------------------------------


def flat(d: float, rng: Rng) -> np.ndarray:
    return np.zeros((N, N))


def rough(d: float, rng: Rng) -> np.ndarray:
    return np.where(START, 0.0, _blocks(rng, _lerp(0.01, 0.05, d)))


def slopes(d: float, rng: Rng) -> np.ndarray:
    grade = np.tan(np.radians(_lerp(5, 25, d))) * rng.choice([-1.0, 1.0])
    ramp = grade * np.clip(R - PLATFORM, 0, 2.7)
    return np.where(START, 0.0, ramp + _blocks(rng, _lerp(0, 0.02, d)))


def waves(d: float, rng: Rng) -> np.ndarray:
    # The centre is a crest or a trough, so the start is level without a platform.
    k, sign = 2 * np.pi / 7.5, rng.choice([-1.0, 1.0], 2)
    a, b = rng.uniform(-0.2, 0.2, 2)
    return _lerp(0.05, 0.25, d) * 0.5 * (sign[0] * np.cos(k * X + a) + sign[1] * np.cos(k * Y + b))


def ame2_rough(d: float, rng: Rng) -> np.ndarray:
    h = _settle(_undulation(rng, _lerp(0, 20, d)))
    return np.where(START, 0.0, h + _blocks(rng, _lerp(0, 0.08, d)))


def rubble(d: float, rng: Rng) -> np.ndarray:
    h = np.zeros((N, N))
    lo, hi = _span((0.01, 0.04), (0.07, 0.22), d)
    for _ in range(int(2 * TILE**2)):
        cx, cy = rng.uniform(-TILE / 2, TILE / 2, 2)
        window, mask, *_ = _rect(cx, cy, rng.uniform(0, np.pi), *rng.uniform(0.15, 0.6, 2))
        _on_top(h, window, mask, rng.uniform(lo, hi))
    return np.where(START, 0.0, h)


def ridges(d: float, rng: Rng) -> np.ndarray:
    a = rng.uniform(0, np.pi)
    s = X * np.cos(a) + Y * np.sin(a) + TILE
    lam = _span((0.8, 1.4), (0.4, 0.8), d)
    top = _span((0.02, 0.03), (0.12, 0.20), d)
    edges = np.cumsum(np.r_[0.0, rng.uniform(*lam, int(2 * TILE / lam[0]) + 2)])
    k = np.searchsorted(edges, s, side="right") - 1
    phase = (s - edges[k]) / np.diff(edges)[k]
    h = rng.uniform(*top, len(edges))[k] * 0.5 * (1 - np.cos(2 * np.pi * phase))
    return np.where(START, 0.0, h + _blocks(rng, 0.005 + 0.005 * d))


# --- Stairs --------------------------------------------------------------------


def _stairs(rng: Rng, riser, tread, sign, tilt: float = 0.0, wobble: float = 0.0) -> np.ndarray:
    """Square rings of steps; ``riser`` and ``tread`` are drawn per step."""
    r = R
    if wobble > 0:  # The edge line wanders along the ring.
        angle = np.arctan2(Y, X)
        for m in range(2, 6):
            r = r + wobble / 4 * np.sin(m * angle + rng.uniform(0, 2 * np.pi))
    h = np.zeros((N, N))
    level, start = 0.0, PLATFORM
    while start < TILE / 2 - 0.3:
        level += sign() * riser()
        band = r >= start
        h[band] = level
        if tilt > 0:
            slope = np.tan(np.radians(rng.uniform(-tilt, tilt)))
            h[band] += slope * np.clip(r[band] - start, 0, 0.4)
        start += tread()
    return np.where(START, 0.0, h)


def stairs_up(d: float, rng: Rng, sign: float = 1.0) -> np.ndarray:
    riser, tread = _lerp(0.04, 0.26, d), rng.uniform(0.28, 0.40)
    return _stairs(rng, lambda: riser, lambda: tread, lambda: sign)


def stairs_down(d: float, rng: Rng) -> np.ndarray:
    return stairs_up(d, rng, -1.0)


def irregular_stairs(d: float, rng: Rng) -> np.ndarray:
    riser = _span((0.04, 0.08), (0.16, 0.30), d)
    tread = _span((0.32, 0.40), (0.20, 0.28), d)
    sign = rng.choice([-1.0, 1.0])
    return _stairs(rng, lambda: rng.uniform(*riser), lambda: rng.uniform(*tread), lambda: sign)


def random_stairs(d: float, rng: Rng) -> np.ndarray:
    riser = _span((0.03, 0.08), (0.12, 0.30), d)
    tread = _span((0.32, 0.40), (0.20, 0.28), d)
    main, reverse = rng.choice([-1.0, 1.0]), 0.15 * d
    return _stairs(
        rng,
        lambda: rng.uniform(*riser),
        lambda: rng.uniform(*tread),
        lambda: -main if rng.random() < reverse else main,
        tilt=6 * d,
        wobble=0.10 * d,
    )


# --- Climbs and drops ----------------------------------------------------------


def _box_ring(rng: Rng, radius: float, yaw_deg: float, inward: bool, depth: float = 1.0):
    """Mask outside a closed line at ``radius`` made of turned box faces.

    Boxes stand around the centre with their inner face at ``radius`` (or, with
    ``inward``, their outer face) and turn about the middle of that face.
    """
    count = max(6, int(round(2 * np.pi * radius / 1.4)))
    phase = rng.uniform(0, 2 * np.pi)
    ground = RHO > radius + 0.35 if not inward else RHO < radius - 0.35
    side = 1.0 if not inward else -1.0
    for k in range(count):
        a = phase + 2 * np.pi * k / count
        yaw = a + np.radians(rng.uniform(-yaw_deg, yaw_deg))
        cx = radius * np.cos(a) + side * depth / 2 * np.cos(yaw)
        cy = radius * np.sin(a) + side * depth / 2 * np.sin(yaw)
        window, mask, *_ = _rect(cx, cy, yaw, depth, 2 * np.pi * radius / count * 1.08)
        ground[window] |= mask
    return ground if not inward else ~ground


def climb_up(d: float, rng: Rng) -> np.ndarray:
    return np.where(_box_ring(rng, 2.5, 45 * d, inward=False), _lerp(0.10, 0.65, d), 0.0)


def ledges(d: float, rng: Rng) -> np.ndarray:
    """One step up onto higher ground, for training only: not a kind of the benchmark.

    Unlike in ``climb_up`` it is 1.3 to 2.7 m away, so that the run-up differs, and lower:
    0.10 to 0.60 m, up to 0.70 m at the levels beyond the hardest."""
    ground = _box_ring(rng, rng.uniform(1.3, 2.7), 45 * min(d, 1.0), inward=False)
    return np.where(ground, _lerp(0.10, 0.60, d), 0.0)


def climb_down(d: float, rng: Rng) -> np.ndarray:
    return np.where(_box_ring(rng, 1.6, 45 * d, inward=True), -_lerp(0.20, 0.88, d), 0.0)


def consecutive(d: float, rng: Rng) -> np.ndarray:
    step, h = _lerp(0.05, 0.35, d), np.zeros((N, N))
    for radius, change in ((1.3, 1), (1.95, 1), (2.6, -1), (3.25, -1)):
        h += change * step * _box_ring(rng, radius, 30 * d, inward=False, depth=0.5)
    return np.where(RHO < 0.9, 0.0, h)


def ame2_boxes(d: float, rng: Rng) -> np.ndarray:
    h, top = np.zeros((N, N)), _lerp(0.05, 0.30, d)
    for _ in range(18):
        cx, cy = rng.uniform(-TILE / 2, TILE / 2, 2)
        window, mask, *_ = _rect(cx, cy, 0.0, *rng.uniform(0.8, 2.0, 2))
        h[window] = np.where(mask, rng.uniform(-top, top), h[window])
    return np.where(START, 0.0, h)


# --- Gaps ----------------------------------------------------------------------


def gaps(d: float, rng: Rng) -> np.ndarray:
    width, h = _lerp(0.08, 0.55, d), np.zeros((N, N))
    pit, start = _pit(rng), rng.uniform(0.8, 1.2)
    for a, b, kind in _ring_edges(rng, start, lambda: width, lambda: rng.uniform(0.5, 1.0)):
        if kind == 0:
            h[(R > a) & (R <= b)] = pit
    return h


def random_gaps(d: float, rng: Rng) -> np.ndarray:
    gap = _span((0.03, 0.08), (0.22, 0.55), d)
    ledge = _span((0.5, 1.0), (0.25, 1.0), d)
    angle, r = np.arctan2(Y, X), R.copy()
    for m in range(2, 6):
        r += 0.05 * np.sin(m * angle + rng.uniform(0, 2 * np.pi))
    h, pit = np.zeros((N, N)), _pit(rng)
    start = rng.uniform(0.95, 1.2)
    for a, b, kind in _ring_edges(
        rng, start, lambda: rng.uniform(*gap), lambda: rng.uniform(*ledge)
    ):
        band = (r > a) & (r <= b)
        h[band] = pit if kind == 0 else rng.uniform(-0.15, 0.15) * d
    return h


def wide_gaps(d: float, rng: Rng) -> np.ndarray:
    width = _lerp(0.18, 0.80, d)
    far = rng.choice([-1.0, 1.0]) * _lerp(0.045, 0.20, d)
    return np.where(RHO <= 1.6, 0.0, np.where(RHO <= 1.6 + width, _pit(rng), far))


def concentric_gaps(d: float, rng: Rng) -> np.ndarray:
    width, ring = _lerp(0.20, 0.35, d), _lerp(0.6, 0.3, d)
    h, pit = np.zeros((N, N)), _pit(rng)
    for a, b, kind in _ring_edges(rng, 0.85, lambda: width, lambda: ring):
        if kind == 0:
            h[(R > a) & (R <= b)] = pit
    return h


# --- Obstacles -----------------------------------------------------------------


def hurdles(d: float, rng: Rng) -> np.ndarray:
    top, h, start = _lerp(0.05, 0.30, d), np.zeros((N, N)), rng.uniform(0.9, 1.3)
    while start < TILE / 2:
        h[(R > start) & (R <= start + rng.uniform(0.08, 0.15))] = top
        start += rng.uniform(0.8, 1.4)
    return h


def obstacles(d: float, rng: Rng) -> np.ndarray:
    h = _settle(_undulation(rng, _lerp(0, 20, d)))
    for _ in range(rng.poisson(0.5 * d * TILE**2)):
        cx, cy = rng.uniform(-TILE / 2, TILE / 2, 2)
        if max(abs(cx), abs(cy)) < PLATFORM + 0.5:
            continue
        window, mask, *_ = _rect(cx, cy, rng.uniform(0, np.pi), *rng.uniform(0.25, 0.6, 2))
        h[window] += mask * rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 2.0)
    return h


def boulders(d: float, rng: Rng) -> np.ndarray:
    radius = _span((0.35, 0.70), (0.15, 0.45), d)
    top = _span((0.03, 0.08), (0.14, 0.35), d)
    over_pit = rng.random() < _lerp(0.10, 0.60, d)
    # Over a pit the boulders are columns with round heads, packed close enough to cross.
    floor = -_lerp(0.2, 1.0, d) if over_pit else 0.0
    sink = np.mean(top) if over_pit else 0.0
    h = floor + _blocks(rng, 0.01 + 0.01 * d)
    count = (2.2 if over_pit else 0.6) * TILE**2 / (np.pi * np.mean(radius) ** 2)
    for _ in range(int(count)):
        rx, ry = rng.uniform(*radius, 2)
        cx, cy = rng.uniform(-TILE / 2, TILE / 2, 2)
        window, _, u, v = _rect(cx, cy, rng.uniform(0, np.pi), 2 * rx, 2 * ry)
        q = 1 - (u / rx) ** 2 - (v / ry) ** 2
        head = rng.uniform(*top) * np.sqrt(np.maximum(q, 0)) - sink
        _on_top(h, window, q > 0, head)
    return np.where(START, 0.0, h)


def scatter(d: float, rng: Rng) -> np.ndarray:
    h = _blocks(rng, 0.005 + 0.01 * d)
    top = _span((0.02, 0.06), (0.09, 0.30), d)
    count = rng.poisson(_lerp(0.3, 1.0, d) * TILE**2)
    for kind in rng.choice(5, count, p=[0.3, 0.2, 0.2, 0.15, 0.15]):
        cx, cy = rng.uniform(-TILE / 2, TILE / 2, 2)
        yaw, z = rng.uniform(0, 2 * np.pi), rng.uniform(*top)
        if kind == 0:  # box
            window, mask, *_ = _rect(cx, cy, yaw, *rng.uniform(0.25, 0.8, 2))
            _on_top(h, window, mask, z)
        elif kind == 1:  # ramp
            lx, ly = rng.uniform(0.4, 1.0, 2)
            window, mask, u, _ = _rect(cx, cy, yaw, lx, ly)
            _on_top(h, window, mask, z * (u / lx + 0.5))
        elif kind == 2:  # log
            window, mask, _, v = _rect(cx, cy, yaw, rng.uniform(0.6, 1.6), 2 * z)
            _on_top(h, window, mask, np.sqrt(np.maximum(z**2 - v**2, 0)))
        elif kind == 3:  # post
            window, mask, *_ = _rect(cx, cy, yaw, *rng.uniform(0.08, 0.2, 2))
            _on_top(h, window, mask, z)
        else:  # hole
            window, mask, *_ = _rect(cx, cy, yaw, *rng.uniform(0.2, 0.5, 2))
            h[window] = np.where(mask, -_lerp(0.10, 0.40, d), h[window])
    return np.where(START, 0.0, h)


# --- Sparse footholds ----------------------------------------------------------


def _lattice(pitch: float) -> np.ndarray:
    k = np.arange(-int(TILE / 2 / pitch) - 1, int(TILE / 2 / pitch) + 2) * pitch
    return np.stack(np.meshgrid(k, k, indexing="ij"), -1).reshape(-1, 2)


def _stone(h, cx, cy, yaw, lx, ly, z, tilt_deg: float, rng: Rng, circle: bool = False) -> None:
    window, mask, u, v = _rect(cx, cy, yaw, lx, ly)
    if circle:
        mask = (2 * u / lx) ** 2 + (2 * v / ly) ** 2 <= 1
    a = rng.uniform(0, 2 * np.pi)
    grade = np.tan(np.radians(rng.uniform(0, tilt_deg))) if tilt_deg > 0 else 0.0
    _on_top(h, window, mask, z + grade * (u * np.cos(a) + v * np.sin(a)))


def stones(d: float, rng: Rng) -> np.ndarray:
    side, gap = _lerp(0.60, 0.25, d), _lerp(0.04, 0.35, d)
    h = np.full((N, N), _pit(rng))
    for c in _lattice(side + gap) + rng.uniform(-side, side, 2) / 2:
        cx, cy = c + rng.uniform(-0.05, 0.05, 2) * d
        _stone(h, cx, cy, 0.0, side, side, rng.uniform(-0.04, 0.04) * d, 0.0, rng)
    return np.where(START, 0.0, h)


def random_stones(d: float, rng: Rng) -> np.ndarray:
    side, gap, spread = _lerp(0.60, 0.25, d), _lerp(0.04, 0.35, d), _lerp(0.02, 0.12, d)
    if rng.random() < 0.30 * d:
        side *= rng.uniform(0.5, 0.8)
    h = np.full((N, N), _pit(rng))
    for c in _lattice(side + gap) + rng.uniform(-side, side, 2) / 2:
        if rng.random() < 0.12 * d:
            continue
        cx, cy = c + rng.uniform(-0.25, 0.25, 2) * gap
        lx, ly = side * rng.uniform(0.7, 1.3, 2)
        yaw, z = rng.uniform(0, np.pi) * min(1.0, 2 * d), rng.uniform(-spread, spread)
        _stone(h, cx, cy, yaw, lx, ly, z, 20 * d, rng, circle=rng.random() < 0.4)
    return np.where(START, 0.0, h)


def ame2_stones(d: float, rng: Rng) -> np.ndarray:
    side, gap, spread = _lerp(0.55, 0.17, d), _lerp(0.16, 0.24, d), _lerp(0.01, 0.06, d)
    h = np.full((N, N), _pit(rng))
    for c in _lattice(side + gap) + rng.uniform(-side, side, 2) / 2:
        cx, cy = c + rng.uniform(-0.3, 0.3, 2) * gap
        post = rng.random() < 0.02 and max(abs(cx), abs(cy)) > PLATFORM + 0.6
        z = rng.uniform(0.6, 1.5) if post else rng.uniform(-spread, spread)
        _stone(h, cx, cy, 0.0, side, side, z, 0.0, rng)
    return np.where(START, 0.0, h)


def rocks(d: float, rng: Rng) -> np.ndarray:
    side, gap, spread = _lerp(0.55, 0.30, d), _lerp(0.05, 0.25, d), _lerp(0.02, 0.15, d)
    h = np.full((N, N), _pit(rng))
    for c in _lattice(side + gap) + rng.uniform(-side, side, 2) / 2:
        cx, cy = c + rng.uniform(-0.2, 0.2, 2) * gap
        lx, ly = side * rng.uniform(0.85, 1.15, 2)
        yaw, z = np.radians(rng.uniform(-15, 15)), rng.uniform(-spread, spread)
        _stone(h, cx, cy, yaw, lx, ly, z, 15 * d, rng)
    return np.where(START, 0.0, h)


def beams(d: float, rng: Rng) -> np.ndarray:
    width, spacing = _lerp(0.45, 0.15, d), _span((0.6, 0.9), (0.8, 1.4), d)
    h, heading = np.full((N, N), _pit(rng)), rng.uniform(0, np.pi)
    for turn in (0.0, np.pi / 2):
        offset = -1.5 * TILE / 2 + rng.uniform(0, spacing[1])
        while offset < 1.5 * TILE / 2:
            a = heading + turn + np.radians(rng.uniform(-12, 12))
            across = -X * np.sin(a) + Y * np.cos(a) - offset
            along = X * np.cos(a) + Y * np.sin(a)
            grade = np.tan(np.radians(rng.uniform(-10, 10) * d))
            # Slopes turn back every 2 m, so a long beam stays near the platform's height.
            z = rng.uniform(-0.15, 0.15) * d + grade * (np.abs((along + 1) % 4 - 2) - 1)
            h = np.where(np.abs(across) <= width / 2, np.maximum(h, z), h)
            offset += rng.uniform(*spacing)
    return np.where(START, 0.0, h)


def balance_beam(d: float, rng: Rng) -> np.ndarray:
    width, inner, pit = _lerp(0.50, 0.17, d), 1.0, 1.9
    h = np.where((RHO <= inner) | (RHO >= inner + pit), 0.0, _pit(rng))
    middle, phase = inner + pit / 2, rng.uniform(0, 2 * np.pi)
    for k in range(12):
        a = phase + 2 * np.pi * k / 12
        yaw, pitch, roll = np.radians(rng.uniform(-5, 5, 3) * d)
        cx, cy = middle * np.cos(a), middle * np.sin(a)
        window, mask, u, v = _rect(cx, cy, a + yaw, pit + 0.2, width)
        _on_top(h, window, mask & (RHO[window] > inner) & (RHO[window] < inner + pit),
                u * np.tan(pitch) + v * np.tan(roll))  # fmt: skip
    return h


def _slat_field(rng: Rng, heading: float, width, gap, spread: float, pit: float) -> np.ndarray:
    s = -X * np.sin(heading) + Y * np.cos(heading) + TILE
    h, at = np.full((N, N), pit), rng.uniform(0, 0.2)
    while at < 2 * TILE:
        w = width()
        h[(s >= at) & (s < at + w)] = rng.uniform(-spread, spread)
        at += w + gap()
    return h


def slats(d: float, rng: Rng) -> np.ndarray:
    gap, pit = _span((0.05, 0.05), (0.12, 0.20), d), _pit(rng)
    region = _voronoi(rng, int(rng.integers(7, 12)))
    h = np.full((N, N), pit)
    for k in range(region.max() + 1):
        z = rng.uniform(-0.10, 0.10) * d
        field = _slat_field(
            rng, rng.uniform(0, np.pi), lambda: rng.uniform(0.1, 0.2), lambda: rng.uniform(*gap),
            0.0, pit - z,
        )  # fmt: skip
        h = np.where(region == k, field + z, h)
    return np.where(START, 0.0, h)


# --- Pallets and mixtures ------------------------------------------------------


def wys_pallets(d: float, rng: Rng) -> np.ndarray:
    widest = _lerp(0.50, 0.25, d)
    side = (min(0.25, widest), widest)
    h, at = np.full((N, N), _pit(rng)), -TILE / 2 - rng.uniform(0, 0.25)
    while at < TILE / 2:
        row = rng.uniform(*side)
        left = -TILE / 2 - rng.uniform(0, 0.25)
        while left < TILE / 2:
            cell = rng.uniform(*side)
            h[(X >= at) & (X < at + row) & (Y >= left) & (Y < left + cell)] = 0.0
            left += cell + 0.05
        at += row + 0.05
    return np.where(START, 0.0, h)


def ame2_pallets(d: float, rng: Rng) -> np.ndarray:
    width, gap = _lerp(0.40, 0.16, d), _lerp(0.16, 0.24, d)
    h = _slat_field(
        rng, rng.uniform(0, np.pi), lambda: width, lambda: gap, 0.10 * d, _pit(rng)
    )  # fmt: skip
    return np.where(START, 0.0, h)


def patchwork(d: float, rng: Rng) -> np.ndarray:
    kinds = [rough, random_stones, beams, boulders, slats, ridges, scatter]
    region, h = _voronoi(rng, int(rng.integers(3, 8))), np.zeros((N, N))
    for k in range(region.max() + 1):
        make = kinds[rng.integers(len(kinds))]
        h = np.where(
            region == k, make(d * rng.uniform(0.6, 1), rng) + 0.2 * d * rng.uniform(-1, 1), h
        )
    return np.where(START, 0.0, h)


def mixed(d: float, rng: Rng) -> np.ndarray:
    h, start, level = np.zeros((N, N)), PLATFORM + 0.1, 0.0
    curb, bump = _lerp(0.05, 0.22, d), _span((0.01, 0.04), (0.07, 0.22), d)
    while start < TILE / 2:
        width = rng.uniform(0.5, 1.0)
        band, along = (R > start) & (R <= start + width), R - start
        kind = rng.choice(["flat", "curb", "slope", "ditch", "stones", "hurdle", "rubble"])
        h[band] = level
        if kind == "curb":
            level += rng.choice([-1.0, 1.0]) * curb
            h[band] = level
        elif kind == "slope":
            grade = rng.choice([-1.0, 1.0]) * np.tan(np.radians(_lerp(5, 25, d)))
            h[band] = level + grade * along[band]
            level += grade * width
        elif kind == "ditch":
            h[band & (along <= min(_lerp(0.08, 0.55, d), width - 0.1))] = level + _pit(rng)
        elif kind == "stones":
            row = band & (along <= _lerp(0.60, 0.25, d) + 2 * _lerp(0.02, 0.17, d))
            h[row] = level + _pit(rng)
            side, gap = _lerp(0.60, 0.25, d), _lerp(0.04, 0.35, d)
            tangent = np.where(np.abs(X) >= np.abs(Y), Y, X)
            on = (tangent + 10 * (side + gap)) % (side + gap) <= side
            middle = np.abs(along - row_half(side, d)) <= side / 2
            h[row & on & middle] = level
        elif kind == "hurdle":
            h[band & (along >= 0.2) & (along <= 0.2 + rng.uniform(0.08, 0.15))] = level + _lerp(
                0.05, 0.30, d
            )
        elif kind == "rubble":
            k = _blocks(rng, 1.0, 0.3)
            h[band & (k > 0)] = level + bump[0] + (bump[1] - bump[0]) * k[band & (k > 0)]
        start += width
    h[R > start] = level
    return np.where(START, 0.0, h)


def row_half(side: float, d: float) -> float:
    """Distance from a band's inner edge to the middle of its row of stones."""
    return side / 2 + _lerp(0.02, 0.17, d)


@dataclass(frozen=True)
class Kind:
    name: str
    family: str
    make: Tile
    held_out: bool = False
    critical: bool = False


KINDS: tuple[Kind, ...] = (
    Kind("flat", "rough", flat),
    Kind("rough", "rough", rough),
    Kind("slopes", "rough", slopes),
    Kind("waves", "rough", waves, held_out=True),
    Kind("ame2_rough", "rough", ame2_rough, held_out=True),
    Kind("rubble", "rough", rubble),
    Kind("ridges", "rough", ridges),
    Kind("stairs_up", "stairs", stairs_up),
    Kind("stairs_down", "stairs", stairs_down),
    Kind("irregular_stairs", "stairs", irregular_stairs),
    Kind("random_stairs", "stairs", random_stairs),
    Kind("climb_up", "climbs", climb_up, held_out=True, critical=True),
    Kind("climb_down", "climbs", climb_down, held_out=True, critical=True),
    Kind("consecutive", "climbs", consecutive, held_out=True),
    Kind("ame2_boxes", "climbs", ame2_boxes, held_out=True),
    Kind("gaps", "gaps", gaps),
    Kind("random_gaps", "gaps", random_gaps),
    Kind("wide_gaps", "gaps", wide_gaps, held_out=True),
    Kind("concentric_gaps", "gaps", concentric_gaps, held_out=True),
    Kind("hurdles", "obstacles", hurdles, critical=True),
    Kind("obstacles", "obstacles", obstacles, held_out=True),
    Kind("boulders", "obstacles", boulders),
    Kind("scatter", "obstacles", scatter),
    Kind("stones", "sparse", stones, critical=True),
    Kind("random_stones", "sparse", random_stones, critical=True),
    Kind("ame2_stones", "sparse", ame2_stones, held_out=True, critical=True),
    Kind("rocks", "sparse", rocks, critical=True),
    Kind("beams", "sparse", beams, critical=True),
    Kind("balance_beam", "sparse", balance_beam, held_out=True, critical=True),
    Kind("slats", "sparse", slats, critical=True),
    Kind("wys_pallets", "pallets", wys_pallets, held_out=True, critical=True),
    Kind("ame2_pallets", "pallets", ame2_pallets, held_out=True, critical=True),
    Kind("patchwork", "pallets", patchwork),
    Kind("mixed", "pallets", mixed),
)
EXTRA = (Kind("ledges", "climbs", ledges),)
"""Kinds for training that are not part of the paper's benchmark."""
BY_NAME = {k.name: k for k in KINDS + EXTRA}
ALL = tuple(k.name for k in KINDS)
"""The benchmark."""
NAMES = tuple(BY_NAME)
"""``ALL``, then ``EXTRA``: a kind's place here is its number."""
TRAIN = tuple(k.name for k in KINDS if not k.held_out)
HELD_OUT = tuple(k.name for k in KINDS if k.held_out)
CRITICAL = tuple(k.name for k in KINDS if k.critical)
LEVELS = 10
"""Levels of the benchmark, from the easiest to the hardest values of Table 11."""
HARDEST = 12
"""Training goes on to values a fifth beyond the hardest, so that these are not its limit."""


def make_tile(name: str, level: int, seed: int) -> np.ndarray:
    """Tile of ``name`` at ``level`` (1 to 12); the same arguments give the same tile."""
    if not 1 <= level <= HARDEST:
        raise ValueError(f"level must be 1 to {HARDEST}, got {level}")
    rng = np.random.default_rng([seed, NAMES.index(name), level])
    difficulty = (level - 1 + rng.random()) / LEVELS
    h = BY_NAME[name].make(difficulty, rng)
    return (h - h[N // 2, N // 2]).astype(np.float32)


def _job(args: tuple[str, int, int]) -> np.ndarray:
    return make_tile(*args)


@dataclass(frozen=True)
class TileSet:
    """Tiles side by side in one height array: rows are along x, columns along y."""

    heights: np.ndarray
    kind: np.ndarray
    """Index into ``NAMES`` per (row, column)."""
    level: np.ndarray
    seed: np.ndarray
    x0: float
    y0: float

    @property
    def centres(self) -> np.ndarray:
        """World position of every start platform, (rows, columns, 2)."""
        rows, cols = self.kind.shape
        cx = self.x0 + (np.arange(rows) * N + N // 2) * CELL
        cy = self.y0 + (np.arange(cols) * N + N // 2) * CELL
        return np.stack(np.meshgrid(cx, cy, indexing="ij"), -1)


def build(
    names: Sequence[str], levels: Sequence[int], seeds: Sequence[int], workers: int = 12
) -> TileSet:
    """One tile per kind, level and seed: columns are kinds, rows are levels within seeds."""
    jobs = [(n, lv, s) for s in seeds for lv in levels for n in names]
    with ProcessPoolExecutor(workers) as pool:
        tiles = list(pool.map(_job, jobs, chunksize=4))
    return _assemble(np.stack(tiles), jobs, len(names))


def _assemble(tiles: np.ndarray, jobs: list[tuple[str, int, int]], columns: int) -> TileSet:
    shape = (len(jobs) // columns, columns)
    heights = tiles.reshape(*shape, N, N).swapaxes(1, 2)
    return TileSet(
        heights=np.ascontiguousarray(heights.reshape(shape[0] * N, shape[1] * N)),
        kind=np.array([NAMES.index(j[0]) for j in jobs]).reshape(shape),
        level=np.array([j[1] for j in jobs]).reshape(shape),
        seed=np.array([j[2] for j in jobs]).reshape(shape),
        x0=-shape[0] * TILE / 2,
        y0=-shape[1] * TILE / 2,
    )


def load(
    names: Sequence[str],
    levels: Sequence[int],
    seeds: Sequence[int],
    cache: str | Path = Path(__file__).parents[2] / "outputs" / "cache",
) -> TileSet:
    """Like ``build``, from a file that changes with this module's source.

    The tiles are made in a process of their own, since forking workers from one
    that already runs CUDA or many threads can hang.
    """
    order = json.dumps([list(names), [int(v) for v in levels], [int(v) for v in seeds]])
    digest = hashlib.sha256(Path(__file__).read_bytes() + order.encode()).hexdigest()[:16]
    path = Path(cache) / f"terrain_{digest}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "sole2.terrain", order, str(path)], check=True)
    with np.load(path) as f:
        return TileSet(**{k: f[k] for k in ("heights", "kind", "level", "seed")},
                       x0=float(f["x0"]), y0=float(f["y0"]))  # fmt: skip


if __name__ == "__main__":
    tiles = build(*json.loads(sys.argv[1]))
    part = Path(sys.argv[2]).with_suffix(".part.npz")
    np.savez(part, **vars(tiles))
    part.rename(sys.argv[2])
