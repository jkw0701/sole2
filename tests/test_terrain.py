import numpy as np
import pytest

from sole2 import terrain as T
from sole2.heightgrid import CELL

C = T.N // 2


def test_kind_sets_match_the_paper():
    assert len(T.ALL) == 34 and len(T.TRAIN) == 21
    assert T.NAMES[:34] == T.ALL and not set(T.ALL) & {k.name for k in T.EXTRA}
    assert len(T.HELD_OUT) == 13 and len(T.CRITICAL) == 12


@pytest.mark.parametrize("name", T.NAMES)
def test_tile_is_finite_repeatable_and_starts_level(name):
    for level in (1, 5, 12):
        h = T.make_tile(name, level, 3)
        assert h.shape == (T.N, T.N) and h.dtype == np.float32 and np.isfinite(h).all()
        assert (h == T.make_tile(name, level, 3)).all()
        start = h[C - 16 : C + 17, C - 16 : C + 17]  # 0.8 m square
        assert np.ptp(start) <= 0.06, f"{name} level {level}: start varies by {np.ptp(start):.3f} m"
        assert h[C, C] == 0
    if name != "flat":
        assert not (T.make_tile(name, 5, 3) == T.make_tile(name, 5, 4)).all()


def _first_change(h, eps=1e-3):
    """Along +x from the centre: distance and size of the first height change."""
    line = h[C:, C]
    i = int(np.argmax(np.abs(np.diff(line)) > eps))
    return i * CELL, float(line[i + 1] - line[i])


@pytest.mark.parametrize(
    "name, low, high",
    [
        ("stairs_up", 0.04, 0.26),
        ("stairs_down", -0.26, -0.04),
        ("climb_up", 0.10, 0.65),
        ("climb_down", -0.88, -0.20),
        ("hurdles", 0.05, 0.30),
        ("ledges", 0.10, 0.60),
        ("consecutive", 0.05, 0.35),
    ],
)
def test_step_heights_span_table_11(name, low, high):
    steps = np.array([_first_change(T.make_tile(name, lv, 0))[1] for lv in range(1, 11)])
    assert (steps >= low - 1e-4).all() and (steps <= high + 1e-4).all()
    assert (np.diff(np.abs(steps)) > 0).all()
    assert abs(steps).max() > 0.9 * max(abs(low), abs(high))


@pytest.mark.parametrize("name, low, high", [("gaps", 0.08, 0.55), ("wide_gaps", 0.18, 0.80)])
def test_gap_widths_span_table_11(name, low, high):
    widths = []
    for level in range(1, 11):
        line = T.make_tile(name, level, 1)[C:, C]
        pit = line < -0.5
        first = int(np.argmax(pit))
        widths.append(int(np.argmax(~pit[first:])) * CELL)
    assert low - CELL <= min(widths) and max(widths) <= high + CELL
    assert max(widths) > 0.85 * high and widths == sorted(widths)


def test_stones_leave_gaps_that_grow_with_level():
    share = [(T.make_tile("stones", lv, 0)[: C - 40] > -0.3).mean() for lv in (1, 5, 10)]
    assert share[0] > 0.8 and share[0] > share[1] > share[2] and share[2] < 0.3


def test_tiles_sit_where_centres_say(tmp_path):
    s = T.load(["stairs_up", "gaps", "beams"], [2, 9], [0, 1], cache=tmp_path)
    assert s.heights.shape == (4 * T.N, 3 * T.N)
    assert s.level[:, 0].tolist() == [2, 9, 2, 9] and s.seed[:, 0].tolist() == [0, 0, 1, 1]
    for r in range(4):
        for c in range(3):
            tile = s.heights[r * T.N : (r + 1) * T.N, c * T.N : (c + 1) * T.N]
            want = T.make_tile(T.ALL[s.kind[r, c]], int(s.level[r, c]), int(s.seed[r, c]))
            assert (tile == want).all()
            i, j = np.round((s.centres[r, c] - [s.x0, s.y0]) / CELL).astype(int)
            assert (i, j) == (r * T.N + C, c * T.N + C)
    again = T.load(["stairs_up", "gaps", "beams"], [2, 9], [0, 1], cache=tmp_path)
    assert (again.heights == s.heights).all() and len(list(tmp_path.iterdir())) == 1
