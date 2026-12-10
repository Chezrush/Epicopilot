import numpy as np
import pytest

from ia.perception.obstacles import build_obstacle_grid


def test_right_column_obstacle():
    proximity_map = np.zeros((90, 90), dtype=np.float32)
    proximity_map[:, 60:] = 1.0

    grid = build_obstacle_grid(
        proximity_map, rows=3, cols=3, critical_threshold=0.8, timestamp=12.0
    )

    assert grid.rows == 3
    assert grid.cols == 3
    for row in range(3):
        assert grid.proximity[row][0] == pytest.approx(0.0)
        assert grid.proximity[row][1] == pytest.approx(0.0)
        assert grid.proximity[row][2] == pytest.approx(1.0)
        assert grid.critical[row][0] is False
        assert grid.critical[row][1] is False
        assert grid.critical[row][2] is True


def test_uneven_size():
    proximity_map = np.zeros((100, 101), dtype=np.float32)

    grid = build_obstacle_grid(
        proximity_map, rows=3, cols=3, critical_threshold=0.8, timestamp=0.0
    )

    assert len(grid.proximity) == 3
    assert all(len(row) == 3 for row in grid.proximity)
    assert len(grid.critical) == 3
    assert all(len(row) == 3 for row in grid.critical)


def test_percentile_ignores_single_outlier():
    proximity_map = np.zeros((30, 30), dtype=np.float32)
    proximity_map[0, 0] = 1.0

    grid = build_obstacle_grid(
        proximity_map, rows=1, cols=1, critical_threshold=0.8, timestamp=0.0
    )

    assert grid.proximity[0][0] < 0.8
    assert grid.critical[0][0] is False


def test_timestamp_is_preserved():
    proximity_map = np.zeros((9, 9), dtype=np.float32)
    grid = build_obstacle_grid(
        proximity_map, rows=3, cols=3, critical_threshold=0.8, timestamp=42.5
    )
    assert grid.timestamp == 42.5


@pytest.mark.parametrize(("rows", "cols"), [(0, 3), (3, 0), (-1, 3), (3, -2)])
def test_invalid_grid_raises(rows, cols):
    proximity_map = np.zeros((9, 9), dtype=np.float32)
    with pytest.raises(ValueError):
        build_obstacle_grid(
            proximity_map, rows=rows, cols=cols, critical_threshold=0.8, timestamp=0.0
        )


@pytest.mark.parametrize("bad_value", [1.5, -0.1])
def test_out_of_range_raises(bad_value):
    proximity_map = np.zeros((9, 9), dtype=np.float32)
    proximity_map[0, 0] = bad_value
    with pytest.raises(ValueError):
        build_obstacle_grid(
            proximity_map, rows=3, cols=3, critical_threshold=0.8, timestamp=0.0
        )
