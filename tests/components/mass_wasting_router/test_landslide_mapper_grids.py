"""Checks that the LandslideMapper test topographies have the intended form."""

import numpy as np
import pytest

from landlab.components import FlowAccumulator

from .landslide_mapper_test_grids import ASPECT_DEGREES
from .landslide_mapper_test_grids import ASPECT_STEP
from .landslide_mapper_test_grids import CROSS_CURVATURE
from .landslide_mapper_test_grids import DOWNSLOPE_GRADIENT
from .landslide_mapper_test_grids import DX
from .landslide_mapper_test_grids import axis_nodes
from .landslide_mapper_test_grids import make_terrain_grid

EXPECTED_CURVATURE = {
    "planar": 0.0,
    "convergent": CROSS_CURVATURE,
    "divergent": -CROSS_CURVATURE,
}


def _step_length(aspect):
    return DX * np.hypot(*ASPECT_STEP[aspect])


def test_shape_spacing_and_datum(terrain_grid):
    _, _, grid = terrain_grid
    assert grid.shape == (12, 12)
    assert grid.dx == DX and grid.dy == DX
    assert grid.at_node["topographic__elevation"].min() == pytest.approx(0.0)


def test_bad_terrain_or_aspect():
    with pytest.raises(ValueError):
        make_terrain_grid("concave", "N")
    with pytest.raises(ValueError):
        make_terrain_grid("planar", "NNE")


@pytest.mark.parametrize(
    "aspect, expected",
    [
        ("N", [5, 17, 29, 41, 53, 65, 77, 89, 101, 113, 125, 137]),
        ("E", [60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71]),
        ("NE", [0, 13, 26, 39, 52, 65, 78, 91, 104, 117, 130, 143]),
        ("SW", [143, 130, 117, 104, 91, 78, 65, 52, 39, 26, 13, 0]),
        ("NW", [120, 109, 98, 87, 76, 65, 54, 43, 32, 21, 10][::-1]),
    ],
)
def test_axis_nodes(aspect, expected):
    grid = make_terrain_grid("planar", aspect)
    np.testing.assert_array_equal(axis_nodes(grid, aspect), expected)


def test_gradient_along_axis(terrain_grid):
    """Along the axis every terrain drops at DOWNSLOPE_GRADIENT in the aspect direction."""
    _, aspect, grid = terrain_grid
    z = grid.at_node["topographic__elevation"][axis_nodes(grid, aspect)]
    np.testing.assert_allclose(-np.diff(z) / _step_length(aspect), DOWNSLOPE_GRADIENT)


def test_cross_slope_curvature(terrain_grid):
    """Second difference across the slope, at every interior node, equals K."""
    terrain, aspect, grid = terrain_grid
    ex, ny = ASPECT_STEP[aspect]
    px, py = -ny, ex  # one node step across the slope
    z = grid.at_node["topographic__elevation"].reshape(grid.shape)
    nr, nc = grid.shape
    rows = np.arange(1, nr - 1)[:, None]
    cols = np.arange(1, nc - 1)[None, :]
    d2 = z[rows + py, cols + px] - 2 * z[rows, cols] + z[rows - py, cols - px]
    d2 /= (DX * np.hypot(px, py)) ** 2
    np.testing.assert_allclose(d2, EXPECTED_CURVATURE[terrain], atol=1e-9)


def test_planar_gradient_everywhere(make_grid):
    """Planar grids: gradient magnitude DOWNSLOPE_GRADIENT, pointing in the aspect direction."""
    for aspect, (ex, ny) in ASPECT_STEP.items():
        z = make_grid("planar", aspect).at_node["topographic__elevation"].reshape(12, 12)
        dzdx = np.diff(z, axis=1) / DX
        dzdy = np.diff(z, axis=0) / DX
        unit = np.array([ex, ny]) / np.hypot(ex, ny)
        np.testing.assert_allclose(dzdx, -DOWNSLOPE_GRADIENT * unit[0], atol=1e-12)
        np.testing.assert_allclose(dzdy, -DOWNSLOPE_GRADIENT * unit[1], atol=1e-12)


def test_planar_landlab_slope_and_aspect(make_grid):
    """landlab's own slope/aspect calculation agrees with the nominal values."""
    for aspect, degrees in ASPECT_DEGREES.items():
        grid = make_grid("planar", aspect)
        slope, asp = grid.calculate_slope_aspect_at_nodes_burrough(vals="topographic__elevation")
        # returned at core nodes only
        np.testing.assert_allclose(np.tan(slope), DOWNSLOPE_GRADIENT, rtol=1e-6)
        np.testing.assert_allclose(np.degrees(asp) % 360, degrees, atol=1e-6)


def test_d8_flow_directions(terrain_grid):
    """D8 receivers of core nodes.

    planar: every node drains one step in the aspect direction.
    convergent: axis nodes drain along the axis; no node drains away from it.
    divergent: axis nodes drain along the axis; no node drains toward it.
    """
    terrain, aspect, grid = terrain_grid
    FlowAccumulator(grid, flow_director="D8").run_one_step()
    receiver = grid.at_node["flow__receiver_node"]
    core = grid.core_nodes
    ex, ny = ASPECT_STEP[aspect]
    step_along = ny * grid.shape[1] + ex

    on_axis = np.isin(core, axis_nodes(grid, aspect))
    np.testing.assert_array_equal(receiver[core[on_axis]], core[on_axis] + step_along)

    if terrain == "planar":
        np.testing.assert_array_equal(receiver[core], core + step_along)
        return

    # signed cross-slope distance of each node from the axis, before and after the step
    def t_of(nodes):
        r, c = np.divmod(nodes, grid.shape[1])
        return -(c - 5) * ny + (r - 5) * ex

    t0 = np.abs(t_of(core[~on_axis]))
    t1 = np.abs(t_of(receiver[core[~on_axis]]))
    if terrain == "convergent":
        assert np.all(t1 <= t0)
    else:
        assert np.all(t1 >= t0)
