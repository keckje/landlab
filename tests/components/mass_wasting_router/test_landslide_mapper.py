"""Tests for the LandslideMapper component."""

import numpy as np
import pytest

from landlab import RasterModelGrid
from landlab.components.mass_wasting_router import LandslideMapper

from .landslide_mapper_test_grids import add_mapper_inputs


# --- _extractLSCells ---------------------------------------------------------
# All on the planar N terrain. A node is extracted when its potential is
# >= threshold ("greater_than") or <= threshold ("less_than"); a value equal
# to the threshold is extracted.

ALL_NODES = np.arange(144)
# core nodes of the 12 x 12 test grids (rows 1-10, columns 1-10); only core
# nodes are extracted, because boundary nodes have no flow direction
_ROWS, _COLS = np.divmod(ALL_NODES, 12)
CORE_NODES = ALL_NODES[(_ROWS >= 1) & (_ROWS <= 10) & (_COLS >= 1) & (_COLS <= 10)]


@pytest.mark.parametrize(
    "threshold_type, threshold, background, landslide_nodes, landslide_value, expected",
    [
        # Test 1: landslide probability; only nodes 88, 99, 100 exceed the threshold
        ("greater_than", 0.99, 0.8, [88, 99, 100], 1.0, [88, 99, 100]),
        # Test 2: factor of safety; nodes 88, 99, 100 equal the threshold
        ("less_than", 1.0, 1.3, [88, 99, 100], 1.0, [88, 99, 100]),
        # Test 3: no node meets the threshold
        ("less_than", 1.0, 1.3, [], 1.0, []),
        # Test 4: every node equals the threshold; every core node is extracted
        ("less_than", 1.0, 1.0, [], 1.0, CORE_NODES),
    ],
    ids=["test1-greater_than", "test2-less_than", "test3-none", "test4-all-equal"],
)
def test_extractLSCells(
    make_grid, threshold_type, threshold, background, landslide_nodes, landslide_value, expected
):
    grid = make_grid("planar", "N")
    potential = np.full(grid.number_of_nodes, background)
    potential[np.asarray(landslide_nodes, dtype=int)] = landslide_value
    add_mapper_inputs(grid, potential)

    # _extractLSCells runs when the component is instantiated
    lm = LandslideMapper(
        grid, mass_wasting_threshold=threshold, threshold_type=threshold_type
    )
    np.testing.assert_array_equal(lm.LS_cells, np.asarray(expected, dtype=int))

    mask = np.zeros(grid.number_of_nodes, dtype=bool)
    mask[np.asarray(expected, dtype=int)] = True
    np.testing.assert_array_equal(lm._this_timesteps_landslides, mask)


def test_extractLSCells_greater_than_equal_to_threshold(make_grid):
    """Test 5: every node equals the threshold, so every core node is extracted."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.9)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.9, threshold_type="greater_than")
    np.testing.assert_array_equal(lm.LS_cells, CORE_NODES)


def test_extractLSCells_bad_threshold_type(make_grid):
    """Test 6: an unknown threshold_type raises a ValueError."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 1.0)
    with pytest.raises(ValueError, match="threshold_type"):
        LandslideMapper(grid, mass_wasting_threshold=0.9, threshold_type="greater")


@pytest.mark.parametrize(
    "threshold_type, threshold, background, landslide_value",
    [("greater_than", 0.99, 0.8, 1.0), ("less_than", 1.0, 1.3, 1.0)],
)
def test_extractLSCells_nan_never_extracted(
    make_grid, threshold_type, threshold, background, landslide_value
):
    """Test 7: NaN (no data) nodes are never extracted, for either threshold type."""
    grid = make_grid("planar", "N")
    potential = np.full(grid.number_of_nodes, background)
    potential[[88, 99, 100]] = landslide_value
    potential[[50, 51, 52, 89]] = np.nan
    add_mapper_inputs(grid, potential)
    lm = LandslideMapper(grid, mass_wasting_threshold=threshold, threshold_type=threshold_type)
    np.testing.assert_array_equal(lm.LS_cells, [88, 99, 100])


def test_extractLSCells_only_core_nodes(make_grid):
    """Test 8: only core nodes are extracted, even when boundary nodes meet the threshold.

    Left, right and bottom edges are closed and the top edge (downslope on the
    N aspect) is open; nodes 64 and 65 are an interior closed patch. Every node
    meets the threshold. Neither the closed nodes nor the open top-edge nodes
    are extracted.
    """
    grid = make_grid("planar", "N")
    grid.set_closed_boundaries_at_grid_edges(True, False, True, True)  # right, top, left, bottom
    grid.status_at_node[[64, 65]] = grid.BC_NODE_IS_CLOSED
    add_mapper_inputs(grid, 1.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.99, threshold_type="greater_than")

    expected = CORE_NODES[~np.isin(CORE_NODES, [64, 65])]
    np.testing.assert_array_equal(lm.LS_cells, expected)


def test_extractLSCells_updates_each_step(make_grid):
    """Test 9: run_one_step re-extracts from the current mass__wasting_potential.

    Step 1: nodes 88, 99, 100 meet the threshold.
    Step 2: values changed in place; only node 50 meets it.
    Step 3: a new array is assigned to the field; no node meets it.
    """
    grid = make_grid("planar", "N")
    potential = np.full(grid.number_of_nodes, 0.8)
    potential[[88, 99, 100]] = 1.0
    add_mapper_inputs(grid, potential)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.99, threshold_type="greater_than")

    lm.run_one_step()
    np.testing.assert_array_equal(lm.LS_cells, [88, 99, 100])

    grid.at_node["mass__wasting_potential"][:] = 0.8
    grid.at_node["mass__wasting_potential"][50] = 1.0
    lm.run_one_step()
    np.testing.assert_array_equal(lm.LS_cells, [50])

    grid.at_node["mass__wasting_potential"] = np.full(grid.number_of_nodes, 0.8)
    lm.run_one_step()
    np.testing.assert_array_equal(lm.LS_cells, np.array([], dtype=int))


# --- AdjCells -----------------------------------------------------------------
# On the planar N terrain (12 x 12). Positions are clockwise from north, with
# north up the grid rows (node + 12): 0 N, 1 NE, 2 E, 3 SE, 4 S, 5 SW, 6 W, 7 NW.

POSITION_OFFSET = {  # position -> (column step, row step)
    0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1),
    4: (0, -1), 5: (-1, -1), 6: (-1, 0), 7: (-1, 1),
}


@pytest.fixture
def planar_n_mapper(make_grid):
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    return LandslideMapper(grid, mass_wasting_threshold=0.5)


@pytest.mark.parametrize(
    "node, expected_ac, expected_acn",
    [
        (132, [133, 121, 120], [2, 3, 4]),  # top left corner
        (143, [131, 130, 142], [4, 5, 6]),  # top right corner
        (11, [23, 10, 22], [0, 6, 7]),  # bottom right corner
        (0, [12, 13, 1], [0, 1, 2]),  # bottom left corner
        (137, [138, 126, 125, 124, 136], [2, 3, 4, 5, 6]),  # top side
        (71, [83, 59, 58, 70, 82], [0, 4, 5, 6, 7]),  # right side
        (5, [17, 18, 6, 4, 16], [0, 1, 2, 6, 7]),  # bottom side
        (60, [72, 73, 61, 49, 48], [0, 1, 2, 3, 4]),  # left side
        (65, [77, 78, 66, 54, 53, 52, 64, 76], [0, 1, 2, 3, 4, 5, 6, 7]),  # inside grid
    ],
    ids=[
        "top_left_corner", "top_right_corner", "bottom_right_corner",
        "bottom_left_corner", "top_side", "right_side", "bottom_side",
        "left_side", "inside_grid",
    ],
)
def test_AdjCells(planar_n_mapper, node, expected_ac, expected_acn):
    ac, acn = planar_n_mapper.AdjCells(node)
    np.testing.assert_array_equal(ac, expected_ac)
    np.testing.assert_array_equal(acn, expected_acn)


def test_AdjCells_every_node_non_square_grid():
    """On a 5 x 7 grid, every node's neighbors are exactly the existing nodes at
    the 8 surrounding positions, each with the right position number."""
    grid = RasterModelGrid((5, 7), xy_spacing=10.0)
    grid.add_field("topographic__elevation", 0.7 * grid.node_y, at="node")
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)

    nrows, ncols = grid.shape
    for node in range(grid.number_of_nodes):
        row, col = divmod(node, ncols)
        expected = [
            (pos, (row + dr) * ncols + (col + dc))
            for pos, (dc, dr) in POSITION_OFFSET.items()
            if 0 <= row + dr < nrows and 0 <= col + dc < ncols
        ]
        ac, acn = lm.AdjCells(node)
        assert list(zip(acn, ac)) == expected, f"node {node}"


# --- NotDivergent -------------------------------------------------------------
# NotDivergent(n, ac, acn) returns, for each adjacent cell from AdjCells(n),
# whether that cell is not divergent from n: it flows parallel to n or angles
# toward n's flow line. Results are listed in AdjCells order (by position,
# clockwise from N).


@pytest.mark.parametrize(
    "terrain, aspect, node, expected",
    [
        # Test 1: node 78 on the NE flank of the nose, flowing NW. Neighbors N,
        # NE, E flow N (away from 78's flow line); SE, S, SW, W, NW flow NW.
        ("divergent", "NW", 78, [False, False, False, True, True, True, True, True]),
        # Test 2: node 40 on the SW flank, flowing W. Neighbors N, NE, E flow NW
        # (away from 40's flow line); SE, S, SW, W, NW flow W.
        ("divergent", "NW", 40, [False, False, False, True, True, True, True, True]),
        # Test 3: node 33 on the NE flank, flowing NW. Neighbor NE flows N (away
        # from 33's flow line); the others flow NW.
        ("divergent", "NW", 33, [True, False, True, True, True, True, True, True]),
        # Test 4: node 105, NE of the nose axis; it and all its neighbors flow N.
        ("divergent", "NW", 105, [True] * 8),
        # Test 5: node 26, SW of the valley axis; it and all its neighbors flow N.
        ("convergent", "NW", 26, [True] * 8),
        # Test 6: node 104, NE of the valley axis; it and all its neighbors flow W.
        ("convergent", "NW", 104, [True] * 8),
        # Test 7: node 79, flowing NW. Neighbors N, NE, E flow W (toward 79's
        # flow line); SE, S, SW, W, NW flow NW.
        ("convergent", "NW", 79, [True] * 8),
        # Test 8: node 67 on a planar slope; it and all its neighbors flow NW
        # (parallel), so none is divergent.
        ("planar", "NW", 67, [True] * 8),
        # Test 9: node 79 flowing E. Neighbors S, SW, W flow SE (away from 79's
        # flow line); the others flow E.
        ("divergent", "SE", 79, [True, True, True, True, False, False, False, True]),
        # Test 10: node 40 flowing S. Neighbors N, NE, E flow SE (away); the
        # others flow S.
        ("divergent", "SE", 40, [False, False, False, True, True, True, True, True]),
        # Test 11: node 90 flowing NE. Neighbors SE, S, SW flow E (away); the
        # others flow NE.
        ("divergent", "E", 90, [True, True, True, False, False, False, True, True]),
        # Test 12: node 41 flowing SE. Neighbors N, NE, NW flow E (away); the
        # others flow SE.
        ("divergent", "E", 41, [False, False, True, True, True, True, True, False]),
        # Test 13: node 92 flowing S. Neighbor SW flows SE (toward 92's flow
        # line); the others flow S.
        ("convergent", "SE", 92, [True] * 8),
        # Test 14: node 30 flowing NE. Neighbors N, NE, NW flow E (toward 30's
        # flow line); the others flow NE.
        ("convergent", "E", 30, [True] * 8),
    ],
    ids=[
        "test1-divergent-NW-78", "test2-divergent-NW-40",
        "test3-divergent-NW-33", "test4-divergent-NW-105",
        "test5-convergent-NW-26", "test6-convergent-NW-104", "test7-convergent-NW-79",
        "test8-planar-NW-67", "test9-divergent-SE-79", "test10-divergent-SE-40",
        "test11-divergent-E-90", "test12-divergent-E-41", "test13-convergent-SE-92",
        "test14-convergent-E-30",
    ],
)
def test_NotDivergent(make_grid, terrain, aspect, node, expected):
    grid = make_grid(terrain, aspect)
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)

    ac, acn = lm.AdjCells(node)
    np.testing.assert_array_equal(lm.NotDivergent(node, ac, acn), expected)


def _expected_not_divergent(grid, center, neighbor):
    """The NotDivergent rule, written independently of the component.

    c: the center's flow step, p: the neighbor's offset from the center,
    d: the neighbor's flow step, in (column, row) node steps. A neighbor is
    not divergent if it is the center's receiver, or if it has a flow
    direction and all three hold:
      1. it does not flow backward relative to the center (d . c >= 0)
      2. its flow does not take it farther from the center's flow line
      3. the cell it flows into is not behind the center ((p + d) . c >= 0)
    """
    ncols = grid.shape[1]
    receiver = grid.at_node["flow__receiver_node"]

    def rowcol(node):
        return np.array(divmod(int(node), ncols))[::-1]  # (column, row)

    c = rowcol(receiver[center]) - rowcol(center)
    p = rowcol(neighbor) - rowcol(center)
    d = rowcol(receiver[neighbor]) - rowcol(neighbor)
    if (p == c).all():
        return True
    if not d.any():  # neighbor drains to itself (no flow direction)
        return False

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    t = p + d
    return bool(d @ c >= 0 and abs(cross(c, t)) <= abs(cross(c, p)) and t @ c >= 0)


def test_NotDivergent_every_core_node(terrain_grid):
    """On each of the 24 test grids, NotDivergent agrees with the rule at every
    core node (so every center flow direction and every edge case is covered)."""
    _, _, grid = terrain_grid
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    receiver = grid.at_node["flow__receiver_node"]

    for node in grid.core_nodes:
        assert receiver[node] != node, f"core node {node} has no flow direction"
        ac, acn = lm.AdjCells(node)
        expected = [_expected_not_divergent(grid, node, a) for a in ac]
        np.testing.assert_array_equal(
            lm.NotDivergent(node, ac, acn), expected, err_msg=f"node {node}"
        )
