"""Tests for the LandslideMapper component."""

import numpy as np
import pytest

from landlab import RasterModelGrid
from landlab.components.mass_wasting_router import LandslideMapper

from .landslide_mapper_test_grids import add_mapper_inputs
from .landslide_mapper_test_grids import kunamaskt_expected
from .landslide_mapper_test_grids import kunamaskt_mapper_kwds
from .landslide_mapper_test_grids import make_kunamaskt_grid


# --- _extract_ls_cells ---------------------------------------------------------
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
def test_extract_ls_cells(
    make_grid, threshold_type, threshold, background, landslide_nodes, landslide_value, expected
):
    grid = make_grid("planar", "N")
    potential = np.full(grid.number_of_nodes, background)
    potential[np.asarray(landslide_nodes, dtype=int)] = landslide_value
    add_mapper_inputs(grid, potential)

    # _extract_ls_cells runs when the component is instantiated
    lm = LandslideMapper(
        grid, mass_wasting_threshold=threshold, threshold_type=threshold_type
    )
    np.testing.assert_array_equal(lm.LS_cells, np.asarray(expected, dtype=int))

    mask = np.zeros(grid.number_of_nodes, dtype=bool)
    mask[np.asarray(expected, dtype=int)] = True
    np.testing.assert_array_equal(lm._is_landslide, mask)


def test_extract_ls_cells_greater_than_equal_to_threshold(make_grid):
    """Test 5: every node equals the threshold, so every core node is extracted."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.9)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.9, threshold_type="greater_than")
    np.testing.assert_array_equal(lm.LS_cells, CORE_NODES)


def test_extract_ls_cells_bad_threshold_type(make_grid):
    """Test 6: an unknown threshold_type raises a ValueError."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 1.0)
    with pytest.raises(ValueError, match="threshold_type"):
        LandslideMapper(grid, mass_wasting_threshold=0.9, threshold_type="greater")


@pytest.mark.parametrize(
    "threshold_type, threshold, background, landslide_value",
    [("greater_than", 0.99, 0.8, 1.0), ("less_than", 1.0, 1.3, 1.0)],
)
def test_extract_ls_cells_nan_never_extracted(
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


def test_extract_ls_cells_only_core_nodes(make_grid):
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


def test_extract_ls_cells_updates_each_step(make_grid):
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


# --- adjacent_cells -----------------------------------------------------------------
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
def test_adjacent_cells(planar_n_mapper, node, expected_ac, expected_acn):
    ac, acn = planar_n_mapper.adjacent_cells(node)
    np.testing.assert_array_equal(ac, expected_ac)
    np.testing.assert_array_equal(acn, expected_acn)


@pytest.mark.parametrize("shape", [(5, 7), (7, 5), (3, 3), (3, 8)])
def test_adjacent_cells_every_node(shape):
    """On grids of several shapes (non-square, and small grids where every node
    is on an edge), every node's neighbors are exactly the existing nodes at the
    8 surrounding positions, each with the right position number."""
    grid = RasterModelGrid(shape, xy_spacing=10.0)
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
        ac, acn = lm.adjacent_cells(node)
        assert list(zip(acn, ac)) == expected, f"node {node}"


def test_adjacent_cells_lists_closed_neighbors(make_grid):
    """Neighbors are found from the grid geometry only: closed neighbors are
    still listed (closed nodes are never landslide cells and have no flow
    direction, which is how the mapper excludes them)."""
    grid = make_grid("planar", "N")
    grid.status_at_node[[64, 66, 77]] = grid.BC_NODE_IS_CLOSED
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    ac, acn = lm.adjacent_cells(65)
    assert ac == [77, 78, 66, 54, 53, 52, 64, 76]
    assert acn == [0, 1, 2, 3, 4, 5, 6, 7]


# --- not_divergent -------------------------------------------------------------
# not_divergent(n, ac, acn) returns, for each adjacent cell from adjacent_cells(n),
# whether that cell is not divergent from n: it flows parallel to n or angles
# toward n's flow line. Results are listed in adjacent_cells order (by position,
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
def test_not_divergent(make_grid, terrain, aspect, node, expected):
    grid = make_grid(terrain, aspect)
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)

    ac, acn = lm.adjacent_cells(node)
    np.testing.assert_array_equal(lm.not_divergent(node, ac, acn), expected)


def _expected_not_divergent(grid, center, neighbor):
    """The not_divergent rule, written independently of the component.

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


def test_not_divergent_every_core_node(terrain_grid):
    """On each of the 24 test grids, not_divergent agrees with the rule at every
    core node (so every center flow direction and every edge case is covered)."""
    _, _, grid = terrain_grid
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    receiver = grid.at_node["flow__receiver_node"]

    for node in grid.core_nodes:
        assert receiver[node] != node, f"core node {node} has no flow direction"
        ac, acn = lm.adjacent_cells(node)
        expected = [_expected_not_divergent(grid, node, a) for a in ac]
        np.testing.assert_array_equal(
            lm.not_divergent(node, ac, acn), expected, err_msg=f"node {node}"
        )


def test_not_divergent_missing_neighbor_is_never_accepted(make_grid):
    """-1 (landlab's marker for a missing neighbor) is never accepted, so
    landlab's adjacent-node arrays can be passed in unfiltered."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    # node 65's straight neighbors, then a missing one
    np.testing.assert_array_equal(lm.not_divergent(65, [77, 66, 53, 64, -1]), [True] * 4 + [False])


def test_not_divergent_pit_accepts_only_neighbors_draining_into_it(make_grid):
    """A core node that drains to itself (a pit) accepts exactly the neighbors
    that drain into it."""
    grid = make_grid("convergent", "N")
    # dig a pit at node 65, just deeper than the 7 m drop to its downslope
    # neighbor, so some neighbors drain into it and some do not
    grid.at_node["topographic__elevation"][65] -= 8.0
    add_mapper_inputs(grid, 0.0)
    receiver = grid.at_node["flow__receiver_node"]
    assert receiver[65] == 65

    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    ac, acn = lm.adjacent_cells(65)
    expected = receiver[ac] == 65
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(lm.not_divergent(65, ac, acn), expected)


def test_clump_links_match_per_cell_rule(make_grid):
    """The vectorized links between landslide cells are exactly the per-cell
    groups from group_adjacent_ls_cells."""
    rng = np.random.default_rng(0)
    for terrain, aspect in [("convergent", "SE"), ("divergent", "W"), ("planar", "NE")]:
        grid = make_grid(terrain, aspect)
        add_mapper_inputs(grid, rng.uniform(0, 1, grid.number_of_nodes))
        lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
        cells, neighbors = lm._clump_links()
        links = set(zip(cells.tolist(), neighbors.tolist()))
        expected = {
            (int(v), int(u)) for v in lm.LS_cells for u in lm.group_adjacent_ls_cells(v)[1:]
        }
        assert links == expected, (terrain, aspect)


@pytest.mark.parametrize(
    "landslide_nodes, min_mw_cells, expected",
    [
        # a chain 64-65-66 flowing N: 64 and 66 are not adjacent but both link
        # to 65, so all three are one clump (the original merge loop split this)
        ([64, 65, 66], 1, [[64, 65, 66]]),
        # two separate chains, ordered by their lowest node
        ([64, 65, 66, 100, 101], 1, [[64, 65, 66], [100, 101]]),
        # a single isolated cell is a clump of one...
        ([65], 1, [[65]]),
        # ...unless min_mw_cells (cell plus its linked neighbors) is 2
        ([65], 2, []),
        ([65, 66], 2, [[65, 66]]),
    ],
    ids=["chain", "two-clumps", "single", "single-below-min", "pair-meets-min"],
)
def test_clumps(make_grid, landslide_nodes, min_mw_cells, expected):
    grid = make_grid("planar", "N")
    potential = np.zeros(grid.number_of_nodes)
    potential[landslide_nodes] = 1.0
    add_mapper_inputs(grid, potential)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5, min_mw_cells=min_mw_cells)
    assert [c.tolist() for c in lm._clumps()] == expected


def test_two_dimensional_receivers_raise(make_grid):
    """Multiple-flow-direction receivers are rejected with a clear error."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    grid.at_node["flow__receiver_node"] = np.tile(
        grid.at_node["flow__receiver_node"][:, None], (1, 8)
    )
    with pytest.raises(ValueError, match="single-receiver"):
        LandslideMapper(grid, mass_wasting_threshold=0.5)


def test_run_one_step_uses_current_flow_directions(make_grid):
    """Flow directions are re-read at every run_one_step."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    np.testing.assert_array_equal(lm._flow_step[65], [0, 1])  # N

    # the terrain changes to an E-facing slope and flow is re-routed
    grid.at_node["topographic__elevation"][:] = -0.7 * grid.node_x + 100.0
    add_mapper_inputs(grid, 0.0)
    lm.run_one_step()
    np.testing.assert_array_equal(lm._flow_step[65], [1, 0])  # E


# --- Kunamaskt Creek regression test -------------------------------------------
# Real DEM, soil depth and LandslideProbability output from
# Kunamaskt_LP_LM_setup.py. The expected output is the mapper's own output
# when the data were saved, so this test fails if the mapper's results change.
# Case 0: the setup script's settings (threshold 0.99, 11 landslide cells).
# Case 1: threshold 0.8 (815 landslide cells, 311 clumps, some sharing
#   downslope nodes).
# Case 2: threshold 0.8, combine_clumps_with_shared_downslope_nodes=True
#   (301 clumps).


@pytest.mark.parametrize(
    "case",
    [0, 1, 2],
    ids=["setup-script-threshold-0.99", "threshold-0.8", "threshold-0.8-combine"],
)
def test_kunamaskt_regression(kunamaskt_data, case):
    grid = make_kunamaskt_grid(kunamaskt_data)
    expected = kunamaskt_expected(kunamaskt_data, case)

    lm = LandslideMapper(grid, **kunamaskt_mapper_kwds(kunamaskt_data, case))
    lm.run_one_step()

    np.testing.assert_array_equal(lm.LS_cells, expected["LS_cells"])
    clumps = [clump["cell"] for clump in lm.LS_table_all_nodes.values()]
    assert len(clumps) == len(expected["clumps"]), (
        f"{len(clumps)} clumps, expected {len(expected['clumps'])}"
    )
    for k, (got, exp) in enumerate(zip(clumps, expected["clumps"])):
        np.testing.assert_array_equal(got, exp, err_msg=f"clump {k}")
    assert list(lm.LS_table) == kunamaskt_data["LS_table_columns"].tolist()
    LS_table_values = np.column_stack([lm.LS_table[key] for key in lm.LS_table]).astype(float)
    np.testing.assert_allclose(LS_table_values, expected["LS_table_values"])
    for name in (
        "mass__wasting_id",
        "mass__wasting_events",
        "mass__wasting_volumes",
        "mass__wasting_clumps",
    ):
        np.testing.assert_allclose(grid.at_node[name], expected[name], err_msg=name)


def test_distance_to_channel_uses_current_channel_nodes_field(make_grid):
    """Distances to the channel are computed from the channel_nodes grid field
    at each step, so a change to the field between steps is used."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    grid.at_node["mass__wasting_potential"][65] = 1.0
    grid.at_node["channel_nodes"][:] = 0
    grid.at_node["channel_nodes"][5] = 1
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    lm.run_one_step()
    np.testing.assert_allclose(lm._dist_to_channel[65], 50.0)

    grid.at_node["channel_nodes"][:] = 0
    grid.at_node["channel_nodes"][[66, 7]] = 1
    lm.run_one_step()
    np.testing.assert_allclose(lm._dist_to_channel[65], 10.0)
    np.testing.assert_allclose(lm._dist_to_channel[5], np.hypot(20.0, 0.0))


def test_distance_to_channel_with_no_channel_nodes(make_grid):
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    grid.at_node["mass__wasting_potential"][65] = 1.0
    grid.at_node["channel_nodes"][:] = 0
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    lm.run_one_step()
    assert np.all(np.isinf(lm._dist_to_channel))


def count_distance_computations(monkeypatch):
    """Count the k-d trees built for distances to the channel."""
    from landlab.components.mass_wasting_router import landslide_mapper

    built = []
    real_tree = landslide_mapper.cKDTree

    def counting_tree(*args, **kwds):
        built.append(1)
        return real_tree(*args, **kwds)

    monkeypatch.setattr(landslide_mapper, "cKDTree", counting_tree)
    return built


def test_distance_to_channel_not_recomputed_if_channel_nodes_unchanged(
    make_grid, monkeypatch
):
    """Distances are computed once and reused while channel_nodes is the same,
    also if the field is replaced by an array with the same channel nodes."""
    built = count_distance_computations(monkeypatch)
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    grid.at_node["mass__wasting_potential"][65] = 1.0
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    lm.run_one_step()
    dist = lm._dist_to_channel
    lm.run_one_step()
    grid.at_node["channel_nodes"] = grid.at_node["channel_nodes"].copy()
    lm.run_one_step()
    assert len(built) == 1
    assert lm._dist_to_channel is dist


def test_distance_to_channel_recomputed_if_channel_nodes_change(
    make_grid, monkeypatch
):
    """A change to channel_nodes, in place or by replacing the field, makes the
    distances be recomputed; changing it back recomputes them again."""
    built = count_distance_computations(monkeypatch)
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    grid.at_node["mass__wasting_potential"][65] = 1.0
    grid.at_node["channel_nodes"][:] = 0
    grid.at_node["channel_nodes"][5] = 1
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    lm.run_one_step()
    np.testing.assert_allclose(lm._dist_to_channel[65], 50.0)

    grid.at_node["channel_nodes"][66] = 1  # in place
    lm.run_one_step()
    np.testing.assert_allclose(lm._dist_to_channel[65], 10.0)

    channel = np.zeros(grid.number_of_nodes)
    channel[5] = 1
    grid.at_node["channel_nodes"] = channel  # replaced
    lm.run_one_step()
    np.testing.assert_allclose(lm._dist_to_channel[65], 50.0)
    assert len(built) == 3


def test_distance_to_channel_not_computed_without_landslides(make_grid, monkeypatch):
    """Steps with no landslide cells do not compute distances; the first step
    with landslides does."""
    built = count_distance_computations(monkeypatch)
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    lm.run_one_step()
    assert len(built) == 0 and lm._dist_to_channel is None
    grid.at_node["mass__wasting_potential"][65] = 1.0
    lm.run_one_step()
    assert len(built) == 1


OUTPUT_FIELDS = (
    "mass__wasting_id",
    "mass__wasting_events",
    "mass__wasting_volumes",
    "mass__wasting_clumps",
)


def test_outputs_cleared_when_step_has_no_landslides(make_grid):
    """A step with no landslide cells leaves no landslides in the outputs."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    grid.at_node["mass__wasting_potential"][[64, 65, 66]] = 1.0
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    lm.run_one_step()
    assert len(lm.LS_table_all_nodes) == 1 and lm.LS_table["cell"].size == 1
    for name in OUTPUT_FIELDS:
        assert grid.at_node[name].any(), name

    grid.at_node["mass__wasting_potential"][:] = 0.0
    lm.run_one_step()
    assert lm.LS_table_all_nodes == {}
    assert all(values.size == 0 for values in lm.LS_table.values())
    for name in OUTPUT_FIELDS:
        assert not grid.at_node[name].any(), name


def test_outputs_only_show_current_steps_landslides(make_grid):
    """Clumps from an earlier step are not kept in mass__wasting_clumps."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    grid.at_node["mass__wasting_potential"][[64, 65, 66]] = 1.0
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    lm.run_one_step()
    first = np.flatnonzero(grid.at_node["mass__wasting_clumps"])

    grid.at_node["mass__wasting_potential"][:] = 0.0
    grid.at_node["mass__wasting_potential"][100] = 1.0
    lm.run_one_step()
    clumps = lm.LS_table_all_nodes[0]["cell"]
    np.testing.assert_array_equal(np.flatnonzero(grid.at_node["mass__wasting_clumps"]), np.sort(clumps))
    np.testing.assert_array_equal(np.flatnonzero(grid.at_node["mass__wasting_id"]), np.sort(clumps))
    assert not np.isin(first, clumps).all()


def test_output_fields_exist_after_a_step_with_no_landslides(make_grid):
    """All output fields are on the grid even if no step found landslides."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5)
    lm.run_one_step()
    for name in OUTPUT_FIELDS:
        assert name in grid.at_node and not grid.at_node[name].any(), name


# --- clumps with shared downslope nodes ----------------------------------------
# Planar N grid: every core node drains north (node + 12) and the channel is the
# top row, so each downslope path runs straight up its column and stops at row 10
# (within part_of_channel_buffer, 10 m, of the channel). A few receivers are
# redirected so that chosen paths meet.
#
# Chain: A = {26} (column 2), B = {28, 29} (columns 4, 5), C = {31} (column 7).
#   A's path is turned at nodes 50 and 63 to join B's column-4 path at node 76;
#   C's path is turned at nodes 67 and 78 to join B's column-5 path at node 89.
#   B shares one run with A and another with C; A and C share nothing.
# Path into a clump: A = {26, 27} (columns 2, 3); B = {62}, on A's column-2 path.

CHAIN_REDIRECTS = {50: 63, 63: 76, 67: 78, 78: 89}
CHAIN_A = [26, 38, 50, 63]
CHAIN_B = [28, 29, 40, 41, 52, 53, 64, 65, 76, 77, 88, 89, 100, 101, 112, 113, 124, 125]
CHAIN_C = [31, 43, 55, 67, 78]
CHAIN_A_FULL = [26, 38, 50, 63, 76, 88, 100, 112, 124]
CHAIN_C_FULL = [31, 43, 55, 67, 78, 89, 101, 113, 125]


def make_shared_path_grid(make_grid, landslide_cells, redirects=None):
    """Planar N grid with the channel along the top row, landslide potential 1
    at landslide_cells (0 elsewhere) and receivers changed as in redirects."""
    grid = make_grid("planar", "N")
    add_mapper_inputs(grid, 0.0)
    grid.at_node["channel_nodes"][:] = 0
    grid.at_node["channel_nodes"][grid.nodes_at_top_edge] = 1
    grid.at_node["mass__wasting_potential"][landslide_cells] = 1.0
    for node, receiver in (redirects or {}).items():
        grid.at_node["flow__receiver_node"][node] = receiver
    return grid


def mapped_clumps(grid, combine):
    lm = LandslideMapper(
        grid,
        mass_wasting_threshold=0.5,
        mw_to_channel_threshold=1000.0,
        combine_clumps_with_shared_downslope_nodes=combine,
    )
    lm.run_one_step()
    return lm, [sorted(df["cell"].astype(int).tolist()) for df in lm.LS_table_all_nodes.values()]


def test_shared_downslope_nodes_go_to_larger_clump(make_grid):
    """False: B (2 landslide cells) is larger than A and C (1 each), so B keeps
    both shared runs; A's and C's paths stop where they reach B's cells."""
    grid = make_shared_path_grid(make_grid, [26, 28, 29, 31], CHAIN_REDIRECTS)
    lm, clumps = mapped_clumps(grid, combine=False)
    assert clumps == [CHAIN_A, CHAIN_B, CHAIN_C]
    # every node is in at most one clump
    np.testing.assert_array_equal(
        np.flatnonzero(grid.at_node["mass__wasting_clumps"]), sorted(CHAIN_A + CHAIN_B + CHAIN_C)
    )
    np.testing.assert_array_equal(
        lm.LS_table["vol [m^3]"], np.array([4, 18, 5]) * grid.dx**2 * 1.0
    )


def test_shared_downslope_nodes_tie_goes_to_first_clump(make_grid):
    """False: A and C (1 landslide cell each) meet; with equal sizes the first
    clump (lowest node id) keeps the shared run."""
    # C's path turns at 67 and 78 into column 5, then at 89 and 100 into A's
    # column-3 path (A = {27}): C reaches node 111
    redirects = {67: 78, 78: 89, 89: 100, 100: 111}
    grid = make_shared_path_grid(make_grid, [27, 31], redirects)
    _, clumps = mapped_clumps(grid, combine=False)
    assert clumps == [[27, 39, 51, 63, 75, 87, 99, 111, 123], [31, 43, 55, 67, 78, 89, 100]]


def test_downslope_path_stops_at_other_clumps_landslide_cells(make_grid):
    """False: landslide cells are reserved for their own clump, even from a
    larger clump: A's column-2 path stops below B; B keeps its cells and the
    cells below them."""
    grid = make_shared_path_grid(make_grid, [26, 27, 62])
    _, clumps = mapped_clumps(grid, combine=False)
    column_3 = [27, 39, 51, 63, 75, 87, 99, 111, 123]
    assert clumps == [sorted([26, 38, 50] + column_3), [62, 74, 86, 98, 110, 122]]


def test_combine_clumps_with_shared_downslope_nodes_chain(make_grid):
    """True: A shares with B and B with C, so all three become one clump with
    every cell of their full downslope paths."""
    grid = make_shared_path_grid(make_grid, [26, 28, 29, 31], CHAIN_REDIRECTS)
    lm, clumps = mapped_clumps(grid, combine=True)
    assert clumps == [sorted(set(CHAIN_A_FULL + CHAIN_B + CHAIN_C_FULL))]
    assert lm.LS_table["cell"].size == 1
    assert set(np.unique(grid.at_node["mass__wasting_clumps"])) == {0.0, 1.0}


def test_combine_clumps_when_path_reaches_other_clumps_landslide_cells(make_grid):
    """True: a path reaching another clump's landslide cells joins the clumps."""
    grid = make_shared_path_grid(make_grid, [26, 27, 62])
    _, clumps = mapped_clumps(grid, combine=True)
    column_2 = [26, 38, 50, 62, 74, 86, 98, 110, 122]
    column_3 = [27, 39, 51, 63, 75, 87, 99, 111, 123]
    assert clumps == [sorted(column_2 + column_3)]


@pytest.mark.parametrize("combine", [False, True])
def test_clumps_without_shared_nodes_are_the_same_for_both_options(make_grid, combine):
    """Clumps whose paths never meet are not changed by either option."""
    grid = make_shared_path_grid(make_grid, [26, 29, 32])
    _, clumps = mapped_clumps(grid, combine=combine)
    assert clumps == [list(range(c, 120 + c % 12 + 1, 12)) for c in (26, 29, 32)]  # up to row 10


def test_combine_option_default_is_false(make_grid):
    grid = make_shared_path_grid(make_grid, [26])
    assert LandslideMapper(grid).combine_clumps_with_shared_downslope_nodes is False


# --- output structure (dicts of arrays, no pandas) -------------------------------
CELL_KEYS = ["cell", "x location", "y location", "elevation [m]", "soil thickness [m]", "slope [m/m]"]


def test_output_dicts_structure(make_grid):
    """LS_table_all_nodes entries hold one value per cell, LS_table one value per clump; the
    initiation cell is the lowest cell of its clump."""
    grid = make_shared_path_grid(make_grid, [26, 28, 29, 31], CHAIN_REDIRECTS)
    lm, _ = mapped_clumps(grid, combine=False)
    assert list(lm.LS_table) == CELL_KEYS + ["vol [m^3]"]
    assert lm.LS_table["cell"].dtype.kind == "i"
    for k, clump in lm.LS_table_all_nodes.items():
        assert list(clump) == CELL_KEYS
        cells = clump["cell"]
        assert cells.dtype.kind == "i"
        assert all(values.shape == cells.shape for values in clump.values())
        np.testing.assert_array_equal(clump["elevation [m]"], grid.at_node["topographic__elevation"][cells])
        np.testing.assert_array_equal(clump["x location"], grid.node_x[cells])
        low = cells[np.argmin(clump["elevation [m]"])]
        assert lm.LS_table["cell"][k] == low
        assert lm.LS_table["elevation [m]"][k] == grid.at_node["topographic__elevation"][low]
    assert all(values.shape == (len(lm.LS_table_all_nodes),) for values in lm.LS_table.values())


def test_mean_soil_thickness_ignores_nan(make_grid):
    """As with pandas before: NaN soil thickness is left out of the mean."""
    grid = make_shared_path_grid(make_grid, [26])
    grid.at_node["soil__thickness"][[38, 50]] = [np.nan, 3.0]
    lm, clumps = mapped_clumps(grid, combine=False)
    n_cells = len(clumps[0])
    expected = (1.0 * (n_cells - 2) + 3.0) / (n_cells - 1)
    np.testing.assert_allclose(lm.LS_table["soil thickness [m]"][0], expected)


def test_landslide_mapper_does_not_import_pandas():
    import landlab.components.mass_wasting_router.landslide_mapper as module

    assert "pd" not in vars(module) and "pandas" not in vars(module)


# --- _mass_wasting_extent ------------------------------------------------------------
# Planar N grid with the channel along the top row (make_shared_path_grid): each
# downslope path runs straight up its column and stops at row 10. A path's
# distance is 10 m per cell on it: 90 m from row 2, 60 m from row 5.
# Clumps are numbered by their lowest node id:
# clump 0 = landslide cell {31} (row 2), clump 1 = {64, 65} (row 5).
CLUMP0_FULL = [31, 43, 55, 67, 79, 91, 103, 115, 127]
CLUMP1_FULL = [64, 65, 76, 77, 88, 89, 100, 101, 112, 113, 124, 125]


def run_mass_wasting_extent(grid, **kwds):
    """_mass_wasting_extent after the setup run_one_step does before it"""
    lm = LandslideMapper(grid, mass_wasting_threshold=0.5, **kwds)
    lm._clear_outputs()
    lm._update_distance_to_channel()
    lm._mass_wasting_extent()
    return lm


def clump_cells(lm):
    return [clump["cell"].tolist() for clump in lm.LS_table_all_nodes.values()]


def test_mass_wasting_extent_outputs(make_grid):
    """Every output, checked against values worked out by hand."""
    grid = make_shared_path_grid(make_grid, [31, 64, 65])
    grid.at_node["soil__thickness"][:] = 1.0 + grid.nodes.flatten() / 100.0
    lm = run_mass_wasting_extent(grid, mw_to_channel_threshold=1000.0)

    # cells of each clump: landslide cells plus their paths to row 10
    assert clump_cells(lm) == [CLUMP0_FULL, CLUMP1_FULL]
    for k, cells in enumerate([CLUMP0_FULL, CLUMP1_FULL]):
        clump = lm.LS_table_all_nodes[k]
        np.testing.assert_array_equal(clump["x location"], grid.node_x[cells])
        np.testing.assert_array_equal(clump["y location"], grid.node_y[cells])
        np.testing.assert_array_equal(
            clump["elevation [m]"], grid.at_node["topographic__elevation"][cells]
        )
        np.testing.assert_array_equal(clump["soil thickness [m]"], 1.0 + np.array(cells) / 100.0)
        np.testing.assert_array_equal(clump["slope [m/m]"], 0.7)

    # LS_table: initiation cell = lowest cell (row 10; in clump 1, 124 and 125
    # tie and the first is used), its location and elevation, mean soil
    # thickness and slope, volume = mean soil thickness * cell area * cells
    st = [1.0 + np.mean(CLUMP0_FULL) / 100.0, 1.0 + np.mean(CLUMP1_FULL) / 100.0]
    np.testing.assert_array_equal(lm.LS_table["cell"], [127, 124])
    np.testing.assert_array_equal(lm.LS_table["x location"], [70.0, 40.0])
    np.testing.assert_array_equal(lm.LS_table["y location"], [100.0, 100.0])
    np.testing.assert_array_equal(
        lm.LS_table["elevation [m]"], grid.at_node["topographic__elevation"][[127, 124]]
    )
    np.testing.assert_allclose(lm.LS_table["soil thickness [m]"], st)
    np.testing.assert_allclose(lm.LS_table["slope [m/m]"], [0.7, 0.7])
    np.testing.assert_allclose(lm.LS_table["vol [m^3]"], [st[0] * 100.0 * 9, st[1] * 100.0 * 12])

    # fields
    clumps = np.zeros(grid.number_of_nodes)
    clumps[CLUMP0_FULL], clumps[CLUMP1_FULL] = 1, 2
    np.testing.assert_array_equal(grid.at_node["mass__wasting_clumps"], clumps)
    events = np.zeros(grid.number_of_nodes, dtype=int)
    events[[127, 124]] = 1
    np.testing.assert_array_equal(grid.at_node["mass__wasting_events"], events)
    volumes = np.zeros(grid.number_of_nodes)
    volumes[[127, 124]] = lm.LS_table["vol [m^3]"]
    np.testing.assert_array_equal(grid.at_node["mass__wasting_volumes"], volumes)
    ids = np.zeros(grid.number_of_nodes, dtype=int)
    ids[CLUMP0_FULL + CLUMP1_FULL] = 1  # every clump has id 1 for now
    np.testing.assert_array_equal(grid.at_node["mass__wasting_id"], ids)


@pytest.mark.parametrize(
    "threshold, expected_cells, expected_initiation",
    [
        (59.9, [[31], [64, 65]], [31, 64]),  # both too far: landslide cells only
        (60.0, [[31], CLUMP1_FULL], [31, 124]),  # clump 1 exactly at threshold: extends
        (89.9, [[31], CLUMP1_FULL], [31, 124]),
        (90.0, [CLUMP0_FULL, CLUMP1_FULL], [127, 124]),  # both extend
    ],
)
def test_mass_wasting_extent_mw_to_channel_threshold(
    make_grid, threshold, expected_cells, expected_initiation
):
    """Downslope cells are added only if the clump's shortest path to the
    channel network is <= mw_to_channel_threshold (60 m for clump 1, 90 m for
    clump 0). The initiation cell is the lowest cell of what was mapped."""
    grid = make_shared_path_grid(make_grid, [31, 64, 65])
    lm = run_mass_wasting_extent(grid, mw_to_channel_threshold=threshold)
    assert clump_cells(lm) == expected_cells
    assert lm.LS_table["cell"].tolist() == expected_initiation


def test_mass_wasting_extent_part_of_channel_buffer(make_grid):
    """Paths stop at the first cell within part_of_channel_buffer of the channel:
    with 20 m, at row 9 (20 m from the top row) instead of row 10."""
    grid = make_shared_path_grid(make_grid, [64, 65])
    lm = run_mass_wasting_extent(grid, mw_to_channel_threshold=1000.0, part_of_channel_buffer=20.0)
    assert clump_cells(lm) == [CLUMP1_FULL[:-2]]
    assert lm.LS_table["cell"].tolist() == [112]


def test_mass_wasting_extent_no_clump_meets_min_mw_cells(make_grid):
    """There are landslide cells, but no clump has min_mw_cells cells: nothing
    is mapped and every output is empty or zero."""
    grid = make_shared_path_grid(make_grid, [31, 64])
    lm = run_mass_wasting_extent(grid, mw_to_channel_threshold=1000.0, min_mw_cells=2)
    assert lm.LS_cells.tolist() == [31, 64]
    assert lm.LS_table_all_nodes == {}
    assert all(values.size == 0 for values in lm.LS_table.values())
    for name in OUTPUT_FIELDS:
        assert not grid.at_node[name].any(), name
