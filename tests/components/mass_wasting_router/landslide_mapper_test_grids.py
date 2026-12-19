"""Test topographies for the LandslideMapper component.

Three terrains, each in eight aspects (24 grids):

    planar      no cross-slope curvature
    convergent  a valley (hollow): the surface curves up away from the axis
    divergent   a nose (spur): the surface curves down away from the axis

Aspect is the direction the slope faces, i.e. the downslope direction:
N, NE, E, SE, S, SW, W, NW, with north = +y (up the grid rows) and
east = +x (along the columns).

Elevation is

    z = -DOWNSLOPE_GRADIENT * s + 0.5 * K * t**2   (then shifted so min(z) = 0)

where s is distance in the aspect direction and t is distance across the
slope, both measured from the axis node AXIS_NODE_ROW_COL. K is the
cross-slope curvature d2z/dt2: 0 (planar), +CROSS_CURVATURE (convergent)
or -CROSS_CURVATURE (divergent). Along the axis (t = 0) the surface drops at
DOWNSLOPE_GRADIENT in the aspect direction for every terrain.

The grid is 12 x 12, so there is no centre node; the axis runs through node
(row 5, col 5). For cardinal aspects the axis is that node's column or row;
for diagonal aspects it is that node's diagonal, which also passes through
nodes.

The builders are plain functions so that plotting scripts can import them.
"""

import os

import numpy as np

from landlab import RasterModelGrid
from landlab.components import FlowAccumulator

DOWNSLOPE_GRADIENT = 0.7  # dz/ds along the aspect [m/m]
CROSS_CURVATURE = 0.014  # |d2z/dt2| across the slope [1/m]; 0.7 cross-slope 50 m from the axis
DX = 10.0  # node spacing [m]
SHAPE = (12, 12)  # (rows, columns)
AXIS_NODE_ROW_COL = (5, 5)  # node the valley / nose axis passes through

TERRAINS = ("planar", "convergent", "divergent")
ASPECTS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

# aspect name -> (east, north) step to the adjacent node in that direction
ASPECT_STEP = {
    "N": (0, 1),
    "NE": (1, 1),
    "E": (1, 0),
    "SE": (1, -1),
    "S": (0, -1),
    "SW": (-1, -1),
    "W": (-1, 0),
    "NW": (-1, 1),
}

# aspect name -> degrees clockwise from north
ASPECT_DEGREES = {a: 45.0 * i for i, a in enumerate(ASPECTS)}

_CURVATURE_SIGN = {"planar": 0.0, "convergent": 1.0, "divergent": -1.0}


def aspect_unit_vector(aspect):
    """(east, north) unit vector pointing downslope for an aspect name."""
    step = np.array(ASPECT_STEP[aspect], dtype=float)
    return step / np.hypot(*step)


def make_terrain_grid(
    terrain,
    aspect,
    shape=SHAPE,
    dx=DX,
    downslope_gradient=DOWNSLOPE_GRADIENT,
    cross_curvature=CROSS_CURVATURE,
    axis_node_row_col=AXIS_NODE_ROW_COL,
):
    """Build one test grid with its topographic__elevation field.

    Parameters
    ----------
    terrain : {"planar", "convergent", "divergent"}
    aspect : {"N", "NE", "E", "SE", "S", "SW", "W", "NW"}
    """
    if terrain not in _CURVATURE_SIGN:
        raise ValueError(f"terrain must be one of {TERRAINS}, not {terrain!r}")
    if aspect not in ASPECT_STEP:
        raise ValueError(f"aspect must be one of {ASPECTS}, not {aspect!r}")

    grid = RasterModelGrid(shape, xy_spacing=dx)

    row, col = axis_node_row_col
    x = grid.node_x - col * dx
    y = grid.node_y - row * dx
    ux, uy = aspect_unit_vector(aspect)
    s = x * ux + y * uy  # distance downslope (in the aspect direction)
    t = -x * uy + y * ux  # distance across the slope

    k = _CURVATURE_SIGN[terrain] * cross_curvature
    z = -downslope_gradient * s + 0.5 * k * t**2
    grid.add_field("topographic__elevation", z - z.min(), at="node")
    return grid


def axis_nodes(grid, aspect, axis_node_row_col=AXIS_NODE_ROW_COL):
    """Node ids on the valley / nose axis, ordered from upslope to downslope."""
    ex, ny = ASPECT_STEP[aspect]
    row, col = axis_node_row_col
    nr, nc = grid.shape
    # walk upslope to the grid edge, then downslope to the other edge
    while 0 <= row - ny < nr and 0 <= col - ex < nc:
        row, col = row - ny, col - ex
    nodes = []
    while 0 <= row < nr and 0 <= col < nc:
        nodes.append(row * nc + col)
        row, col = row + ny, col + ex
    return np.array(nodes)


CHANNEL_THRESHOLD_AREA = 1000.0  # drainage area [m2] at which channel_nodes start (provisional)


def add_mapper_inputs(
    grid,
    mass_wasting_potential,
    soil_thickness=1.0,
    channel_threshold_area=CHANNEL_THRESHOLD_AREA,
):
    """Add the fields LandslideMapper needs to a test grid.

    Runs D8 flow routing (flow__receiver_node, drainage_area), copies
    topographic__steepest_slope to topographic__slope, and adds
    soil__thickness, channel_nodes (drainage_area >= channel_threshold_area)
    and mass__wasting_potential (a scalar or an array over the nodes).
    """
    FlowAccumulator(grid, flow_director="D8").run_one_step()
    grid.at_node["topographic__slope"] = grid.at_node["topographic__steepest_slope"].copy()
    grid.at_node["soil__thickness"] = np.full(grid.number_of_nodes, float(soil_thickness))
    grid.at_node["channel_nodes"] = (
        grid.at_node["drainage_area"] >= channel_threshold_area
    ).astype(int)
    grid.at_node["mass__wasting_potential"] = np.broadcast_to(
        np.asarray(mass_wasting_potential, dtype=float), grid.number_of_nodes
    ).copy()
    return grid


# --- Kunamaskt Creek (real-world regression test) ----------------------------
# Inputs and expected LandslideMapper output saved by
# code/landlab/LandslideMapper/make_kunamaskt_test_data.py, which runs
# Kunamaskt_LP_LM_setup.py (DEM, soil depth, LandslideProbability, mapper).

KUNAMASKT_DATA = os.path.join(os.path.dirname(__file__), "data", "kunamaskt_landslide_mapper.npz")

KUNAMASKT_INPUT_FIELDS = (
    "topographic__elevation",
    "topographic__slope",
    "soil__thickness",
    "flow__receiver_node",
    "channel_nodes",
    "mass__wasting_potential",
)


def load_kunamaskt(path=KUNAMASKT_DATA):
    """Load the saved Kunamaskt inputs and expected outputs (a dict of arrays)."""
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def make_kunamaskt_grid(data):
    """Rebuild the Kunamaskt grid with the mapper's input fields.

    Flow directions, channel nodes and mass__wasting_potential are the saved
    values; nothing is recomputed.
    """
    grid = RasterModelGrid(
        tuple(data["shape"]),
        xy_spacing=float(data["xy_spacing"]),
        xy_of_lower_left=tuple(data["xy_of_lower_left"]),
    )
    grid.status_at_node[:] = data["status_at_node"]
    for name in KUNAMASKT_INPUT_FIELDS:
        grid.add_field(name, data[name].copy(), at="node")
    return grid


def kunamaskt_mapper_kwds(data, case):
    """LandslideMapper keyword arguments for a case: 0 (setup script),
    1 (threshold 0.8) or 2 (threshold 0.8, clumps sharing nodes combined)."""
    return dict(
        mw_to_channel_threshold=float(data["MW_to_channel_threshold"]),
        mass_wasting_threshold=float(data["thresholds"][case]),
        threshold_type=str(data["threshold_type"]),
        min_mw_cells=int(data["min_mw_cells"]),
        combine_clumps_with_shared_downslope_nodes=bool(data["combine"][case]),
    )


def kunamaskt_expected(data, case):
    """Expected mapper output for a case; clumps as a list of node-id arrays."""
    prefix = f"case{case}_"
    starts = data[prefix + "clump_starts"]
    out = {key[len(prefix):]: value for key, value in data.items() if key.startswith(prefix)}
    out["clumps"] = [
        data[prefix + "clump_cells"][b:e] for b, e in zip(starts[:-1], starts[1:])
    ]
    return out
