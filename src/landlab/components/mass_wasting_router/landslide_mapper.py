"""Map hillslope-scale landslides from a raster of landslide potential."""

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from landlab import Component
from landlab import FieldError
from landlab import RasterModelGrid


def _nanmean(values: ArrayLike) -> float:
    """Mean of the values that are not NaN.

    Parameters
    ----------
    values : array_like of float
        Values to average.

    Returns
    -------
    mean : float
        Mean of the values that are not NaN, or NaN (without a warning)
        if every value is NaN.
    """
    values = np.asarray(values, dtype=float)
    is_number = ~np.isnan(values)
    return values[is_number].sum() / is_number.sum() if is_number.any() else np.nan


class LandslideMapper(Component):
    """Map hillslope-scale landslides from a grid of landslide potential.

    Landslide cells are the core nodes whose mass__wasting_potential (a
    landslide probability or a factor of safety) meets a threshold.
    Adjacent landslide cells whose flow directions do not diverge are
    grouped into clumps. A clump close enough to the channel network also
    includes the cells on the downslope paths of its landslide cells.
    Each clump is one mapped landslide.

    The mapped landslides are returned as grid fields (mass__wasting_id,
    mass__wasting_events, mass__wasting_volumes and mass__wasting_clumps)
    and as two tables:

    LS_table_all_nodes : dict
        One entry per clump (keys 0, 1, ...); each is a dict of arrays with
        one value per cell of the clump: "cell", "x location", "y location",
        "elevation [m]", "soil thickness [m]", "slope [m/m]".
    LS_table : dict
        A dict of arrays with one value per clump, in the order of
        LS_table_all_nodes: the initiation cell (lowest cell of the clump)
        "cell", "x location", "y location", "elevation [m]"; the clump's mean
        "soil thickness [m]" and mean "slope [m/m]"; and "vol [m^3]" (mean
        soil thickness * cell area * number of cells). Arrays are empty if
        there are no landslides.
    """

    _name = "LandslideMapper"

    _unit_agnostic = False

    _version = 1.0

    _info = {
        # slope stability metric: landslide probability or factor of safety
        "mass__wasting_potential": {
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Land surface topographic elevation",
        },
        "topographic__elevation": {
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Land surface topographic elevation",
        },
        "soil__thickness": {
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "regolith (soil) thickness, measured perpendicular to the \
            land surface and includes all materials above the unweathered bedrock \
            surface, e.g., saprolite, colluvium, alluvium, glacial drift",
        },
        "flow__receiver_node": {
            "dtype": int,
            "intent": "out",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Node array of receivers (node that receives flow from current node)",
        },
        "topographic__slope": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "The steepest *downhill* slope",
        },
    }

    # output fields and their types; all are reset to zero at the start of each step
    _OUTPUT_FIELDS = {
        "mass__wasting_id": int,
        "mass__wasting_events": int,
        "mass__wasting_volumes": float,
        "mass__wasting_clumps": float,
    }

    # keys of each LS_table_all_nodes entry (one value per cell) and of
    # LS_table (one value per clump)
    _CELL_KEYS = (
        "cell",
        "x location",
        "y location",
        "elevation [m]",
        "soil thickness [m]",
        "slope [m/m]",
    )
    _LS_TABLE_KEYS = _CELL_KEYS + ("vol [m^3]",)

    def __init__(
        self,
        grid: RasterModelGrid,
        nmgrid=None,
        mw_to_channel_threshold: float = 50,
        part_of_channel_buffer: float = 10,
        mass_wasting_threshold: float = 0.75,
        threshold_type: str = "greater_than",
        min_mw_cells: int = 1,
        combine_clumps_with_shared_downslope_nodes: bool = False,
    ):
        """Initialize the LandslideMapper.

        Parameters
        ----------
        grid : RasterModelGrid
            A grid with the node fields topographic__elevation,
            soil__thickness, topographic__slope, flow__receiver_node (D8,
            one receiver per node), mass__wasting_potential and
            channel_nodes (nonzero at channel nodes).
        nmgrid : NetworkModelGrid, optional
            Not used.
        mw_to_channel_threshold : float, optional
            Maximum downslope distance [m] from a clump to the channel
            network for the cells below the clump to fail with it. The
            default is 50.
        part_of_channel_buffer : float, optional
            Downslope paths stop at the first cell whose distance [m] to
            the nearest channel node is less than or equal to this value.
            The default is 10.
        mass_wasting_threshold : float, optional
            Threshold value of mass__wasting_potential. The default is 0.75.
        threshold_type : {"greater_than", "less_than"}, optional
            "greater_than": cells with mass__wasting_potential >= threshold
            are landslide cells (e.g., landslide probability).
            "less_than": cells with mass__wasting_potential <= threshold
            are landslide cells (e.g., factor of safety). The default is
            "greater_than".
        min_mw_cells : int, optional
            Minimum number of cells in a landslide cell's group (the cell
            plus its adjacent, not divergent landslide cells) for the cell
            to be part of a clump. The default is 1.
        combine_clumps_with_shared_downslope_nodes : bool, optional
            How to handle clumps whose downslope cells meet (see
            _clump_extents). If False, each node belongs to one clump: a
            downslope path stops where it reaches another clump's landslide
            cells or downslope cells already given to another clump; clumps
            are given downslope cells largest first (most landslide cells;
            ties in clump order). If True, clumps that share any node become
            one clump. The default is False.

        Raises
        ------
        FieldError
            If topographic__elevation, flow__receiver_node,
            mass__wasting_potential or channel_nodes is not a node field.
        """
        super().__init__(grid)

        if "topographic__elevation" not in grid.at_node:
            raise FieldError("A topography is required as a component input!")

        if "flow__receiver_node" in grid.at_node:
            # (column, row) of every node, for neighbor and flow-step arithmetic
            row, col = np.divmod(np.arange(grid.number_of_nodes), grid.shape[1])
            self._node_col_row = np.column_stack((col, row))
            # the 8 neighbors of every node, clockwise from north (see
            # adjacent_cells); landlab orders adjacent nodes E, N, W, S and
            # diagonals NE, NW, SW, SE
            adj = grid.adjacent_nodes_at_node
            diag = grid.diagonal_adjacent_nodes_at_node
            self._neighbors_at_node = np.column_stack(
                (
                    adj[:, 1],  # N
                    diag[:, 0],  # NE
                    adj[:, 0],  # E
                    diag[:, 3],  # SE
                    adj[:, 3],  # S
                    diag[:, 2],  # SW
                    adj[:, 2],  # W
                    diag[:, 1],  # NW
                )
            )
            self._update_flow_directions()
        else:
            raise FieldError(
                "A flow__receiver_node field is required as a component input!"
            )

        if "mass__wasting_potential" in grid.at_node:
            self._mw_potential = grid.at_node["mass__wasting_potential"]
        else:
            raise FieldError(
                "A mass__wasting_potential field is required as a component input!"
            )

        if "mass__wasting_clumps" in grid.at_node:
            self._mw_clumps = grid.at_node["mass__wasting_clumps"]
        else:
            self._mw_clumps = grid.add_zeros("mass__wasting_clumps", at="node")

        # channel_nodes is read from the grid at each step (see
        # _update_distance_to_channel), so it can change between steps
        if "channel_nodes" not in grid.at_node:
            raise FieldError("A channel_nodes field is required as a component input!")

        self._mw_to_channel_threshold = mw_to_channel_threshold
        self._part_of_channel_buffer = part_of_channel_buffer
        self.mass_wasting_threshold = mass_wasting_threshold
        self.threshold_type = threshold_type
        self.min_mw_cells = min_mw_cells
        self.combine_clumps_with_shared_downslope_nodes = (
            combine_clumps_with_shared_downslope_nodes
        )

        self._extract_ls_cells()
        # distance from every node to the channel network, set when there
        # are landslides and recomputed only when the channel nodes change
        self._dist_to_channel = None
        self._channel_nodes = None  # channel node ids used for _dist_to_channel
        self.LS_table = self._empty_ls_table()
        self.LS_table_all_nodes = {}

    @classmethod
    def _empty_ls_table(cls) -> dict[str, NDArray]:
        """Make an LS_table with no clumps.

        Returns
        -------
        LS_table : dict
            Every LS_table key, each with an empty array.
        """
        return {
            key: np.array([], dtype=int if key == "cell" else float)
            for key in cls._LS_TABLE_KEYS
        }

    def _clear_outputs(self) -> None:
        """Reset the outputs of the previous step.

        The output fields are set to zero (and added if missing) and
        LS_table and LS_table_all_nodes are emptied, so a step with no
        landslides leaves no landslides in the outputs.
        """
        for name, dtype in self._OUTPUT_FIELDS.items():
            if name in self._grid.at_node:
                self._grid.at_node[name][:] = 0
            else:
                self._grid.add_zeros(name, at="node", dtype=dtype)
        self._mw_clumps = self._grid.at_node["mass__wasting_clumps"]
        self.LS_table = self._empty_ls_table()
        self.LS_table_all_nodes = {}

    def _extract_ls_cells(self) -> None:
        """Find the landslide cells: the core nodes that meet the threshold.

        A node's mass__wasting_potential meets the threshold if it is
        >= mass_wasting_threshold for threshold_type "greater_than" (e.g.,
        landslide probability) or <= mass_wasting_threshold for "less_than"
        (e.g., factor of safety). Only core nodes are landslide cells:
        boundary nodes (open or closed) are not part of landlab's flow
        routing (they drain to themselves). NaN values never meet the
        threshold.

        Sets LS_cells (node ids of the landslide cells, sorted) and
        _is_landslide (bool for every node).

        Raises
        ------
        ValueError
            If threshold_type is not "greater_than" or "less_than".
        """
        potential = self._mw_potential

        if self.threshold_type == "greater_than":
            is_landslide = potential >= self.mass_wasting_threshold
        elif self.threshold_type == "less_than":
            is_landslide = potential <= self.mass_wasting_threshold
        else:
            raise ValueError(
                "threshold_type must be 'greater_than' or 'less_than', "
                f"not {self.threshold_type!r}"
            )

        # only core nodes: boundary nodes have no flow direction
        is_landslide &= self._grid.status_at_node == self._grid.BC_NODE_IS_CORE

        self._is_landslide = is_landslide
        self.LS_cells = np.flatnonzero(is_landslide)

    def adjacent_cells(self, node: int) -> tuple[list[int], list[int]]:
        """Get the cells adjacent to a cell and their positions.

        Cells on the grid edges and corners have only the neighbors that
        exist. Uses landlab's grid.adjacent_nodes_at_node and
        grid.diagonal_adjacent_nodes_at_node.

        Parameters
        ----------
        node : int
            Node id of the cell.

        Returns
        -------
        adjacent : list of int
            Node ids of the adjacent cells, ordered by position.
        positions : list of int
            Position of each adjacent cell, clockwise from north: 0 N, 1 NE,
            2 E, 3 SE, 4 S, 5 SW, 6 W, 7 NW. North is up the grid rows (+y,
            node + number of columns).
        """
        neighbors = self._neighbors_at_node[node]
        positions = np.flatnonzero(neighbors != -1)
        return neighbors[positions].tolist(), positions.tolist()

    def _update_flow_directions(self) -> None:
        """Read the D8 flow directions from flow__receiver_node.

        Called at instantiation and at the start of every run_one_step, so
        the mapper uses the current flow directions after the terrain
        changes.

        Raises
        ------
        ValueError
            If flow__receiver_node has more than one receiver per node.
        """
        receivers = self._grid.at_node["flow__receiver_node"]
        if receivers.ndim != 1:
            raise ValueError(
                "LandslideMapper needs single-receiver (D8 or steepest descent) "
                f"flow directions, but flow__receiver_node has shape "
                f"{receivers.shape}. Run a D8 flow director before the mapper."
            )
        self._receivers = receivers
        # distance from each node to its receiver; 0 = drains to itself
        dx = self._grid.node_x[receivers] - self._grid.node_x
        dy = self._grid.node_y[receivers] - self._grid.node_y
        self._step_length = np.hypot(dx, dy)
        # (column, row) step from each node to its receiver; (0, 0) = drains
        # to itself
        self._flow_step = self._node_col_row[receivers] - self._node_col_row

    def _not_divergent_pairs(self, centers: ArrayLike, neighbors: ArrayLike) -> NDArray:
        """Apply the not-divergent rule to pairs of adjacent nodes.

        With c the center's flow step, p the neighbor's offset from the
        center and d the neighbor's flow step (all in node steps), the
        neighbor is not divergent from the center if it is the center's
        receiver, or if it has a flow direction and all three hold:

            1. it does not flow backward relative to the center (d . c >= 0)
            2. its flow does not take it farther from the center's flow line
               (|c x (p + d)| <= |c x p|)
            3. the cell it flows into is not behind the center
               ((p + d) . c >= 0)

        A center with no flow direction (a pit or flat that drains to
        itself) accepts only the neighbors that drain into it.

        Parameters
        ----------
        centers : array_like of int
            Node ids of the centers.
        neighbors : array_like of int
            Node ids of the neighbors, the same shape as centers; each must
            be adjacent to its center. A neighbor of -1 (landlab's marker
            for a missing neighbor) is never accepted.

        Returns
        -------
        is_not_divergent : ndarray of bool
            True where the neighbor is not divergent from its center.
        """
        centers = np.asarray(centers, dtype=int)
        neighbors = np.asarray(neighbors, dtype=int)
        exists = neighbors >= 0
        neighbors = np.where(exists, neighbors, centers)  # placeholder, masked below

        c = self._flow_step[centers]
        d = self._flow_step[neighbors]
        p = self._node_col_row[neighbors] - self._node_col_row[centers]
        t = p + d  # offset of the cell the neighbor drains into

        def dot(a, b):
            return (a * b).sum(axis=-1)

        def cross(a, b):
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        has_c = c.any(axis=-1)
        has_d = d.any(axis=-1)
        is_receiver = (p == c).all(axis=-1)
        follows = (
            has_d
            & (dot(d, c) >= 0)
            & (np.abs(cross(c, t)) <= np.abs(cross(c, p)))
            & (dot(t, c) >= 0)
        )
        drains_into_center = has_d & ~t.any(axis=-1)
        return exists & np.where(has_c, is_receiver | follows, drains_into_center)

    def not_divergent(
        self, node: int, adjacent: ArrayLike, positions: ArrayLike | None = None
    ) -> NDArray:
        """Check which adjacent cells are not divergent from a cell.

        See _not_divergent_pairs for the rule.

        Parameters
        ----------
        node : int
            Node id of the cell.
        adjacent : array_like of int
            Node ids of the adjacent cells (from adjacent_cells).
        positions : array_like of int, optional
            Positions of the adjacent cells (from adjacent_cells). Not used;
            accepted so that not_divergent(node, *adjacent_cells(node))
            works.

        Returns
        -------
        is_not_divergent : ndarray of bool
            One value per adjacent cell, True if it is not divergent.
        """
        adjacent = np.asarray(adjacent, dtype=int)
        return self._not_divergent_pairs(
            np.full(adjacent.shape, node, dtype=int), adjacent
        )

    def group_adjacent_ls_cells(self, node: int) -> list[int]:
        """Get a landslide cell's group: the cell and its linked neighbors.

        Linked neighbors are the adjacent landslide cells that are not
        divergent from the cell.

        Parameters
        ----------
        node : int
            Node id of the landslide cell.

        Returns
        -------
        group : list of int
            Node ids of the group, starting with node.
        """
        adjacent, _ = self.adjacent_cells(node)
        adjacent = np.asarray(adjacent, dtype=int)
        keep = self.not_divergent(node, adjacent) & self._is_landslide[adjacent]
        return [node] + list(adjacent[keep])

    def _clump_links(self) -> tuple[NDArray, NDArray]:
        """Find the links between landslide cells.

        A link is a (cell, neighbor) pair where the neighbor is an adjacent
        landslide cell that is not divergent from the cell. All landslide
        cells and their 8 neighbors are processed at once.

        Returns
        -------
        cells : ndarray of int
            Node id of the cell of each link.
        neighbors : ndarray of int
            Node id of the neighbor of each link.
        """
        neighbors = self._neighbors_at_node[self.LS_cells]  # (cells, 8); -1 = none
        cells = np.broadcast_to(self.LS_cells[:, np.newaxis], neighbors.shape)
        is_ls = (neighbors != -1) & self._is_landslide[neighbors]
        keep = is_ls & self._not_divergent_pairs(cells, neighbors)
        return cells[keep], neighbors[keep]

    def _clumps(self) -> list[NDArray]:
        """Group the landslide cells into clumps.

        Each landslide cell's group is the cell plus its linked neighbors
        (see _clump_links); groups with fewer than min_mw_cells cells are
        dropped. Clumps are the connected components of the remaining links,
        treated as undirected (two cells are joined if either accepts the
        other). Only components that contain a cell whose group was kept
        become clumps.

        Returns
        -------
        clumps : list of ndarray of int
            Sorted node ids of each clump, ordered by each clump's
            lowest-numbered kept cell.
        """
        ls_cells = self.LS_cells  # sorted node ids
        n_ls_cells = ls_cells.size
        if n_ls_cells == 0:
            return []
        cells, neighbors = self._clump_links()
        i = np.searchsorted(ls_cells, cells)
        j = np.searchsorted(ls_cells, neighbors)

        group_size = 1 + np.bincount(i, minlength=n_ls_cells)
        kept = group_size >= self.min_mw_cells
        link_kept = kept[i]
        graph = coo_matrix(
            (np.ones(link_kept.sum()), (i[link_kept], j[link_kept])),
            shape=(n_ls_cells, n_ls_cells),
        )
        _, labels = connected_components(graph, directed=False)

        # components holding a kept cell, ordered by their first kept cell
        kept_idx = np.flatnonzero(kept)
        clump_labels, first = np.unique(labels[kept_idx], return_index=True)
        clump_labels = clump_labels[np.argsort(first)]

        order = np.argsort(labels, kind="stable")
        starts = np.searchsorted(labels[order], clump_labels)
        ends = np.searchsorted(labels[order], clump_labels, side="right")
        return [ls_cells[order[s:e]] for s, e in zip(starts, ends)]

    def _update_distance_to_channel(self) -> None:
        """Compute the distance from every node to the nearest channel node.

        The distance is measured as the crow flies and is the same value
        landlab.utils.channel_network_grid_tools.min_distance_to_network
        gives for one node: a k-d tree finds each node's nearest channel
        node, and the distance is then computed with np.hypot. If there are
        no channel nodes, every distance is inf.

        Channel nodes are the nodes where the grid field channel_nodes is
        nonzero, read each time this is called. The distances are only
        recomputed if the channel nodes changed since they were last
        computed (including changes made to the field in place).
        """
        channel = np.flatnonzero(self._grid.at_node["channel_nodes"])
        if self._channel_nodes is not None and np.array_equal(
            channel, self._channel_nodes
        ):
            return  # same channel network: distances are unchanged
        self._channel_nodes = channel  # a new array, not a view of the field

        x, y = self._grid.node_x, self._grid.node_y
        if channel.size == 0:
            self._dist_to_channel = np.full(self._grid.number_of_nodes, np.inf)
            return
        tree = cKDTree(np.column_stack((x[channel], y[channel])))
        _, nearest = tree.query(np.column_stack((x, y)))
        nearest = channel[nearest]
        self._dist_to_channel = np.hypot(x[nearest] - x, y[nearest] - y)

    def _downslope_cells(self, start: int) -> tuple[float, list[int]]:
        """Follow the D8 flow path from a cell to near the channel network.

        The path stops at the first cell whose distance to the channel
        network is less than or equal to part_of_channel_buffer, or at a
        cell that drains to itself. Used to find the lower extent of a
        landslide: (1) whether its clump is close enough to the channel
        network for the hillslope below to fail and (2) if so, which cells
        are added to the clump.

        Parameters
        ----------
        start : int
            Node id of the first cell of the path.

        Returns
        -------
        distance : float
            Length of the path [m]: the sum of the distance from each cell
            on the path to its receiver.
        path : list of int
            Node ids of the cells on the path, starting with start.
        """
        path = [int(start)]
        steps = [self._step_length[path[0]]]
        while self._dist_to_channel[path[-1]] > self._part_of_channel_buffer:
            receiver = self._receivers[path[-1]]
            path.append(receiver)
            steps.append(self._step_length[receiver])
            if path[-1] == path[-2]:  # the cell drains to itself
                break
        return np.array(steps).sum(), path

    def _clump_extents(self, clumps: list[NDArray]) -> list[NDArray]:
        """Find all cells of each clump.

        A clump's cells are its landslide cells plus, if the clump is within
        mw_to_channel_threshold of the channel network, the cells on the
        downslope paths of its landslide cells (see _downslope_cells).

        Clumps whose downslope paths meet are handled as set by
        combine_clumps_with_shared_downslope_nodes:

        False - every node belongs to one clump. The landslide cells of all
            clumps are reserved first. Then clumps take their downslope
            cells, largest clump (most landslide cells) first, ties in clump
            order. Each downslope path is followed until it reaches a node
            that is another clump's landslide cell or was already taken by
            another clump, and stops there. Because D8 paths that meet stay
            together downslope, the cells below that point belong to the
            other clump.
        True - clumps that share any node (a downslope path reaching another
            clump's cells, or two clumps' paths meeting) are merged, also in
            chains (A shares with B and B with C: one clump). Merged clumps
            are ordered by their first clump.

        If no clumps share nodes, True and False give the same result.

        Parameters
        ----------
        clumps : list of ndarray of int
            Node ids of the landslide cells of each clump (from _clumps).

        Returns
        -------
        extents : list of ndarray of int
            Sorted node ids of all cells of each clump.
        """
        # downslope paths of each clump's cells; none if the clump is not
        # close enough to the channel network for the cells below to fail
        clump_paths = []
        for cells in clumps:
            distances, paths = zip(*(self._downslope_cells(cell) for cell in cells))
            close = min(distances) <= self._mw_to_channel_threshold
            clump_paths.append(paths if close else ())

        if self.combine_clumps_with_shared_downslope_nodes:
            extents = [
                np.unique(
                    np.concatenate([cells] + [np.asarray(p, dtype=int) for p in paths])
                )
                for cells, paths in zip(clumps, clump_paths)
            ]
            # clumps sharing a node are linked through that node; clump-node
            # incidence matrix M, clumps sharing nodes: M @ M.T
            sizes = [extent.size for extent in extents]
            incidence = coo_matrix(
                (
                    np.ones(sum(sizes)),
                    (
                        np.repeat(np.arange(len(extents)), sizes),
                        np.concatenate(extents),
                    ),
                ),
                shape=(len(extents), self._grid.number_of_nodes),
            ).tocsr()
            _, labels = connected_components(incidence @ incidence.T, directed=False)
            _, first = np.unique(labels, return_index=True)
            return [
                np.unique(
                    np.concatenate(
                        [extents[k] for k in np.flatnonzero(labels == labels[f])]
                    )
                )
                for f in np.sort(first)
            ]

        owner = np.full(self._grid.number_of_nodes, -1)
        for k, cells in enumerate(clumps):
            owner[cells] = k  # landslide cells are reserved for their clump
        extents = [None] * len(clumps)
        for k in sorted(range(len(clumps)), key=lambda k: (-clumps[k].size, k)):
            taken = []
            for path in clump_paths[k]:
                for node in path:
                    if owner[node] == -1:
                        owner[node] = k
                        taken.append(node)
                    elif owner[node] != k:
                        break  # another clump's cells: the path stops here
            extents[k] = np.unique(
                np.concatenate([clumps[k], np.asarray(taken, dtype=int)])
            )
        return extents

    def _mass_wasting_extent(self) -> None:
        """Map the landslides and write the output tables and fields.

        Groups the landslide cells into clumps, adds their downslope cells
        and fills LS_table_all_nodes, LS_table and the mass__wasting_clumps,
        mass__wasting_events, mass__wasting_volumes and mass__wasting_id
        fields.
        """
        clumps = self._clumps()

        if len(clumps) > 0:
            # LS_table_all_nodes - for each clump, the attributes of each of
            # its cells (landslide cells plus the downslope cells that fail
            # with them)
            z = self._grid.at_node["topographic__elevation"]
            soil = self._grid.at_node["soil__thickness"]
            slope = self._grid.at_node["topographic__slope"]
            LS_table_all_nodes = {}
            for c, cells in enumerate(self._clump_extents(clumps)):
                cells = np.asarray(cells, dtype=int)
                LS_table_all_nodes[c] = {
                    "cell": cells,
                    "x location": self._grid.node_x[cells],
                    "y location": self._grid.node_y[cells],
                    "elevation [m]": z[cells],
                    "soil thickness [m]": soil[cells],
                    "slope [m/m]": slope[cells],
                }

            # LS_table - one value per clump: the initiation cell (lowest
            # cell of the clump; the first one if tied) and its location and
            # elevation, the clump's mean soil thickness and slope, and volume
            cell_area = self._grid.area_of_cell[0]
            table = {key: [] for key in self._LS_TABLE_KEYS}
            for clump in LS_table_all_nodes.values():
                low = np.argmin(clump["elevation [m]"])
                for key in ("cell", "x location", "y location", "elevation [m]"):
                    table[key].append(clump[key][low])
                soil_thickness = _nanmean(clump["soil thickness [m]"])
                table["soil thickness [m]"].append(soil_thickness)
                table["slope [m/m]"].append(_nanmean(clump["slope [m/m]"]))
                table["vol [m^3]"].append(
                    soil_thickness * cell_area * clump["cell"].size
                )
            self.LS_table = {
                key: np.array(values, dtype=int if key == "cell" else float)
                for key, values in table.items()
            }
            self.LS_table_all_nodes = LS_table_all_nodes

            # mass__wasting_clumps: clump number of each cell, starting at 1
            for c, clump in enumerate(LS_table_all_nodes.values()):
                self._mw_clumps[clump["cell"]] = c + 1
            self._grid.at_node["mass__wasting_clumps"] = self._mw_clumps

            # mass__wasting_events and mass__wasting_volumes: 1 and the
            # clump volume at each initiation cell
            n_nodes = self._grid.number_of_nodes
            mw_events = np.zeros(n_nodes)
            mw_volumes = np.zeros(n_nodes)
            initiation_cells = self.LS_table["cell"]
            mw_events[initiation_cells] = 1
            mw_volumes[initiation_cells] = self.LS_table["vol [m^3]"]
            self._grid.at_node["mass__wasting_events"] = mw_events.astype(int)
            self._grid.at_node["mass__wasting_volumes"] = mw_volumes

            # mass__wasting_id: 1 at every cell of every clump
            mw_ids = np.zeros(n_nodes)
            mw_id = 1
            for clump in self.LS_table_all_nodes.values():
                mw_ids[clump["cell"]] = mw_id
            self._grid.at_node["mass__wasting_id"] = mw_ids.astype(int)
        else:
            self._grid.at_node["mass__wasting_id"] = np.zeros(
                self._grid.number_of_nodes
            ).astype(int)

    def run_one_step(self) -> None:
        """Map hillslope-scale landslides from the landslide potential.

        The outputs (LS_table, LS_table_all_nodes and the mass__wasting_id,
        _events, _volumes and _clumps fields) are cleared first, so they
        only describe this step's landslides; if there are none, they are
        empty or zero.
        """
        self._mw_potential = self._grid.at_node["mass__wasting_potential"]
        self._clear_outputs()  # remove the previous step's landslides
        self._update_flow_directions()  # may have changed since the last step
        self._extract_ls_cells()

        if self._is_landslide.any():
            print("new landslides")
            # distance from every node to the channel network, used to find
            # the downslope extent of the landslides
            self._update_distance_to_channel()
            self._mass_wasting_extent()
            print("mapped landslides")
        else:
            print("no cells meet mass wasting threshold")
