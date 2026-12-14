# -*- coding: utf-8 -*-

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from landlab import RasterModelGrid
from landlab import Component, FieldError
from landlab.components import FlowAccumulator
from landlab.components import(FlowDirectorD8, 
                                FlowDirectorDINF, 
                                FlowDirectorMFD, 
                                FlowDirectorSteepest)




def _nanmean(values):
    """mean of the values that are not NaN; NaN if all are NaN (no warning)"""
    values = np.asarray(values, dtype=float)
    ok = ~np.isnan(values)
    return values[ok].sum() / ok.sum() if ok.any() else np.nan


class LandslideMapper(Component):

    """ a component that maps hillslope scale landslides from a raster model grid
    of topographic elevation and landslide factor of saftey or landslide 
    probability and returns a table and raster model grid fields that indicate
    the location and summarize the attributes of each mapped landslide
    
    Outputs (besides the mass__wasting_* fields):

    LSclump : dict
        one entry per clump (keys 0, 1, ...); each is a dict of arrays with one
        value per cell of the clump: 'cell', 'x location', 'y location',
        'elevation [m]', 'soil thickness [m]', 'slope [m/m]'
    LS_df : dict
        a dict of arrays with one value per clump, ordered as LSclump: the
        initiation cell (lowest cell of the clump) 'cell', 'x location',
        'y location', 'elevation [m]'; the clump's mean 'soil thickness [m]'
        and mean 'slope [m/m]'; and 'vol [m^3]' (mean soil thickness * cell
        area * number of cells). Arrays are empty if there are no landslides.

    TODO:   1.look at replacing the NotDivergent function with the landlab convergence function
            2.rethink how to combine clumps and remove them from the initial clump list

    """

    _name = 'LandslideMapper'

    _unit_agnostic = False

    _version = 1.0

    
    _info = {
        
        'mass__wasting_potential': {            # slope stability metric that can be 'landslide probability' or "factor of safety"
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Land surface topographic elevation",
            },
        
        'topographic__elevation': {            
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Land surface topographic elevation",
            },
        
        'soil__thickness': {            
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "regolith (soil) thickness, measured perpendicular to the \
            land surface and includes all materials above the unweathered bedrock \
            surface, e.g., saprolite, colluvium, alluvium, glacial drift"
            },
        
        "flow__receiver_node": {
            "dtype": int,
            "intent": "out",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Node array of receivers (node that receives flow from current node)",
            },
        
        'topographic__slope': {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "The steepest *downhill* slope",
            
            },

        }
        
        
    def __init__(
        self,
        grid,
        nmgrid = None,
        MW_to_channel_threshold = 50,
        PartOfChannel_buffer = 10, # may not need this parameter            
        mass_wasting_threshold = 0.75,  # landslide mapping parameters
        threshold_type = "greater_than",
        min_mw_cells = 1,
        combine_clumps_with_shared_downslope_nodes = False,
        ):
        """
        combine_clumps_with_shared_downslope_nodes : bool
            How to handle clumps whose downslope cells meet (see _clump_extents).
            False (default): each node belongs to one clump. A downslope path
            stops where it reaches another clump's landslide cells or downslope
            cells already given to another clump; clumps are given downslope
            cells largest first (most landslide cells; ties in clump order).
            True: clumps that share any node become one clump.
        """

        
        super().__init__(grid)

        self.nodes = grid.nodes.reshape(grid.shape[0]*grid.shape[1],1)
        self.rnodes = grid.nodes.reshape(grid.shape[0]*grid.shape[1]) #nodes in single column array


        if 'topographic__elevation' in grid.at_node:
            self.dem = grid.at_node['topographic__elevation']
        else:
            raise FieldError(
                'A topography is required as a component input!')


        #   flow receiver node
        if 'flow__receiver_node' in grid.at_node:
            # (column, row) of every node, for neighbor and flow-step arithmetic
            row, col = np.divmod(np.arange(grid.number_of_nodes), grid.shape[1])
            self._node_colrow = np.column_stack((col, row))
            # the 8 neighbors of every node, clockwise from north (see AdjCells);
            # landlab orders adjacent nodes E, N, W, S and diagonals NE, NW, SW, SE
            adj = grid.adjacent_nodes_at_node
            diag = grid.diagonal_adjacent_nodes_at_node
            self._neighbors_at_node = np.column_stack((
                adj[:, 1], diag[:, 0], adj[:, 0], diag[:, 3],   # N, NE, E, SE
                adj[:, 3], diag[:, 2], adj[:, 2], diag[:, 1],   # S, SW, W, NW
            ))
            self._update_flow_directions()
        else:
            raise FieldError(
                'A flow__receiver_node field is required as a component input!')  


        if 'mass__wasting_potential' in grid.at_node:
            self.mwprob = grid.at_node['mass__wasting_potential']
        else:
            raise FieldError(
                'A mass__wasting_potential field is required as a component input!')

        #   mass wasting clumps
        if 'mass__wasting_clumps' in grid.at_node:
            self.mwclump = grid.at_node['mass__wasting_clumps']
        else:
            self.mwclump = grid.add_zeros('node',
                                        'mass__wasting_clumps')      

        # channel_nodes is read from the grid at each step (see
        # _update_distance_to_channel), so it can change between steps
        if 'channel_nodes' not in grid.at_node:
            raise FieldError(
                'A channel_nodes field is required as a component input!')                   
 
       
        ### prep LandslideMapper
        self.MW_to_C_threshold = MW_to_channel_threshold # maximum distance [m] from channel for downslope clumping
        self.mass_wasting_threshold = mass_wasting_threshold # probability of landslide threshold
        self.threshold_type = threshold_type
        self.min_mw_cells = min_mw_cells # minimum number of cells to be a mass wasting clump
        self.combine_clumps_with_shared_downslope_nodes = combine_clumps_with_shared_downslope_nodes
              
        
        # initial class variable values
        self._extractLSCells() # initial high landslide probability grid cells
        self.POCbuffer = PartOfChannel_buffer
        self._dist_to_channel = None # distance from every node to the channel network, set when there are landslides
        self.LS_df = self._empty_LS_df()
        self.LSclump = {} # initial empty


    # output fields and their types; all are reset to zero at the start of each step
    _OUTPUT_FIELDS = {
        'mass__wasting_id': int,
        'mass__wasting_events': int,
        'mass__wasting_volumes': float,
        'mass__wasting_clumps': float,
    }

    # keys of each LSclump entry (one value per cell) and of LS_df (one value per clump)
    _CELL_KEYS = ('cell', 'x location', 'y location', 'elevation [m]',
                  'soil thickness [m]', 'slope [m/m]')
    _LS_DF_KEYS = _CELL_KEYS + ('vol [m^3]',)

    @classmethod
    def _empty_LS_df(cls):
        """LS_df with no clumps: every key, each an empty array"""
        return {key: np.array([], dtype=int if key == 'cell' else float)
                for key in cls._LS_DF_KEYS}

    def _clear_outputs(self):
        """Reset the outputs of the previous step: the output fields are set to
        zero (and added if missing) and LS_df and LSclump are emptied, so a
        step with no landslides leaves no landslides in the outputs."""
        for name, dtype in self._OUTPUT_FIELDS.items():
            if name in self._grid.at_node:
                self._grid.at_node[name][:] = 0
            else:
                self._grid.add_zeros(name, at='node', dtype=dtype)
        self.mwclump = self._grid.at_node['mass__wasting_clumps']
        self.LS_df = self._empty_LS_df()
        self.LSclump = {}

    def _extractLSCells(self):
        '''extracts the node id numbers of all nodes whose mass__wasting_potential
        meets the user specified threshold: >= threshold for "greater_than"
        (e.g. landslide probability), <= threshold for "less_than" (e.g. factor
        of safety). A value equal to the threshold is extracted. Only core
        nodes are extracted: boundary nodes (open or closed) are not part of
        landlab's flow routing (they drain to themselves), and NaN values are
        never extracted.
        '''
        a = self.mwprob

        if self.threshold_type == 'greater_than':
            mask = a >= self.mass_wasting_threshold
        elif self.threshold_type == 'less_than':
            mask = a <= self.mass_wasting_threshold
        else:
            raise ValueError(
                "threshold_type must be 'greater_than' or 'less_than', "
                "not {!r}".format(self.threshold_type))

        # only core nodes: boundary nodes have no flow direction
        mask &= self._grid.status_at_node == self._grid.BC_NODE_IS_CORE

        # boolean list of which grid cells are landslides
        self._this_timesteps_landslides = mask

        a_th = a[mask] # Make all values less than threshold NaN

        # add new field to grid that contains all cells with annual probability greater than threshold
        self.hmwprob = a_th #consider removing this instance variable

        # self.grid.at_node['high__MW_probability'] = self.hmwprob # change to mass__wasting_potential

        # create mass wasting unit list
        self.LS_cells = self._grid.nodes.flatten()[mask]

                
    def AdjCells(self, n):
        """returns cell numbers of cells adjacent to cell (n) AND their positions

        n - cell number other cells are adjacent to

        returns
        ac - node numbers of the adjacent cells
        acn - position of each adjacent cell, clockwise from north:
              0 N, 1 NE, 2 E, 3 SE, 4 S, 5 SW, 6 W, 7 NW
              north is up the grid rows (+y, node n + number of columns)

        Cells on the grid edges and corners have only the neighbors that exist;
        ac and acn are ordered by position. Uses landlab's
        grid.adjacent_nodes_at_node and grid.diagonal_adjacent_nodes_at_node.
        """
        neighbors = self._neighbors_at_node[n]
        acn = np.flatnonzero(neighbors != -1)
        return neighbors[acn].tolist(), acn.tolist()

    def _update_flow_directions(self):
        """Read the D8 flow directions from flow__receiver_node.

        Called at instantiation and at the start of every run_one_step, so the
        mapper uses the current flow directions after the terrain changes.
        """
        receivers = self._grid.at_node['flow__receiver_node']
        if receivers.ndim != 1:
            raise ValueError(
                'LandslideMapper needs single-receiver (D8 or steepest descent) '
                'flow directions, but flow__receiver_node has shape {}. Run a '
                'D8 flow director before the mapper.'.format(receivers.shape))
        self.frnode = receivers
        self.xdif = self._grid.node_x[receivers] - self._grid.node_x # change in x from node to receiver node
        self.ydif = self._grid.node_y[receivers] - self._grid.node_y # change in y from node to receiver node, positive = north
        # (column, row) step from each node to its receiver; (0, 0) = drains to itself
        self._flow_step = self._node_colrow[receivers] - self._node_colrow

    def _not_divergent(self, centers, neighbors):
        """Vectorized not-divergent rule for pairs of adjacent nodes.

        With c the center's flow step, p the neighbor's offset from the center
        and d the neighbor's flow step (all in node steps), the neighbor is not
        divergent from the center if it is the center's receiver, or if it has
        a flow direction and all three hold:

            1. it does not flow backward relative to the center (d . c >= 0)
            2. its flow does not take it farther from the center's flow line
               (|c x (p + d)| <= |c x p|)
            3. the cell it flows into is not behind the center ((p + d) . c >= 0)

        This is the same rule as the original hand-written table for each of
        the 8 flow directions. A center with no flow direction (a pit or flat
        that drains to itself) accepts only the neighbors that drain into it.

        Parameters
        ----------
        centers, neighbors : int arrays of the same shape
            Node ids; each neighbor must be adjacent to its center. A neighbor
            of -1 (landlab's marker for a missing neighbor, e.g. from
            grid.adjacent_nodes_at_node at the grid edge) is never accepted.

        Returns
        -------
        bool array, True where the neighbor is not divergent.
        """
        centers = np.asarray(centers, dtype=int)
        neighbors = np.asarray(neighbors, dtype=int)
        exists = neighbors >= 0
        neighbors = np.where(exists, neighbors, centers)  # placeholder, masked below

        c = self._flow_step[centers]
        d = self._flow_step[neighbors]
        p = self._node_colrow[neighbors] - self._node_colrow[centers]
        t = p + d  # offset of the cell the neighbor drains into

        def dot(a, b):
            return (a * b).sum(axis=-1)

        def cross(a, b):
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        has_c = c.any(axis=-1)
        has_d = d.any(axis=-1)
        is_receiver = (p == c).all(axis=-1)
        follows = (has_d
                   & (dot(d, c) >= 0)
                   & (np.abs(cross(c, t)) <= np.abs(cross(c, p)))
                   & (dot(t, c) >= 0))
        drains_into_center = has_d & ~t.any(axis=-1)
        return exists & np.where(has_c, is_receiver | follows, drains_into_center)

    def NotDivergent(self, n, ac, acn=None):
        """For each adjacent cell ac of cell n, is it not divergent from n?

        n - int, mass wasting unit cell
        ac - list of int, node ids of the adjacent cells (from AdjCells)
        acn - adjacent cell positions (from AdjCells); not needed, kept so
              existing calls NotDivergent(n, ac, acn) still work

        returns a boolean array, one value per adjacent cell. See
        _not_divergent for the rule.
        """
        ac = np.asarray(ac, dtype=int)
        return self._not_divergent(np.full(ac.shape, n, dtype=int), ac)

    def GroupAdjacentLScells(self, lsc):
        """returns list of cells to clump (adjacent, not divergent and landslide
        cells) with input cell (lsc), starting with lsc
        """
        ac, acn = self.AdjCells(lsc)
        ac = np.asarray(ac, dtype=int)
        keep = self.NotDivergent(lsc, ac) & self._this_timesteps_landslides[ac]
        return [lsc] + list(ac[keep])

    def _clump_links(self):
        """Links between landslide cells: (cell, neighbor) pairs where the
        neighbor is an adjacent landslide cell that is not divergent from the
        cell. All landslide cells and their 8 neighbors are processed at once.
        """
        neighbors = self._neighbors_at_node[self.LS_cells]  # (cells, 8); -1 = none
        cells = np.broadcast_to(self.LS_cells[:, np.newaxis], neighbors.shape)
        is_ls = (neighbors != -1) & self._this_timesteps_landslides[neighbors]
        keep = is_ls & self._not_divergent(cells, neighbors)
        return cells[keep], neighbors[keep]

    def _clumps(self):
        """Group the landslide cells into clumps.

        Each landslide cell's group is the cell plus its linked neighbors (see
        _clump_links); groups with fewer than min_mw_cells cells are dropped.
        Clumps are the connected components of the remaining links, treated as
        undirected (two cells are joined if either accepts the other). Only
        components that contain a cell whose group was kept become clumps.

        Returns a list of sorted node-id arrays, ordered by each clump's
        lowest-numbered kept cell.
        """
        ls = self.LS_cells  # sorted node ids
        n_ls = ls.size
        if n_ls == 0:
            return []
        cells, neighbors = self._clump_links()
        i = np.searchsorted(ls, cells)
        j = np.searchsorted(ls, neighbors)

        group_size = 1 + np.bincount(i, minlength=n_ls)
        kept = group_size >= self.min_mw_cells
        link_kept = kept[i]
        graph = coo_matrix(
            (np.ones(link_kept.sum()), (i[link_kept], j[link_kept])),
            shape=(n_ls, n_ls))
        _, labels = connected_components(graph, directed=False)

        # components holding a kept cell, ordered by their first kept cell
        kept_idx = np.flatnonzero(kept)
        clump_labels, first = np.unique(labels[kept_idx], return_index=True)
        clump_labels = clump_labels[np.argsort(first)]

        order = np.argsort(labels, kind='stable')
        bounds = np.searchsorted(labels[order], clump_labels)
        ends = np.searchsorted(labels[order], clump_labels, side='right')
        return [ls[order[b:e]] for b, e in zip(bounds, ends)]

    
    def _update_distance_to_channel(self):
        """Distance (as the crow flies) from every node to the nearest channel
        node, the same value
        landlab.utils.channel_network_grid_tools_all.min_distance_to_network
        gives for one node.

        A k-d tree finds each node's nearest channel node; the distance is then
        computed with np.hypot, as in min_distance_to_network, so the values
        are identical. If there are no channel nodes, every distance is inf.

        Channel nodes are the nodes where the grid field channel_nodes is
        nonzero, read each time this is called.
        """
        x, y = self._grid.node_x, self._grid.node_y
        channel = np.flatnonzero(self._grid.at_node['channel_nodes'])
        if channel.size == 0:
            self._dist_to_channel = np.full(self._grid.number_of_nodes, np.inf)
            return
        tree = cKDTree(np.column_stack((x[channel], y[channel])))
        _, nearest = tree.query(np.column_stack((x, y)))
        nearest = channel[nearest]
        self._dist_to_channel = np.hypot(x[nearest] - x, y[nearest] - y)

    def _downslopecells(self,StartCell):
        '''MWR
        compute distance between a given cell and the nearest downslope channel 
        network cell. distance is computed to POCbuffer distance from channel network
        cell. Track which cells are downslope
        
        channel network is the colluvial channel network
        
        this function is used to determine the lower extent of a landslide.
        
        use this to determine 
        
        (1) check if clump meets distance threshold (is close enough to channel network)
          to causethe hillslope below to fail         
        
        (2) if it does, get list of all unique cells and add to clump
        
        '''

        loc = []
        dist = []
        c = 0
        
        loc.append(int(StartCell))
        dist.append((self.xdif[int(StartCell)]**2+self.ydif[int(StartCell)]**2)**.5)

        flow = True
        
        while flow == True:
            
            # distance from this cell to the channel network (precomputed)
            cdist = self._dist_to_channel[loc[c]]

            if cdist > self.POCbuffer: # downslope distance measured to POCbuffer from channel    
                receiver = self.frnode[loc[c]] # flow__receiver_node, read at the start of the step
                loc.append(receiver)
                dist.append((self.xdif[receiver]**2+self.ydif[receiver]**2)**.5)
                c=c+1
                if loc[-1] == loc[-2]: # check that runout is not stuck at same node # NEED TO DEBUG
                    break
            else:
                flow = False
        
        Dista = np.array(dist)
        Dist = Dista.sum()
        return (Dist,loc)


    def _clump_extents(self, clumps):
        """All cells of each clump: its landslide cells plus, if the clump is
        within MW_to_C_threshold of the channel network, the cells on the
        downslope paths of its landslide cells (see _downslopecells).

        Clumps whose downslope paths meet are handled as set by
        combine_clumps_with_shared_downslope_nodes:

        False - every node belongs to one clump. The landslide cells of all
            clumps are reserved first. Then clumps take their downslope cells,
            largest clump (most landslide cells) first, ties in clump order.
            Each downslope path is followed until it reaches a node that is
            another clump's landslide cell or was already taken by another
            clump, and stops there. Because D8 paths that meet stay together
            downslope, the cells below that point belong to the other clump.
        True - clumps that share any node (a downslope path reaching another
            clump's cells, or two clumps' paths meeting) are merged, also in
            chains (A shares with B and B with C: one clump). Merged clumps are
            ordered by their first clump.

        If no clumps share nodes, both give the same result.

        Returns a list of sorted node-id arrays.
        """
        # downslope paths of each clump's cells; none if the clump is not
        # close enough to the channel network for the cells below to fail
        clump_paths = []
        for cells in clumps:
            dists, paths = zip(*(self._downslopecells(cell) for cell in cells))
            clump_paths.append(paths if min(dists) <= self.MW_to_C_threshold else ())

        if self.combine_clumps_with_shared_downslope_nodes:
            extents = [
                np.unique(np.concatenate([cells] + [np.asarray(p, dtype=int) for p in paths]))
                for cells, paths in zip(clumps, clump_paths)
            ]
            # clumps sharing a node are linked through that node; clump-node
            # incidence matrix M, clumps sharing nodes: M @ M.T
            sizes = [e.size for e in extents]
            incidence = coo_matrix(
                (np.ones(sum(sizes)),
                 (np.repeat(np.arange(len(extents)), sizes), np.concatenate(extents))),
                shape=(len(extents), self._grid.number_of_nodes)).tocsr()
            _, labels = connected_components(incidence @ incidence.T, directed=False)
            _, first = np.unique(labels, return_index=True)
            return [
                np.unique(np.concatenate([extents[k] for k in np.flatnonzero(labels == labels[f])]))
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
            extents[k] = np.unique(np.concatenate([clumps[k], np.asarray(taken, dtype=int)]))
        return extents

    def _MassWastingExtent(self):
        """maps hillslope scale landslides from a raster model grid fields of
        topographic elevation and landslide factor of saftey or landslide probability
        """

        clumps = self._clumps()

        if len(clumps) > 0: # if any landslide clumps, run the following:

            # LSclump - for each clump, the attributes of each of its cells
            # (landslide cells plus the downslope cells that fail with them;
            # shared downslope cells handled as set by
            # combine_clumps_with_shared_downslope_nodes)
            z = self._grid.at_node['topographic__elevation']
            soil = self._grid.at_node['soil__thickness']
            slope = self._grid.at_node['topographic__slope']
            LSclump = {}
            for c, cells in enumerate(self._clump_extents(clumps)):
                cells = np.asarray(cells, dtype=int)
                LSclump[c] = {'cell': cells,
                              'x location': self._grid.node_x[cells],
                              'y location': self._grid.node_y[cells],
                              'elevation [m]': z[cells],
                              'soil thickness [m]': soil[cells],
                              'slope [m/m]': slope[cells]}

                # modify DEM and soil thickness in mapper? No, leave this for runout model

            # LS_df - one value per clump: the initiation cell (lowest cell of
            # the clump; the first one if tied) and its location and
            # elevation, the clump's mean soil thickness and slope, and volume
            cellarea = self._grid.area_of_cell[0]
            LS = {key: [] for key in self._LS_DF_KEYS}
            for clump in LSclump.values():
                low = np.argmin(clump['elevation [m]'])
                for key in ('cell', 'x location', 'y location', 'elevation [m]'):
                    LS[key].append(clump[key][low])
                st = _nanmean(clump['soil thickness [m]'])
                LS['soil thickness [m]'].append(st)
                LS['slope [m/m]'].append(_nanmean(clump['slope [m/m]']))
                LS['vol [m^3]'].append(st * cellarea * clump['cell'].size)
            LS_df = {key: np.array(values, dtype=int if key == 'cell' else float)
                     for key, values in LS.items()}

            #create mass__wasting_clumps field
            for c, clump in enumerate(LSclump.values()):
                self.mwclump[clump['cell']] = c+1 #plus one so that first value is 1
    
            self.grid.at_node['mass__wasting_clumps'] = self.mwclump
            self.LS_df = LS_df
            self.LSclump = LSclump
            # self.LS_df_dict[self._time_idx] = LS_df.copy()
            # self.LSclump_dict[self._time_idx] = LSclump.copy(); print('SAVED A CLUMP')
     
            # prepare raster model grid fields "mass__wasting_events", "mass__wasting_volumes"
            # and "mass__wasting_ids"
                
            mw_events = np.zeros(np.hstack(self._grid.nodes).shape[0])
            mw_events_volumes = np.zeros(np.hstack(self._grid.nodes).shape[0])
            mw_event_ids = np.zeros(np.hstack(self._grid.nodes).shape[0])
    
            ivL = self.LS_df['vol [m^3]'] # initial volume list
            innL = self.LS_df['cell'] # initial node number list
            
            #ls clump
            mw_events[innL] = 1
            mw_events_volumes[innL] = ivL 
            
            self._grid.at_node["mass__wasting_events"] = mw_events.astype(int)
            self._grid.at_node["mass__wasting_volumes"] = mw_events_volumes
            
            mw_id = 1
            for key in self.LSclump:
                
                nds = self.LSclump[key]['cell']
                mw_event_ids[nds] = mw_id
                # mw_id+=1
                
            self._grid.at_node["mass__wasting_id"] = mw_event_ids.astype(int) # need to check for clumps, update mass__wasting_id with zeros if no clumps
        else:
            self._grid.at_node["mass__wasting_id"] =  np.zeros(self._grid.number_of_nodes).astype(int)

    def run_one_step(self):
        """map hillslope scale landslides from the grid of landslide potential
        values.

        The outputs (LS_df, LSclump and the mass__wasting_id, _events,
        _volumes and _clumps fields) are cleared first, so they only describe
        this step's landslides; if there are none, they are empty or zero.
        """
        self.mwprob = self.grid.at_node['mass__wasting_potential'] #  update mw probability variable
        self._clear_outputs() # remove the previous step's landslides
        self._update_flow_directions() # flow directions may have changed since the last step
        self._extractLSCells()


        if self._this_timesteps_landslides.any():
            print('new landslides')
            # distance from every node to the channel network, used to find the
            # downslope extent of the landslides
            self._update_distance_to_channel()
            # determine extent of landslides
            self._MassWastingExtent()
            print('mapped landslides')
        else:
            print('no cells meet mass wasting threshold')
