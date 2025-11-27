import json

import numpy as np
import networkx as nx
import pandas as pd

from ast import literal_eval
from copy import deepcopy
from shapely.geometry import Polygon


def n_largest_values(df : pd.DataFrame, n : int) -> pd.Series:
    """

    Parameters
    ----------
    df : pd.DataFrame
        Data frame to calculate the n largest values of.
    n : int
        Number of largest values to calculate.
    Returns
    -------

    """
    flat_indices = np.argpartition(df.values.ravel(), -2*n)[-2*n:]
    row_idx, col_idx = np.unravel_index(flat_indices, df.values.shape)
    indices = list(zip(row_idx, col_idx))
    values = df.values[(row_idx, col_idx)]
    res_idx = pd.MultiIndex.from_tuples(indices)
    return pd.Series(values, index=res_idx).sort_values(ascending=False).round(5).drop_duplicates()


def n_smallest_values(df : pd.DataFrame, n : int) -> pd.Series:
    """

    Parameters
    ----------
    df : pd.DataFrame
        Data frame to calculate the n smallest values of.
    n : int
        Number of smallest values to calculate.

    Returns
    -------

    """
    flat_indices = np.argpartition(df.values.ravel(), 2*n)[:2*n]
    row_idx, col_idx = np.unravel_index(flat_indices, df.values.shape)
    indices = list(zip(row_idx, col_idx))
    values = df.values[(row_idx, col_idx)]
    res_idx = pd.MultiIndex.from_tuples(indices)
    return pd.Series(values, index=res_idx).sort_values(ascending=True).round(5).drop_duplicates()



def get_direction(
        g_ego : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
        edge : tuple[int],
        direction_before : int,
) -> int:
    """

    Parameters
    ----------
    g_ego : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
        Ego graph to calculate the direction in.
    edge : tuple[int]
        Edge to start
    direction_before

    Returns
    -------

    """
    sps_len = {k: v for k, v in nx.shortest_path(g_ego, source=direction_before, weight="length").items() if k in edge}
    try:
        direction = max(sps_len, key=sps_len.get)
    except ValueError:
        direction = -1
    return direction


def n_neighbour_edges_directed(
        edge : tuple[int],
        direction : int,
        neighbours : int,
        g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
):
    """

    Parameters
    ----------
    edge : tuple[int]
    direction : int
    neighbours : int
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph

    Returns
    -------

    """
    g_complete = deepcopy(g)
    g_complete.remove_edge(edge[0], edge[1], 0)
    try:
        g_complete.remove_edge(edge[1], edge[0], 0)
    except nx.NetworkXError:
        pass
    g_reduced = nx.ego_graph(g_complete, direction, radius=neighbours, undirected=True)
    return list(g_reduced.edges()), g_reduced


def n_neighbour_edges_sp_tree(
        edge : tuple[int],
        direction : int,
        neighbours : int,
        g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
):
    """

    Parameters
    ----------
    edge : tuple[int],
    direction : int
    neighbours : int
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph

    Returns
    -------

    """
    g_complete = deepcopy(g)
    g_complete.remove_edge(edge[0], edge[1], 0)
    try:
        g_complete.remove_edge(edge[1], edge[0], 0)
    except nx.NetworkXError:
        pass
    g_ego = nx.ego_graph(g_complete, direction, radius=neighbours, undirected=True)
    ego_sps = nx.shortest_path(g_ego, source=direction, weight="length")
    edges = set()
    for t, nodes in ego_sps.items():
        u = t
        for v in nodes:
            edges.add((u, v, 0))
            u = v
    g_reduced = g.edge_subgraph(edges)
    return list(g_reduced.edges()), g_reduced


def get_syn_edge_corridor_average(
        potential_corridor_edges_fg : list | np.ndarray,
        corridor_edges_fg : list | np.ndarray,
        util_so_cross_syn_fg : pd.DataFrame, 
        edge_mapping_fg2bpn : dict, 
        corridor_len : int = 20,
        edge_lengths_fg : list | np.ndarray | None = None
) -> tuple[tuple[int], int]:
    """

    Parameters
    ----------
    potential_corridor_edges_fg : list | np.ndarray
    corridor_edges_fg : list | np.ndarray,
    util_so_cross_syn_fg : pd.DataFrame,
    edge_mapping_fg2bpn : dict,
    corridor_len : int = 20
    edge_lengths_fg : list | np.ndarray | None = None

    Returns
    -------

    """
    if edge_lengths_fg is None:
        potential_corridor_edges_lengths_fg = np.ones_like(potential_corridor_edges_fg)
    else:
        potential_corridor_edges_lengths_fg = [edge_lengths_fg[e] for e in potential_corridor_edges_fg]
    potential_corridor_edges_avg_cross_syn = util_so_cross_syn_fg.loc[potential_corridor_edges_fg, corridor_edges_fg].mean(axis=1).div(potential_corridor_edges_lengths_fg).nlargest(2 * corridor_len, keep='all')
    if potential_corridor_edges_avg_cross_syn.max() >= 0.0:
        try:
            new_corridor_edge_fg = np.setdiff1d(potential_corridor_edges_avg_cross_syn.index.to_list(), corridor_edges_fg, assume_unique=True).tolist()[0]
            new_corridor_edge_bpn = edge_mapping_fg2bpn[new_corridor_edge_fg + 1]
        except IndexError:
            new_corridor_edge_fg = -1
            new_corridor_edge_bpn = (-1, -1)
    else:
        new_corridor_edge_fg = -1
        new_corridor_edge_bpn = (-1, -1)
    return new_corridor_edge_bpn, new_corridor_edge_fg


def get_total_util_edge_corridor_average(
        potential_corridor_edges_fg : list | np.ndarray,
        corridor_edges_fg : list | np.ndarray, 
        util_fo_fg : pd.DataFrame,
        util_so_self_syn_fg : pd.DataFrame,
        util_so_cross_syn_fg : pd.DataFrame,
        edge_mapping_fg2bpn: dict,
        corridor_len : int = 20,
        edge_lengths_fg : list | None = None
) -> tuple[tuple[int], int]:
    """

    Parameters
    ----------
    potential_corridor_edges_fg : list | np.ndarray
    corridor_edges_fg : list | np.ndarray,
    util_fo_fg : pd.DataFrame
    util_so_self_syn_fg : pd.DataFrame
    util_so_cross_syn_fg : pd.DataFrame
    edge_mapping_fg2bpn: dict
    corridor_len : int = 20
    edge_lengths_fg : list | None = None

    Returns
    -------

    """
    if edge_lengths_fg is None:
        potential_corridor_edges_lengths_fg = np.ones_like(potential_corridor_edges_fg)
    else:
        potential_corridor_edges_lengths_fg = [edge_lengths_fg[e] for e in potential_corridor_edges_fg]
    potential_corridor_edges_util_fg = util_fo_fg.loc[potential_corridor_edges_fg] + util_so_self_syn_fg.loc[potential_corridor_edges_fg] + pd.DataFrame(2 * util_so_cross_syn_fg.loc[potential_corridor_edges_fg, corridor_edges_fg].sum(axis=1))
    potential_corridor_edges_avg_cross_syn = potential_corridor_edges_util_fg[0].div(potential_corridor_edges_lengths_fg).nlargest(2*corridor_len, keep='all')
    if potential_corridor_edges_avg_cross_syn.max() >= 0.0:
        try:
            new_corridor_edge_fg = np.setdiff1d(
                potential_corridor_edges_avg_cross_syn.index.to_list(),
                corridor_edges_fg,
                assume_unique=True).tolist()[0]
            new_corridor_edge_bpn = edge_mapping_fg2bpn[new_corridor_edge_fg + 1]
        except IndexError:
            new_corridor_edge_fg = -1
            new_corridor_edge_bpn = (-1, -1)
    else:
        new_corridor_edge_fg = -1
        new_corridor_edge_bpn = (-1, -1)
    return new_corridor_edge_bpn, new_corridor_edge_fg


def global_synergy_corridor(
        corridor_length : int,
        start_edges_fg : list | np.ndarray,
        util_so_cross_syn_fg : pd.DataFrame,
        edge_mapping_fg2bpn : dict,
        edge_mapping_bpn2fg : dict,
        edge_lengths_fg : list | None = None,
        exinf : list | None = None,
) -> tuple[list, list]:
    """

    Parameters
    ----------
    corridor_length : int
    start_edges_fg : list | np.ndarray
    util_so_cross_syn_fg : pd.DataFrame
    edge_mapping_fg2bpn : dict
    edge_mapping_bpn2fg : dict
    edge_lengths_fg : list | None = None
    exinf : list | None = None

    Returns
    -------

    """
    if exinf is None:
        corridor_bpn = list()
        corridor_fg = list()
    else:
        corridor_bpn = [e for e in exinf]
        corridor_fg = [edge_mapping_bpn2fg[e]-1 for e in exinf]

    start_edges_bpn = [edge_mapping_fg2bpn[start_edge_fg + 1] for start_edge_fg in start_edges_fg]
    corridor_fg += start_edges_fg
    corridor_bpn += start_edges_bpn

    pot_corr_edges_fg = list(range(max(edge_mapping_fg2bpn.keys())))
    for i in range(corridor_length):
        new_corridor_edge_bpn, new_corridor_edge_fg = get_syn_edge_corridor_average(pot_corr_edges_fg, corridor_fg, util_so_cross_syn_fg, edge_mapping_fg2bpn, corridor_len=corridor_length+len(corridor_bpn), edge_lengths_fg=edge_lengths_fg)
        if new_corridor_edge_fg == -1:
            break
        corridor_fg.append(new_corridor_edge_fg)
        corridor_bpn.append(new_corridor_edge_bpn)

    return corridor_bpn, corridor_fg


def global_utility_corridor(
        corridor_length : int,
        start_edges_fg : list | np.ndarray,
        util_fo_fg : pd.DataFrame,
        util_so_self_syn_fg : pd.DataFrame,
        util_so_cross_syn_fg : pd.DataFrame,
        edge_mapping_fg2bpn : dict,
        edge_mapping_bpn2fg : dict,
        edge_lengths_fg : list | None = None,
        exinf : list | None = None,
) -> tuple[list, list]:
    """

    Parameters
    ----------
    corridor_length : int
    start_edges_fg : list | np.ndarray
    util_fo_fg : pd.DataFrame
    util_so_self_syn_fg : pd.DataFrame
    util_so_cross_syn_fg : pd.DataFrame
    edge_mapping_fg2bpn : dict
    edge_mapping_bpn2fg : dict
    edge_lengths_fg : list | None = None
    exinf : list | None = None

    Returns
    -------

    """
    if exinf is None:
        corridor_bpn = list()
        corridor_fg = list()
    else:
        corridor_bpn = [e for e in exinf]
        corridor_fg = [edge_mapping_bpn2fg[e] - 1 for e in exinf]

    start_edges_bpn = [edge_mapping_fg2bpn[start_edge_fg + 1] for start_edge_fg in start_edges_fg]
    corridor_fg += start_edges_fg
    corridor_bpn += start_edges_bpn

    pot_corr_edges_fg = list(range(max(edge_mapping_fg2bpn.keys())))
    for i in range(corridor_length):
        new_corridor_edge_bpn, new_corridor_edge_fg = get_total_util_edge_corridor_average(pot_corr_edges_fg, corridor_fg, util_fo_fg, util_so_self_syn_fg, util_so_cross_syn_fg, edge_mapping_fg2bpn, corridor_len=corridor_length+len(corridor_bpn), edge_lengths_fg=edge_lengths_fg)
        if new_corridor_edge_fg == -1:
            break
        corridor_fg.append(new_corridor_edge_fg)
        corridor_bpn.append(new_corridor_edge_bpn)

    return corridor_bpn, corridor_fg


def directed_synergy_corridor(
        corridor_length : int,
        start_edge_fg : int,
        search_distance : int,
        g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
        util_so_cross_syn_fg : pd.DataFrame,
        edge_mapping_fg2bpn : dict,
        edge_mapping_bpn2fg : dict,
        edge_lengths_fg : list | None = None,
        exinf : list | None = None,
) -> tuple[list, list]:
    """

    Parameters
    ----------
    corridor_length : int
    start_edge_fg : int
    search_distance : int
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
    util_so_cross_syn_fg : pd.DataFrame
    edge_mapping_fg2bpn : dict
    edge_mapping_bpn2fg : dict
    edge_lengths_fg : list | None = None
    exinf : list | None = None

    Returns
    -------

    """
    if exinf is None:
        corridor_bpn = list()
        corridor_fg = list()
    else:
        corridor_bpn = [e for e in exinf]
        corridor_fg = [edge_mapping_bpn2fg[e] - 1 for e in exinf]

    start_edge_bpn = edge_mapping_fg2bpn[start_edge_fg + 1]
    corridor_fg.append(start_edge_fg)
    corridor_bpn.append(start_edge_bpn)

    added_corr_edge_bpn_right = start_edge_bpn
    path_direction_right = start_edge_bpn[0]

    added_corr_edge_bpn_left = start_edge_bpn
    path_direction_left = start_edge_bpn[1]

    pot_corr_edges_cache_bpn_right = []
    pot_corr_edges_cache_bpn_left = []

    dead_end_right = False
    dead_end_left = False

    for i in range(corridor_length):
        if not dead_end_right:
            if len(pot_corr_edges_cache_bpn_right) == 0:
                pot_corr_edges_bpn_right, g_right = n_neighbour_edges_directed(added_corr_edge_bpn_right, path_direction_right, search_distance, g)
            else:
                pot_corr_edges_bpn_right = pot_corr_edges_cache_bpn_right
            pot_corr_edges_fg_right = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_right]
        else:
            pot_corr_edges_bpn_right = []
            pot_corr_edges_fg_right = []

        if not dead_end_left:
            if len(pot_corr_edges_cache_bpn_left) == 0:
                pot_corr_edges_bpn_left, g_left = n_neighbour_edges_directed(added_corr_edge_bpn_left, path_direction_left, search_distance, g)
            else:
                pot_corr_edges_bpn_left = pot_corr_edges_cache_bpn_left
            pot_corr_edges_fg_left = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_left]

        else:
            print("Reached dead end on both sides. Aborting search.")
            break

        pot_corr_edges_fg = pot_corr_edges_fg_right + pot_corr_edges_fg_left
        new_corr_edge_bpn, new_corr_edge_fg = get_syn_edge_corridor_average(pot_corr_edges_fg, corridor_fg, util_so_cross_syn_fg, edge_mapping_fg2bpn, corridor_length, edge_lengths_fg=edge_lengths_fg)

        if new_corr_edge_fg == -1:
            print("Reached dead end on both sides. Aborting search.")
            break
        else:
            corridor_fg.append(new_corr_edge_fg)
            corridor_bpn.append(new_corr_edge_bpn)

            if new_corr_edge_bpn in pot_corr_edges_bpn_right:
                added_corr_edge_bpn_right = new_corr_edge_bpn
                path_direction_right = get_direction(g_right, new_corr_edge_bpn, path_direction_right)
                if path_direction_right == -1:
                    print("Reached dead end on the right. Aborting search to the right.")
                    dead_end_right = True
                pot_corr_edges_cache_bpn_right = []
                pot_corr_edges_cache_bpn_left = pot_corr_edges_bpn_left
            else:
                added_corr_edge_bpn_left = new_corr_edge_bpn
                path_direction_left = get_direction(g_left, new_corr_edge_bpn, path_direction_left)
                if path_direction_left == -1:
                    print("Reached dead end on the left. Aborting search to the left.")
                    dead_end_left = True
                pot_corr_edges_cache_bpn_right = pot_corr_edges_bpn_right
                pot_corr_edges_cache_bpn_left = []

    return corridor_bpn, corridor_fg


def directed_utility_corridor(
        corridor_length : int,
        start_edge_fg : int,
        search_distance : int,
        g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
        util_fo_fg : pd.DataFrame,
        util_so_self_syn_fg : pd.DataFrame,
        util_so_cross_syn_fg : pd.DataFrame,
        edge_mapping_fg2bpn : dict,
        edge_mapping_bpn2fg : dict,
        edge_lengths_fg : list | None = None,
        exinf: list | None = None,
) -> tuple[list, list]:
    """

    Parameters
    ----------
    corridor_length : int
    start_edge_fg : int
    search_distance : int
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
    util_fo_fg : pd.DataFrame
    util_so_self_syn_fg : pd.DataFrame
    util_so_cross_syn_fg : pd.DataFrame
    edge_mapping_fg2bpn : dict
    edge_mapping_bpn2fg : dict
    edge_lengths_fg : list | None = None
    exinf: list | None = None

    Returns
    -------

    """
    if exinf is None:
        corridor_bpn = list()
        corridor_fg = list()
    else:
        corridor_bpn = [e for e in exinf]
        corridor_fg = [edge_mapping_bpn2fg[e] - 1 for e in exinf]

    start_edge_bpn = edge_mapping_fg2bpn[start_edge_fg + 1]
    corridor_fg.append(start_edge_fg)
    corridor_bpn.append(start_edge_bpn)

    added_corr_edge_bpn_right = start_edge_bpn
    path_direction_right = start_edge_bpn[0]

    added_corr_edge_bpn_left = start_edge_bpn
    path_direction_left = start_edge_bpn[1]

    pot_corr_edges_cache_bpn_right = []
    pot_corr_edges_cache_bpn_left = []

    dead_end_right = False
    dead_end_left = False

    for i in range(corridor_length):
        if not dead_end_right:
            if len(pot_corr_edges_cache_bpn_right) == 0:
                pot_corr_edges_bpn_right, g_right = n_neighbour_edges_directed(added_corr_edge_bpn_right, path_direction_right, search_distance, g)
            else:
                pot_corr_edges_bpn_right = pot_corr_edges_cache_bpn_right
            pot_corr_edges_fg_right = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_right]
        else:
            pot_corr_edges_bpn_right = []
            pot_corr_edges_fg_right = []

        if not dead_end_left:
            if len(pot_corr_edges_cache_bpn_left) == 0:
                pot_corr_edges_bpn_left, g_left = n_neighbour_edges_directed(added_corr_edge_bpn_left, path_direction_left, search_distance, g)
            else:
                pot_corr_edges_bpn_left = pot_corr_edges_cache_bpn_left
            pot_corr_edges_fg_left = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_left]

        else:
            print("Reached dead end on both sides. Aborting search.")
            break

        pot_corr_edges_fg = pot_corr_edges_fg_right + pot_corr_edges_fg_left
        new_corr_edge_bpn, new_corr_edge_fg = get_total_util_edge_corridor_average(pot_corr_edges_fg, corridor_fg, util_fo_fg, util_so_self_syn_fg, util_so_cross_syn_fg, edge_mapping_fg2bpn, corridor_len=corridor_length, edge_lengths_fg=edge_lengths_fg)

        if new_corr_edge_fg == -1:
            print("Reached dead end on both sides. Aborting search.")
            break
        else:
            corridor_fg.append(new_corr_edge_fg)
            corridor_bpn.append(new_corr_edge_bpn)

            if new_corr_edge_bpn in pot_corr_edges_bpn_right:
                added_corr_edge_bpn_right = new_corr_edge_bpn
                path_direction_right = get_direction(g_right, new_corr_edge_bpn, path_direction_right)
                if path_direction_right == -1:
                    print("Reached dead end on the right. Aborting search to the right.")
                    dead_end_right = True
                pot_corr_edges_cache_bpn_right = []
                pot_corr_edges_cache_bpn_left = pot_corr_edges_bpn_left
            else:
                added_corr_edge_bpn_left = new_corr_edge_bpn
                path_direction_left = get_direction(g_left, new_corr_edge_bpn, path_direction_left)
                if path_direction_left == -1:
                    print("Reached dead end on the left. Aborting search to the left.")
                    dead_end_left = True
                pot_corr_edges_cache_bpn_right = pot_corr_edges_bpn_right
                pot_corr_edges_cache_bpn_left = []

    return corridor_bpn, corridor_fg


def sp_tree_synergy_corridor(
        corridor_length : int,
        start_edge_fg : int,
        search_distance : int,
        g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
        synergy_matrix : pd.DataFrame,
        edge_mapping_fg2bpn : dict,
        edge_mapping_bpn2fg : dict,
        edge_lengths_fg : list | None = None,
        exinf : list | None = None,
) -> tuple[list, list]:
    """

    Parameters
    ----------
    corridor_length : int
    start_edge_fg : int
    search_distance : int
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
    synergy_matrix : pd.DataFrame
    edge_mapping_fg2bpn : dict
    edge_mapping_bpn2fg : dict
    edge_lengths_fg : list | None = None
    exinf : list | None = None

    Returns
    -------

    """
    if exinf is None:
        corridor_bpn = list()
        corridor_fg = list()
    else:
        corridor_bpn = [e for e in exinf]
        corridor_fg = [edge_mapping_bpn2fg[e] - 1 for e in exinf]

    start_edge_bpn = edge_mapping_fg2bpn[start_edge_fg + 1]
    corridor_fg.append(start_edge_fg)
    corridor_bpn.append(start_edge_bpn)

    added_corr_edge_bpn_right = start_edge_bpn
    path_direction_right = start_edge_bpn[0]

    added_corr_edge_bpn_left = start_edge_bpn
    path_direction_left = start_edge_bpn[1]

    pot_corr_edges_cache_bpn_right = []
    pot_corr_edges_cache_bpn_left = []

    dead_end_right = False
    dead_end_left = False

    for i in range(corridor_length):
        if not dead_end_right or not dead_end_left:
            if not dead_end_right:
                if len(pot_corr_edges_cache_bpn_right) == 0:
                    pot_corr_edges_bpn_right, g_right = n_neighbour_edges_sp_tree(added_corr_edge_bpn_right, path_direction_right, search_distance, g)
                else:
                    pot_corr_edges_bpn_right = pot_corr_edges_cache_bpn_right
                pot_corr_edges_fg_right = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_right]
            else:
                pot_corr_edges_bpn_right = []
                pot_corr_edges_fg_right = []

            if not dead_end_left:
                if len(pot_corr_edges_cache_bpn_left) == 0:
                    pot_corr_edges_bpn_left, g_left = n_neighbour_edges_sp_tree(added_corr_edge_bpn_left, path_direction_left, search_distance, g)
                else:
                    pot_corr_edges_bpn_left = pot_corr_edges_cache_bpn_left
                pot_corr_edges_fg_left = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_left]
            else:
                pot_corr_edges_bpn_left = []
                pot_corr_edges_fg_left = []
        else:
            print("Reached dead end on both sides. Aborting search.")
            break

        pot_corr_edges_fg = pot_corr_edges_fg_right + pot_corr_edges_fg_left
        new_corr_edge_bpn, new_corr_edge_fg = get_syn_edge_corridor_average(pot_corr_edges_fg, corridor_fg, synergy_matrix, edge_mapping_fg2bpn, corridor_length, edge_lengths_fg=edge_lengths_fg)

        if new_corr_edge_fg == -1:
            print("Reached dead end on both sides. Aborting search.")
            break
        else:
            corridor_fg.append(new_corr_edge_fg)
            corridor_bpn.append(new_corr_edge_bpn)

            if new_corr_edge_bpn in pot_corr_edges_bpn_right:
                added_corr_edge_bpn_right = new_corr_edge_bpn
                path_direction_right = get_direction(g_right, new_corr_edge_bpn, path_direction_right)
                if path_direction_right == -1:
                    print("Reached dead end on the right. Aborting search to the right.")
                    dead_end_right = True
                pot_corr_edges_cache_bpn_right = []
                pot_corr_edges_cache_bpn_left = pot_corr_edges_bpn_left
            else:
                added_corr_edge_bpn_left = new_corr_edge_bpn
                path_direction_left = get_direction(g_left, new_corr_edge_bpn, path_direction_left)
                if path_direction_left == -1:
                    print("Reached dead end on the left. Aborting search to the left.")
                    dead_end_left = True
                pot_corr_edges_cache_bpn_right = pot_corr_edges_bpn_right
                pot_corr_edges_cache_bpn_left = []

    return corridor_bpn, corridor_fg


def sp_tree_utility_corridor(
        corridor_length : int,
        start_edge_fg : int,
        search_distance : int,
        g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
        util_fo_fg : pd.DataFrame,
        util_so_self_syn_fg : pd.DataFrame,
        util_so_cross_syn_fg : pd.DataFrame,
        edge_mapping_fg2bpn : dict,
        edge_mapping_bpn2fg : dict,
        edge_lengths_fg : list | None = None,
        exinf : list | None = None,
) -> tuple[list, list]:
    """

    Parameters
    ----------
    corridor_length : int
    start_edge_fg : int
    search_distance : int
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
    util_fo_fg : pd.DataFrame
    util_so_self_syn_fg : pd.DataFrame
    util_so_cross_syn_fg : pd.DataFrame
    edge_mapping_fg2bpn : dict
    edge_mapping_bpn2fg : dict
    edge_lengths_fg : list | None = None
    exinf : list | None = None

    Returns
    -------

    """
    if exinf is None:
        corridor_bpn = list()
        corridor_fg = list()
    else:
        corridor_bpn = [e for e in exinf]
        corridor_fg = [edge_mapping_bpn2fg[e] - 1 for e in exinf]

    start_edge_bpn = edge_mapping_fg2bpn[start_edge_fg + 1]
    corridor_fg.append(start_edge_fg)
    corridor_bpn.append(start_edge_bpn)

    added_corr_edge_bpn_right = start_edge_bpn
    path_direction_right = start_edge_bpn[0]

    added_corr_edge_bpn_left = start_edge_bpn
    path_direction_left = start_edge_bpn[1]

    pot_corr_edges_cache_bpn_right = []
    pot_corr_edges_cache_bpn_left = []

    dead_end_right = False
    dead_end_left = False

    for i in range(corridor_length):
        if not dead_end_right:
            if len(pot_corr_edges_cache_bpn_right) == 0:
                pot_corr_edges_bpn_right, g_right = n_neighbour_edges_sp_tree(added_corr_edge_bpn_right, path_direction_right, search_distance, g)
            else:
                pot_corr_edges_bpn_right = pot_corr_edges_cache_bpn_right
            pot_corr_edges_fg_right = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_right]
        else:
            pot_corr_edges_bpn_right = []
            pot_corr_edges_fg_right = []

        if not dead_end_left:
            if len(pot_corr_edges_cache_bpn_left) == 0:
                pot_corr_edges_bpn_left, g_left = n_neighbour_edges_sp_tree(added_corr_edge_bpn_left, path_direction_left, search_distance, g)
            else:
                pot_corr_edges_bpn_left = pot_corr_edges_cache_bpn_left
            pot_corr_edges_fg_left = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_left]

        else:
            print("Reached dead end on both sides. Aborting search.")
            break

        pot_corr_edges_fg = pot_corr_edges_fg_right + pot_corr_edges_fg_left
        new_corr_edge_bpn, new_corr_edge_fg = get_total_util_edge_corridor_average(pot_corr_edges_fg, corridor_fg, util_fo_fg, util_so_self_syn_fg, util_so_cross_syn_fg, edge_mapping_fg2bpn, corridor_len=corridor_length, edge_lengths_fg=edge_lengths_fg)

        if new_corr_edge_fg == -1:
            print("Reached dead end on both sides. Aborting search.")
            break
        else:
            corridor_fg.append(new_corr_edge_fg)
            corridor_bpn.append(new_corr_edge_bpn)

            if new_corr_edge_bpn in pot_corr_edges_bpn_right:
                added_corr_edge_bpn_right = new_corr_edge_bpn
                path_direction_right = get_direction(g_right, new_corr_edge_bpn, path_direction_right)
                if path_direction_right == -1:
                    print("Reached dead end on the right. Aborting search to the right.")
                    dead_end_right = True
                pot_corr_edges_cache_bpn_right = []
                pot_corr_edges_cache_bpn_left = pot_corr_edges_bpn_left
            else:
                added_corr_edge_bpn_left = new_corr_edge_bpn
                path_direction_left = get_direction(g_left, new_corr_edge_bpn, path_direction_left)
                if path_direction_left == -1:
                    print("Reached dead end on the left. Aborting search to the left.")
                    dead_end_left = True
                pot_corr_edges_cache_bpn_right = pot_corr_edges_bpn_right
                pot_corr_edges_cache_bpn_left = []

    return corridor_bpn, corridor_fg


def network_utility_change_est(
        corridor_edges_bpn : list | np.ndarray,
        util_fo_bpn : dict,
        util_so_self_syn_bpn : dict,
        util_so_cross_syn_fg : pd.DataFrame,
        e_mapping_bpn2fg : dict,
) -> tuple[float, float, float, float]:
    """ Calculates the estimated utility change for the given derivatives.

    Parameters
    ----------
    corridor_edges_bpn : list | np.ndarray
    util_fo_bpn : dict
    util_so_self_syn_bpn : dict
    util_so_cross_syn_fg : pd.DataFrame
    e_mapping_bpn2fg : dict

    Returns
    -------
    tuple[float, float, float, float]
    """
    corridor_edges_fg = [e_mapping_bpn2fg[e]-1 for e in corridor_edges_bpn]
    util_so_cross_syn_fg_summed = util_so_cross_syn_fg[corridor_edges_fg].loc[corridor_edges_fg].sum(axis=1)
    util_so_cross_syn_bpn_summed = {e: util_so_cross_syn_fg_summed[e_mapping_bpn2fg[e]-1] for e in corridor_edges_bpn}

    nw_utility_fo = sum(util_fo_bpn.get(e, 0.0) for e in corridor_edges_bpn)
    nw_utility_so_self_syn = sum(util_so_self_syn_bpn.get(e, 0.0)for e in corridor_edges_bpn)
    nw_utility_so_cross_syn = sum(util_so_cross_syn_bpn_summed.get(e, 0.0) for e in corridor_edges_bpn)
    nw_utility = sum(util_fo_bpn.get(e, 0.0) + util_so_self_syn_bpn.get(e, 0.0) + util_so_cross_syn_bpn_summed.get(e, 0.0) for e in corridor_edges_bpn)

    return nw_utility, nw_utility_fo, nw_utility_so_self_syn, nw_utility_so_cross_syn


def get_crit_edges(flow_dict_base: dict, flow_dict_now: dict) -> list:
    crit_edges = []
    for e, e_flow_base in flow_dict_base.items():
        e_flow_now = flow_dict_now.get(e, 0.0)
        if e_flow_base == 1.0:
            if e_flow_now != 1.0:
                crit_edges.append(e)
        if e_flow_now == 1.0:
            if e_flow_base != 1.0:
                crit_edges.append(e)
        if e_flow_base == 0.0:
            if e_flow_now > 0.0:
                crit_edges.append(e)
        if e_flow_base > 0.0:
            if e_flow_now == 0.0:
                crit_edges.append(e)
    return crit_edges


def get_polygon_from_json(path_to_json: str) -> Polygon:
    """Reads json with single polygon. json can be created at http://geojson.io/.

    Parameters
    ----------
    path_to_json : str
        file path to json.

    Returns
    -------
    Polygon

    """
    with open(path_to_json) as j_file:
        data = json.load(j_file)
    coordinates = data["features"][0]["geometry"]["coordinates"][0]
    coordinates = [(item[0], item[1]) for item in coordinates]
    polygon = Polygon(coordinates)
    return polygon


def load_json(file_path: str) -> dict:
    """Loads and returns json dictionary from give path.

    Parameters
    ----------
    file_path : str
        File path to json.

    Returns
    -------
    dict
    """
    with open(file_path) as json_file:
        data = json.load(json_file)
    return data


def load_demand(file_path: str) -> dict:
    """Loads and returns demand dictionary from give path.

    Parameters
    ----------
    file_path : str
        File path to data.

    Returns
    -------
    dict
    """
    demand = load_json(file_path)
    demand = {literal_eval(k): v["1"] for k, v in demand.items()}
    return demand


def load_edge_data(file_path: str) -> dict:
    """Loads and returns edge data from give path.

    Parameters
    ----------
     file_path : str
        File path to data.

    Returns
    -------
    dict
    """
    edge_data = load_json(file_path)
    return {literal_eval(k): v for k, v in edge_data.items()}


def load_edge_mapping(file_path: str) -> tuple[dict, dict]:
    """Loads and returns edge mapping from give path.

    Parameters
    ----------
    file_path : str
        File path to data.

    Returns
    -------
    tuple[dict, dict]
    """
    e_mapping = load_json(file_path)
    fg_to_bpn = {literal_eval(k): tuple(v) for k, v in e_mapping.items()}
    bpn_to_fg = {v: k for k, v in fg_to_bpn.items()}
    return bpn_to_fg, fg_to_bpn