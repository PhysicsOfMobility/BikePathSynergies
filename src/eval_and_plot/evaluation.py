import json

import numpy as np
import networkx as nx
import pandas as pd

from ast import literal_eval
from copy import deepcopy
from shapely.geometry import Polygon


def n_largest_values(df: pd.DataFrame, n: int) -> pd.Series:
    """
    Get the `n` largest values in the given DataFrame `df` returned as a Series.

    The result is indexed by a MultiIndex of ``(row_index, column_index)``
    positional tuples identifying where each value was found, sorted in
    descending order, rounded to 5 decimals and de-duplicated.

    Parameters
    ----------
    df : pd.DataFrame
        Data frame to calculate the n largest values of.
    n : int
        Number of largest values to calculate.

    Returns
    -------
    pd.Series
        The largest values, indexed by a ``(row, column)`` MultiIndex,
        sorted in descending order.
    """
    flat_indices = np.argpartition(df.values.ravel(), -2 * n)[-2 * n :]
    row_idx, col_idx = np.unravel_index(flat_indices, df.values.shape)
    indices = list(zip(row_idx, col_idx))
    values = df.values[(row_idx, col_idx)]
    res_idx = pd.MultiIndex.from_tuples(indices)
    return pd.Series(values, index=res_idx).sort_values(ascending=False).round(5).drop_duplicates()


def n_smallest_values(df: pd.DataFrame, n: int) -> pd.Series:
    """
    Get the `n` smallest values in the given DataFrame `df` returned as a Series.

    The result is indexed by a MultiIndex of ``(row_index, column_index)``
    positional tuples identifying where each value was found, sorted in
    ascending order, rounded to 5 decimals and de-duplicated.

    Parameters
    ----------
    df : pd.DataFrame
        Data frame to calculate the n smallest values of.
    n : int
        Number of smallest values to calculate.

    Returns
    -------
    pd.Series
        The smallest values, indexed by a ``(row, column)`` MultiIndex,
        sorted in ascending order.
    """
    flat_indices = np.argpartition(df.values.ravel(), 2 * n)[: 2 * n]
    row_idx, col_idx = np.unravel_index(flat_indices, df.values.shape)
    indices = list(zip(row_idx, col_idx))
    values = df.values[(row_idx, col_idx)]
    res_idx = pd.MultiIndex.from_tuples(indices)
    return pd.Series(values, index=res_idx).sort_values(ascending=True).round(5).drop_duplicates()


def get_direction(
    g_ego: nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
    edge: tuple[int],
    direction_before: int,
) -> int:
    """Determine the node of `edge` that lies farthest from `direction_before`.

    Computes the shortest-path lengths (weighted by ``"length"``) from
    ``direction_before`` to the two endpoints of `edge` and returns the endpoint
    that is farthest away. This endpoint is used as the new search direction
    (i.e. the node from which the corridor keeps growing). If no path can be
    found, ``-1`` is returned to signal a dead end.

    Parameters
    ----------
    g_ego : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
        Ego graph to calculate the direction in.
    edge : tuple[int]
        Edge (as a ``(u, v)`` node pair edge) whose endpoints are evaluated.
    direction_before : int
        Node from which shortest-path distances are measured (the current
        search direction).

    Returns
    -------
    int
        The endpoint node of `edge` that is farthest from `direction_before`,
        or ``-1`` if no path exists (dead end).
    """
    sps_len = {
        k: v
        for k, v in nx.shortest_path(g_ego, source=direction_before, weight="length").items()
        if k in edge
    }
    try:
        direction = max(sps_len, key=sps_len.get)
    except ValueError:
        direction = -1
    return direction


def n_neighbour_edges_directed(
    edge: tuple[int],
    direction: int,
    neighbours: int,
    g: nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
):
    """Collect edges within `neighbours` hops of `direction`, excluding `edge`.

    Builds a copy of `g` with `edge` (and its reverse, if present) removed, then
    extracts the ego graph around `direction` up to a radius of `neighbours`.
    This yields the set of candidate edges reachable from the current search
    direction without traversing the edge just added to the corridor.

    Parameters
    ----------
    edge : tuple[int]
        Edge (as a ``(u, v)`` node pair edge) to remove before searching, so the
        corridor does not fold back on itself.
    direction : int
        Node at the center of the ego graph (the current search direction).
    neighbours : int
        Radius (in hops) of the ego graph, i.e. how far to search for
        candidate edges.
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
        Graph to search in.

    Returns
    -------
    tuple[list, nx.Graph]
        A tuple of ``(edges, g_reduced)`` where ``edges`` is the list of
        candidate edges as ``(u, v)`` node pair edges and ``g_reduced`` is the ego
        subgraph they were taken from.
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
    edge: tuple[int],
    direction: int,
    neighbours: int,
    g: nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
):
    """Collect edges of the shortest-path tree rooted at `direction`.

    Builds a copy of `g` with `edge` (and its reverse, if present) removed,
    extracts the ego graph around `direction` up to a radius of `neighbours`,
    and then keeps only the edges that lie on the shortest paths (weighted by
    ``"length"``) from `direction` to every reachable node. This restricts
    candidate edges to a tree structure rather than the full neighbourhood.

    Parameters
    ----------
    edge : tuple[int]
        Edge (as a ``(u, v)`` node pair edge) to remove before searching, so the
        corridor does not fold back on itself.
    direction : int
        Root node of the shortest-path tree (the current search direction).
    neighbours : int
        Radius (in hops) of the ego graph used to bound the search.
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
        Graph to search in.

    Returns
    -------
    tuple[list, nx.Graph]
        A tuple of ``(edges, g_reduced)`` where ``edges`` is the list of
        shortest-path-tree edges as ``(u, v)`` node pair edges and ``g_reduced`` is
        the corresponding edge-induced subgraph.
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
    potential_corridor_edges_fg: list | np.ndarray,
    corridor_edges_fg: list | np.ndarray,
    util_so_cross_syn_fg: pd.DataFrame,
    edge_mapping_fg2bpn: dict,
    edge_mapping_bpn2fg: dict,
    corridor_len: int = 20,
    edge_lengths_fg: list | np.ndarray | None = None,
    directed: bool = True,
) -> tuple[tuple[int], int]:
    """Select the next corridor edge with the highest average cross-synergy.

    For each candidate edge, the mean cross-synergy against all edges already in
    the corridor is computed (optionally normalised by edge length and, in the
    undirected case, augmented with the reverse-edge synergy). The best candidate
    not already part of the corridor is returned. If no positive-synergy
    candidate exists, a sentinel value is returned to signal termination.

    Parameters
    ----------
    potential_corridor_edges_fg : list | np.ndarray
        Candidate edges (flow graph ids) that may be added to the corridor.
    corridor_edges_fg : list | np.ndarray
        Edges (flow graph ids) already part of the corridor.
    util_so_cross_syn_fg : pd.DataFrame
        Second-order cross-synergy matrix indexed by flow graph edge ids.
    edge_mapping_fg2bpn : dict
        Mapping from flow graph edge id (1-based) to ``(u, v)`` node pair edge.
    edge_mapping_bpn2fg : dict
        Mapping from ``(u, v)`` node pair edge to flow graph edge id (1-based).
    corridor_len : int, default 20
        Target corridor length, used to size the candidate short-list.
    edge_lengths_fg : list | np.ndarray | None, optional
        Per-edge lengths (flow graph-indexed) used to normalise synergy. If ``None``,
        all edges are treated as unit length.
    directed : bool, default True
        Whether the corridor is directed. If ``False``, reverse edges are also
        considered and returned as pairs.

    Returns
    -------
    tuple[tuple[int], int]
        A tuple ``(new_corridor_edge_bpn, new_corridor_edge_fg)`` of the chosen
        edge in both representations. Returns ``((-1, -1), -1)`` if no suitable
        edge is found. In the undirected case each element is a list containing
        the forward and reverse edge.
    """
    if edge_lengths_fg is None:
        potential_corridor_edges_lengths_fg = np.ones_like(potential_corridor_edges_fg)
    else:
        potential_corridor_edges_lengths_fg = [
            edge_lengths_fg[e] for e in potential_corridor_edges_fg
            ]

    potential_corridor_edges_cross_syn_fg = util_so_cross_syn_fg.loc[
        potential_corridor_edges_fg, corridor_edges_fg
    ].sum(axis=1)
    if not directed:
        corridor_len *= 2
        rev_edges_fg = {
            e_fg: edge_mapping_bpn2fg[tuple(reversed(e_bpn))]
            for e_bpn, e_fg in edge_mapping_bpn2fg.items()
        }
        util_so_cross_syn_fg_rev = util_so_cross_syn_fg.rename(
            {k - 1: v - 1 for k, v in rev_edges_fg.items()}, axis="index"
        )
        potential_corridor_edges_cross_syn_fg += util_so_cross_syn_fg_rev.loc[
            potential_corridor_edges_fg, corridor_edges_fg
        ].sum(axis=1)

    potential_corridor_edges_avg_cross_syn = potential_corridor_edges_cross_syn_fg.div(
        potential_corridor_edges_lengths_fg
    ).nlargest(2 * corridor_len, keep="all")

    if potential_corridor_edges_avg_cross_syn.max() >= 0.0:
        try:
            new_corridor_edge_fg = np.setdiff1d(
                potential_corridor_edges_avg_cross_syn.index.to_list(),
                corridor_edges_fg,
                assume_unique=True,
            ).tolist()[0]
            new_corridor_edge_bpn = edge_mapping_fg2bpn[new_corridor_edge_fg + 1]
            if not directed:
                new_corridor_edge_bpn = [
                    new_corridor_edge_bpn,
                    tuple(reversed(new_corridor_edge_bpn)),
                ]
                new_corridor_edge_fg = [
                    new_corridor_edge_fg,
                    edge_mapping_bpn2fg[new_corridor_edge_bpn[1]] - 1,
                ]
        except IndexError:
            new_corridor_edge_fg = -1
            new_corridor_edge_bpn = (-1, -1)
    else:
        new_corridor_edge_fg = -1
        new_corridor_edge_bpn = (-1, -1)
    return new_corridor_edge_bpn, new_corridor_edge_fg


def get_total_util_edge_corridor_average(
    potential_corridor_edges_fg: list | np.ndarray,
    corridor_edges_fg: list | np.ndarray,
    util_fo_fg: pd.DataFrame,
    util_so_self_syn_fg: pd.DataFrame,
    util_so_cross_syn_fg: pd.DataFrame,
    edge_mapping_fg2bpn: dict,
    edge_mapping_bpn2fg: dict,
    corridor_len: int = 20,
    edge_lengths_fg: list | None = None,
    directed: bool = True,
) -> tuple[tuple[int], int]:
    """Select the next corridor edge with the highest average total utility.

    For each candidate edge the total utility. The value is optionally normalised
    by edge length and, in the undirected case, augmented with the corresponding
    reverse-edge contributions. The best candidate not already in the corridor is
    returned, or a sentinel if none qualifies.

    Parameters
    ----------
    potential_corridor_edges_fg : list | np.ndarray
        Candidate edges (flow graph ids) that may be added to the corridor.
    corridor_edges_fg : list | np.ndarray
        Edges (flow graph ids) already part of the corridor.
    util_fo_fg : pd.DataFrame
        First-order utility values indexed by flow graph edge ids.
    util_so_self_syn_fg : pd.DataFrame
        Second-order self-synergy values indexed by flow graph edge ids.
    util_so_cross_syn_fg : pd.DataFrame
        Second-order cross-synergy matrix indexed by flow graph edge ids.
    edge_mapping_fg2bpn : dict
        Mapping from flow graph edge id (1-based) to ``(u, v)`` node pair edge.
    edge_mapping_bpn2fg : dict
        Mapping from ``(u, v)`` node pair edge to flow graph edge id (1-based).
    corridor_len : int, default 20
        Target corridor length, used to size the candidate short-list.
    edge_lengths_fg : list | None, optional
        Per-edge lengths (flow graph-indexed) used to normalise utility. If ``None``,
        all edges are treated as unit length.
    directed : bool, default True
        Whether the corridor is directed. If ``False``, reverse edges are also
        considered and returned as pairs.

    Returns
    -------
    tuple[tuple[int], int]
        A tuple ``(new_corridor_edge_bpn, new_corridor_edge_fg)`` of the chosen
        edge in both representations. Returns ``((-1, -1), -1)`` if no suitable
        edge is found. In the undirected case each element is a list containing
        the forward and reverse edge.
    """
    if edge_lengths_fg is None:
        potential_corridor_edges_lengths_fg = np.ones_like(potential_corridor_edges_fg)
    else:
        potential_corridor_edges_lengths_fg = [
                edge_lengths_fg[e] for e in potential_corridor_edges_fg
            ]

    potential_corridor_edges_util_fg = (
        util_fo_fg.loc[potential_corridor_edges_fg]
        + util_so_self_syn_fg.loc[potential_corridor_edges_fg]
        + pd.DataFrame(
            2 * util_so_cross_syn_fg.loc[potential_corridor_edges_fg, corridor_edges_fg].sum(axis=1)
        )
    )
    if not directed:
        corridor_len *= 2
        rev_edges_fg = {
            e_fg: edge_mapping_bpn2fg[tuple(reversed(e_bpn))]
            for e_bpn, e_fg in edge_mapping_bpn2fg.items()
        }
        util_fo_fg_rev = util_fo_fg.rename(
            {k - 1: v - 1 for k, v in rev_edges_fg.items()}, axis="index"
        )
        util_so_self_syn_fg_rev = util_so_self_syn_fg.rename(
            {k - 1: v - 1 for k, v in rev_edges_fg.items()}, axis="index"
        )
        util_so_cross_syn_fg_rev = util_so_cross_syn_fg.rename(
            {k - 1: v - 1 for k, v in rev_edges_fg.items()}, axis="index"
        )
        potential_corridor_edges_util_fg += (
            util_fo_fg_rev.loc[potential_corridor_edges_fg]
            + util_so_self_syn_fg_rev.loc[potential_corridor_edges_fg]
            + pd.DataFrame(
                2
                * util_so_cross_syn_fg_rev.loc[potential_corridor_edges_fg, corridor_edges_fg].sum(
                    axis=1
                )
            )
        )

    potential_corridor_edges_avg_util = (
        potential_corridor_edges_util_fg[0]
        .div(potential_corridor_edges_lengths_fg)
        .nlargest(2 * corridor_len, keep="all")
    )

    if potential_corridor_edges_avg_util.max() >= 0.0:
        try:
            new_corridor_edge_fg = np.setdiff1d(
                potential_corridor_edges_avg_util.index.to_list(),
                corridor_edges_fg,
                assume_unique=True,
            ).tolist()[0]
            new_corridor_edge_bpn = edge_mapping_fg2bpn[new_corridor_edge_fg + 1]
            if not directed:
                new_corridor_edge_bpn = [
                    new_corridor_edge_bpn,
                    tuple(reversed(new_corridor_edge_bpn)),
                ]
                new_corridor_edge_fg = [
                    new_corridor_edge_fg,
                    edge_mapping_bpn2fg[new_corridor_edge_bpn[1]] - 1,
                ]
        except IndexError:
            new_corridor_edge_fg = -1
            new_corridor_edge_bpn = (-1, -1)
    else:
        new_corridor_edge_fg = -1
        new_corridor_edge_bpn = (-1, -1)
    return new_corridor_edge_bpn, new_corridor_edge_fg


def global_synergy_corridor(
    corridor_length: int,
    start_edges_fg: list | np.ndarray,
    util_so_cross_syn_fg: pd.DataFrame,
    edge_mapping_fg2bpn: dict,
    edge_mapping_bpn2fg: dict,
    edge_lengths_fg: list | None = None,
    exinf: list | None = None,
    directed: bool = True,
) -> tuple[list, list]:
    """Grow a corridor globally by greedily maximising average cross-synergy.

    Starting from `start_edges_fg` (and any pre-existing infrastructure `exinf`),
    the corridor is extended one edge at a time. At each step every remaining
    edge in the network is a candidate, and the edge with the highest average
    cross-synergy relative to the current corridor is added. The process stops
    after `corridor_length` iterations or when no beneficial edge remains.

    Parameters
    ----------
    corridor_length : int
        Number of edges to add to the corridor.
    start_edges_fg : list | np.ndarray
        Seed edges (flow graph ids) from which the corridor grows.
    util_so_cross_syn_fg : pd.DataFrame
        Second-order cross-synergy matrix indexed by flow graph edge ids.
    edge_mapping_fg2bpn : dict
        Mapping from flow graph edge id (1-based) to ``(u, v)`` node pair edge.
    edge_mapping_bpn2fg : dict
        Mapping from ``(u, v)`` node pair edge to flow graph edge id (1-based).
    edge_lengths_fg : list | None, optional
        Per-edge lengths (flow graph-indexed) used to normalise synergy.
    exinf : list | None, optional
        Existing infrastructure edges (``bpn`` node pair edges) to seed the corridor.
    directed : bool, default True
        Whether the corridor is directed.

    Returns
    -------
    tuple[list, list]
        A tuple ``(corridor_bpn, corridor_fg)`` giving the corridor edges in the
        ``bpn`` (node-pair) and flow graph (integer-id) representations respectively.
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

    pot_corr_edges_fg = set(range(max(edge_mapping_fg2bpn.keys()))) - set(corridor_fg)
    for i in range(corridor_length):
        new_corridor_edge_bpn, new_corridor_edge_fg = get_syn_edge_corridor_average(
            list(pot_corr_edges_fg),
            corridor_fg,
            util_so_cross_syn_fg,
            edge_mapping_fg2bpn,
            edge_mapping_bpn2fg,
            corridor_len=corridor_length + len(corridor_bpn),
            edge_lengths_fg=edge_lengths_fg,
            directed=directed,
        )
        if new_corridor_edge_fg == -1:
            break
        if directed:
            pot_corr_edges_fg.remove(new_corridor_edge_fg)
            corridor_fg.append(new_corridor_edge_fg)
            corridor_bpn.append(new_corridor_edge_bpn)
        else:
            pot_corr_edges_fg = pot_corr_edges_fg - set(new_corridor_edge_fg)
            corridor_fg += new_corridor_edge_fg
            corridor_bpn += new_corridor_edge_bpn

    return corridor_bpn, corridor_fg


def global_utility_corridor(
    corridor_length: int,
    start_edges_fg: list | np.ndarray,
    util_fo_fg: pd.DataFrame,
    util_so_self_syn_fg: pd.DataFrame,
    util_so_cross_syn_fg: pd.DataFrame,
    edge_mapping_fg2bpn: dict,
    edge_mapping_bpn2fg: dict,
    edge_lengths_fg: list | None = None,
    exinf: list | None = None,
    directed: bool = True,
) -> tuple[list, list]:
    """Grow a corridor globally by greedily maximising average total utility.

    Starting from `start_edges_fg` (and any pre-existing infrastructure `exinf`),
    the corridor is extended one edge at a time. At each step every remaining
    edge in the network is a candidate, and the edge with the highest average
    total utility (first-order utility + self-synergy + cross-synergy) relative
    to the current corridor is added. The process stops after `corridor_length`
    iterations or when no beneficial edge remains.

    Parameters
    ----------
    corridor_length : int
        Number of edges to add to the corridor.
    start_edges_fg : list | np.ndarray
        Seed edges (flow graph ids) from which the corridor grows.
    util_fo_fg : pd.DataFrame
        First-order utility values indexed by flow graph edge ids.
    util_so_self_syn_fg : pd.DataFrame
        Second-order self-synergy values indexed by flow graph edge ids.
    util_so_cross_syn_fg : pd.DataFrame
        Second-order cross-synergy matrix indexed by flow graph edge ids.
    edge_mapping_fg2bpn : dict
        Mapping from flow graph edge id (1-based) to ``(u, v)`` node pair edge.
    edge_mapping_bpn2fg : dict
        Mapping from ``(u, v)`` node pair edge to flow graph edge id (1-based).
    edge_lengths_fg : list | None, optional
        Per-edge lengths (flow graph-indexed) used to normalise utility.
    exinf : list | None, optional
        Existing infrastructure edges (``bpn`` node pair edges) to seed the corridor.
    directed : bool, default True
        Whether the corridor is directed.

    Returns
    -------
    tuple[list, list]
        A tuple ``(corridor_bpn, corridor_fg)`` giving the corridor edges in the
        ``bpn`` (node-pair) and flow graph (integer-id) representations respectively.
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

    pot_corr_edges_fg = set(range(max(edge_mapping_fg2bpn.keys()))) - set(corridor_fg)
    for i in range(corridor_length):
        new_corridor_edge_bpn, new_corridor_edge_fg = get_total_util_edge_corridor_average(
            list(pot_corr_edges_fg),
            corridor_fg,
            util_fo_fg,
            util_so_self_syn_fg,
            util_so_cross_syn_fg,
            edge_mapping_fg2bpn,
            edge_mapping_bpn2fg,
            corridor_len=corridor_length + len(corridor_bpn),
            edge_lengths_fg=edge_lengths_fg,
            directed=directed,
        )
        if new_corridor_edge_fg == -1:
            break
        if directed:
            pot_corr_edges_fg.remove(new_corridor_edge_fg)
            corridor_fg.append(new_corridor_edge_fg)
            corridor_bpn.append(new_corridor_edge_bpn)
        else:
            pot_corr_edges_fg = pot_corr_edges_fg - set(new_corridor_edge_fg)
            corridor_fg += new_corridor_edge_fg
            corridor_bpn += new_corridor_edge_bpn

    return corridor_bpn, corridor_fg


def directed_synergy_corridor(
    corridor_length: int,
    start_edge_fg: int,
    search_distance: int,
    g: nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
    util_so_cross_syn_fg: pd.DataFrame,
    edge_mapping_fg2bpn: dict,
    edge_mapping_bpn2fg: dict,
    edge_lengths_fg: list | None = None,
    exinf: list | None = None,
) -> tuple[list, list]:
    """Grow a corridor from a single edge by cross-synergy, expanding both ways.

    Beginning at `start_edge_fg`, the corridor is extended simultaneously in two
    directions ("left" and "right"). At each iteration, candidate edges within
    `search_distance` hops of each current frontier are gathered via
    ``n_neighbour_edges_directed``, and the edge maximising average cross-synergy
    is added. The frontier and search direction on the chosen side are then
    advanced (via ``get_direction``). Search stops after `corridor_length`
    iterations or when both sides reach a dead end.

    Parameters
    ----------
    corridor_length : int
        Maximum number of edges to add to the corridor.
    start_edge_fg : int
        Seed edge (flow graph id) from which the corridor grows in both directions.
    search_distance : int
        Radius (in hops) used to gather candidate edges around each frontier.
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
        Graph the corridor is grown on.
    util_so_cross_syn_fg : pd.DataFrame
        Second-order cross-synergy matrix indexed by flow graph edge ids.
    edge_mapping_fg2bpn : dict
        Mapping from flow graph edge id (1-based) to ``(u, v)`` node pair edge.
    edge_mapping_bpn2fg : dict
        Mapping from ``(u, v)`` node pair edge to flow graph edge id (1-based).
    edge_lengths_fg : list | None, optional
        Per-edge lengths (flow graph-indexed) used to normalise synergy.
    exinf : list | None, optional
        Existing infrastructure edges (``bpn`` node pair edges) to seed the corridor.

    Returns
    -------
    tuple[list, list]
        A tuple ``(corridor_bpn, corridor_fg)`` giving the corridor edges in the
        ``bpn`` (node-pair) and flow graph (integer-id) representations respectively.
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
                pot_corr_edges_bpn_right, g_right = n_neighbour_edges_directed(
                    added_corr_edge_bpn_right, path_direction_right, search_distance, g
                )
            else:
                pot_corr_edges_bpn_right = pot_corr_edges_cache_bpn_right
            pot_corr_edges_fg_right = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_right]
        else:
            pot_corr_edges_bpn_right = []
            pot_corr_edges_fg_right = []

        if not dead_end_left:
            if len(pot_corr_edges_cache_bpn_left) == 0:
                pot_corr_edges_bpn_left, g_left = n_neighbour_edges_directed(
                    added_corr_edge_bpn_left, path_direction_left, search_distance, g
                )
            else:
                pot_corr_edges_bpn_left = pot_corr_edges_cache_bpn_left
            pot_corr_edges_fg_left = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_left]

        else:
            print("Reached dead end on both sides. Aborting search.")
            break

        pot_corr_edges_fg = pot_corr_edges_fg_right + pot_corr_edges_fg_left
        new_corr_edge_bpn, new_corr_edge_fg = get_syn_edge_corridor_average(
            pot_corr_edges_fg,
            corridor_fg,
            util_so_cross_syn_fg,
            edge_mapping_fg2bpn,
            edge_mapping_bpn2fg,
            corridor_len=corridor_length,
            edge_lengths_fg=edge_lengths_fg,
        )

        if new_corr_edge_fg == -1:
            print("Reached dead end on both sides. Aborting search.")
            break
        else:
            corridor_fg.append(new_corr_edge_fg)
            corridor_bpn.append(new_corr_edge_bpn)

            if new_corr_edge_bpn in pot_corr_edges_bpn_right:
                added_corr_edge_bpn_right = new_corr_edge_bpn
                path_direction_right = get_direction(
                    g_right, new_corr_edge_bpn, path_direction_right
                )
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
    corridor_length: int,
    start_edge_fg: int,
    search_distance: int,
    g: nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
    util_fo_fg: pd.DataFrame,
    util_so_self_syn_fg: pd.DataFrame,
    util_so_cross_syn_fg: pd.DataFrame,
    edge_mapping_fg2bpn: dict,
    edge_mapping_bpn2fg: dict,
    edge_lengths_fg: list | None = None,
    exinf: list | None = None,
) -> tuple[list, list]:
    """Grow a corridor from a single edge by total utility, expanding both ways.

    Beginning at `start_edge_fg`, the corridor is extended simultaneously in two
    directions ("left" and "right"). At each iteration, candidate edges within
    `search_distance` hops of each current frontier are gathered via
    ``n_neighbour_edges_directed``, and the edge maximising average total utility
    (first-order utility + self-synergy + cross-synergy) is added. The frontier
    and search direction on the chosen side are then advanced. Search stops after
    `corridor_length` iterations or when both sides reach a dead end.

    Parameters
    ----------
    corridor_length : int
        Maximum number of edges to add to the corridor.
    start_edge_fg : int
        Seed edge (flow graph id) from which the corridor grows in both directions.
    search_distance : int
        Radius (in hops) used to gather candidate edges around each frontier.
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
        Graph the corridor is grown on.
    util_fo_fg : pd.DataFrame
        First-order utility values indexed by flow graph edge ids.
    util_so_self_syn_fg : pd.DataFrame
        Second-order self-synergy values indexed by flow graph edge ids.
    util_so_cross_syn_fg : pd.DataFrame
        Second-order cross-synergy matrix indexed by flow graph edge ids.
    edge_mapping_fg2bpn : dict
        Mapping from flow graph edge id (1-based) to ``(u, v)`` node pair edge.
    edge_mapping_bpn2fg : dict
        Mapping from ``(u, v)`` node pair edge to flow graph edge id (1-based).
    edge_lengths_fg : list | None, optional
        Per-edge lengths (flow graph-indexed) used to normalise utility.
    exinf : list | None, optional
        Existing infrastructure edges (``bpn`` node pair edges) to seed the corridor.

    Returns
    -------
    tuple[list, list]
        A tuple ``(corridor_bpn, corridor_fg)`` giving the corridor edges in the
        ``bpn`` (node-pair) and flow graph (integer-id) representations respectively.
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
                pot_corr_edges_bpn_right, g_right = n_neighbour_edges_directed(
                    added_corr_edge_bpn_right, path_direction_right, search_distance, g
                )
            else:
                pot_corr_edges_bpn_right = pot_corr_edges_cache_bpn_right
            pot_corr_edges_fg_right = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_right]
        else:
            pot_corr_edges_bpn_right = []
            pot_corr_edges_fg_right = []

        if not dead_end_left:
            if len(pot_corr_edges_cache_bpn_left) == 0:
                pot_corr_edges_bpn_left, g_left = n_neighbour_edges_directed(
                    added_corr_edge_bpn_left, path_direction_left, search_distance, g
                )
            else:
                pot_corr_edges_bpn_left = pot_corr_edges_cache_bpn_left
            pot_corr_edges_fg_left = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_left]

        else:
            print("Reached dead end on both sides. Aborting search.")
            break

        pot_corr_edges_fg = pot_corr_edges_fg_right + pot_corr_edges_fg_left
        new_corr_edge_bpn, new_corr_edge_fg = get_total_util_edge_corridor_average(
            pot_corr_edges_fg,
            corridor_fg,
            util_fo_fg,
            util_so_self_syn_fg,
            util_so_cross_syn_fg,
            edge_mapping_fg2bpn,
            edge_mapping_bpn2fg,
            corridor_len=corridor_length,
            edge_lengths_fg=edge_lengths_fg,
        )

        if new_corr_edge_fg == -1:
            print("Reached dead end on both sides. Aborting search.")
            break
        else:
            corridor_fg.append(new_corr_edge_fg)
            corridor_bpn.append(new_corr_edge_bpn)

            if new_corr_edge_bpn in pot_corr_edges_bpn_right:
                added_corr_edge_bpn_right = new_corr_edge_bpn
                path_direction_right = get_direction(
                    g_right, new_corr_edge_bpn, path_direction_right
                )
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
    corridor_length: int,
    start_edge_fg: int,
    search_distance: int,
    g: nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
    synergy_matrix: pd.DataFrame,
    edge_mapping_fg2bpn: dict,
    edge_mapping_bpn2fg: dict,
    edge_lengths_fg: list | None = None,
    exinf: list | None = None,
) -> tuple[list, list]:
    """Grow a corridor by cross-synergy using shortest-path-tree candidates.

    Like ``directed_synergy_corridor``, the corridor grows from `start_edge_fg`
    in two directions, but candidate edges are restricted to those on the
    shortest-path tree around each frontier (gathered via
    ``n_neighbour_edges_sp_tree``). At each step the edge maximising average
    cross-synergy is added and the corresponding frontier advanced. Search stops
    after `corridor_length` iterations or when both sides reach a dead end.

    Parameters
    ----------
    corridor_length : int
        Maximum number of edges to add to the corridor.
    start_edge_fg : int
        Seed edge (flow graph id) from which the corridor grows in both directions.
    search_distance : int
        Radius (in hops) used to bound the shortest-path-tree candidate search.
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
        Graph the corridor is grown on.
    synergy_matrix : pd.DataFrame
        Cross-synergy matrix indexed by flow graph edge ids.
    edge_mapping_fg2bpn : dict
        Mapping from flow graph edge id (1-based) to ``(u, v)`` node pair edge.
    edge_mapping_bpn2fg : dict
        Mapping from ``(u, v)`` node pair edge to flow graph edge id (1-based).
    edge_lengths_fg : list | None, optional
        Per-edge lengths (flow graph-indexed) used to normalise synergy.
    exinf : list | None, optional
        Existing infrastructure edges (``bpn`` node pair edges) to seed the corridor.

    Returns
    -------
    tuple[list, list]
        A tuple ``(corridor_bpn, corridor_fg)`` giving the corridor edges in the
        ``bpn`` (node-pair) and flow graph (integer-id) representations respectively.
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
                    pot_corr_edges_bpn_right, g_right = n_neighbour_edges_sp_tree(
                        added_corr_edge_bpn_right, path_direction_right, search_distance, g
                    )
                else:
                    pot_corr_edges_bpn_right = pot_corr_edges_cache_bpn_right
                pot_corr_edges_fg_right = [
                    edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_right
                ]
            else:
                pot_corr_edges_bpn_right = []
                pot_corr_edges_fg_right = []

            if not dead_end_left:
                if len(pot_corr_edges_cache_bpn_left) == 0:
                    pot_corr_edges_bpn_left, g_left = n_neighbour_edges_sp_tree(
                        added_corr_edge_bpn_left, path_direction_left, search_distance, g
                    )
                else:
                    pot_corr_edges_bpn_left = pot_corr_edges_cache_bpn_left
                pot_corr_edges_fg_left = [
                    edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_left
                ]
            else:
                pot_corr_edges_bpn_left = []
                pot_corr_edges_fg_left = []
        else:
            print("Reached dead end on both sides. Aborting search.")
            break

        pot_corr_edges_fg = pot_corr_edges_fg_right + pot_corr_edges_fg_left
        new_corr_edge_bpn, new_corr_edge_fg = get_syn_edge_corridor_average(
            pot_corr_edges_fg,
            corridor_fg,
            synergy_matrix,
            edge_mapping_fg2bpn=edge_mapping_fg2bpn,
            edge_mapping_bpn2fg=edge_mapping_bpn2fg,
            corridor_len=corridor_length,
            edge_lengths_fg=edge_lengths_fg,
        )

        if new_corr_edge_fg == -1:
            print("Reached dead end on both sides. Aborting search.")
            break
        else:
            corridor_fg.append(new_corr_edge_fg)
            corridor_bpn.append(new_corr_edge_bpn)

            if new_corr_edge_bpn in pot_corr_edges_bpn_right:
                added_corr_edge_bpn_right = new_corr_edge_bpn
                path_direction_right = get_direction(
                    g_right, new_corr_edge_bpn, path_direction_right
                )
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
    corridor_length: int,
    start_edge_fg: int,
    search_distance: int,
    g: nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph,
    util_fo_fg: pd.DataFrame,
    util_so_self_syn_fg: pd.DataFrame,
    util_so_cross_syn_fg: pd.DataFrame,
    edge_mapping_fg2bpn: dict,
    edge_mapping_bpn2fg: dict,
    edge_lengths_fg: list | None = None,
    exinf: list | None = None,
) -> tuple[list, list]:
    """Grow a corridor by total utility using shortest-path-tree candidates.

    Like ``directed_utility_corridor``, the corridor grows from `start_edge_fg`
    in two directions, but candidate edges are restricted to those on the
    shortest-path tree around each frontier (gathered via
    ``n_neighbour_edges_sp_tree``). At each step the edge maximising average
    total utility (first-order utility + self-synergy + cross-synergy) is added
    and the corresponding frontier advanced. Search stops after
    `corridor_length` iterations or when both sides reach a dead end.

    Parameters
    ----------
    corridor_length : int
        Maximum number of edges to add to the corridor.
    start_edge_fg : int
        Seed edge (flow graph id) from which the corridor grows in both directions.
    search_distance : int
        Radius (in hops) used to bound the shortest-path-tree candidate search.
    g : nx.MultiDiGraph | nx.MultiGraph | nx.DiGraph | nx.Graph
        Graph the corridor is grown on.
    util_fo_fg : pd.DataFrame
        First-order utility values indexed by flow graph edge ids.
    util_so_self_syn_fg : pd.DataFrame
        Second-order self-synergy values indexed by flow graph edge ids.
    util_so_cross_syn_fg : pd.DataFrame
        Second-order cross-synergy matrix indexed by flow graph edge ids.
    edge_mapping_fg2bpn : dict
        Mapping from flow graph edge id (1-based) to ``(u, v)`` node pair edge.
    edge_mapping_bpn2fg : dict
        Mapping from ``(u, v)`` node pair edge to flow graph edge id (1-based).
    edge_lengths_fg : list | None, optional
        Per-edge lengths (flow graph-indexed) used to normalise utility.
    exinf : list | None, optional
        Existing infrastructure edges (``bpn`` node pair edges) to seed the corridor.

    Returns
    -------
    tuple[list, list]
        A tuple ``(corridor_bpn, corridor_fg)`` giving the corridor edges in the
        ``bpn`` (node-pair) and flow graph (integer-id) representations respectively.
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
                pot_corr_edges_bpn_right, g_right = n_neighbour_edges_sp_tree(
                    added_corr_edge_bpn_right, path_direction_right, search_distance, g
                )
            else:
                pot_corr_edges_bpn_right = pot_corr_edges_cache_bpn_right
            pot_corr_edges_fg_right = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_right]
        else:
            pot_corr_edges_bpn_right = []
            pot_corr_edges_fg_right = []

        if not dead_end_left:
            if len(pot_corr_edges_cache_bpn_left) == 0:
                pot_corr_edges_bpn_left, g_left = n_neighbour_edges_sp_tree(
                    added_corr_edge_bpn_left, path_direction_left, search_distance, g
                )
            else:
                pot_corr_edges_bpn_left = pot_corr_edges_cache_bpn_left
            pot_corr_edges_fg_left = [edge_mapping_bpn2fg[e] - 1 for e in pot_corr_edges_bpn_left]

        else:
            print("Reached dead end on both sides. Aborting search.")
            break

        pot_corr_edges_fg = pot_corr_edges_fg_right + pot_corr_edges_fg_left
        new_corr_edge_bpn, new_corr_edge_fg = get_total_util_edge_corridor_average(
            pot_corr_edges_fg,
            corridor_fg,
            util_fo_fg,
            util_so_self_syn_fg,
            util_so_cross_syn_fg,
            edge_mapping_fg2bpn,
            edge_mapping_bpn2fg,
            corridor_len=corridor_length,
            edge_lengths_fg=edge_lengths_fg,
        )

        if new_corr_edge_fg == -1:
            print("Reached dead end on both sides. Aborting search.")
            break
        else:
            corridor_fg.append(new_corr_edge_fg)
            corridor_bpn.append(new_corr_edge_bpn)

            if new_corr_edge_bpn in pot_corr_edges_bpn_right:
                added_corr_edge_bpn_right = new_corr_edge_bpn
                path_direction_right = get_direction(
                    g_right, new_corr_edge_bpn, path_direction_right
                )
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
    corridor_edges_bpn: list | np.ndarray,
    util_fo_bpn: dict,
    util_so_self_syn_bpn: dict,
    util_so_cross_syn_fg: pd.DataFrame,
    e_mapping_bpn2fg: dict,
) -> tuple[float, float, float, float]:
    """Calculate the estimated network utility change for a given corridor.

    Aggregates the utility contributions of all edges in `corridor_edges_bpn`.
    The cross-synergy component is summed only over the corridor's own edges
    (i.e. intra-corridor synergy). Returns the total change together with its
    three constituent components.

    Parameters
    ----------
    corridor_edges_bpn : list | np.ndarray
        Corridor edges as ``(u, v)`` node pair edges.
    util_fo_bpn : dict
        First-order utility per edge, keyed by ``bpn`` node pair edge.
    util_so_self_syn_bpn : dict
        Second-order self-synergy per edge, keyed by ``bpn`` node pair edge.
    util_so_cross_syn_fg : pd.DataFrame
        Second-order cross-synergy matrix indexed by flow graph edge ids.
    e_mapping_bpn2fg : dict
        Mapping from ``(u, v)`` node pair edge to flow graph edge id (1-based).

    Returns
    -------
    tuple[float, float, float, float]
        A tuple ``(nw_utility, nw_utility_fo, nw_utility_so_self_syn,
        nw_utility_so_cross_syn)`` containing the total network utility change
        and its first-order, second-order self-synergy, and second-order
        cross-synergy components respectively.
    """
    corridor_edges_fg = [e_mapping_bpn2fg[e] - 1 for e in corridor_edges_bpn]
    util_so_cross_syn_fg_summed = (
        util_so_cross_syn_fg[corridor_edges_fg].loc[corridor_edges_fg].sum(axis=1)
    )
    util_so_cross_syn_bpn_summed = {
        e: util_so_cross_syn_fg_summed[e_mapping_bpn2fg[e] - 1] for e in corridor_edges_bpn
    }

    nw_utility_fo = sum(util_fo_bpn.get(e, 0.0) for e in corridor_edges_bpn)
    nw_utility_so_self_syn = sum(util_so_self_syn_bpn.get(e, 0.0) for e in corridor_edges_bpn)
    nw_utility_so_cross_syn = sum(
        util_so_cross_syn_bpn_summed.get(e, 0.0) for e in corridor_edges_bpn
    )
    nw_utility = sum(
        util_fo_bpn.get(e, 0.0)
        + util_so_self_syn_bpn.get(e, 0.0)
        + util_so_cross_syn_bpn_summed.get(e, 0.0)
        for e in corridor_edges_bpn
    )

    return nw_utility, nw_utility_fo, nw_utility_so_self_syn, nw_utility_so_cross_syn


def get_crit_edges(flow_dict_base: dict, flow_dict_now: dict) -> list:
    """Identify edges whose flow status changed between two scenarios.

    Compares a baseline flow assignment against a current one and flags an edge
    as critical if its flow crosses a meaningful boundary between the two: it
    gained or lost full flow (``1.0``), or it switched between zero and non-zero
    flow. Such edges indicate where routing behaviour changed.

    Parameters
    ----------
    flow_dict_base : dict
        Baseline flow per edge, keyed by edge, with values in ``[0.0, 1.0]``.
    flow_dict_now : dict
        Current flow per edge, keyed by edge, with values in ``[0.0, 1.0]``.
        Missing edges are treated as ``0.0``.

    Returns
    -------
    list
        The edges whose flow status changed between the two scenarios. An edge
        may appear more than once if it satisfies multiple change conditions.
    """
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
    """Read a JSON file containing a single polygon and return it as a Polygon.

    The JSON is expected to follow the GeoJSON structure produced by
    http://geojson.io/, where the polygon coordinates live at
    ``features[0].geometry.coordinates[0]``.

    Parameters
    ----------
    path_to_json : str
        File path to the GeoJSON file.

    Returns
    -------
    Polygon
        A shapely ``Polygon`` built from the file's coordinates.
    """
    with open(path_to_json) as j_file:
        data = json.load(j_file)
    coordinates = data["features"][0]["geometry"]["coordinates"][0]
    coordinates = [(item[0], item[1]) for item in coordinates]
    polygon = Polygon(coordinates)
    return polygon


def load_json(file_path: str) -> dict:
    """Load and return a JSON dictionary from the given path.

    Parameters
    ----------
    file_path : str
        File path to the JSON file.

    Returns
    -------
    dict
        The parsed JSON content.
    """
    with open(file_path) as json_file:
        data = json.load(json_file)
    return data


def load_demand(file_path: str) -> dict:
    """Load and return a demand dictionary from the given path.

    Reads a JSON file and converts its string keys into tuples (via
    ``literal_eval``), extracting the value stored under the ``"1"`` key for each
    entry.

    Parameters
    ----------
    file_path : str
        File path to the demand JSON file.

    Returns
    -------
    dict
        Demand keyed by tuple (e.g. an origin-destination pair).
    """
    demand = load_json(file_path)
    demand = {literal_eval(k): v["1"] for k, v in demand.items()}
    return demand


def load_edge_data(file_path: str) -> dict:
    """Load and return edge data from the given path.

    Reads a JSON file and converts its string keys into tuples (via
    ``literal_eval``) so that edges are keyed by their node-pair representation.

    Parameters
    ----------
    file_path : str
        File path to the edge data JSON file.

    Returns
    -------
    dict
        Edge data keyed by tuple edge identifiers.
    """
    edge_data = load_json(file_path)
    return {literal_eval(k): v for k, v in edge_data.items()}


def load_edge_mapping(file_path: str) -> tuple[dict, dict]:
    """Load an edge mapping and return both forward and reverse dictionaries.

    Reads a JSON file mapping flow graph edge ids to ``bpn`` node pair edges, converting
    keys via ``literal_eval`` and values to tuples, then also builds the inverse
    mapping.

    Parameters
    ----------
    file_path : str
        File path to the edge mapping JSON file.

    Returns
    -------
    tuple[dict, dict]
        A tuple ``(bpn_to_fg, fg_to_bpn)`` where ``fg_to_bpn`` maps flow graph edge
        ids to ``(u, v)`` node pair edges and ``bpn_to_fg`` is its inverse.
    """
    e_mapping = load_json(file_path)
    fg_to_bpn = {literal_eval(k): tuple(v) for k, v in e_mapping.items()}
    bpn_to_fg = {v: k for k, v in fg_to_bpn.items()}
    return bpn_to_fg, fg_to_bpn
