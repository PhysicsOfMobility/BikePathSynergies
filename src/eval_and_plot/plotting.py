import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox

from matplotlib.colors import rgb2hex, Normalize, LinearSegmentedColormap, Colormap
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from osmnx.plot import _config_ax, _save_and_show


def truncate_colormap(old_cmap: Colormap, minval: float = 0.0, maxval: float = 1.0, n: int = 256) -> LinearSegmentedColormap:
    """Truncates given color map at specified min and max values and turns it into a LinearSegmentedColormap with n segments.

    Parameters
    ----------
    old_cmap : Colormap
    minval : float = 0.0
    maxval : float = 1.0
    n : int = 256

    Returns
    -------
    LinearSegmentedColormap
    """
    new_cmap = LinearSegmentedColormap.from_list(
        "trunc({n},{a:.2f},{b:.2f})".format(n=old_cmap.name, a=minval, b=maxval),
        old_cmap(np.linspace(minval, maxval, n)))
    return new_cmap


def plot_graph(
        g : nx.MultiDiGraph | nx.MultiGraph,
        ax = None,
        figsize : tuple[int] | tuple[float] = (8, 8),
        bgcolor : str = "#ffffff",
        node_color = "w",
        node_size : int | float | list | np.ndarray = 15,
        node_alpha  : int | float | None = None,
        node_edgecolor : str = "none",
        node_zorder : int | float | list | np.ndarray  = 1,
        edge_color : str | list = "#999999",
        edge_linewidth : int | float | list | np.ndarray = 1,
        edge_alpha : int | float | list | np.ndarray | None = None,
        edge_zorder : int | float | list | np.ndarray | None = None,
        show : bool = True,
        close : bool = False,
        save : bool = False,
        filepath : str | None = None,
        dpi : int = 300,
        bbox : list | np.ndarray | tuple | None = None,
):
    """
    Adapted plot_graph from OSMnx [1].

    [1] Boeing, G. Modeling and Analyzing Urban Networks and Amenities with OSMnx. Geogr. Anal. (2025) doi:10.1111/gean.70009

    Parameters
    ----------
    g : nx.MultiDiGraph | nx.MultiGraph
    ax : plt.axis = None
    figsize : tuple[int] | tuple[float] = (8, 8)
    bgcolor = "#ffffff"
    node_color = "w"
    node_size : int | float = 15
    node_alpha  : int | float | None = None
    node_edgecolor : str  = "none"
    node_zorder : int | float = 1
    edge_color : str | list  = "#999999"
    edge_linewidth : int | float = 1
    edge_alpha : int | float | list | np.ndarray | None = None
    edge_zorder : int | float | list | np.ndarray | None = None
    show : bool = True
    close : bool = False
    save : bool = False
    filepath : str | None = None
    dpi : int = 300
    bbox : list | tuple| np.ndarray | None = None

    Returns
    -------
        Figure and axis of the plot
    """

    max_node_size = max(node_size) if hasattr(node_size, "__iter__") else node_size
    max_edge_lw = max(edge_linewidth) if hasattr(edge_linewidth, "__iter__") else edge_linewidth
    if max_node_size <= 0 and max_edge_lw <= 0:  # pragma: no cover
        msg = "Either node_size or edge_linewidth must be > 0 to plot something."
        raise ValueError(msg)

    # create fig, ax as needed
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, facecolor=bgcolor, frameon=False)
        ax.set_facecolor(bgcolor)
    else:
        fig = ax.figure
        ax.set_facecolor(bgcolor)

    if max_edge_lw > 0:
        # plot the edges' geometries
        gdf_edges = ox.convert.graph_to_gdfs(g, nodes=False)
        gdf_edges["zorder"] = edge_zorder
        gdf_edges["color"] = edge_color
        gdf_edges["linewidth"] = edge_linewidth
        gdf_edges["alpha"] = edge_alpha
        gdf_edges.sort_values("zorder", ascending=True, inplace=True)

        color = gdf_edges.color if edge_color is not None else None
        linewidth = gdf_edges.linewidth if edge_linewidth is not None else None
        alpha = gdf_edges.alpha if edge_alpha is not None else None

        ax = gdf_edges.plot(ax=ax, color=color, lw=linewidth, alpha=alpha, zorder=1)

    if max_node_size > 0:
        # scatter plot the nodes' x/y coordinates
        gdf_nodes = ox.convert.graph_to_gdfs(g, edges=False, node_geometry=False)[["x", "y"]]
        ax.scatter(
            x=gdf_nodes["x"],
            y=gdf_nodes["y"],
            s=node_size,
            c=node_color,
            alpha=node_alpha,
            edgecolor=node_edgecolor,
            zorder=node_zorder,
        )

    # get spatial extents from bbox parameter or the edges' geometries
    padding = 0.0
    if bbox is None:
        try:
            left, bottom, right, top = gdf_edges.total_bounds
        except NameError:
            left, bottom = gdf_nodes.min()
            right, top = gdf_nodes.max()
        bbox = left, bottom, right, top
        padding = 0.02  # pad 2% to not cut off peripheral nodes' circles

    # configure axis appearance, save/show figure as specified, and return
    ax = _config_ax(ax, g.graph["crs"], bbox, padding)  # type: ignore[arg-type]
    fig, ax = _save_and_show(
        fig=fig,
        ax=ax,
        show=show,
        close=close,
        save=save,
        filepath=filepath,
        dpi=dpi,
    )
    return fig, ax


def plot_street_types(g, st_colors, st_order, plot_params, node_color="k", node_size=0, fig_title=None, bbox=None):
    edge_color = [st_colors.get(d, plot_params["edge_color"]) for _, _, d in g.edges(data="highway")]
    edge_zorder = [st_order.get(d, 0) for _, _, d in g.edges(data="highway")]
    edge_linewidth = [plot_params["edge_lw_thin"] for _, _ in g.edges()]

    fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])

    plot_graph(
        g,
        ax=ax,
        node_color=node_color,
        node_size=node_size,
        edge_color=edge_color,
        edge_linewidth=edge_linewidth,
        edge_zorder=edge_zorder,
        bbox=bbox,
        show=False,
        close=False,
    )

    legend_elements = [Line2D([0], [0], color=v, lw=plot_params["edge_lw_thick"], label=k) for k, v in st_colors.items()]
    ax.legend(handles=legend_elements, fontsize=plot_params["fs_cbar_label"], frameon=False, bbox_to_anchor=(0., 1.02, 1., .102), loc='lower left', ncols=min(3, len(legend_elements)), mode="expand", borderaxespad=0.)

    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax


def plot_edge_load(
        g,
        load_attribute,
        cmap,
        plot_params,
        node_color="k",
        node_size=0,
        edge_linewidth=None,
        edge_zorder=None,
        divnorm=None,
        cbar=True,
        cbar_orientation="horizontal",
        cbar_extend="neither",
        cbar_label="",
        fig_title=None,
        bbox=None
):

    edge_load = [d for _, _, d in g.edges(data=load_attribute)]
    if edge_zorder is None:
        edge_zorder = [round(abs(d))+2 if abs(d) > 0.0 else 1 for d in edge_load]
    if edge_linewidth is None:
        edge_linewidth = [plot_params["edge_lw_thick"] if abs(d) > 0.0 else plot_params["edge_lw_thin"] for d in edge_load]

    fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])

    if divnorm is None:
        divnorm = Normalize(vmin=min(edge_load), vmax=max(edge_load), clip=True)
    edge_color = [rgb2hex(cmap(divnorm(d))) for d in edge_load]
    plot_graph(
        g,
        ax=ax,
        node_color=node_color,
        node_size=node_size,
        edge_color=edge_color,
        edge_linewidth=edge_linewidth,
        edge_zorder=edge_zorder,
        bbox=bbox,
        show=False,
        close=False,
    )

    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=plot_params["fs_title"])

    if cbar:
        sm = plt.cm.ScalarMappable(
            cmap=cmap,
            norm=divnorm,
        )
        divider = make_axes_locatable(ax)
        if cbar_orientation == "horizontal":
            cbaxes = divider.append_axes("bottom", size="5%", pad=0.05)
        else:
            cbaxes = divider.append_axes("right", size="5%", pad=0.05)
        cbar = fig.colorbar(
            sm,
            ax=ax,
            orientation=cbar_orientation,
            cax=cbaxes,
            extend=cbar_extend,
        )
        cbar.set_label(label=cbar_label, size=plot_params["fs_cbar_label"])
        cbar.ax.tick_params(labelsize=plot_params["fs_cbar_ticks"])

        return fig, ax, cbar
    else:
        return fig, ax


def plot_edge_synergies(
        g,
        syn_edges_base,
        syn_edges,
        plot_params,
        cmap,
        divnorm,
        ax=None,
        fig_title=None,
        cbar=True,
        cbar_orientation="horizontal",
        cbar_extend="neither",
        cbar_label="",
        bbox=None,
):
    edge_zorder = []
    edge_linewidth = []
    edge_color = []
    for u, v in g.edges():
        edge_syn = syn_edges.get((u, v), 0.0)
        if (u, v) in syn_edges_base:
            edge_zorder.append(round(max(abs(syn) for syn in syn_edges.values())) + 3)
            edge_linewidth.append(1.25*plot_params.get("edge_lw_thick", 0.75))
            edge_color.append(plot_params.get("edge_color_base", "k"))
        elif abs(edge_syn) > 0.0:
            edge_zorder.append(round(abs(edge_syn)) + 2)
            edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
            edge_color.append(rgb2hex(cmap(divnorm(edge_syn))))
        else:
            edge_zorder.append(1)
            edge_linewidth.append(plot_params.get("edge_lw_thin", 0.1))
            edge_color.append(rgb2hex(cmap(divnorm(edge_syn))))

    if ax is None:
        fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])
    else:
        fig = ax.figure

    plot_graph(
        g,
        ax=ax,
        node_size=0,
        edge_color=edge_color,
        edge_linewidth=edge_linewidth,
        edge_zorder=edge_zorder,
        bbox=bbox,
        show=False,
        close=False,
    )

    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=plot_params["fs_title"])

    if cbar:
        sm = plt.cm.ScalarMappable(
            cmap=cmap,
            norm=divnorm,
        )
        divider = make_axes_locatable(ax)
        if cbar_orientation == "horizontal":
            cbaxes = divider.append_axes("bottom", size="5%", pad=0.05)
        else:
            cbaxes = divider.append_axes("right", size="5%", pad=0.05)
        cbar = fig.colorbar(
            sm,
            ax=ax,
            orientation=cbar_orientation,
            cax=cbaxes,
            extend=cbar_extend,
        )
        cbar.set_label(label=cbar_label, size=plot_params["fs_cbar_label"])
        cbar.ax.tick_params(labelsize=plot_params["fs_cbar_ticks"])

        return fig, ax, cbar
    else:
        return fig, ax


def plot_ex_inf_extension(g, ex_inf, extension, plot_params, fig_title=""):
    edge_color = list()
    edge_linewidth = list()
    edge_zorder = list()
    for e in g.edges():
        if e in ex_inf:
            edge_color.append(plot_params.get("edge_color_exinf", "C1"))
            edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
            edge_zorder.append(3)
        elif e in extension:
            edge_color.append(plot_params.get("edge_color_bikepath", "C0"))
            edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
            edge_zorder.append(2)
        else:
            edge_color.append(plot_params.get("edge_color_nw", "#dddddd"))
            edge_linewidth.append(plot_params.get("edge_lw_thin", 0.1))
            edge_zorder.append(1)

    fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])
    plot_graph(
        g,
        ax=ax,
        node_size=0,
        edge_color=edge_color,
        edge_linewidth=edge_linewidth,
        edge_zorder=edge_zorder,
        show=False,
        close=False,
    )
    ax.set_title(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax


def plot_corridor(
        g,
        corridor_edges,
        base_edges,
        plot_params,
        fig_title="",
        bbox=None,
):
    edge_color = list()
    edge_linewidth = list()
    edge_zorder = list()
    for e in g.edges():
        if e in base_edges:
            edge_color.append(plot_params.get("edge_color_base", "C1"))
            edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
            edge_zorder.append(3)
        elif e in corridor_edges:
            edge_color.append(plot_params.get("edge_color_bikepath", "C0"))
            edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
            edge_zorder.append(2)
        else:
            edge_color.append(plot_params.get("edge_color_nw", "#dddddd"))
            edge_linewidth.append(plot_params.get("edge_lw_thin", 0.1))
            edge_zorder.append(1)

    fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])
    plot_graph(
        g,
        ax=ax,
        node_size=0,
        edge_color=edge_color,
        edge_linewidth=edge_linewidth,
        edge_zorder=edge_zorder,
        bbox=bbox,
        show=False,
        close=False,
    )
    ax.set_title(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax


def plot_corridor_growth_step(g, corridor_edges, sub_corridor_edges, base_edge, plot_params, fig_title="", bbox=None):
    edge_color = list()
    edge_linewidth = list()
    edge_zorder = list()
    for e in g.edges():
        if e == base_edge:
            edge_color.append(plot_params.get("edge_color_base", "C1"))
            edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
            edge_zorder.append(4)
        elif e in sub_corridor_edges:
            edge_color.append(plot_params.get("edge_color_bikepath", "C0"))
            edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
            edge_zorder.append(3)
        elif e in corridor_edges:
            edge_color.append(plot_params.get("edge_color_nw", "#dddddd"))
            edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
            edge_zorder.append(2)
        else:
            edge_color.append(plot_params.get("edge_color_nw", "#dddddd"))
            edge_linewidth.append(plot_params.get("edge_lw_thin", 0.1))
            edge_zorder.append(1)

    fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])
    plot_graph(
        g,
        ax=ax,
        node_size=0,
        edge_color=edge_color,
        edge_linewidth=edge_linewidth,
        edge_zorder=edge_zorder,
        bbox=bbox,
        show=False,
        close=False,
    )
    ax.set_title(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax

def plot_multiple_corridors(
        g: nx.MultiDiGraph,
        corridors: dict,
        colors: dict,
        plot_params: dict,
        fig_title: str = "",
        bbox=None
):

    fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])
    edge_to_corridor = {e: corridor_id for corridor_id, corridor_edges in corridors.items() for e in corridor_edges}

    max_corridor = max(corridors.keys())

    edge_color = list()
    edge_linewidth = list()
    edge_zorder = list()
    for e in g.edges():
        corridor_id = edge_to_corridor.get(e, -1)
        if corridor_id != -1:
            edge_color.append(colors[corridor_id])
            edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
            edge_zorder.append(max_corridor + 2 - corridor_id)
        else:
            edge_color.append(plot_params.get("edge_color_nw", "#dddddd"))
            edge_linewidth.append(plot_params.get("edge_lw_thin", 0.1))
            edge_zorder.append(1)


    plot_graph(
        g,
        ax=ax,
        node_size=0,
        edge_color=edge_color,
        edge_linewidth=edge_linewidth,
        edge_zorder=edge_zorder,
        bbox=bbox,
        show=False,
        close=False,
    )
    ax.set_title(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax

def plot_used_nodes(
        g: nx.MultiGraph | nx.MultiDiGraph,
        trips: dict,
        stations: list,
        cmap,
        norm,
        plot_params: dict | None = None,
        fig_title=None,
        cbar=True,
        cbar_orientation="horizontal",
        cbar_extend="neither",
        cbar_label="",
        bbox=None,

):
    """Plots usage of nodes in graph G.

    Parameters
    ----------
    g : nx.MultiGraph | nx.MultiDiGraph
        Street network
    trips : dict
        Demand, hould be structured as returned from load_trips().
    stations : list
        Nodes used as stations, should be structured as returned from load_trips().
    plot_params : dict | None
        Params for plots etc., check 'setup_params.py' in the 'scripts' folder.
        (Default value = None)

    Returns
    -------

    """

    node_load = {n: 0.0 for n in g.nodes()}
    for s_node in g.nodes():
        for e_node in g.nodes():
            if e_node == s_node:
                continue
            if (s_node, e_node) in trips:
                node_load[s_node] += trips[(s_node, e_node)]
                node_load[e_node] += trips[(s_node, e_node)]

    max_load = max(node_load.values())
    print(f"Maximal station usage: {max_load:3.2f}")
    min_load = min([load for n, load in node_load.items() if n in stations])
    print(f"Minimal station usage: {min_load:3.2f}")

    divnorm = norm(vmin=min_load, vmax=max_load)

    node_size = [plot_params["node_size"] if n in stations else 0 for n in g.nodes()]
    node_color = [rgb2hex(cmap(divnorm(node_load[n]))) for n in g.nodes()]

    fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])
    plot_graph(
        g,
        ax=ax,
        node_size=node_size,
        node_color=node_color,
        node_zorder=3,
        edge_color=plot_params["edge_color"],
        edge_linewidth=plot_params["edge_lw_thin"],
        bbox=bbox,
        show=False,
        close=False,
    )

    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=plot_params["fs_title"])

    if cbar:
        sm = plt.cm.ScalarMappable(
            cmap=cmap,
            norm=divnorm,
        )
        divider = make_axes_locatable(ax)
        if cbar_orientation == "horizontal":
            cbaxes = divider.append_axes("bottom", size="5%", pad=0.05)
        else:
            cbaxes = divider.append_axes("right", size="5%", pad=0.05)
        cbar = fig.colorbar(
            sm,
            ax=ax,
            orientation=cbar_orientation,
            cax=cbaxes,
            extend=cbar_extend,
        )
        cbar.set_label(label=cbar_label, size=plot_params["fs_cbar_label"])
        cbar.ax.tick_params(labelsize=plot_params["fs_cbar_ticks"])

        return fig, ax, cbar
    else:
        return fig, ax