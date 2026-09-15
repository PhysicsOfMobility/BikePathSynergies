import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox

from matplotlib.colors import rgb2hex, Normalize, LinearSegmentedColormap, Colormap
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from osmnx.plot import _config_ax, _save_and_show


def truncate_colormap(
    old_cmap: Colormap, minval: float = 0.0, maxval: float = 1.0, n: int = 256
) -> LinearSegmentedColormap:
    """Truncate a colormap to a sub-range and resample it into `n` segments.

    Extracts the portion of `old_cmap` between `minval` and `maxval` (both in
    ``[0, 1]``) and rebuilds it as a new ``LinearSegmentedColormap`` sampled at
    `n` evenly spaced points. Useful for dropping the very light or very dark
    ends of a colormap before plotting.

    Parameters
    ----------
    old_cmap : Colormap
        The colormap to truncate.
    minval : float, default 0.0
        Lower bound of the range to keep, in ``[0, 1]``.
    maxval : float, default 1.0
        Upper bound of the range to keep, in ``[0, 1]``.
    n : int, default 256
        Number of discrete color samples in the resulting colormap.

    Returns
    -------
    LinearSegmentedColormap
        The truncated, resampled colormap.
    """
    new_cmap = LinearSegmentedColormap.from_list(
        "trunc({n},{a:.2f},{b:.2f})".format(n=old_cmap.name, a=minval, b=maxval),
        old_cmap(np.linspace(minval, maxval, n)),
    )
    return new_cmap


def plot_graph(
    g: nx.MultiDiGraph | nx.MultiGraph,
    ax=None,
    figsize: tuple[int] | tuple[float] = (8, 8),
    bgcolor: str = "#ffffff",
    node_color="w",
    node_size: int | float | list | np.ndarray = 15,
    node_alpha: int | float | None = None,
    node_edgecolor: str = "none",
    node_zorder: int | float | list | np.ndarray = 1,
    edge_color: str | list = "#999999",
    edge_linewidth: int | float | list | np.ndarray = 1,
    edge_alpha: int | float | list | np.ndarray | None = None,
    edge_zorder: int | float | list | np.ndarray | None = None,
    show: bool = True,
    close: bool = False,
    save: bool = False,
    filepath: str | None = None,
    dpi: int = 300,
    bbox: list | np.ndarray | tuple | None = None,
):
    """Plot the nodes and edges of a spatial graph.

    Adapted from OSMnx's ``plot_graph`` [1]. Renders the edges' geometries as
    lines and (optionally) the nodes as a scatter plot, then configures the axis
    extent, and saves and/or shows the figure. Styling of every visual element
    (color, width, transparency, draw order) can be given either as a single
    value applied to all elements or as a per-element list/array.

    [1] Boeing, G. Modeling and Analyzing Urban Networks and Amenities with
    OSMnx. Geogr. Anal. (2025) doi:10.1111/gean.70009

    Parameters
    ----------
    g : nx.MultiDiGraph | nx.MultiGraph
        Graph to plot. Must carry a ``"crs"`` graph attribute and node ``x``/``y``
        coordinates (as produced by OSMnx).
    ax : plt.Axes, optional
        Axis to draw on. If ``None``, a new figure and axis are created.
    figsize : tuple[int] | tuple[float], default (8, 8)
        Size of the figure in inches (only used when `ax` is ``None``).
    bgcolor : str, default "#ffffff"
        Background color of the figure and axis.
    node_color : str | list | np.ndarray, default "w"
        Color(s) of the nodes.
    node_size : int | float | list | np.ndarray, default 15
        Size(s) of the node markers. If ``<= 0``, nodes are not drawn.
    node_alpha : int | float | None, optional
        Opacity of the nodes.
    node_edgecolor : str, default "none"
        Color of the node marker borders.
    node_zorder : int | float | list | np.ndarray, default 1
        Draw order of the nodes (higher is drawn on top).
    edge_color : str | list, default "#999999"
        Color(s) of the edges.
    edge_linewidth : int | float | list | np.ndarray, default 1
        Width(s) of the edges. If the maximum is ``<= 0``, edges are not drawn.
    edge_alpha : int | float | list | np.ndarray | None, optional
        Opacity of the edges.
    edge_zorder : int | float | list | np.ndarray | None, optional
        Draw order of the edges (higher is drawn on top).
    show : bool, default True
        Whether to display the figure.
    close : bool, default False
        Whether to close the figure after showing/saving.
    save : bool, default False
        Whether to save the figure to `filepath`.
    filepath : str | None, optional
        Destination path used when `save` is ``True``.
    dpi : int, default 300
        Resolution in dots per inch used when saving.
    bbox : list | np.ndarray | tuple | None, optional
        Spatial extent as ``(left, bottom, right, top)``. If ``None``, the extent
        is inferred from the edge (or node) geometries with 2% padding.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The figure and axis of the plot.

    Raises
    ------
    ValueError
        If both `node_size` and `edge_linewidth` are ``<= 0``, leaving nothing
        to draw.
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


def plot_street_types(
    g: nx.MultiDiGraph | nx.MultiGraph,
    st_colors: dict,
    st_order: dict,
    plot_params: dict,
    node_color: str = "k",
    node_size: int | float = 0,
    fig_title: str | None = None,
    bbox: list | tuple | np.ndarray | None = None,
):
    """Plot a street network colored by street (highway) type.

    Each edge is colored according to its ``"highway"`` attribute using the
    `st_colors` lookup, drawn in an order determined by `st_order`, and
    annotated with a legend mapping colors to street types.

    Parameters
    ----------
    g : nx.MultiDiGraph | nx.MultiGraph
        Street network to plot. Edges must carry a ``"highway"`` attribute.
    st_colors : dict
        Mapping from street type to color. Types not present fall back to
        ``plot_params["edge_color"]``.
    st_order : dict
        Mapping from street type to draw order (zorder); missing types default
        to ``0``.
    plot_params : dict
        Plot configuration (see ``setup_params.py``). Uses ``dpi``,
        ``figsize_map``, ``edge_color``, ``edge_lw_thin``, ``edge_lw_thick``,
        ``fs_cbar_label`` and ``fs_title``.
    node_color : str, default "k"
        Color of the nodes.
    node_size : int | float, default 0
        Size of the node markers (``0`` hides nodes).
    fig_title : str | None, optional
        Optional figure title.
    bbox : list | tuple | np.ndarray | None, optional
        Spatial extent as ``(left, bottom, right, top)``.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The figure and axis of the plot.
    """
    edge_color = [
        st_colors.get(d, plot_params["edge_color"]) for _, _, d in g.edges(data="highway")
    ]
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

    legend_elements = [
        Line2D([0], [0], color=v, lw=plot_params["edge_lw_thick"], label=k)
        for k, v in st_colors.items()
    ]
    ax.legend(
        handles=legend_elements,
        fontsize=plot_params["fs_cbar_label"],
        frameon=False,
        bbox_to_anchor=(0.0, 1.02, 1.0, 0.102),
        loc="lower left",
        ncols=min(3, len(legend_elements)),
        mode="expand",
        borderaxespad=0.0,
    )

    if fig_title is not None:
        fig.suptitle(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax


def plot_edge_load(
    g: nx.MultiDiGraph | nx.MultiGraph,
    load_attribute: str,
    cmap: Colormap,
    plot_params: dict,
    node_color: str = "k",
    node_size: int | float = 0,
    edge_linewidth: list | np.ndarray | None = None,
    edge_zorder: list | np.ndarray | None = None,
    divnorm=None,
    cbar: bool = True,
    cbar_orientation: str = "horizontal",
    cbar_extend: str = "neither",
    cbar_label: str = "",
    fig_title: str | None = None,
    bbox: list | tuple | np.ndarray | None = None,
):
    """Plot a street network with edges colored by a per-edge load value.

    Reads a scalar edge attribute (`load_attribute`), maps it to colors through
    `cmap` and a normalization, and draws loaded edges thicker and on top of
    unloaded ones. Optionally attaches a colorbar.

    Parameters
    ----------
    g : nx.MultiDiGraph | nx.MultiGraph
        Street network to plot.
    load_attribute : str
        Name of the edge attribute holding the load value.
    cmap : Colormap
        Colormap used to color edges by load.
    plot_params : dict
        Plot configuration (see ``setup_params.py``). Uses ``dpi``,
        ``figsize_map``, ``edge_lw_thick``, ``edge_lw_thin``, ``fs_title``,
        ``fs_cbar_label`` and ``fs_cbar_ticks``.
    node_color : str, default "k"
        Color of the nodes.
    node_size : int | float, default 0
        Size of the node markers (``0`` hides nodes).
    edge_linewidth : list | np.ndarray | None, optional
        Per-edge widths. If ``None``, loaded edges use the thick width and
        unloaded edges the thin width.
    edge_zorder : list | np.ndarray | None, optional
        Per-edge draw order. If ``None``, it is derived from the load magnitude
        so more heavily loaded edges are drawn on top.
    divnorm : optional
        Normalization mapping load values to ``[0, 1]``. If ``None``, a linear
        ``Normalize`` spanning the min/max load is used.
    cbar : bool, default True
        Whether to add a colorbar.
    cbar_orientation : str, default "horizontal"
        Colorbar orientation, ``"horizontal"`` or ``"vertical"``.
    cbar_extend : str, default "neither"
        Colorbar extension arrows (passed to ``fig.colorbar``).
    cbar_label : str, default ""
        Label for the colorbar.
    fig_title : str | None, optional
        Optional figure title.
    bbox : list | tuple | np.ndarray | None, optional
        Spatial extent as ``(left, bottom, right, top)``.

    Returns
    -------
    tuple[plt.Figure, plt.Axes, matplotlib.colorbar.Colorbar] or tuple[plt.Figure, plt.Axes]
        The figure, axis, and colorbar if `cbar` is ``True``; otherwise just the
        figure and axis.
    """
    edge_load = [d for _, _, d in g.edges(data=load_attribute)]
    if edge_zorder is None:
        edge_zorder = [round(abs(d)) + 2 if abs(d) > 0.0 else 1 for d in edge_load]
    if edge_linewidth is None:
        edge_linewidth = [
            plot_params["edge_lw_thick"] if abs(d) > 0.0 else plot_params["edge_lw_thin"]
            for d in edge_load
        ]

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
    g: nx.MultiDiGraph | nx.MultiGraph,
    syn_edges_base: set | list,
    syn_edges: dict,
    plot_params: dict,
    cmap: Colormap,
    divnorm,
    ax: plt.Axes | None = None,
    fig_title: str | None = None,
    cbar: bool = True,
    cbar_orientation: str = "horizontal",
    cbar_extend: str = "neither",
    cbar_label: str = "",
    bbox: list | tuple | np.ndarray | None = None,
):
    """Plot a street network with edges colored by their synergy value.

    Base (reference) edges in `syn_edges_base` are highlighted with a fixed
    color and the thickest lines drawn on top. Remaining edges are colored by
    their synergy value from `syn_edges` via `cmap`/`divnorm`, with edges having
    non-zero synergy drawn thicker and above zero-synergy edges. Optionally adds
    a colorbar.

    Parameters
    ----------
    g : nx.MultiDiGraph | nx.MultiGraph
        Street network to plot.
    syn_edges_base : set | list
        Base edges (as ``(u, v)`` node pairs) to highlight with the base color.
    syn_edges : dict
        Mapping from edge ``(u, v)`` to its synergy value. Missing edges are
        treated as ``0.0``.
    plot_params : dict
        Plot configuration (see ``setup_params.py``). Uses ``dpi``,
        ``figsize_map``, ``edge_lw_thick``, ``edge_lw_thin``, ``edge_color_base``,
        ``fs_title``, ``fs_cbar_label`` and ``fs_cbar_ticks``.
    cmap : Colormap
        Colormap used to color edges by synergy.
    divnorm
        Normalization mapping synergy values to ``[0, 1]``.
    ax : plt.Axes, optional
        Axis to draw on. If ``None``, a new figure and axis are created.
    fig_title : str | None, optional
        Optional figure title.
    cbar : bool, default True
        Whether to add a colorbar.
    cbar_orientation : str, default "horizontal"
        Colorbar orientation, ``"horizontal"`` or ``"vertical"``.
    cbar_extend : str, default "neither"
        Colorbar extension arrows (passed to ``fig.colorbar``).
    cbar_label : str, default ""
        Label for the colorbar.
    bbox : list | tuple | np.ndarray | None, optional
        Spatial extent as ``(left, bottom, right, top)``.

    Returns
    -------
    tuple[plt.Figure, plt.Axes, matplotlib.colorbar.Colorbar] or tuple[plt.Figure, plt.Axes]
        The figure, axis, and colorbar if `cbar` is ``True``; otherwise just the
        figure and axis.
    """
    edge_zorder = []
    edge_linewidth = []
    edge_color = []
    for u, v in g.edges():
        edge_syn = syn_edges.get((u, v), 0.0)
        if (u, v) in syn_edges_base:
            edge_zorder.append(round(max(abs(syn) for syn in syn_edges.values())) + 3)
            edge_linewidth.append(1.25 * plot_params.get("edge_lw_thick", 0.75))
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


def plot_ex_inf_extension(
    g: nx.MultiDiGraph | nx.MultiGraph,
    ex_inf: set | list,
    extension: set | list,
    plot_params: dict,
    fig_title: str | None = None,
):
    """Plot existing infrastructure alongside a proposed extension.

    Colors edges into three groups: existing infrastructure (`ex_inf`), the
    proposed extension (`extension`), and the remaining background network.
    Existing infrastructure is drawn on top, the extension beneath it, and the
    background network last.

    Parameters
    ----------
    g : nx.MultiDiGraph | nx.MultiGraph
        Street network to plot.
    ex_inf : set | list
        Edges (``(u, v)`` node pairs) belonging to existing infrastructure.
    extension : set | list
        Edges (``(u, v)`` node pairs) belonging to the proposed extension.
    plot_params : dict
        Plot configuration (see ``setup_params.py``). Uses ``dpi``,
        ``figsize_map``, ``edge_color_exinf``, ``edge_color_bikepath``,
        ``edge_color_nw``, ``edge_lw_thick``, ``edge_lw_thin`` and ``fs_title``.
    fig_title : str | None , optional
        Title of the plot.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The figure and axis of the plot.
    """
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
    if fig_title is not None:
        ax.set_title(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax


def plot_corridor(
    g: nx.MultiDiGraph | nx.MultiGraph,
    corridor_edges: set | list,
    base_edges: set | list,
    plot_params: dict,
    comp_corr: set | list | None = None,
    ax: plt.Axes | None = None,
    fig_title: str | None = None,
    bbox: list | tuple | np.ndarray | None = None,
):
    """Plot a corridor and its base edges over the background network.

    Edges are grouped into base edges (`base_edges`), corridor edges
    (`corridor_edges`), and the remaining network. Base edges are drawn on top,
    corridor edges beneath them, and background edges last. Edges that also
    appear in `comp_corr` (a comparison corridor) are emphasised with a wider
    line.

    Parameters
    ----------
    g : nx.MultiDiGraph | nx.MultiGraph
        Street network to plot.
    corridor_edges : set | list
        Edges (``(u, v)`` node pairs) forming the corridor.
    base_edges : set | list
        Base/reference edges (``(u, v)`` node pairs).
    plot_params : dict
        Plot configuration (see ``setup_params.py``). Uses ``dpi``,
        ``figsize_map``, ``edge_color_base``, ``edge_color_bikepath``,
        ``edge_color_nw``, ``edge_lw_thick``, ``edge_lw_thin`` and ``fs_title``.
    comp_corr : set | list | None, optional
        Comparison corridor edges to emphasise with wider lines. Defaults to an
        empty list.
    ax : plt.Axes, optional
        Axis to draw on. If ``None``, a new figure and axis are created.
    fig_title : str | None, optional
        Title of the plot.
    bbox : list | tuple | np.ndarray | None, optional
        Spatial extent as ``(left, bottom, right, top)``.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The figure and axis of the plot.
    """
    if comp_corr is None:
        comp_corr = []

    edge_color = list()
    edge_linewidth = list()
    edge_zorder = list()
    for e in g.edges():
        if e in base_edges:
            if e in comp_corr:
                edge_color.append(plot_params.get("edge_color_base", "C1"))
                edge_linewidth.append(3 * plot_params.get("edge_lw_thick", 1.5))
                edge_zorder.append(3)
            else:
                edge_color.append(plot_params.get("edge_color_base", "C1"))
                edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
                edge_zorder.append(3)
        elif e in corridor_edges:
            if e in comp_corr:
                edge_color.append(plot_params.get("edge_color_bikepath", "C0"))
                edge_linewidth.append(3 * plot_params.get("edge_lw_thick", 1.5))
                edge_zorder.append(2)
            else:
                edge_color.append(plot_params.get("edge_color_bikepath", "C0"))
                edge_linewidth.append(plot_params.get("edge_lw_thick", 0.75))
                edge_zorder.append(2)
        else:
            if e in comp_corr:
                edge_color.append(plot_params.get("edge_color_nw", "#dddddd"))
                edge_linewidth.append(2 * plot_params.get("edge_lw_thick", 1.5))
                edge_zorder.append(1)
            else:
                edge_color.append(plot_params.get("edge_color_nw", "#dddddd"))
                edge_linewidth.append(plot_params.get("edge_lw_thin", 0.1))
                edge_zorder.append(1)

    if ax is None:
        fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])
    else:
        fig = ax.get_figure()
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
        ax.set_title(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax


def plot_corridor_growth_step(
    g: nx.MultiDiGraph | nx.MultiGraph,
    corridor_edges: set | list,
    sub_corridor_edges: set | list,
    base_edge: tuple,
    plot_params: dict,
    fig_title: str | None = None,
    bbox: list | tuple | np.ndarray | None = None,
):
    """Plot a single step of the corridor-growth process.

    Visualises the state of the corridor at one iteration: the seed edge
    (`base_edge`) is drawn on top, the edges added so far (`sub_corridor_edges`)
    beneath it, the full set of previously known corridor edges
    (`corridor_edges`) below that, and the background network last. Useful for
    building step-by-step animations of corridor construction.

    Parameters
    ----------
    g : nx.MultiDiGraph | nx.MultiGraph
        Street network to plot.
    corridor_edges : set | list
        The full set of corridor edges known so far (``(u, v)`` node pairs).
    sub_corridor_edges : set | list
        Edges already added in the current growth run (``(u, v)`` node pairs).
    base_edge : tuple
        The seed edge (``(u, v)`` node pair) of the current growth step.
    plot_params : dict
        Plot configuration (see ``setup_params.py``). Uses ``dpi``,
        ``figsize_map``, ``edge_color_base``, ``edge_color_bikepath``,
        ``edge_color_nw``, ``edge_lw_thick``, ``edge_lw_thin`` and ``fs_title``.
    fig_title : str | None, optional
        Title of the plot.
    bbox : list | tuple | np.ndarray | None, optional
        Spatial extent as ``(left, bottom, right, top)``.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The figure and axis of the plot.
    """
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
    if fig_title is not None:
        ax.set_title(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax


def plot_multiple_corridors(
    g: nx.MultiDiGraph | nx.MultiGraph,
    corridors: dict,
    colors: dict,
    plot_params: dict,
    fig_title: str | None = None,
    bbox: list | tuple | np.ndarray | None = None,
):
    """Plot several corridors on the same network, each in its own color.

    Builds a lookup from edge to corridor id and colors each edge according to
    the corridor it belongs to (via `colors`), leaving all other edges in the
    background style. Lower-numbered corridors are drawn on top of
    higher-numbered ones.

    Parameters
    ----------
    g : nx.MultiDiGraph | nx.MultiGraph
        Street network to plot.
    corridors : dict
        Mapping from corridor id to an iterable of that corridor's edges
        (``(u, v)`` node pairs).
    colors : dict
        Mapping from corridor id to the color used for its edges.
    plot_params : dict
        Plot configuration (see ``setup_params.py``). Uses ``dpi``,
        ``figsize_map``, ``edge_color_nw``, ``edge_lw_thick``, ``edge_lw_thin``
        and ``fs_title``.
    fig_title : str | None, optional
        Title of the plot.
    bbox : list | tuple | np.ndarray | None, optional
        Spatial extent as ``(left, bottom, right, top)``.

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The figure and axis of the plot.
    """
    fig, ax = plt.subplots(dpi=plot_params["dpi"], figsize=plot_params["figsize_map"])
    edge_to_corridor = {
        e: corridor_id for corridor_id, corridor_edges in corridors.items() for e in corridor_edges
    }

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
    if fig_title is not None:
        ax.set_title(fig_title, fontsize=plot_params["fs_title"])

    return fig, ax


def plot_used_nodes(
    g: nx.MultiGraph | nx.MultiDiGraph,
    trips: dict,
    stations: list,
    cmap,
    norm,
    plot_params: dict,
    fig_title: str | None = None,
    cbar: bool = True,
    cbar_orientation: str = "horizontal",
    cbar_extend: str = "neither",
    cbar_label: str = "",
    bbox: list | tuple | np.ndarray | None = None,
):
    """Plot node usage (station load) across a street network.

    Aggregates trip demand onto nodes: for every origin-destination pair present
    in `trips`, the demand is added to both endpoints. Nodes designated as
    `stations` are then drawn as markers colored by their total load via
    `cmap`/`norm`, over a thin background network. The minimum and maximum
    station usage are printed to stdout, and a colorbar is optionally added.

    Parameters
    ----------
    g : nx.MultiGraph | nx.MultiDiGraph
        Street network.
    trips : dict
        Demand keyed by ``(origin, destination)`` node pairs, as returned by
        ``load_trips()``.
    stations : list
        Nodes used as stations, as returned by ``load_trips()``. Only these
        nodes are drawn as markers, and the color scale is anchored to their
        load range.
    cmap : Colormap
        Colormap used to color nodes by load.
    norm : type[Normalize]
        Normalization class (e.g. ``Normalize``) instantiated internally with
        the station load's ``vmin``/``vmax``.
    plot_params : dict | None, optional
        Plot configuration (see ``setup_params.py`` in the ``scripts`` folder).
        Uses ``dpi``, ``figsize_map``, ``node_size``, ``edge_color``,
        ``edge_lw_thin``, ``fs_title``, ``fs_cbar_label`` and ``fs_cbar_ticks``.
    fig_title : str | None, optional
        Optional figure title.
    cbar : bool, default True
        Whether to add a colorbar.
    cbar_orientation : str, default "horizontal"
        Colorbar orientation, ``"horizontal"`` or ``"vertical"``.
    cbar_extend : str, default "neither"
        Colorbar extension arrows (passed to ``fig.colorbar``).
    cbar_label : str, default ""
        Label for the colorbar.
    bbox : list | tuple | np.ndarray | None, optional
        Spatial extent as ``(left, bottom, right, top)``.

    Returns
    -------
    tuple[plt.Figure, plt.Axes, matplotlib.colorbar.Colorbar] or tuple[plt.Figure, plt.Axes]
        The figure, axis, and colorbar if `cbar` is ``True``; otherwise just the
        figure and axis.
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
