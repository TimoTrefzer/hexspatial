"""Plotting hexagonal maps of features and counts."""

from typing import Optional, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .features import _finish_figure, extract_feature_data


def plot_hex_feature(
    adata: "sc.AnnData",
    gdf_hex: gpd.GeoDataFrame,
    feature: str,
    cmap: str = "viridis",
    title: str = "",
    figsize: tuple = (8, 6),
    ax: Optional[Axes] = None,
    show: bool = True,
) -> Tuple[Figure, Axes]:
    """
    Plot a hex map colored by a gene's expression or an `adata.obs` column.

    Parameters
    ----------
    adata : AnnData
        Pseudocell x gene AnnData object.
    gdf_hex : gpd.GeoDataFrame
        Hexagonal grid with a `hex_id` column matching `adata.obs_names`.
    feature : str
        Gene name or `adata.obs` column to plot, passed to
        :func:`hexspatial.features.extract_feature_data`.
    cmap : str, default "viridis"
        Matplotlib colormap.
    title : str, default ""
        Plot title.
    figsize : tuple, default (8, 6)
        Figure size if `ax` is None.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure and axes are created.
    show : bool, default True
        Display the figure. If False, it is not displayed: a figure created
        here is closed (and returned); a figure passed in via `ax` is left
        open for the caller (e.g. to fill other panels first).

    Returns
    -------
    Tuple[Figure, Axes]
        The figure and axes of the plot.
    """
    df_features = extract_feature_data(adata, feature)

    gdf_plot = gdf_hex.merge(df_features, on="hex_id", how="inner").fillna(0)

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    gdf_plot.plot(column=feature, cmap=cmap, edgecolor="none", ax=ax, legend=True)
    ax.set_title(title)

    if show or own_fig:
        _finish_figure(fig, show)

    return fig, ax


def plot_hex_counts(
    gdf_hex: gpd.GeoDataFrame,
    column: str,
    title: str,
    min_total_count: int = 1000,
    cmap: str = "viridis",
    ax: Optional[Axes] = None,
    figsize: Tuple[int, int] = (8, 8),
    show: bool = True,
) -> Tuple[Figure, Axes]:
    """
    Plot hexagons from a GeoDataFrame colored by a specified column.

    Parameters
    ----------
    gdf_hex : gpd.GeoDataFrame
        GeoDataFrame containing hexagon geometries and data.
    column : str
        Column name to color the hexagons by.
    title : str
        Title of the plot.
    min_total_count : int, optional
        Minimum total points per hex to include (default is 1000).
    cmap : str, optional
        Matplotlib colormap to use (default is 'viridis').
    ax : Optional[Axes], optional
        Axes object to plot on. If None, a new figure and axes are created.
    figsize : Tuple[int, int], optional
        Figure size if ax is None (default is (8, 8)).
    show : bool, default True
        Display the figure. If False, it is not displayed: a figure created
        here is closed (and returned); a figure passed in via `ax` is left
        open for the caller.

    Returns
    -------
    Tuple[Figure, Axes]
        The figure and axes objects of the plot.
    """
    gdf_filtered = gdf_hex[gdf_hex.total_points > min_total_count]

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    gdf_filtered.plot(column=column, cmap=cmap, edgecolor="none", ax=ax, legend=True)
    ax.set_title(title)

    if show or own_fig:
        _finish_figure(fig, show)

    return fig, ax
