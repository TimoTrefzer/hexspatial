"""Spatial autocorrelation statistics (local and bivariate Moran's I)."""

import matplotlib.pyplot as plt
import esda
from libpysal import weights
from splot import esda as esdaplot
from esda.moran import Moran_BV, Moran_Local_BV

from .features import _finish_figure, extract_feature_data


def local_morans(
    adata: "sc.AnnData",
    gdf_hex: "gpd.GeoDataFrame",
    feature: str,
    k: int = 8,
    pval: float = 0.05,
    w_transform: str = "R",
    path: str = None,
    show: bool = True,
    return_figure: bool = False,
) -> "esda.moran.Moran_Local":
    """
    Compute local Moran's I for a single feature across the hex grid and
    plot the resulting LISA cluster map at two significance thresholds.

    Parameters
    ----------
    adata : AnnData
        Pseudocell x gene AnnData object.
    gdf_hex : gpd.GeoDataFrame
        Hexagonal grid with a `hex_id` column matching `adata.obs_names`.
    feature : str
        Gene name or `adata.obs` column to test, passed to
        :func:`hexspatial.features.extract_feature_data`.
    k : int, default 8
        Number of nearest neighbors used to build the spatial weights
        matrix (``libpysal.weights.KNN``). Must be less than the number
        of hexagons with data.
    pval : float, default 0.05
        Significance threshold for the second cluster map panel.
    w_transform : str, default "R"
        Transform applied to the spatial weights matrix (see
        ``libpysal.weights.W.transform``); "R" row-standardizes.
    path : str, optional
        If given, saves the figure as a PDF to this path.
    show : bool, default True
        Display the cluster maps. If False, the figure is closed instead
        of displayed (it is still saved to `path` and can be returned).
    return_figure : bool, default False
        If True, return ``(lisa, fig)`` instead of ``lisa``.

    Returns
    -------
    esda.moran.Moran_Local
        Fitted local Moran's I result. Notable attributes include
        ``.Is`` (local I values) and ``.p_sim`` (simulated p-values).
    fig : matplotlib.figure.Figure, only if `return_figure` is True
        The cluster map figure.
    """
    df_features = extract_feature_data(adata, feature)

    gdf_test = gdf_hex.merge(df_features, on="hex_id", how="inner").fillna(0)

    w = weights.distance.KNN.from_dataframe(gdf_test, k=k)
    w.transform = w_transform

    lisa = esda.moran.Moran_Local(gdf_test[feature], w)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    esdaplot.lisa_cluster(lisa, gdf_test, p=1, ax=axes[0])
    axes[0].set_title(f"{feature} - Local Autocorrelation Cluster (p=1)")

    esdaplot.lisa_cluster(lisa, gdf_test, p=pval, ax=axes[1])
    axes[1].set_title(f"{feature} - Local Autocorrelation Cluster (p={pval})")

    plt.tight_layout()

    if path:
        fig.savefig(path, format="pdf", bbox_inches="tight")

    _finish_figure(fig, show)

    if return_figure:
        return lisa, fig
    return lisa


def plot_local_bivariate_autocorrelation(
    adata: "sc.AnnData",
    gdf_hex: "gpd.GeoDataFrame",
    feature_1: str,
    feature_2: str,
    feature_plot: str = None,
    pval: float = 0.05,
    w_transform: str = "R",
    k: int = 8,
    path: str = None,
    show: bool = True,
    return_figures: bool = False,
) -> tuple:
    """
    Compute and plot local bivariate Moran's I between two features.

    Tests whether high/low values of `feature_1` at one hexagon are
    spatially associated with high/low values of `feature_2` at
    neighboring hexagons.

    Parameters
    ----------
    adata : AnnData
        Pseudocell x gene AnnData object.
    gdf_hex : gpd.GeoDataFrame
        Hexagonal grid with a `hex_id` column matching `adata.obs_names`.
    feature_1, feature_2 : str
        Gene names or `adata.obs` columns to test, passed to
        :func:`hexspatial.features.extract_feature_data`.
    feature_plot : str, optional
        Which feature's values to use for the cluster-combination plot.
        Defaults to `feature_1`.
    pval : float, default 0.05
        Significance threshold used in the combination plot.
    w_transform : str, default "R"
        Transform applied to the spatial weights matrix; "R"
        row-standardizes.
    k : int, default 8
        Number of nearest neighbors for the spatial weights matrix.
        Must be less than the number of hexagons with data.
    path : str, optional
        If given, saves the combination figure as a PDF to this path.
    show : bool, default True
        Display the figures. If False, they are closed instead of
        displayed (the combination figure is still saved to `path`).
    return_figures : bool, default False
        If True, also return the figures as a fourth element.

    Returns
    -------
    moran_bv : esda.moran.Moran_BV
        Global bivariate Moran's I result.
    moran_loc_bv : esda.moran.Moran_Local_BV
        Local bivariate Moran's I result.
    gdf_test : gpd.GeoDataFrame
        The hex grid merged with both features' values, as used in the
        calculation.
    figures : dict, only if `return_figures` is True
        ``{"local", "combination"}``: the local bivariate map
        (``Moran_Local_BV.plot``) and the combination figure.
    """
    df_features_1 = extract_feature_data(adata, feature_1)
    df_features_2 = extract_feature_data(adata, feature_2)

    gdf_test = gdf_hex.merge(df_features_1, on="hex_id", how="inner").fillna(0)
    gdf_test = gdf_test.merge(df_features_2, on="hex_id", how="inner").fillna(0)

    x = gdf_test[feature_1].values
    y = gdf_test[feature_2].values

    w = weights.distance.KNN.from_dataframe(gdf_test, k=k)
    w.transform = w_transform

    moran_bv = Moran_BV(x, y, w)
    moran_loc_bv = Moran_Local_BV(x, y, w)

    if feature_plot is None:
        feature_plot = feature_1

    fig_local = moran_loc_bv.plot(gdf_test).figure

    axes_array = moran_loc_bv.plot_combination(gdf_test, feature_plot, crit_value=pval)

    fig = axes_array[0].figure

    if path:
        fig.savefig(path, format="pdf", bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig_local)
        plt.close(fig)

    if return_figures:
        return moran_bv, moran_loc_bv, gdf_test, {"local": fig_local, "combination": fig}
    return moran_bv, moran_loc_bv, gdf_test
