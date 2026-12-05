"""Pseudocell (hex) feature matrices, QC filtering, and feature extraction."""

import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc

from .grid import geodf_hexgrid


def _finish_figure(fig, show: bool) -> None:
    """Display `fig` (show=True) or close it so that Jupyter's inline
    backend does not display it at the end of the cell (show=False). A
    closed figure can still be saved or displayed with ``display(fig)``."""
    if show:
        plt.show()
    else:
        plt.close(fig)


def calc_hex_totalcounts(
    gdata: "gpd.GeoDataFrame",
    hex_size: float,
    feature_name: str = "feature_name",
    show: bool = True,
) -> "plt.Figure":
    """
    Plot a histogram of total transcript counts per hexagon.

    Useful as a quick diagnostic before choosing a `min_total_count`
    threshold for :func:`calc_hex_features`.

    Parameters
    ----------
    gdata : gpd.GeoDataFrame
        Point-level transcript data (e.g. from
        :func:`hexspatial.io.geodf_from_sdata`).
    hex_size : float
        Hexagon size (distance from center to vertex) passed to
        :func:`hexspatial.grid.geodf_hexgrid`.
    feature_name : str, default "feature_name"
        Column in `gdata` identifying the transcript/gene of each point.
    show : bool, default True
        Display the figure. If False, the figure is closed instead of
        displayed (useful in scripts and rendered notebooks) and only
        returned.

    Returns
    -------
    matplotlib.figure.Figure
        The histogram figure.
    """
    gdf_joined, gdf_hex = geodf_hexgrid(gdata, hex_size=hex_size)

    counts = gdf_joined.groupby(["hex_id", feature_name]).size().unstack(fill_value=0)

    row_sums = counts.sum(axis=1)

    fig = plt.figure(figsize=(6, 4))
    plt.hist(row_sums, bins=100, color="skyblue", edgecolor="black")
    plt.title("Histogram of Row Sums")
    plt.xlabel("Sum of Rows")
    plt.ylabel("Frequency")
    _finish_figure(fig, show)

    return fig


def calc_hex_features(
    gdata: "gpd.GeoDataFrame",
    hex_size: float,
    feature_name: str = "feature_name",
    mt_regex: str = "^[Mm][Tt]-",
    exclude_highly_expressed: bool = False,
    gene_sets: dict = {},
    min_total_count: int = 3000,
    min_genes: int = 10,
    min_cells: int = 3,
    show: bool = True,
    return_figures: bool = False,
) -> tuple:
    """
    Build a pseudocell (hex) x gene count matrix, run QC filtering and
    normalization, and score gene modules.

    Points in `gdata` are assigned to hexagons, aggregated into a
    hex x gene count matrix, filtered by total counts and mitochondrial
    fraction, normalized, and optionally scored against user-supplied
    gene sets via ``scanpy.tl.score_genes``.

    Parameters
    ----------
    gdata : gpd.GeoDataFrame
        Point-level transcript data with a `feature_name` column.
    hex_size : float
        Hexagon size (distance from center to vertex).
    feature_name : str, default "feature_name"
        Column in `gdata` identifying the gene/transcript of each point.
    mt_regex : str, default "^[Mm][Tt]-"
        Regular expression (``re.search`` semantics, i.e. matched anywhere
        unless anchored with ``^``) that flags mitochondrial genes for QC
        (``adata.var["mt"]``, ``pct_counts_mt``). The default matches
        mouse (``mt-Co1``) and human (``MT-CO1``) gene names.
    exclude_highly_expressed : bool, default False
        Passed to ``scanpy.pp.normalize_total``.
    gene_sets : dict, default {}
        Mapping of ``{module_name: [gene, ...]}``. Each entry adds a
        ``score_<module_name>`` column to ``adata.obs`` via
        ``scanpy.tl.score_genes``.
    min_total_count : int, default 3000
        Hexagons with fewer total transcripts than this are dropped.
    min_genes : int, default 10
        Passed to ``scanpy.pp.filter_cells`` (here, "cells" are hexagons).
    min_cells : int, default 3
        Passed to ``scanpy.pp.filter_genes``.
    show : bool, default True
        Display the four diagnostic plots. If False, they are closed
        instead of displayed (see `return_figures`).
    return_figures : bool, default False
        If True, also return the diagnostic figures as a third element.

    Returns
    -------
    gdf_hex : gpd.GeoDataFrame
        The hexagonal grid (unfiltered — includes hexagons dropped from
        `adata`).
    adata : AnnData
        Pseudocell x gene AnnData object with QC metrics, normalized
        counts, and gene-set scores. Raw counts are preserved in
        ``adata.layers["counts"]``.
    figures : dict, only if `return_figures` is True
        ``{"counts_before", "counts_after", "qc_before", "qc_after"}``:
        count histograms and QC violin plots before/after filtering.

    Notes
    -----
    With ``show=True`` (default), displays four diagnostic plots as a side
    effect (count histograms before/after filtering, QC violin plots
    before/after filtering).
    """
    figures = {}
    gdf_joined, gdf_hex = geodf_hexgrid(gdata, hex_size=hex_size)

    counts = gdf_joined.groupby(["hex_id", feature_name]).size().unstack(fill_value=0)

    row_sums = counts.sum(axis=1)
    fig = plt.figure(figsize=(6, 4))
    plt.hist(row_sums, bins=100, color="skyblue", edgecolor="black")
    plt.title("Histogram of Row Sums")
    plt.xlabel("Sum of Rows")
    plt.ylabel("Frequency")
    figures["counts_before"] = fig
    _finish_figure(fig, show)

    print(f"Number of hexagons before filtering: {counts.shape[0]}")
    counts = counts[counts.sum(axis=1) > min_total_count]
    print(f"Number of hexagons after filtering: {counts.shape[0]}")

    row_sums = counts.sum(axis=1)
    fig = plt.figure(figsize=(6, 4))
    plt.hist(row_sums, bins=100, color="skyblue", edgecolor="black")
    plt.title("Histogram of Row Sums")
    plt.xlabel("Sum of Rows")
    plt.ylabel("Frequency")
    figures["counts_after"] = fig
    _finish_figure(fig, show)

    adata = sc.AnnData(counts, counts.index.to_frame(), counts.columns.to_frame())

    # str.contains: regex search (str.startswith would match the pattern
    # literally, so "^Mt-" flagged no gene)
    adata.var["mt"] = adata.var_names.str.contains(mt_regex, regex=True)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, log1p=True)

    grid = sc.pl.violin(
        adata,
        ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
        jitter=0.4,
        multi_panel=True,
        show=False,
    )
    figures["qc_before"] = grid.figure
    _finish_figure(grid.figure, show)

    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)

    grid = sc.pl.violin(
        adata,
        ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
        jitter=0.4,
        multi_panel=True,
        show=False,
    )
    figures["qc_after"] = grid.figure
    _finish_figure(grid.figure, show)

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, exclude_highly_expressed=exclude_highly_expressed)

    for module_name, genes in gene_sets.items():
        sc.tl.score_genes(
            adata,
            gene_list=genes,
            score_name=f"score_{module_name}",
            ctrl_size=50,
        )

    if return_figures:
        return gdf_hex, adata, figures
    return gdf_hex, adata


def extract_feature_data(adata: "sc.AnnData", feature: str) -> pd.DataFrame:
    """
    Extract a single feature's values as a hex_id-indexed DataFrame.

    The feature can be either a gene (looked up in ``adata.var_names``,
    pulling values from ``adata.X``) or a precomputed per-hex column
    (looked up in ``adata.obs.columns``, e.g. a QC metric or gene-set
    score produced by :func:`calc_hex_features`).

    Parameters
    ----------
    adata : AnnData
        Pseudocell (hex) x gene AnnData object. ``adata.obs_names`` is
        expected to be the hex id (as produced by
        :func:`hexspatial.grid.geodf_hexgrid`).
    feature : str
        Either a gene name in ``adata.var_names`` or a column name in
        ``adata.obs``.

    Returns
    -------
    pd.DataFrame
        Two columns: ``hex_id`` (int) and `feature` (float64), one row
        per hexagon.

    Raises
    ------
    KeyError
        If `feature` is not found in either ``adata.var_names`` or
        ``adata.obs.columns``.
    """
    if feature in adata.var_names:
        gene_idx = adata.var_names.get_loc(feature)
        gene_expr = adata[:, gene_idx].X
        if hasattr(gene_expr, "toarray"):
            gene_expr = gene_expr.toarray().flatten()
        else:
            gene_expr = gene_expr.flatten()

        df = pd.Series(gene_expr, index=adata.obs_names, name=feature)
        df = df.to_frame().reset_index()

    elif feature in adata.obs.columns:
        df = adata.obs[[feature]].reset_index()

    else:
        raise KeyError(
            f"'{feature}' was not found in adata.var_names (genes) or "
            f"adata.obs.columns (per-hex metadata/scores). Check spelling, "
            f"or run calc_hex_features first if this is a score column."
        )

    df = df.rename(columns={df.columns[0]: "hex_id"})
    df["hex_id"] = df["hex_id"].astype(int)
    df[feature] = df[feature].astype("float64")

    return df
