"""Shared pytest fixtures: synthetic point data, hex grids, and AnnData."""

import matplotlib

matplotlib.use("Agg")  # noqa: E402 -- must run before importing pyplot anywhere

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from shapely.geometry import Point


@pytest.fixture
def rng():
    return np.random.default_rng(seed=0)


@pytest.fixture
def synthetic_points(rng):
    """
    A small GeoDataFrame of point 'transcripts' scattered over a
    100x100 unit square, labeled with one of three synthetic genes.
    """
    n = 300
    xs = rng.uniform(0, 100, n)
    ys = rng.uniform(0, 100, n)
    genes = rng.choice(["GeneA", "GeneB", "GeneC"], size=n)

    gdf = gpd.GeoDataFrame(
        {"feature_name": genes},
        geometry=[Point(x, y) for x, y in zip(xs, ys)],
        crs="EPSG:3857",
    )
    return gdf


@pytest.fixture
def synthetic_hex_grid(synthetic_points):
    """A coarse hex grid (few hexagons) with synthetic_points assigned."""
    from hexspatial.grid import geodf_hexgrid

    gdf_joined, gdf_hex = geodf_hexgrid(synthetic_points, hex_size=25)
    return gdf_joined, gdf_hex


@pytest.fixture
def synthetic_adata(rng):
    """
    A small pseudocell (hex) x gene AnnData object, mimicking the output
    of calc_hex_features: obs_names/index named 'hex_id', a couple of
    genes, and an obs column to exercise the non-gene extraction path.
    """
    n_hex, n_genes = 6, 3
    hex_ids = [str(i) for i in range(n_hex)]
    gene_names = ["GeneA", "GeneB", "GeneC"][:n_genes]

    counts = rng.integers(0, 50, size=(n_hex, n_genes))

    obs = pd.DataFrame(index=pd.Index(hex_ids, name="hex_id"))
    obs["total_counts"] = counts.sum(axis=1).astype(float)

    var = pd.DataFrame(index=pd.Index(gene_names, name="gene"))

    adata = sc.AnnData(X=counts.astype(float), obs=obs, var=var)
    return adata
