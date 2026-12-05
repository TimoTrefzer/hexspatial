import geopandas as gpd
import numpy as np
import scanpy as sc
import pandas as pd
from esda.moran import Moran_Local, Moran_BV, Moran_Local_BV

from hexspatial.stats import local_morans, plot_local_bivariate_autocorrelation


def _make_hex_and_adata(rng, n_hex=20, n_genes=2):
    """A larger synthetic hex grid + AnnData, sized so KNN(k=4) is valid."""
    xs = rng.uniform(0, 100, n_hex)
    ys = rng.uniform(0, 100, n_hex)
    gdf_hex = gpd.GeoDataFrame(
        {"hex_id": range(n_hex)},
        geometry=gpd.points_from_xy(xs, ys).buffer(5),
        crs="EPSG:3857",
    )

    hex_ids = [str(i) for i in range(n_hex)]
    gene_names = [f"Gene{i}" for i in range(n_genes)]
    counts = rng.integers(0, 50, size=(n_hex, n_genes)).astype(float)

    obs = pd.DataFrame(index=pd.Index(hex_ids, name="hex_id"))
    var = pd.DataFrame(index=pd.Index(gene_names, name="gene"))
    adata = sc.AnnData(X=counts, obs=obs, var=var)

    return gdf_hex, adata


class TestLocalMorans:
    def test_returns_moran_local_with_expected_length(self, rng):
        gdf_hex, adata = _make_hex_and_adata(rng)
        lisa = local_morans(adata, gdf_hex, feature="Gene0", k=4)
        assert isinstance(lisa, Moran_Local)
        assert len(lisa.Is) == gdf_hex.shape[0]


class TestBivariateAutocorrelation:
    def test_returns_expected_types_and_shapes(self, rng):
        gdf_hex, adata = _make_hex_and_adata(rng, n_genes=2)
        moran_bv, moran_loc_bv, gdf_test = plot_local_bivariate_autocorrelation(
            adata, gdf_hex, feature_1="Gene0", feature_2="Gene1", k=4
        )
        assert isinstance(moran_bv, Moran_BV)
        assert isinstance(moran_loc_bv, Moran_Local_BV)
        assert len(gdf_test) == gdf_hex.shape[0]


class TestShowOption:
    def test_local_morans_show_false(self, rng, no_show):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        gdf_hex, adata = _make_hex_and_adata(rng)
        lisa, fig = local_morans(adata, gdf_hex, feature="Gene0", k=4, show=False,
                                 return_figure=True)
        assert isinstance(lisa, Moran_Local)
        assert isinstance(fig, Figure)
        assert no_show == []
        assert plt.get_fignums() == []

    def test_local_morans_default_return_is_unchanged(self, rng, no_show):
        gdf_hex, adata = _make_hex_and_adata(rng)
        lisa = local_morans(adata, gdf_hex, feature="Gene0", k=4)
        assert isinstance(lisa, Moran_Local)
        assert len(no_show) == 1

    def test_bivariate_show_false(self, rng, no_show):
        import matplotlib.pyplot as plt

        gdf_hex, adata = _make_hex_and_adata(rng, n_genes=2)
        out = plot_local_bivariate_autocorrelation(
            adata, gdf_hex, feature_1="Gene0", feature_2="Gene1", k=4, show=False,
            return_figures=True,
        )
        assert len(out) == 4
        assert set(out[3]) == {"local", "combination"}
        assert no_show == []
        assert plt.get_fignums() == []
