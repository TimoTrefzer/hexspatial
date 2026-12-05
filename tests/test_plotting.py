import geopandas as gpd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from hexspatial.plotting import plot_hex_feature, plot_hex_counts


class TestPlotHexFeature:
    def test_returns_figure_and_axes(self, synthetic_adata):
        # hex grid whose hex_id values match the synthetic AnnData's obs_names
        gdf_hex = gpd.GeoDataFrame(
            {"hex_id": range(synthetic_adata.n_obs)},
            geometry=gpd.points_from_xy(
                range(synthetic_adata.n_obs), [0] * synthetic_adata.n_obs
            ).buffer(1),
            crs="EPSG:3857",
        )
        fig, ax = plot_hex_feature(synthetic_adata, gdf_hex, feature="GeneA")
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_reuses_provided_axes(self, synthetic_adata):
        import matplotlib.pyplot as plt

        gdf_hex = gpd.GeoDataFrame(
            {"hex_id": range(synthetic_adata.n_obs)},
            geometry=gpd.points_from_xy(
                range(synthetic_adata.n_obs), [0] * synthetic_adata.n_obs
            ).buffer(1),
            crs="EPSG:3857",
        )
        _, ax_in = plt.subplots()
        fig, ax_out = plot_hex_feature(synthetic_adata, gdf_hex, feature="GeneA", ax=ax_in)
        assert ax_out is ax_in


class TestPlotHexCounts:
    def test_returns_figure_and_axes(self):
        gdf_hex = gpd.GeoDataFrame(
            {
                "hex_id": range(5),
                "total_points": [500, 1500, 2000, 100, 3000],
            },
            geometry=gpd.points_from_xy(range(5), [0] * 5).buffer(1),
            crs="EPSG:3857",
        )
        fig, ax = plot_hex_counts(gdf_hex, column="total_points", title="test")
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_filters_below_min_total_count(self):
        gdf_hex = gpd.GeoDataFrame(
            {
                "hex_id": range(3),
                "total_points": [10, 5000, 20],
            },
            geometry=gpd.points_from_xy(range(3), [0] * 3).buffer(1),
            crs="EPSG:3857",
        )
        # only the middle hexagon (5000) survives a min_total_count of 1000
        fig, ax = plot_hex_counts(
            gdf_hex, column="total_points", title="test", min_total_count=1000
        )
        assert isinstance(fig, Figure)


class TestShowOption:
    def _grid(self, n):
        return gpd.GeoDataFrame(
            {"hex_id": range(n)},
            geometry=gpd.points_from_xy(range(n), [0] * n).buffer(1),
            crs="EPSG:3857",
        )

    def test_show_false_closes_own_figure(self, synthetic_adata, no_show):
        import matplotlib.pyplot as plt

        fig, ax = plot_hex_feature(synthetic_adata, self._grid(synthetic_adata.n_obs),
                                   feature="GeneA", show=False)
        assert isinstance(fig, Figure)
        assert no_show == []
        assert plt.get_fignums() == []

    def test_show_false_keeps_callers_figure_open(self, synthetic_adata, no_show):
        import matplotlib.pyplot as plt

        fig_in, ax_in = plt.subplots()
        plot_hex_feature(synthetic_adata, self._grid(synthetic_adata.n_obs), feature="GeneA",
                         ax=ax_in, show=False)
        assert no_show == []
        assert fig_in.number in plt.get_fignums()

    def test_plot_hex_counts_show_false(self, no_show):
        import matplotlib.pyplot as plt

        g = self._grid(5).assign(total_points=[10, 2000, 3000, 4000, 5000])
        fig, ax = plot_hex_counts(g, "total_points", "t", show=False)
        assert no_show == []
        assert plt.get_fignums() == []
