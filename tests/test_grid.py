import geopandas as gpd
import pytest
from shapely.geometry import Point

from hexspatial.grid import hex_grid, geodf_hexgrid, geodf_grid_features


class TestHexGrid:
    def test_covers_bounds(self):
        hexes = hex_grid(0, 100, 0, 100, hex_size=10)
        assert len(hexes) > 0

    def test_hexagons_are_valid_polygons(self):
        hexes = hex_grid(0, 100, 0, 100, hex_size=10)
        assert all(h.is_valid for h in hexes)
        assert all(len(list(h.exterior.coords)) == 7 for h in hexes)  # 6 verts + closing point

    @pytest.mark.parametrize("hex_size", [5, 10, 25])
    def test_smaller_hex_size_means_more_hexagons(self, hex_size):
        n_small = len(hex_grid(0, 100, 0, 100, hex_size=hex_size))
        n_large = len(hex_grid(0, 100, 0, 100, hex_size=hex_size * 2))
        assert n_small >= n_large

    def test_degenerate_bbox_does_not_raise(self):
        # xmin == xmax: should still return something sensible, not crash
        hexes = hex_grid(0, 0, 0, 100, hex_size=10)
        assert isinstance(hexes, list)


class TestGeodfHexgrid:
    def test_every_point_gets_a_hex_id(self, synthetic_points):
        gdf_joined, gdf_hex = geodf_hexgrid(synthetic_points, hex_size=25)
        assert "hex_id" in gdf_joined.columns
        assert gdf_joined["hex_id"].notna().all()

    def test_point_assigned_to_containing_hexagon(self, synthetic_points):
        gdf_joined, gdf_hex = geodf_hexgrid(synthetic_points, hex_size=25)
        # spot-check a handful of points: each assigned hex must actually
        # contain that point
        sample = gdf_joined.sample(min(20, len(gdf_joined)), random_state=0)
        for _, row in sample.iterrows():
            hex_geom = gdf_hex.loc[gdf_hex["hex_id"] == row["hex_id"], "geometry"].iloc[0]
            assert hex_geom.contains(row.geometry) or hex_geom.touches(row.geometry)

    def test_default_crs_matches_input_points(self, synthetic_points):
        # crs=None (default) should build the grid in the points' own CRS,
        # not force a reprojection
        _, gdf_hex = geodf_hexgrid(synthetic_points, hex_size=25)
        assert gdf_hex.crs == synthetic_points.crs

    def test_mismatched_crs_reprojects_points_not_just_grid(self, synthetic_points):
        # points are EPSG:3857; request EPSG:4326 (lat/lon) for the grid
        gdf_joined, gdf_hex = geodf_hexgrid(synthetic_points, hex_size=25, crs="EPSG:4326")

        assert gdf_hex.crs == "EPSG:4326"
        assert gdf_joined.crs == "EPSG:4326"
        # after reprojecting to lat/lon, coordinates should look like
        # degrees, not meters (original points were in [0, 100])
        assert gdf_joined.geometry.x.abs().max() < 180
        assert gdf_joined.geometry.y.abs().max() < 90
        # and every point should still land inside its assigned hexagon
        for _, row in gdf_joined.sample(min(10, len(gdf_joined)), random_state=0).iterrows():
            hex_geom = gdf_hex.loc[gdf_hex["hex_id"] == row["hex_id"], "geometry"].iloc[0]
            assert hex_geom.contains(row.geometry) or hex_geom.touches(row.geometry)

    def test_no_crs_anywhere_raises(self):
        gdf_no_crs = gpd.GeoDataFrame(
            {"feature_name": ["GeneA", "GeneB"]},
            geometry=[Point(0, 0), Point(10, 10)],
            crs=None,
        )
        with pytest.raises(ValueError, match="no CRS"):
            geodf_hexgrid(gdf_no_crs, hex_size=25)

    def test_output_crs_matches_requested(self, synthetic_points):
        _, gdf_hex = geodf_hexgrid(synthetic_points, hex_size=25, crs="EPSG:4326")
        assert gdf_hex.crs.to_string() == "EPSG:4326"


class TestGeodfGridFeatures:
    def test_counts_are_non_negative_and_consistent(self, synthetic_points):
        gdf_hex = geodf_grid_features(
            synthetic_points,
            hex_size=25,
            feature_name="feature_name",
            feature_of_interest=["GeneA"],
        )
        assert (gdf_hex["total_points"] >= 0).all()
        assert (gdf_hex["feature_count"] >= 0).all()
        assert (gdf_hex["feature_count"] <= gdf_hex["total_points"]).all()

    def test_empty_hexagons_get_zero_not_nan(self, synthetic_points):
        # a hex_size much smaller than the point spread guarantees some
        # empty hexagons at the edges
        gdf_hex = geodf_grid_features(
            synthetic_points,
            hex_size=5,
            feature_name="feature_name",
            feature_of_interest=["GeneA"],
        )
        assert gdf_hex["total_points"].isna().sum() == 0
