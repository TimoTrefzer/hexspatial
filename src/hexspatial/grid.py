"""Hexagonal grid construction and point-to-hex assignment."""

from typing import Optional

import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon


def _align_points_crs(gdf_points: "gpd.GeoDataFrame", crs: Optional[str]):
    """
    Resolve which CRS to build the hex grid in, reprojecting
    `gdf_points` if necessary so the grid and the points always end up
    in the same CRS.

    - If `crs` is None, use `gdf_points`'s own CRS (no reprojection).
    - If `gdf_points` has no CRS set, assume it is already in `crs`
      (or raise if `crs` is also None — there's nothing to go on).
    - If `gdf_points` has a CRS that differs from `crs`, reproject a
      copy of `gdf_points` into `crs`.

    Returns
    -------
    gdf_points : gpd.GeoDataFrame
        Possibly-reprojected copy of the input (unchanged if no
        reprojection was needed).
    resolved_crs
        The CRS both `gdf_points` and the resulting hex grid are in.
    """
    if gdf_points.crs is None:
        if crs is None:
            raise ValueError(
                "gdf_points has no CRS set and no `crs` was provided; "
                "specify one explicitly, e.g. crs='EPSG:3857', or set "
                "gdf_points.crs before calling."
            )
        return gdf_points, crs

    if crs is None:
        return gdf_points, gdf_points.crs

    if gdf_points.crs != crs:
        gdf_points = gdf_points.to_crs(crs)

    return gdf_points, crs


def hex_grid(xmin: float, xmax: float, ymin: float, ymax: float, hex_size: float) -> list:
    """
    Create a hexagonal grid covering given bounds.

    Parameters
    ----------
    xmin, xmax, ymin, ymax : float
        Bounding box to cover.
    hex_size : float
        Distance from hexagon center to vertex (approx spacing). Must be
        positive.

    Returns
    -------
    list of shapely.geometry.Polygon
        Hexagons covering the bounding box (with a small margin), in
        column-major order.

    Examples
    --------
    >>> hexes = hex_grid(0, 100, 0, 100, hex_size=10)
    >>> len(hexes) > 0
    True
    """
    dx = 3 / 2 * hex_size
    dy = np.sqrt(3) * hex_size

    cols = np.arange(xmin - dx, xmax + dx, dx)
    rows = np.arange(ymin - dy, ymax + dy, dy)

    hexes = []
    for i, x in enumerate(cols):
        for j, y in enumerate(rows):
            # shift odd columns
            x_offset = x
            y_offset = y + (dy / 2 if i % 2 else 0)
            hexagon = Polygon(
                [
                    (
                        x_offset + hex_size * np.cos(np.pi / 3 * k),
                        y_offset + hex_size * np.sin(np.pi / 3 * k),
                    )
                    for k in range(6)
                ]
            )
            hexes.append(hexagon)
    return hexes


def geodf_hexgrid(
    gdf_points: "gpd.GeoDataFrame", hex_size: float, crs: Optional[str] = None
) -> tuple:
    """
    Create a hexagonal grid covering the bounds of the given GeoDataFrame
    and assign each point to a hexagon via a spatial join.

    Parameters
    ----------
    gdf_points : gpd.GeoDataFrame
        GeoDataFrame with point geometries.
    hex_size : float
        Size of hexagons in the grid (distance from center to vertex).
    crs : str, optional
        Coordinate reference system for the hex grid. If None
        (default), the grid is built in `gdf_points`'s own CRS. If
        given and it differs from `gdf_points`'s CRS, `gdf_points` is
        reprojected into `crs` first so the grid and points always
        share one CRS.

    Returns
    -------
    gdf_joined : gpd.GeoDataFrame
        gdf_points (reprojected into `crs` if requested) with an added
        "hex_id" column.
    gdf_hex : gpd.GeoDataFrame
        The hexagonal grid, in the same CRS as `gdf_joined`.
    """
    gdf_points, resolved_crs = _align_points_crs(gdf_points, crs)

    xmin, ymin, xmax, ymax = gdf_points.total_bounds
    hexes = hex_grid(xmin, xmax, ymin, ymax, hex_size)
    gdf_hex = gpd.GeoDataFrame({"hex_id": range(len(hexes))}, geometry=hexes, crs=resolved_crs)

    gdf_joined = gpd.sjoin(gdf_points, gdf_hex, predicate="within")

    return gdf_joined, gdf_hex


def geodf_grid_features(
    gdf_points: "gpd.GeoDataFrame",
    hex_size: float,
    feature_name: str,
    feature_of_interest: list,
    crs: Optional[str] = None,
) -> "gpd.GeoDataFrame":
    """
    Calculate per-hex counts of total points and points matching a feature
    of interest.

    Parameters
    ----------
    gdf_points : gpd.GeoDataFrame
        GeoDataFrame with point geometries and a feature column.
    hex_size : float
        Size of hexagons in the grid (distance from center to vertex).
    feature_name : str
        Name of the column in gdf_points to check for features.
    feature_of_interest : list
        Feature values to count as matches.
    crs : str, optional
        Coordinate reference system for the hex grid. If None
        (default), the grid is built in `gdf_points`'s own CRS. If
        given and it differs from `gdf_points`'s CRS, points are
        reprojected into `crs` first so the grid and points always
        share one CRS.

    Returns
    -------
    gpd.GeoDataFrame
        Hex grid with `total_points` and `feature_count` columns.
        Hexagons with no assigned points have both set to 0.

    Notes
    -----
    Mutates `gdf_points` in place: the `feature_name` column is
    overwritten with "yes"/"no" labels. If reprojection is needed, the
    reprojected copy (not the original) is what gets this treatment.
    """
    gdf_points, resolved_crs = _align_points_crs(gdf_points, crs)

    gdf_points[feature_name] = gdf_points[feature_name].isin(feature_of_interest).map(
        {True: "yes", False: "no"}
    )

    feature_check = "yes"

    xmin, ymin, xmax, ymax = gdf_points.total_bounds
    hexes = hex_grid(xmin, xmax, ymin, ymax, hex_size)
    gdf_hex = gpd.GeoDataFrame({"hex_id": range(len(hexes))}, geometry=hexes, crs=resolved_crs)

    joined = gpd.sjoin(gdf_points, gdf_hex, predicate="within")

    counts = (
        joined.groupby("hex_id")
        .agg(
            total_points=(feature_name, "count"),
            feature_count=(feature_name, lambda x: (x == feature_check).sum()),
        )
        .reset_index()
    )

    gdf_hex = gdf_hex.merge(counts, on="hex_id", how="left").fillna(0)

    return gdf_hex
