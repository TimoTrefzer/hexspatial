"""Loading spatial transcript data into GeoDataFrames."""

import geopandas as gpd


def geodf_from_sdata(
    sdata,
    codewords_included=["predesigned_gene", "custom_gene"],
    qv_filter=20,
    crs="EPSG:3857",
):
    """
    Convert spatial transcript data from SpatialData-zarr to GeoDataFrame.

    Parameters
    ----------
    sdata : SpatialData
        SpatialData object containing a "transcripts" points element.
    codewords_included : list
        Codeword categories to include.
    qv_filter : float
        Minimum quality value to include.
    crs : str
        Coordinate reference system for the GeoDataFrame. Default
        "EPSG:3857" is web mercator.
    """
    # Read in transcript data from zarr store
    tdata = sdata.points["transcripts"].compute()

    # Filter transcript data based on codeword category and quality value
    tdata = tdata[tdata.codeword_category.isin(codewords_included)]
    tdata = tdata[tdata.qv > qv_filter]

    # Convert to GeoDataFrame
    gdf_points = gpd.GeoDataFrame(
        tdata, geometry=gpd.points_from_xy(tdata.x, tdata.y), crs=crs
    )

    return gdf_points
