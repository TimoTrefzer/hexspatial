"""hexspatial: hexagonal binning and spatial statistics for spatial transcriptomics."""

from .io import geodf_from_sdata
from .grid import hex_grid, geodf_hexgrid, geodf_grid_features
from .features import calc_hex_totalcounts, calc_hex_features, extract_feature_data
from .plotting import plot_hex_feature, plot_hex_counts
from .stats import local_morans, plot_local_bivariate_autocorrelation

__all__ = [
    "geodf_from_sdata",
    "hex_grid",
    "geodf_hexgrid",
    "geodf_grid_features",
    "calc_hex_totalcounts",
    "calc_hex_features",
    "extract_feature_data",
    "plot_hex_feature",
    "plot_hex_counts",
    "local_morans",
    "plot_local_bivariate_autocorrelation",
]

__version__ = "0.1.0"
