# hexspatial

Hexagonal binning and spatial statistics utilities for spatial transcriptomics
data (SpatialData / geopandas / scanpy / pysal-based).

## Installation

```bash
conda create -n hexspatial python=3.12 pip git
pip install git+https://github.com/TimoTrefzer/hexspatial.git
```

For local development:

```bash
git clone https://github.com/TimoTrefzer/hexspatial.git
cd hexspatial
pip install -e ".[dev]"
```

## Usage

```python
import hexspatial as hs

# Load transcripts from a SpatialData zarr store into a GeoDataFrame
gdf_points = hs.geodf_from_sdata(sdata)

# Build a pseudocell (hex) x gene AnnData object with QC + normalization
gdf_hex, adata = hs.calc_hex_features(
    gdf_points, hex_size=50, feature_name="feature_name", gene_sets: dict = {}
)

# Plot a gene's expression across the hex grid
hs.plot_hex_feature(adata, gdf_hex, feature="Gene1")

# Local spatial autocorrelation
lisa = hs.local_morans(adata, gdf_hex, feature="Gene1")
```

Functions that plot accept `show=False` (scripts, rendered notebooks): the
figures are then closed instead of displayed, and can be returned, e.g.

```python
gdf_hex, adata, figs = hs.calc_hex_features(
    gdf_points, hex_size=50, show=False, return_figures=True
)
lisa, fig = hs.local_morans(adata, gdf_hex, feature="Gene1", show=False, return_figure=True)
```

Mitochondrial genes are flagged with the regular expression `mt_regex`
(default `"^[Mm][Tt]-"`: mouse `mt-Co1` and human `MT-CO1`).

## Module layout

- `hexspatial.io` — loading transcript data into GeoDataFrames
- `hexspatial.grid` — hexagonal grid construction and point assignment
- `hexspatial.features` — pseudocell feature matrices, QC, normalization
- `hexspatial.plotting` — hex map plotting
- `hexspatial.stats` — local and bivariate Moran's I spatial statistics

## License

MIT
