import pytest

from hexspatial.features import extract_feature_data


class TestExtractFeatureData:
    def test_extracts_gene_expression(self, synthetic_adata):
        df = extract_feature_data(synthetic_adata, "GeneA")
        assert list(df.columns) == ["hex_id", "GeneA"]
        assert len(df) == synthetic_adata.n_obs
        assert df["hex_id"].dtype.kind == "i"
        assert df["GeneA"].dtype.kind == "f"

    def test_extracts_obs_column(self, synthetic_adata):
        df = extract_feature_data(synthetic_adata, "total_counts")
        assert list(df.columns) == ["hex_id", "total_counts"]
        assert len(df) == synthetic_adata.n_obs

    def test_gene_values_match_source_matrix(self, synthetic_adata):
        df = extract_feature_data(synthetic_adata, "GeneB")
        gene_idx = synthetic_adata.var_names.get_loc("GeneB")
        expected = synthetic_adata.X[:, gene_idx].flatten()
        assert (df["GeneB"].to_numpy() == expected).all()

    def test_unknown_feature_raises_keyerror(self, synthetic_adata):
        with pytest.raises(KeyError, match="not_a_real_feature"):
            extract_feature_data(synthetic_adata, "not_a_real_feature")

    def test_hex_id_matches_number_of_hexagons(self, synthetic_adata):
        df = extract_feature_data(synthetic_adata, "GeneC")
        assert set(df["hex_id"]) == set(range(synthetic_adata.n_obs))


class TestCalcHexFeatures:
    KW = dict(hex_size=25, min_total_count=0, min_genes=1, min_cells=1)

    def test_default_mt_regex_flags_mouse_and_human_genes(self, points_with_mt_genes, no_show):
        from hexspatial.features import calc_hex_features

        _, adata = calc_hex_features(points_with_mt_genes, show=False, **self.KW)
        flagged = set(adata.var_names[adata.var["mt"]])
        assert flagged == {"mt-Co1", "mt-Nd2", "MT-CO1"}
        assert (adata.obs["pct_counts_mt"] > 0).any()

    def test_mt_regex_is_a_regular_expression(self, points_with_mt_genes, no_show):
        # previously matched literally with str.startswith -> nothing flagged
        from hexspatial.features import calc_hex_features

        _, adata = calc_hex_features(points_with_mt_genes, mt_regex="^mt-", show=False, **self.KW)
        assert set(adata.var_names[adata.var["mt"]]) == {"mt-Co1", "mt-Nd2"}

    def test_show_false_displays_nothing_and_returns_figures(self, points_with_mt_genes, no_show):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        from hexspatial.features import calc_hex_features

        out = calc_hex_features(points_with_mt_genes, show=False, return_figures=True, **self.KW)
        assert len(out) == 3
        figs = out[2]
        assert set(figs) == {"counts_before", "counts_after", "qc_before", "qc_after"}
        assert all(isinstance(f, Figure) for f in figs.values())
        assert no_show == []
        assert plt.get_fignums() == []

    def test_default_return_is_unchanged(self, points_with_mt_genes, no_show):
        from hexspatial.features import calc_hex_features

        out = calc_hex_features(points_with_mt_genes, **self.KW)
        assert len(out) == 2
        assert len(no_show) == 4


class TestCalcHexTotalcounts:
    def test_show_false(self, synthetic_points, no_show):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        from hexspatial.features import calc_hex_totalcounts

        fig = calc_hex_totalcounts(synthetic_points, hex_size=25, show=False)
        assert isinstance(fig, Figure)
        assert no_show == []
        assert plt.get_fignums() == []
