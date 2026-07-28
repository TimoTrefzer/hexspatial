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
