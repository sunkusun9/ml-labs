import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from mllabs import ColSelector
from mllabs._data_wrapper import PandasWrapper, NumpyWrapper

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    pl = None
    HAS_POLARS = False

requires_polars = pytest.mark.skipif(not HAS_POLARS, reason="polars not installed")

from mllabs.processor import (
    CatConverter,
    CatPairCombiner,
    CatOOVFilter,
    FrequencyEncoder,
    TypeConverter,
)

if HAS_POLARS:
    from mllabs.processor import (
        PolarsLoader,
        ExprProcessor,
        PandasConverter,
    )


@pytest.fixture
def sample_csv(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("a,b,c\n1,2.5,x\n2,3.5,y\n3,4.5,z\n")
    return str(csv_path)


@pytest.fixture
def sample_csv_list(tmp_path):
    csv1 = tmp_path / "sample1.csv"
    csv2 = tmp_path / "sample2.csv"
    csv1.write_text("a,b,c\n1,2.5,x\n2,3.5,y\n")
    csv2.write_text("a,b,c\n3,4.5,z\n4,5.5,w\n")
    return [str(csv1), str(csv2)]


@pytest.fixture
def sample_polars_df():
    if not HAS_POLARS:
        pytest.skip("polars not installed")
    return pl.DataFrame({
        "a": [1, 2, 3],
        "b": [2.5, 3.5, 4.5],
        "c": ["x", "y", "z"],
    })


@pytest.fixture
def sample_pandas_df():
    return pd.DataFrame({
        "a": [1, 2, 3],
        "b": [2.5, 3.5, 4.5],
        "c": ["x", "y", "z"],
    })


@requires_polars
class TestPolarsLoader:
    def test_fit_single_csv(self, sample_csv):
        loader = PolarsLoader()
        loader.fit(sample_csv)
        assert hasattr(loader, 'df_type_')
        assert hasattr(loader, 'pl_type_')
        assert loader.fitted_ is True

    def test_fit_csv_list(self, sample_csv_list):
        loader = PolarsLoader()
        loader.fit(sample_csv_list)
        assert loader.fitted_ is True

    def test_transform_single_csv(self, sample_csv):
        loader = PolarsLoader()
        loader.fit(sample_csv)
        result = loader.transform(sample_csv)
        assert isinstance(result, pl.DataFrame)
        assert len(result) == 3
        assert result.columns == ["a", "b", "c"]

    def test_transform_csv_list(self, sample_csv_list):
        loader = PolarsLoader()
        loader.fit(sample_csv_list)
        result = loader.transform(sample_csv_list)
        assert isinstance(result, pl.DataFrame)
        assert len(result) == 4

    def test_get_feature_names_out(self, sample_csv):
        loader = PolarsLoader()
        loader.fit(sample_csv)
        names = loader.get_feature_names_out()
        assert "a" in names
        assert "b" in names
        assert "c" in names

    def test_get_params(self):
        loader = PolarsLoader(predefined_types={"a": pl.Int32}, read_method="read_csv")
        params = loader.get_params()
        assert params["predefined_types"] == {"a": pl.Int32}
        assert params["read_method"] == "read_csv"
        assert params["safe_cast"] is True

    def test_predefined_types(self, sample_csv):
        loader = PolarsLoader(predefined_types={"a": pl.Int32})
        loader.fit(sample_csv)
        result = loader.transform(sample_csv)
        assert result["a"].dtype == pl.Int32

    def test_predefined_categorical_on_numeric_column_normalizes_format(self, tmp_path):
        # "1" and "1.0" are the same numeric value but distinct raw CSV tokens --
        # reading straight into Categorical would key on the raw text and split them.
        csv_path = tmp_path / "mixed_format.csv"
        csv_path.write_text("grade\n1\n2\n3\n1.0\n2\n")
        loader = PolarsLoader(predefined_types={"grade": pl.Categorical})
        loader.fit(str(csv_path))
        result = loader.transform(str(csv_path))
        assert result["grade"].dtype == pl.Categorical
        assert set(result["grade"].unique().to_list()) == {"1.0", "2.0", "3.0"}

    def test_predefined_categorical_safe_cast_false_keeps_raw_text_split(self, tmp_path):
        csv_path = tmp_path / "mixed_format.csv"
        csv_path.write_text("grade\n1\n2\n3\n1.0\n2\n")
        loader = PolarsLoader(predefined_types={"grade": pl.Categorical}, safe_cast=False)
        loader.fit(str(csv_path))
        result = loader.transform(str(csv_path))
        assert set(result["grade"].unique().to_list()) == {"1", "1.0", "2", "3"}

    def test_predefined_categorical_skips_when_column_absent(self, tmp_path):
        # column targeted by predefined_types isn't present in the file being
        # transformed (e.g. a later file in a multi-file list with a different
        # schema) -- the two-stage cast must not choke on a missing column.
        fit_csv = tmp_path / "has_grade.csv"
        fit_csv.write_text("grade,name\n1,a\n2,b\n")
        other_csv = tmp_path / "no_grade.csv"
        other_csv.write_text("name\nc\nd\n")

        loader = PolarsLoader(predefined_types={"grade": pl.Categorical})
        loader.fit(str(fit_csv))
        result = loader.transform(str(other_csv))
        assert result.columns == ["name"]

    def test_predefined_categorical_on_string_column_untouched(self, sample_csv):
        loader = PolarsLoader(predefined_types={"c": pl.Categorical})
        loader.fit(sample_csv)
        assert loader._numeric_to_cat_cols_ == []
        result = loader.transform(sample_csv)
        assert result["c"].dtype == pl.Categorical


@requires_polars
class TestExprProcessor:
    def test_with_columns_true(self, sample_polars_df):
        proc = ExprProcessor(dict_expr={"d": pl.col("a") * 2}, with_columns=True)
        proc.fit(sample_polars_df)
        result = proc.transform(sample_polars_df)
        assert "a" in result.columns
        assert "b" in result.columns
        assert "c" in result.columns
        assert "d" in result.columns
        assert result["d"].to_list() == [2, 4, 6]

    def test_with_columns_false(self, sample_polars_df):
        proc = ExprProcessor(dict_expr={"d": pl.col("a") * 2}, with_columns=False)
        proc.fit(sample_polars_df)
        result = proc.transform(sample_polars_df)
        assert "d" in result.columns
        assert len(result.columns) == 1

    def test_get_feature_names_out(self, sample_polars_df):
        proc = ExprProcessor(dict_expr={"d": pl.col("a") * 2}, with_columns=True)
        proc.fit(sample_polars_df)
        names = proc.get_feature_names_out()
        assert "a" in names
        assert "b" in names
        assert "c" in names
        assert "d" in names

    def test_get_params(self):
        expr = {"d": pl.col("a") * 2}
        proc = ExprProcessor(dict_expr=expr, with_columns=True)
        params = proc.get_params()
        assert params["dict_expr"] == expr
        assert params["with_columns"] is True


@requires_polars
class TestPandasConverter:
    def test_basic_conversion(self, sample_polars_df):
        conv = PandasConverter()
        conv.fit(sample_polars_df)
        result = conv.transform(sample_polars_df)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["a", "b", "c"]

    def test_with_index_col(self, sample_polars_df):
        conv = PandasConverter(index_col="a")
        conv.fit(sample_polars_df)
        result = conv.transform(sample_polars_df)
        assert isinstance(result, pd.DataFrame)
        assert result.index.name == "a"
        assert "a" not in result.columns

    def test_get_feature_names_out(self, sample_polars_df):
        conv = PandasConverter(index_col="a")
        conv.fit(sample_polars_df)
        names = conv.get_feature_names_out()
        assert "a" not in names
        assert "b" in names
        assert "c" in names

    def test_get_params(self):
        conv = PandasConverter(index_col="id")
        params = conv.get_params()
        assert params["index_col"] == "id"


class TestCatConverter:
    def test_pandas_all_columns(self, sample_pandas_df):
        conv = CatConverter()
        conv.fit(sample_pandas_df)
        result = conv.transform(sample_pandas_df)
        for col in result.columns:
            assert result[col].dtype.name == "category"

    def test_pandas_specific_columns(self, sample_pandas_df):
        conv = CatConverter(columns=["c"])
        conv.fit(sample_pandas_df)
        result = conv.transform(sample_pandas_df)
        assert result["c"].dtype.name == "category"
        assert result["a"].dtype != "category"

    @requires_polars
    def test_polars_all_columns(self):
        df = pl.DataFrame({"a": ["x", "y", "z"], "b": ["p", "q", "r"]})
        conv = CatConverter()
        conv.fit(df)
        result = conv.transform(df)
        for col in result.columns:
            assert result[col].dtype == pl.Categorical

    @requires_polars
    def test_polars_specific_columns(self, sample_polars_df):
        conv = CatConverter(columns=["c"])
        conv.fit(sample_polars_df)
        result = conv.transform(sample_polars_df)
        assert result["c"].dtype == pl.Categorical
        assert result["a"].dtype != pl.Categorical

    def test_numpy(self):
        arr = np.array([[1, "a"], [2, "b"], [3, "c"]], dtype=object)
        conv = CatConverter(columns=[1])
        conv.fit(arr)
        result = conv.transform(arr)
        assert result.dtype == object

    def test_get_feature_names_out(self, sample_pandas_df):
        conv = CatConverter(columns=["a", "c"])
        conv.fit(sample_pandas_df)
        names = conv.get_feature_names_out()
        assert "a" in names
        assert "c" in names

    def test_pandas_safe_cast_default_routes_float_through_string(self, sample_pandas_df):
        conv = CatConverter(columns=["a", "b"])
        conv.fit(sample_pandas_df)
        result = conv.transform(sample_pandas_df)
        # int categories are already accepted by xgboost -- left as int
        assert pd.api.types.is_integer_dtype(result["a"].cat.categories)
        # float category names are rejected by xgboost -- routed through str
        assert all(isinstance(c, str) for c in result["b"].cat.categories)

    def test_pandas_safe_cast_false_keeps_float_categories(self, sample_pandas_df):
        conv = CatConverter(columns=["b"], safe_cast=False)
        conv.fit(sample_pandas_df)
        result = conv.transform(sample_pandas_df)
        assert pd.api.types.is_float_dtype(result["b"].cat.categories)

    def test_pandas_safe_cast_preserves_na(self):
        df = pd.DataFrame({"b": [1.0, np.nan, 3.0]})
        conv = CatConverter(columns=["b"])
        conv.fit(df)
        result = conv.transform(df)
        assert result["b"].isna().tolist() == [False, True, False]

    @requires_polars
    def test_polars_safe_cast_default_handles_numeric_columns(self, sample_polars_df):
        conv = CatConverter(columns=["a", "b"])
        conv.fit(sample_polars_df)
        result = conv.transform(sample_polars_df)
        assert result["a"].dtype == pl.Categorical
        assert result["b"].dtype == pl.Categorical

    @requires_polars
    def test_polars_safe_cast_false_raises_on_numeric_column(self, sample_polars_df):
        conv = CatConverter(columns=["a"], safe_cast=False)
        conv.fit(sample_polars_df)
        with pytest.raises(pl.exceptions.InvalidOperationError):
            conv.transform(sample_polars_df)

    def test_column_index(self, sample_pandas_df):
        conv = CatConverter(columns=[2])
        conv.fit(sample_pandas_df)
        result = conv.transform(sample_pandas_df)
        assert result["c"].dtype.name == "category"


class TestCatPairCombiner:
    @pytest.fixture
    def pair_pandas_df(self):
        return pd.DataFrame({
            "cat1": ["a", "a", "b", "b", "c"],
            "cat2": ["x", "x", "y", "y", "z"],
            "val": [1, 2, 3, 4, 5],
        })

    @pytest.fixture
    def pair_polars_df(self):
        if not HAS_POLARS:
            pytest.skip("polars not installed")
        return pl.DataFrame({
            "cat1": ["a", "a", "b", "b", "c"],
            "cat2": ["x", "x", "y", "y", "z"],
            "val": [1, 2, 3, 4, 5],
        })

    def test_pandas_basic(self, pair_pandas_df):
        comb = CatPairCombiner(pairs=[("cat1", "cat2")])
        comb.fit(pair_pandas_df)
        result = comb.transform(pair_pandas_df)
        assert list(result.columns) == ["cat1__cat2"]
        assert result["cat1__cat2"].tolist() == ["a__x", "a__x", "b__y", "b__y", "c__z"]

    @requires_polars
    def test_polars_basic(self, pair_polars_df):
        comb = CatPairCombiner(pairs=[("cat1", "cat2")])
        comb.fit(pair_polars_df)
        result = comb.transform(pair_polars_df)
        assert result.columns == ["cat1__cat2"]
        assert result["cat1__cat2"].to_list() == ["a__x", "a__x", "b__y", "b__y", "c__z"]

    def test_custom_sep(self, pair_pandas_df):
        comb = CatPairCombiner(pairs=[("cat1", "cat2")], sep="-")
        comb.fit(pair_pandas_df)
        result = comb.transform(pair_pandas_df)
        assert list(result.columns) == ["cat1-cat2"]
        assert result["cat1-cat2"].tolist()[0] == "a-x"

    def test_custom_new_col_names(self, pair_pandas_df):
        comb = CatPairCombiner(pairs=[("cat1", "cat2")], new_col_names=["combined"])
        comb.fit(pair_pandas_df)
        result = comb.transform(pair_pandas_df)
        assert list(result.columns) == ["combined"]

    def test_missing_none_passthrough(self):
        df = pd.DataFrame({
            "cat1": ["a", None, "b"],
            "cat2": ["x", "y", None],
        })
        comb = CatPairCombiner(pairs=[("cat1", "cat2")])
        comb.fit(df)
        result = comb.transform(df)
        values = result["cat1__cat2"].tolist()
        assert values[0] == "a__x"
        assert pd.isna(values[1])
        assert pd.isna(values[2])

    def test_numpy_basic(self):
        arr = np.array([["a", "x"], ["a", "x"], ["b", "y"]], dtype=object)
        comb = CatPairCombiner(pairs=[(0, 1)])
        comb.fit(arr)
        result = comb.transform(arr)
        assert result.shape == (3, 1)
        assert result[0, 0] == "a__x"

    def test_multiple_pairs(self, pair_pandas_df):
        df = pair_pandas_df.copy()
        df["cat3"] = ["p", "q", "p", "q", "p"]
        comb = CatPairCombiner(pairs=[("cat1", "cat2"), ("cat1", "cat3")])
        comb.fit(df)
        result = comb.transform(df)
        assert list(result.columns) == ["cat1__cat2", "cat1__cat3"]

    def test_not_fitted_error(self, pair_pandas_df):
        comb = CatPairCombiner(pairs=[("cat1", "cat2")])
        with pytest.raises(RuntimeError):
            comb.transform(pair_pandas_df)

    def test_pandas_output_dtype_categorical(self, pair_pandas_df):
        comb = CatPairCombiner(pairs=[("cat1", "cat2")])
        comb.fit(pair_pandas_df)
        result = comb.transform(pair_pandas_df)
        assert result["cat1__cat2"].dtype.name == "category"

    @requires_polars
    def test_polars_output_dtype_categorical(self, pair_polars_df):
        comb = CatPairCombiner(pairs=[("cat1", "cat2")])
        comb.fit(pair_polars_df)
        result = comb.transform(pair_polars_df)
        assert result["cat1__cat2"].dtype == pl.Categorical

    def test_get_feature_names_out(self, pair_pandas_df):
        comb = CatPairCombiner(pairs=[("cat1", "cat2")])
        comb.fit(pair_pandas_df)
        assert comb.get_feature_names_out() == ["cat1__cat2"]

    def test_get_feature_names_out_multiple_pairs(self, pair_pandas_df):
        df = pair_pandas_df.copy()
        df["cat3"] = ["p", "q", "p", "q", "p"]
        comb = CatPairCombiner(pairs=[("cat1", "cat2"), ("cat1", "cat3")])
        comb.fit(df)
        assert comb.get_feature_names_out() == ["cat1__cat2", "cat1__cat3"]

    def test_get_feature_names_out_custom_names(self, pair_pandas_df):
        comb = CatPairCombiner(pairs=[("cat1", "cat2")], new_col_names=["combined"])
        comb.fit(pair_pandas_df)
        assert comb.get_feature_names_out() == ["combined"]

    def test_get_feature_names_out_numpy(self):
        arr = np.array([["a", "x"], ["b", "y"]], dtype=object)
        comb = CatPairCombiner(pairs=[(0, 1)])
        comb.fit(arr)
        assert comb.get_feature_names_out() == ["0__1"]

    def test_triple_pandas(self, pair_pandas_df):
        df = pair_pandas_df.copy()
        df["cat3"] = ["p", "q", "p", "q", "p"]
        comb = CatPairCombiner(pairs=[("cat1", "cat2", "cat3")])
        comb.fit(df)
        result = comb.transform(df)
        assert list(result.columns) == ["cat1__cat2__cat3"]
        assert result["cat1__cat2__cat3"].tolist()[0] == "a__x__p"

    @requires_polars
    def test_triple_polars(self, pair_polars_df):
        df = pair_polars_df.with_columns(pl.Series("cat3", ["p", "q", "p", "q", "p"]))
        comb = CatPairCombiner(pairs=[("cat1", "cat2", "cat3")])
        comb.fit(df)
        result = comb.transform(df)
        assert result.columns == ["cat1__cat2__cat3"]
        assert result["cat1__cat2__cat3"].to_list()[0] == "a__x__p"

    def test_triple_missing(self, pair_pandas_df):
        df = pd.DataFrame({
            "cat1": ["a", None, "b"],
            "cat2": ["x", "y", None],
            "cat3": ["p", "q", "r"],
        })
        comb = CatPairCombiner(pairs=[("cat1", "cat2", "cat3")])
        comb.fit(df)
        result = comb.transform(df)
        values = result["cat1__cat2__cat3"].tolist()
        assert values[0] == "a__x__p"
        assert pd.isna(values[1])
        assert pd.isna(values[2])

    def test_triple_numpy(self):
        arr = np.array([["a", "x", "p"], ["b", "y", "q"]], dtype=object)
        comb = CatPairCombiner(pairs=[(0, 1, 2)])
        comb.fit(arr)
        result = comb.transform(arr)
        assert result.shape == (2, 1)
        assert result[0, 0] == "a__x__p"


class TestCatOOVFilter:
    @pytest.fixture
    def oov_pandas_df(self):
        return pd.DataFrame({
            "cat1": ["a", "a", "b", "b", "c"],
            "cat2": ["x", "x", "y", "y", "z"],
        })

    @pytest.fixture
    def oov_polars_df(self):
        if not HAS_POLARS:
            pytest.skip("polars not installed")
        return pl.DataFrame({
            "cat1": ["a", "a", "b", "b", "c"],
            "cat2": ["x", "x", "y", "y", "z"],
        })

    def test_pandas_basic(self, oov_pandas_df):
        filt = CatOOVFilter()
        filt.fit(oov_pandas_df)
        result = filt.transform(oov_pandas_df)
        assert result["cat1"].tolist() == ["a", "a", "b", "b", "c"]

    def test_pandas_output_dtype_categorical(self, oov_pandas_df):
        filt = CatOOVFilter()
        filt.fit(oov_pandas_df)
        result = filt.transform(oov_pandas_df)
        assert result["cat1"].dtype.name == "category"
        assert result["cat2"].dtype.name == "category"

    def test_pandas_min_frequency(self, oov_pandas_df):
        # "c", "z" 각각 1회 등장 → min_frequency=1이면 >1이어야 살아남으므로 OOV
        filt = CatOOVFilter(min_frequency=1)
        filt.fit(oov_pandas_df)
        result = filt.transform(oov_pandas_df)
        values = result["cat1"].tolist()
        assert values[:4] == ["a", "a", "b", "b"]
        assert pd.isna(values[4])

    def test_pandas_missing_value(self, oov_pandas_df):
        filt = CatOOVFilter(min_frequency=1, missing_value="OOV")
        filt.fit(oov_pandas_df)
        result = filt.transform(oov_pandas_df)
        assert result["cat1"].tolist()[-1] == "OOV"

    def test_pandas_fixed_categories(self, oov_pandas_df):
        filt = CatOOVFilter(min_frequency=1, missing_value="OOV")
        filt.fit(oov_pandas_df)
        result = filt.transform(oov_pandas_df)
        cats = result["cat1"].cat.categories.tolist()
        assert "OOV" in cats
        assert "a" in cats
        assert "b" in cats
        assert "c" not in cats

    def test_pandas_missing_value_in_categories(self, oov_pandas_df):
        filt = CatOOVFilter(missing_value="OOV")
        filt.fit(oov_pandas_df)
        result = filt.transform(oov_pandas_df)
        cats = result["cat1"].cat.categories.tolist()
        assert "OOV" in cats

    def test_pandas_unseen_in_transform(self, oov_pandas_df):
        filt = CatOOVFilter(missing_value="OOV")
        filt.fit(oov_pandas_df)
        test_df = pd.DataFrame({"cat1": ["a", "UNSEEN"], "cat2": ["x", "UNSEEN"]})
        result = filt.transform(test_df)
        assert result["cat1"].tolist() == ["a", "OOV"]

    def test_pandas_none_input(self, oov_pandas_df):
        filt = CatOOVFilter(missing_value="OOV")
        filt.fit(oov_pandas_df)
        test_df = pd.DataFrame({"cat1": [None, "a"], "cat2": ["x", None]})
        result = filt.transform(test_df)
        assert result["cat1"].tolist()[0] == "OOV"
        assert result["cat2"].tolist()[1] == "OOV"

    def test_pandas_empty_string_as_missing(self, oov_pandas_df):
        filt = CatOOVFilter(missing_value="OOV", treat_empty_string_as_missing=True)
        filt.fit(oov_pandas_df)
        test_df = pd.DataFrame({"cat1": ["", "a"], "cat2": ["x", ""]})
        result = filt.transform(test_df)
        assert result["cat1"].tolist()[0] == "OOV"
        assert result["cat2"].tolist()[1] == "OOV"

    def test_pandas_specific_columns(self, oov_pandas_df):
        filt = CatOOVFilter(columns=["cat1"])
        filt.fit(oov_pandas_df)
        result = filt.transform(oov_pandas_df)
        assert result["cat1"].dtype.name == "category"
        assert result["cat2"].dtype.name != "category"

    @requires_polars
    def test_polars_basic(self, oov_polars_df):
        filt = CatOOVFilter()
        filt.fit(oov_polars_df)
        result = filt.transform(oov_polars_df)
        assert result["cat1"].to_list() == ["a", "a", "b", "b", "c"]

    @requires_polars
    def test_polars_output_dtype_categorical(self, oov_polars_df):
        filt = CatOOVFilter()
        filt.fit(oov_polars_df)
        result = filt.transform(oov_polars_df)
        assert result["cat1"].dtype == pl.Enum(filt.categories_["cat1"])
        assert result["cat2"].dtype == pl.Enum(filt.categories_["cat2"])

    @requires_polars
    def test_polars_oov_filter(self, oov_polars_df):
        filt = CatOOVFilter(min_frequency=1, missing_value="OOV")
        filt.fit(oov_polars_df)
        result = filt.transform(oov_polars_df)
        assert result["cat1"].to_list()[4] == "OOV"

    def test_numpy_basic(self):
        arr = np.array([["a", "x"], ["a", "x"], ["b", "y"]], dtype=object)
        filt = CatOOVFilter(columns=[0, 1])
        filt.fit(arr)
        result = filt.transform(arr)
        assert result[0, 0] == "a"
        assert result[0, 1] == "x"

    def test_numpy_oov_filter(self):
        arr = np.array([["a", "x"], ["a", "x"], ["b", "y"]], dtype=object)
        # "b" 1번 등장, min_frequency=1 → >1이어야 살아남으므로 OOV
        filt = CatOOVFilter(columns=[0], min_frequency=1, missing_value="OOV")
        filt.fit(arr)
        result = filt.transform(arr)
        assert result[0, 0] == "a"
        assert result[2, 0] == "OOV"

    def test_numpy_missing_maps_to_missing_value(self):
        arr = np.array([["a"], ["a"], [None], [np.nan], [""], ["a"]], dtype=object)
        filt = CatOOVFilter(columns=[0], missing_value="OOV")
        filt.fit(arr)
        assert filt.categories_[0] == ["a"]
        result = filt.transform(arr)
        assert result[:, 0].tolist() == ["a", "a", "OOV", "OOV", "OOV", "a"]

    def test_pandas_int_column(self):
        df = pd.DataFrame({"c": [1, 1, 2, 2, 3]})
        filt = CatOOVFilter(min_frequency=1)
        filt.fit(df)
        result = filt.transform(pd.DataFrame({"c": [1, 3, 9]}))
        values = result["c"].tolist()
        assert values[0] == "1"
        assert pd.isna(values[1]) and pd.isna(values[2])
        assert result["c"].cat.categories.tolist() == ["1", "2"]

    def test_pandas_empty_string_kept_when_not_missing(self):
        df = pd.DataFrame({"c": ["", "", "a", "a"]})
        filt = CatOOVFilter(treat_empty_string_as_missing=False)
        filt.fit(df)
        assert filt.transform(df)["c"].tolist() == ["", "", "a", "a"]

    @requires_polars
    def test_polars_none_and_empty(self, oov_polars_df):
        filt = CatOOVFilter(missing_value="OOV")
        filt.fit(oov_polars_df)
        test_df = pl.DataFrame({"cat1": [None, "", "a", "UNSEEN"], "cat2": ["x", "x", "x", "x"]})
        assert filt.transform(test_df)["cat1"].to_list() == ["OOV", "OOV", "a", "OOV"]

    @requires_polars
    def test_polars_no_missing_value_gives_null(self, oov_polars_df):
        filt = CatOOVFilter(min_frequency=1)
        filt.fit(oov_polars_df)
        result = filt.transform(oov_polars_df)
        assert result["cat1"].to_list() == ["a", "a", "b", "b", None]

    @requires_polars
    def test_polars_int_column(self):
        df = pl.DataFrame({"c": [1, 1, 2, 2, 3]})
        filt = CatOOVFilter(min_frequency=1)
        filt.fit(df)
        result = filt.transform(pl.DataFrame({"c": [1, 3, None]}))
        assert result["c"].to_list() == ["1", None, None]

    def test_get_feature_names_out(self, oov_pandas_df):
        filt = CatOOVFilter(columns=["cat1"])
        filt.fit(oov_pandas_df)
        assert filt.get_feature_names_out() == list(filt.transform(oov_pandas_df).columns)

    def test_not_fitted_error(self, oov_pandas_df):
        filt = CatOOVFilter()
        with pytest.raises(RuntimeError):
            filt.transform(oov_pandas_df)

    def test_pipeline_with_pair_combiner(self):
        df = pd.DataFrame({
            "cat1": ["a", "a", "b", "b", "c"],
            "cat2": ["x", "x", "y", "y", "z"],
        })
        comb = CatPairCombiner(pairs=[("cat1", "cat2")])
        comb.fit(df)
        combined = comb.transform(df)
        filt = CatOOVFilter(columns=["cat1__cat2"], min_frequency=1, missing_value="OOV")
        filt.fit(combined)
        result = filt.transform(combined)
        values = result["cat1__cat2"].tolist()
        assert values[0] == "a__x"
        assert values[4] == "OOV"
        assert result["cat1__cat2"].dtype.name == "category"


class TestFrequencyEncoder:
    @pytest.fixture
    def freq_pandas_df(self):
        return pd.DataFrame({'ST depression': [0.0, 0.0, 0.0, 1.2, 1.2, 3.5]})

    @pytest.fixture
    def freq_polars_df(self):
        if not HAS_POLARS:
            pytest.skip("polars not installed")
        return pl.DataFrame({'ST depression': [0.0, 0.0, 0.0, 1.2, 1.2, 3.5]})

    def test_pandas_output_columns(self, freq_pandas_df):
        fe = FrequencyEncoder()
        fe.fit(freq_pandas_df)
        result = fe.transform(freq_pandas_df)
        assert list(result.columns) == ['ST depression_freq']

    def test_pandas_normalize(self, freq_pandas_df):
        fe = FrequencyEncoder(normalize=True)
        fe.fit(freq_pandas_df)
        result = fe.transform(freq_pandas_df)
        assert abs(result['ST depression_freq'].iloc[0] - 3/6) < 1e-6
        assert abs(result['ST depression_freq'].iloc[3] - 2/6) < 1e-6
        assert abs(result['ST depression_freq'].iloc[5] - 1/6) < 1e-6

    def test_pandas_count(self, freq_pandas_df):
        fe = FrequencyEncoder(normalize=False)
        fe.fit(freq_pandas_df)
        result = fe.transform(freq_pandas_df)
        assert result['ST depression_freq'].iloc[0] == 3
        assert result['ST depression_freq'].iloc[3] == 2
        assert result['ST depression_freq'].iloc[5] == 1

    def test_pandas_unseen_value(self, freq_pandas_df):
        fe = FrequencyEncoder()
        fe.fit(freq_pandas_df)
        unseen = pd.DataFrame({'ST depression': [99.9]})
        result = fe.transform(unseen)
        assert result['ST depression_freq'].iloc[0] == 0.0

    def test_pandas_multiple_columns(self):
        df = pd.DataFrame({'a': [1, 1, 2], 'b': [3, 3, 3]})
        fe = FrequencyEncoder()
        fe.fit(df)
        result = fe.transform(df)
        assert list(result.columns) == ['a_freq', 'b_freq']

    def test_get_feature_names_out(self, freq_pandas_df):
        fe = FrequencyEncoder()
        fe.fit(freq_pandas_df)
        names = fe.get_feature_names_out()
        assert names == ['ST depression_freq']

    def test_get_feature_names_out_with_input(self, freq_pandas_df):
        fe = FrequencyEncoder()
        fe.fit(freq_pandas_df)
        names = fe.get_feature_names_out(['ST depression'])
        assert names == ['ST depression_freq']

    @requires_polars
    def test_polars_output_columns(self, freq_polars_df):
        fe = FrequencyEncoder()
        fe.fit(freq_polars_df)
        result = fe.transform(freq_polars_df)
        assert result.columns == ['ST depression_freq']

    @requires_polars
    def test_polars_normalize(self, freq_polars_df):
        fe = FrequencyEncoder(normalize=True)
        fe.fit(freq_polars_df)
        result = fe.transform(freq_polars_df)
        assert abs(result['ST depression_freq'][0] - 3/6) < 1e-6
        assert abs(result['ST depression_freq'][3] - 2/6) < 1e-6

    @requires_polars
    def test_polars_unseen_value(self, freq_polars_df):
        fe = FrequencyEncoder()
        fe.fit(freq_polars_df)
        unseen = pl.DataFrame({'ST depression': [99.9]})
        result = fe.transform(unseen)
        assert result['ST depression_freq'][0] == 0.0

    def test_numpy_output_shape(self):
        arr = np.array([[0.0], [0.0], [0.0], [1.2], [1.2], [3.5]])
        fe = FrequencyEncoder()
        fe.fit(arr)
        result = fe.transform(arr)
        assert result.shape == (6, 1)

    def test_numpy_normalize(self):
        arr = np.array([[0.0], [0.0], [0.0], [1.2], [1.2], [3.5]])
        fe = FrequencyEncoder(normalize=True)
        fe.fit(arr)
        result = fe.transform(arr)
        assert abs(result[0, 0] - 3/6) < 1e-6
        assert abs(result[3, 0] - 2/6) < 1e-6

    def test_numpy_unseen_value(self):
        arr = np.array([[0.0], [1.0], [2.0]])
        fe = FrequencyEncoder()
        fe.fit(arr)
        unseen = np.array([[99.0]])
        result = fe.transform(unseen)
        assert result[0, 0] == 0.0

    def test_numpy_multiple_columns(self):
        arr = np.array([[1, 5], [1, 5], [2, 5], [3, 6]])
        fe = FrequencyEncoder(normalize=False)
        fe.fit(arr)
        result = fe.transform(np.array([[1, 6], [9, 5]]))
        assert result.tolist() == [[2.0, 1.0], [0.0, 3.0]]

    @requires_polars
    def test_polars_null_and_strings(self):
        df = pl.DataFrame({'c': ['a', 'a', 'b', None]})
        fe = FrequencyEncoder(normalize=False)
        fe.fit(df)
        result = fe.transform(pl.DataFrame({'c': ['a', 'b', 'z', None]}))
        assert result['c_freq'].dtype == pl.Float64
        assert result['c_freq'].to_list() == [2.0, 1.0, 0.0, 0.0]

    @requires_polars
    def test_polars_null_matches_pandas(self):
        values = ['a', 'a', 'b', None]
        pd_fe = FrequencyEncoder().fit(pd.DataFrame({'c': values}))
        pl_fe = FrequencyEncoder().fit(pl.DataFrame({'c': values}))
        pd_out = pd_fe.transform(pd.DataFrame({'c': values}))['c_freq'].tolist()
        pl_out = pl_fe.transform(pl.DataFrame({'c': values}))['c_freq'].to_list()
        assert pl_out == pytest.approx(pd_out)
        assert pl_out == pytest.approx([2/3, 2/3, 1/3, 0.0])


class TestColSelector:
    @pytest.fixture
    def pandas_df(self):
        return pd.DataFrame({
            'cat_col': pd.Categorical(['a', 'b', 'a']),
            'int_col': pd.array([1, 2, 3], dtype='int32'),
            'float_col': [1.0, 2.0, 3.0],
            'str_col': ['x', 'y', 'z'],
            'cat_col2': pd.Categorical(['p', 'q', 'p']),
        })

    @pytest.fixture
    def numpy_int(self):
        return NumpyWrapper(np.array([[1, 2], [3, 4]], dtype=np.int32))

    @pytest.fixture
    def numpy_float(self):
        return NumpyWrapper(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))

    @pytest.fixture
    def numpy_object(self):
        return NumpyWrapper(np.array([['a', 'b'], ['c', 'd']], dtype=object))

    # --- ColSelector 기본 (dsl_string 기반, eval_expr로 resolve) ---

    def test_col_selector_init(self):
        cs = ColSelector('cat.*@categorical')
        assert cs.dsl_string == 'cat.*@categorical'

    def test_col_selector_defaults(self):
        cs = ColSelector()
        assert cs.dsl_string == '*'

    def _resolve(self, wrapper, dsl_string):
        from mllabs._edge_dsl import parse, eval_expr
        return eval_expr(parse(dsl_string), wrapper)

    # --- PandasWrapper.select_by_dtype / ColSelector resolution ---

    def test_pandas_no_filter(self, pandas_df):
        w = PandasWrapper(pandas_df)
        assert self._resolve(w, ColSelector().dsl_string) == list(pandas_df.columns)

    def test_pandas_category(self, pandas_df):
        w = PandasWrapper(pandas_df)
        assert set(w.select_by_dtype('category')) == {'cat_col', 'cat_col2'}

    def test_pandas_int(self, pandas_df):
        w = PandasWrapper(pandas_df)
        result = w.select_by_dtype('int')
        assert 'int_col' in result
        assert 'float_col' not in result

    def test_pandas_float(self, pandas_df):
        w = PandasWrapper(pandas_df)
        result = w.select_by_dtype('float')
        assert 'float_col' in result
        assert 'int_col' not in result

    def test_pandas_numeric(self, pandas_df):
        w = PandasWrapper(pandas_df)
        result = w.select_by_dtype('numeric')
        assert 'int_col' in result
        assert 'float_col' in result
        assert 'str_col' not in result
        assert 'cat_col' not in result

    def test_pandas_str(self, pandas_df):
        w = PandasWrapper(pandas_df)
        result = w.select_by_dtype('str')
        assert 'str_col' in result
        assert 'int_col' not in result

    def test_pandas_pattern(self, pandas_df):
        w = PandasWrapper(pandas_df)
        assert set(self._resolve(w, 'cat.*')) == {'cat_col', 'cat_col2'}

    def test_pandas_col_type_and_pattern(self, pandas_df):
        w = PandasWrapper(pandas_df)
        assert self._resolve(w, '.*2$@categorical') == ['cat_col2']

    # --- PolarsWrapper.select_by_dtype ---

    @requires_polars
    def test_polars_category(self):
        from mllabs._data_wrapper import PolarsWrapper
        df = pl.DataFrame({
            'cat_col': pl.Series(['a', 'b', 'a'], dtype=pl.Categorical),
            'int_col': pl.Series([1, 2, 3], dtype=pl.Int32),
            'float_col': pl.Series([1.0, 2.0, 3.0], dtype=pl.Float64),
            'str_col': pl.Series(['x', 'y', 'z'], dtype=pl.Utf8),
        })
        w = PolarsWrapper(df)
        assert w.select_by_dtype('category') == ['cat_col']

    @requires_polars
    def test_polars_int(self):
        from mllabs._data_wrapper import PolarsWrapper
        df = pl.DataFrame({
            'int_col': pl.Series([1, 2, 3], dtype=pl.Int32),
            'float_col': pl.Series([1.0, 2.0, 3.0], dtype=pl.Float64),
            'str_col': pl.Series(['x', 'y', 'z'], dtype=pl.Utf8),
        })
        w = PolarsWrapper(df)
        assert w.select_by_dtype('int') == ['int_col']

    @requires_polars
    def test_polars_float(self):
        from mllabs._data_wrapper import PolarsWrapper
        df = pl.DataFrame({
            'int_col': pl.Series([1, 2, 3], dtype=pl.Int32),
            'float_col': pl.Series([1.0, 2.0, 3.0], dtype=pl.Float64),
        })
        w = PolarsWrapper(df)
        assert w.select_by_dtype('float') == ['float_col']

    @requires_polars
    def test_polars_numeric(self):
        from mllabs._data_wrapper import PolarsWrapper
        df = pl.DataFrame({
            'int_col': pl.Series([1, 2, 3], dtype=pl.Int32),
            'float_col': pl.Series([1.0, 2.0, 3.0], dtype=pl.Float64),
            'str_col': pl.Series(['x', 'y', 'z'], dtype=pl.Utf8),
        })
        w = PolarsWrapper(df)
        assert set(w.select_by_dtype('numeric')) == {'int_col', 'float_col'}

    @requires_polars
    def test_polars_str(self):
        from mllabs._data_wrapper import PolarsWrapper
        df = pl.DataFrame({
            'int_col': pl.Series([1, 2, 3], dtype=pl.Int32),
            'str_col': pl.Series(['x', 'y', 'z'], dtype=pl.Utf8),
        })
        w = PolarsWrapper(df)
        assert w.select_by_dtype('str') == ['str_col']

    @requires_polars
    def test_polars_pattern_and_category(self):
        from mllabs._data_wrapper import PolarsWrapper
        df = pl.DataFrame({
            'cat_a': pl.Series(['a', 'b'], dtype=pl.Categorical),
            'cat_b': pl.Series(['p', 'q'], dtype=pl.Categorical),
            'int_col': pl.Series([1, 2], dtype=pl.Int32),
        })
        w = PolarsWrapper(df)
        assert self._resolve(w, 'cat_a@categorical') == ['cat_a']

    # --- NumpyWrapper.select_by_dtype / ColSelector resolution ---

    def test_numpy_int(self, numpy_int):
        assert numpy_int.select_by_dtype('int') == [0, 1]

    def test_numpy_int_no_match_float(self, numpy_float):
        assert numpy_float.select_by_dtype('int') == []

    def test_numpy_float(self, numpy_float):
        assert numpy_float.select_by_dtype('float') == [0, 1]

    def test_numpy_numeric_int(self, numpy_int):
        assert numpy_int.select_by_dtype('numeric') == [0, 1]

    def test_numpy_numeric_float(self, numpy_float):
        assert numpy_float.select_by_dtype('numeric') == [0, 1]

    def test_numpy_str(self, numpy_object):
        assert numpy_object.select_by_dtype('str') == [0, 1]

    def test_numpy_category_empty(self, numpy_object):
        assert numpy_object.select_by_dtype('category') == []

    def test_numpy_no_filter(self, numpy_int):
        assert self._resolve(numpy_int, ColSelector().dsl_string) == [0, 1]

    def test_numpy_pattern(self, numpy_int):
        assert self._resolve(numpy_int, '^0$') == [0]


class TestPipelineDesc:
    @pytest.fixture
    def pipeline(self):
        from mllabs._pipeline import PipelineBuilder
        p = PipelineBuilder()
        p.set_grp('g1')
        p.set_node('n1', 'g1', processor='mock._DummyProc', edges={'X': '{x1}'}, method='fit_transform')
        return p

    # --- 기본값 ---

    def test_grp_desc_default_none(self, pipeline):
        assert pipeline.grps['g1'].desc is None

    def test_node_desc_default_none(self, pipeline):
        assert pipeline.nodes['n1'].desc is None

    # --- set_grp / set_node ---

    def test_set_grp_desc(self):
        from mllabs._pipeline import PipelineBuilder
        p = PipelineBuilder()
        p.set_grp('g1', desc='my group')
        assert p.grps['g1'].desc == 'my group'

    def test_set_node_desc(self, pipeline):
        pipeline.set_node('n1', 'g1', processor='mock._DummyProc', edges={'X': '{x1}'}, method='fit_transform', desc='my node', exist='replace')
        assert pipeline.nodes['n1'].desc == 'my node'

    # --- get_spec에 desc 포함 안 됨 (상속 없음) ---

    def test_desc_not_in_get_spec(self, pipeline):
        pipeline.set_grp('g1', desc='group desc', exist='replace')
        pipeline.set_node('n1', 'g1', processor='mock._DummyProc', edges={'X': '{x1}'}, method='fit_transform', desc='node desc', exist='replace')
        spec = pipeline.get_node_spec('n1')
        assert not hasattr(spec, 'desc')

    def test_node_desc_not_inherited_from_grp(self, pipeline):
        pipeline.set_grp('g1', desc='group desc', exist='replace')
        assert pipeline.nodes['n1'].desc is None

    # --- copy ---

    def test_grp_copy_preserves_desc(self):
        from mllabs._pipeline import PipelineBuilder
        p = PipelineBuilder()
        p.set_grp('g1', desc='group desc')
        assert p.copy().grps['g1'].desc == 'group desc'

    def test_node_copy_preserves_desc(self, pipeline):
        pipeline.set_node('n1', 'g1', processor='mock._DummyProc', edges={'X': '{x1}'}, method='fit_transform', desc='node desc', exist='replace')
        assert pipeline.copy().nodes['n1'].desc == 'node desc'

    # --- desc 변경은 affected_nodes에 영향 없음 ---

    def test_set_grp_desc_only_change_returns_skip(self, pipeline):
        pipeline.set_grp('g1', desc='old', exist='replace')
        result = pipeline.set_grp('g1', desc='new')
        assert result['result'] == 'skip'
        assert result['affected_nodes'] == []

    def test_set_grp_desc_only_change_updates_desc(self, pipeline):
        pipeline.set_grp('g1', desc='old', exist='replace')
        pipeline.set_grp('g1', desc='new')
        assert pipeline.grps['g1'].desc == 'new'

    def test_set_node_desc_only_change_returns_skip(self, pipeline):
        pipeline.set_node('n1', 'g1', processor='mock._DummyProc', edges={'X': '{x1}'}, method='fit_transform', desc='old', exist='replace')
        result = pipeline.set_node('n1', 'g1', processor='mock._DummyProc', edges={'X': '{x1}'}, method='fit_transform', desc='new')
        assert result['result'] == 'skip'
        assert result['affected_nodes'] == []

    def test_set_node_desc_only_change_updates_desc(self, pipeline):
        pipeline.set_node('n1', 'g1', processor='mock._DummyProc', edges={'X': '{x1}'}, method='fit_transform', desc='old', exist='replace')
        pipeline.set_node('n1', 'g1', processor='mock._DummyProc', edges={'X': '{x1}'}, method='fit_transform', desc='new')
        assert pipeline.nodes['n1'].desc == 'new'

    # --- 모델 속성 변경 시 affected_nodes 정상 동작 확인 ---

    def test_set_grp_model_change_returns_update(self, pipeline):
        from mllabs.processor import CatConverter
        result = pipeline.set_grp('g1', processor='mllabs.processor.CatConverter')
        assert result['result'] == 'update'


class TestTypeConverter:
    @pytest.fixture
    def df_pd(self):
        return pd.DataFrame({
            'a': pd.Categorical(['x', 'y', 'z']),
            'b': pd.Categorical([1, 2, 3]),
            'c': [1.0, 2.0, 3.0],
        })

    def test_pandas_to_str(self, df_pd):
        tc = TypeConverter(to='str').fit(df_pd)
        out = tc.transform(df_pd)
        assert pd.api.types.is_string_dtype(out['a'])
        assert pd.api.types.is_string_dtype(out['b'])
        assert pd.api.types.is_string_dtype(out['c'])

    def test_pandas_to_float(self, df_pd):
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        tc = TypeConverter(to='float').fit(df)
        out = tc.transform(df)
        assert out['a'].dtype == np.float64

    def test_pandas_to_int(self, df_pd):
        df = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0]})
        tc = TypeConverter(to='int').fit(df)
        out = tc.transform(df)
        assert out['a'].dtype == np.int64

    def test_numpy_to_str(self):
        arr = np.array([[1, 2], [3, 4]])
        tc = TypeConverter(to='str').fit(arr)
        out = tc.transform(arr)
        assert out.dtype.kind == 'U'

    def test_numpy_to_float(self):
        arr = np.array([[1, 2], [3, 4]])
        tc = TypeConverter(to='float').fit(arr)
        out = tc.transform(arr)
        assert out.dtype == np.float64

    def test_get_feature_names_out(self, df_pd):
        tc = TypeConverter(to='str').fit(df_pd)
        assert tc.get_feature_names_out() == ['a', 'b', 'c']

    def test_get_feature_names_out_with_input(self, df_pd):
        tc = TypeConverter(to='str').fit(df_pd)
        assert tc.get_feature_names_out(['x', 'y', 'z']) == ['x', 'y', 'z']

    @requires_polars
    def test_polars_to_str(self):
        df = pl.DataFrame({'a': pl.Series(['x', 'y']).cast(pl.Categorical), 'b': [1, 2]})
        tc = TypeConverter(to='str').fit(df)
        out = tc.transform(df)
        assert out['a'].dtype == pl.Utf8
        assert out['b'].dtype == pl.Utf8

    @requires_polars
    def test_polars_to_int(self):
        df = pl.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]})
        tc = TypeConverter(to='int').fit(df)
        out = tc.transform(df)
        assert out['a'].dtype == pl.Int64

    @requires_polars
    def test_polars_unsupported_to(self):
        df = pl.DataFrame({'a': [1, 2]})
        tc = TypeConverter(to='bool').fit(df)
        with pytest.raises(ValueError):
            tc.transform(df)


class _WeightRecorder:
    """Regressor that remembers the sample_weight it was fitted with."""

    def __init__(self):
        pass

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self

    def fit(self, X, y, sample_weight=None):
        self.sample_weight_ = None if sample_weight is None else np.asarray(sample_weight)
        return self

    def predict(self, X):
        w = self.sample_weight_
        return np.full(len(X), -1.0 if w is None else float(w.sum()))


class TestCrossFitTransformer:

    @pytest.fixture
    def xy(self):
        X = pd.DataFrame({'a': np.arange(10, dtype=float)})
        y = pd.Series(np.arange(10, dtype=float))
        return X, y

    def test_sample_weight_reaches_full_and_oof_models(self, xy):
        from mllabs.processor import CrossFitTransformer
        X, y = xy
        w = np.arange(1, 11, dtype=float)
        cft = CrossFitTransformer(_WeightRecorder(), cv=5, method='predict', stratified=False)
        oof = cft.fit_transform(X, y, sample_weight=w)
        np.testing.assert_array_equal(cft.estimator_.sample_weight_, w)
        for train_idx, val_idx in cft._make_cv(y).split(X, y):
            np.testing.assert_allclose(oof.iloc[val_idx, 0], w[train_idx].sum())

    def test_fit_accepts_sample_weight(self, xy):
        from mllabs.processor import CrossFitTransformer
        X, y = xy
        w = np.ones(10)
        cft = CrossFitTransformer(_WeightRecorder(), cv=5, method='predict',
                                  stratified=False).fit(X, y, sample_weight=w)
        np.testing.assert_array_equal(cft.estimator_.sample_weight_, w)

    def test_without_sample_weight(self, xy):
        from mllabs.processor import CrossFitTransformer
        X, y = xy
        cft = CrossFitTransformer(_WeightRecorder(), cv=5, method='predict', stratified=False)
        oof = cft.fit_transform(X, y)
        assert cft.estimator_.sample_weight_ is None
        assert (oof.iloc[:, 0] == -1.0).all()


class TestCategoryCodesStable:
    """CatConverter / CatPairCombiner infer categories per transform; a
    following CatOOVFilter pins them so a value keeps its fit-time code."""

    def test_cat_converter_then_oov_filter_pandas(self):
        from mllabs.processor import CatConverter
        train = pd.DataFrame({'c': ['a', 'b', 'c']})
        test = pd.DataFrame({'c': ['c', 'c', 'z']})
        cc = CatConverter().fit(train)
        filt = CatOOVFilter().fit(cc.transform(train))
        fit_out = filt.transform(cc.transform(train))['c']
        out = filt.transform(cc.transform(test))['c']
        assert list(out.cat.categories) == list(fit_out.cat.categories)
        assert list(out.cat.codes) == [2, 2, -1]

    @requires_polars
    def test_cat_converter_then_oov_filter_polars(self):
        from mllabs.processor import CatConverter
        train = pl.DataFrame({'c': ['a', 'b', 'c']})
        test = pl.DataFrame({'c': ['c', 'c', 'z']})
        cc = CatConverter().fit(train)
        filt = CatOOVFilter().fit(cc.transform(train))
        out = filt.transform(cc.transform(test))['c']
        assert out.dtype == pl.Enum(['a', 'b', 'c'])
        assert out.to_physical().to_list() == [2, 2, None]

    def test_pair_combiner_then_oov_filter_pandas(self):
        train = pd.DataFrame({'a': ['x', 'y'], 'b': ['p', 'q']})
        test = pd.DataFrame({'a': ['y', 'x'], 'b': ['q', 'q']})
        comb = CatPairCombiner(pairs=[('a', 'b')]).fit(train)
        filt = CatOOVFilter().fit(comb.transform(train))
        out = filt.transform(comb.transform(test))['a__b']
        assert list(out.cat.categories) == ['x__p', 'y__q']
        assert list(out.cat.codes) == [1, -1]


class TestCategoricalProcessorEdgeCases:
    @requires_polars
    def test_freq_polars_categorical_input(self):
        df = pl.DataFrame({'c': ['a', 'a', 'b']}).with_columns(pl.col('c').cast(pl.Categorical))
        fe = FrequencyEncoder(normalize=False).fit(df)
        assert fe.transform(df)['c_freq'].to_list() == [2.0, 2.0, 1.0]

    @requires_polars
    def test_freq_polars_enum_input(self):
        df = pl.DataFrame({'c': ['a', 'a', 'b']}).with_columns(pl.col('c').cast(pl.Enum(['a', 'b'])))
        fe = FrequencyEncoder(normalize=False).fit(df)
        assert fe.transform(df)['c_freq'].to_list() == [2.0, 2.0, 1.0]

    @requires_polars
    def test_freq_polars_all_null_fit(self):
        df = pl.DataFrame({'c': pl.Series([None, None], dtype=pl.Utf8)})
        fe = FrequencyEncoder().fit(df)
        assert fe.transform(pl.DataFrame({'c': ['a', None]}))['c_freq'].to_list() == [0.0, 0.0]

    @requires_polars
    def test_freq_polars_int_dtype_mismatch(self):
        fe = FrequencyEncoder(normalize=False).fit(pl.DataFrame({'c': pl.Series([1, 1, 2], dtype=pl.Int64)}))
        out = fe.transform(pl.DataFrame({'c': pl.Series([1, 2], dtype=pl.Int32)}))
        assert out['c_freq'].to_list() == [2.0, 1.0]

    def test_freq_pandas_categorical_input(self):
        df = pd.DataFrame({'c': pd.Categorical(['a', 'a', 'b', 'c'])})
        fe = FrequencyEncoder(normalize=False).fit(df)
        out = fe.transform(pd.DataFrame({'c': pd.Categorical(['a', 'b', 'z'])}))['c_freq']
        assert out.dtype.kind == 'f'
        assert out.tolist() == [2.0, 1.0, 0.0]

    @requires_polars
    def test_oov_polars_empty_categories(self):
        df = pl.DataFrame({'c': ['a', 'b']})
        filt = CatOOVFilter(min_frequency=5).fit(df)
        assert filt.categories_['c'] == []
        assert filt.transform(df)['c'].to_list() == [None, None]

    @requires_polars
    def test_oov_polars_empty_categories_with_missing_value(self):
        df = pl.DataFrame({'c': ['a', 'b']})
        filt = CatOOVFilter(min_frequency=5, missing_value='OOV').fit(df)
        assert filt.transform(df)['c'].to_list() == ['OOV', 'OOV']

    def test_oov_pandas_empty_categories(self):
        df = pd.DataFrame({'c': ['a', 'b']})
        filt = CatOOVFilter(min_frequency=5).fit(df)
        assert filt.transform(df)['c'].isna().all()

    @requires_polars
    def test_oov_polars_categorical_input(self):
        df = pl.DataFrame({'c': ['a', 'a', 'b']}).with_columns(pl.col('c').cast(pl.Categorical))
        filt = CatOOVFilter(min_frequency=1, missing_value='OOV').fit(df)
        assert filt.transform(df)['c'].to_list() == ['a', 'a', 'OOV']

    def test_oov_pandas_string_dtype_input(self):
        df = pd.DataFrame({'c': pd.array(['a', 'a', None, ''], dtype='string')})
        filt = CatOOVFilter(missing_value='OOV').fit(df)
        assert filt.transform(df)['c'].tolist() == ['a', 'a', 'OOV', 'OOV']

    def test_oov_pandas_bool_column(self):
        df = pd.DataFrame({'c': [True, True, False]})
        filt = CatOOVFilter().fit(df)
        assert filt.transform(df)['c'].tolist() == ['True', 'True', 'False']

    def test_oov_numpy_str_dtype(self):
        arr = np.array([['a'], ['a'], ['b']])
        filt = CatOOVFilter(columns=[0], min_frequency=1, missing_value='OOV').fit(arr)
        assert filt.transform(arr)[:, 0].tolist() == ['a', 'a', 'OOV']


@requires_polars
class TestFrequencyEncoderNaN:
    def test_polars_nan_matches_pandas(self):
        values = [1.0, 1.0, float('nan')]
        pd_out = FrequencyEncoder(normalize=False).fit(pd.DataFrame({'c': values})).transform(pd.DataFrame({'c': values}))['c_freq'].tolist()
        pl_out = FrequencyEncoder(normalize=False).fit(pl.DataFrame({'c': values})).transform(pl.DataFrame({'c': values}))['c_freq'].to_list()
        assert pl_out == pd_out

    def test_polars_nan_left_out_of_the_proportion(self):
        values = [1.0, 1.0, 2.0, float('nan')]
        pd_out = FrequencyEncoder().fit(pd.DataFrame({'c': values})).transform(pd.DataFrame({'c': values}))['c_freq'].tolist()
        pl_out = FrequencyEncoder().fit(pl.DataFrame({'c': values})).transform(pl.DataFrame({'c': values}))['c_freq'].to_list()
        assert pl_out == pytest.approx(pd_out)

    def test_numpy_nan_matches_pandas(self):
        values = [1.0, 1.0, 2.0, float('nan')]
        pd_out = FrequencyEncoder().fit(pd.DataFrame({'c': values})).transform(pd.DataFrame({'c': values}))['c_freq'].tolist()
        arr = np.array(values).reshape(-1, 1)
        np_out = FrequencyEncoder().fit(arr).transform(arr)[:, 0].tolist()
        assert np_out == pytest.approx(pd_out)

    def test_polars_nan_and_null_together(self):
        df = pl.DataFrame({'c': [1.0, None, float('nan'), 1.0]})
        enc = FrequencyEncoder(normalize=False).fit(df)
        assert enc.freq_['c'] == {1.0: 2}
        assert enc.transform(df)['c_freq'].to_list() == [2.0, 0.0, 0.0, 2.0]


def _fit_node(cls, X, **params):
    from mllabs._data_wrapper import wrap
    from mllabs._node_processor import TransformProcessor
    return TransformProcessor('n', cls, params=params).fit_process({'X': wrap(X)})


class TestOutputNamesMatchTheOutput:
    @pytest.mark.parametrize('cls', [CatConverter, CatOOVFilter])
    def test_columns_subset_pandas(self, cls):
        out = _fit_node(cls, pd.DataFrame({'a': ['x', 'y'], 'b': ['u', 'v']}), columns=['b'])
        assert list(out.get_columns()) == ['n__a', 'n__b']
        assert out.data['n__a'].tolist() == ['x', 'y']

    @requires_polars
    @pytest.mark.parametrize('cls', [CatConverter, CatOOVFilter])
    def test_columns_subset_polars(self, cls):
        out = _fit_node(cls, pl.DataFrame({'a': ['x', 'y'], 'b': ['u', 'v']}), columns=['b'])
        assert out.get_columns() == ['n__a', 'n__b']

    @requires_polars
    def test_expr_overwriting_a_column(self):
        out = _fit_node(ExprProcessor, pl.DataFrame({'a': [1, 2], 'b': [3, 4]}),
                        dict_expr={'a': pl.col('a') * 2, 'c': pl.col('b')})
        assert out.get_columns() == ['n__a', 'n__b', 'n__c']
        assert out.data['n__a'].to_list() == [2, 4]


def test_cat_converter_numpy_numeric_becomes_str():
    X = np.array([[1.5, 2.0], [2.5, 3.0]])
    out = CatConverter(columns=[0]).fit(X).transform(X)
    assert out[:, 0].tolist() == ['1.5', '2.5']
    assert out[:, 1].tolist() == [2.0, 3.0]


@requires_polars
class TestTypeInference:
    def test_int_in_one_file_float_in_another(self, tmp_path):
        files = [tmp_path / 'a.csv', tmp_path / 'b.csv']
        files[0].write_text('v\n1\n2\n')
        files[1].write_text('v\n1.5\n2.5\n')
        files = [str(f) for f in files]
        out = PolarsLoader().fit(files).transform(files)
        assert out['v'].to_list() == [1.0, 2.0, 1.5, 2.5]

    def test_datetime_column(self):
        from datetime import datetime
        from mllabs.processor._dproc import get_type_df, get_type_pd, get_type_pl
        df = pl.DataFrame({'d': [datetime(2020, 1, 1), datetime(2020, 1, 2)], 'n': [1, 2]})
        info = get_type_df(df)
        assert get_type_pl(info) == {'d': pl.Datetime, 'n': pl.Int8}
        assert get_type_pd(info) == {'d': 'datetime64[ns]', 'n': 'int8'}

    def test_integers_with_nulls_keep_their_value(self, tmp_path):
        f = tmp_path / 'x.csv'
        f.write_text(f'small,mid,big,v\n1,123456789,{2**53 + 1},1\n,,,2\n')
        out = PolarsLoader().fit(str(f)).transform(str(f))
        assert out.schema['small'] == pl.Float32
        assert out['mid'].to_list() == [123456789, None]
        assert out['big'].to_list() == [2**53 + 1, None]

    def test_pandas_types_respect_f32_and_precision(self):
        from mllabs.processor._dproc import get_type_df, get_type_pd
        info = get_type_df(pl.DataFrame({'f': [1.5, 2.5], 'i': [1, None], 'big': [123456789, None]}))
        assert get_type_pd(info) == {'f': 'float32', 'i': 'float32', 'big': 'float64'}
        assert get_type_pd(info, f32=False) == {'f': 'float64', 'i': 'float64', 'big': 'float64'}

    def test_csv_without_numeric_columns(self, tmp_path):
        f = tmp_path / 'x.csv'
        f.write_text('a,b\nx,y\nz,w\n')
        out = PolarsLoader().fit(str(f)).transform(str(f))
        assert out['a'].to_list() == ['x', 'z']

    def test_parquet(self, tmp_path):
        from datetime import date
        files = []
        for i in range(2):
            files.append(str(tmp_path / f'{i}.parquet'))
            pl.DataFrame({'n': [1, 200], 'u': pl.Series([1, 2], dtype=pl.UInt8), 's': ['x', 'y'],
                          'b': [True, False], 'd': [date(2020, 1, 1)] * 2}).write_parquet(files[-1])
        loader = PolarsLoader(read_method='read_parquet', predefined_types={'s': pl.Categorical}).fit(files)
        out = loader.transform(files)
        assert dict(out.schema) == {'n': pl.Int16, 'u': pl.UInt8, 's': pl.Categorical,
                                    'b': pl.Boolean, 'd': pl.Date}
        assert len(out) == 4


NATIVES = [pd.DataFrame, pytest.param('polars', marks=requires_polars)]


def _native(kind, data):
    return pl.DataFrame(data) if kind == 'polars' else kind(data)


def _values(frame, col):
    s = frame[col]
    values = s.to_list() if hasattr(s, 'to_list') else list(s)
    return [None if v is None or v != v else v for v in values]


@pytest.mark.parametrize('kind', NATIVES)
class TestCategoryNamesDoNotDependOnDtype:
    INT = {'a': [1, 2, 1], 'b': ['x', 'y', 'x']}
    FLOAT = {'a': [1.0, 2.0, None], 'b': ['x', 'y', 'x']}

    @pytest.mark.parametrize('first, second', [(INT, FLOAT), (FLOAT, INT)])
    def test_oov_filter(self, kind, first, second):
        filt = CatOOVFilter().fit(_native(kind, first))
        assert _values(filt.transform(_native(kind, first)), 'a')[:2] == ['1', '2']
        assert _values(filt.transform(_native(kind, second)), 'a')[:2] == ['1', '2']

    def test_pair_combiner(self, kind):
        comb = CatPairCombiner(pairs=[('a', 'b')]).fit(_native(kind, self.INT))
        assert _values(comb.transform(_native(kind, self.INT)), 'a__b') == ['1__x', '2__y', '1__x']
        assert _values(comb.transform(_native(kind, self.FLOAT)), 'a__b') == ['1__x', '2__y', None]

    @pytest.mark.parametrize('first, second', [(INT, FLOAT), (FLOAT, INT)])
    def test_cat_converter(self, kind, first, second):
        conv = CatConverter(columns=['a']).fit(_native(kind, first))
        out = [_values(conv.transform(_native(kind, d)), 'a')[:2] for d in (first, second)]
        assert out[0] == out[1]
        assert [type(v) for v in out[0]] == [type(v) for v in out[1]]

    def test_non_integral_floats_keep_their_text(self, kind):
        filt = CatOOVFilter().fit(_native(kind, {'a': [1.5, 2.0]}))
        assert filt.categories_ == {'a': ['1.5', '2']}

    def test_nan_is_missing(self, kind):
        d = _native(kind, {'a': [1.0, float('nan'), 1.0], 'b': ['x', 'y', 'z']})
        assert CatOOVFilter().fit(d).categories_['a'] == ['1']
        assert _values(CatConverter().fit_transform(d), 'a') == ['1', None, '1']
        assert _values(CatPairCombiner(pairs=[('a', 'b')]).fit_transform(d), 'a__b') == ['1__x', None, '1__z']

    def test_missing_value_that_is_not_a_string(self, kind):
        d = _native(kind, {'a': ['x', None]})
        assert _values(CatOOVFilter(missing_value=-1).fit_transform(d), 'a') == ['x', '-1']


def test_category_names_of_numpy_floats():
    ints, floats = np.array([[1], [2]]), np.array([[1.0], [np.nan]])
    assert CatOOVFilter().fit(ints).transform(floats)[:, 0].tolist() == ['1', None]


class TestPandasCategoryCodes:
    def test_labels_that_collapse_to_one_name(self):
        d = pd.DataFrame({'a': pd.Series([1, '1', 'x', None, ''], dtype=object)})
        filt = CatOOVFilter(min_frequency=1).fit(d)
        assert filt.categories_ == {'a': ['1']}
        assert _values(filt.transform(d), 'a') == ['1', '1', None, None, None]

    def test_unused_categories_are_not_learned(self):
        d = pd.DataFrame({'a': pd.Categorical(['x'], categories=['x', 'y'])})
        assert CatOOVFilter().fit(d).categories_ == {'a': ['x']}

    def test_combinations_with_the_same_name(self):
        d = pd.DataFrame({'a': ['p__q', 'p'], 'b': ['r', 'q__r'], 'c': ['s', 's']}, index=[5, 6])
        out = CatPairCombiner(pairs=[('a', 'b', 'c')]).fit_transform(d)
        assert out['a__b__c'].tolist() == ['p__q__r__s'] * 2
        assert out.index.tolist() == [5, 6]


def test_pair_combiner_can_be_cloned():
    from sklearn.base import clone
    comb = clone(CatPairCombiner(pairs=[('a', 'b')], new_col_names=('n',)))
    assert list(comb.fit_transform(pd.DataFrame({'a': ['x'], 'b': ['y']})).columns) == ['n']


@requires_polars
def test_cat_converter_polars_bool():
    out = CatConverter().fit_transform(pl.DataFrame({'a': [True, False, None]}))
    assert out['a'].dtype == pl.Categorical
    assert out['a'].to_list() == ['true', 'false', None]


def test_frequency_encoder_numpy_none():
    d = np.array([['a'], [None], ['a'], [1]], dtype=object)
    assert FrequencyEncoder(normalize=False).fit(d).transform(d)[:, 0].tolist() == [2, 0, 2, 1]


@requires_polars
@pytest.mark.parametrize('cls', [CatOOVFilter, FrequencyEncoder])
def test_polars_column_named_count(cls):
    cls().fit_transform(pl.DataFrame({'count': ['a', 'b'], 'proportion': ['a', 'b']}))


class TestCrossFitFolds:
    X = pd.DataFrame({'a': np.arange(12.)})

    def _cft(self, estimator, **kw):
        from mllabs.processor import CrossFitTransformer
        return CrossFitTransformer(estimator, **kw)

    def test_fold_trained_on_one_class(self):
        from sklearn.model_selection import KFold
        from sklearn.naive_bayes import GaussianNB
        y = pd.Series([0] * 8 + [1] * 4)
        oof = self._cft(GaussianNB(), cv=KFold(3)).fit_transform(self.X, y).to_numpy()
        np.testing.assert_allclose(oof.sum(axis=1), 1)
        assert oof[8:].tolist() == [[1.0, 0.0]] * 4

    def test_scores_without_a_neutral_value_are_refused(self):
        from sklearn.model_selection import KFold
        from sklearn.linear_model import LogisticRegression
        y = pd.Series([0] * 4 + [1] * 4 + [2] * 4)
        with pytest.raises(ValueError, match='class'):
            self._cft(LogisticRegression(), cv=KFold(3), method='decision_function').fit_transform(self.X, y)

    def test_binary_decision_function(self):
        from sklearn.linear_model import LogisticRegression
        out = self._cft(LogisticRegression(), cv=2, method='decision_function').fit_transform(
            self.X, pd.Series([0, 1] * 6))
        assert out.shape == (12, 1)

    def test_regression_with_the_defaults(self):
        from sklearn.linear_model import LinearRegression
        for y in (self.X['a'] * 1.5, pd.Series(range(12))):
            assert self._cft(LinearRegression(), method='predict').fit_transform(self.X, y).shape == (12, 1)

    @pytest.mark.parametrize('kind', NATIVES)
    def test_string_labels(self, kind):
        from sklearn.linear_model import LogisticRegression
        d = _native(kind, {'a': np.arange(12.), 'y': ['u', 'vv'] * 6})
        X = d[['a']]
        cft = self._cft(LogisticRegression(), cv=2, method='predict')
        out = cft.fit_transform(X, d['y'])
        assert set(_values(out, 'logisticregression_pred')) <= {'u', 'vv'}
        assert set(_values(cft.transform(X), 'logisticregression_pred')) <= {'u', 'vv'}

    def test_rows_no_fold_predicts_are_refused(self):
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import TimeSeriesSplit
        with pytest.raises(ValueError, match='partition'):
            self._cft(LinearRegression(), cv=TimeSeriesSplit(3), method='predict').fit_transform(
                self.X, self.X['a'])


@requires_polars
def test_expr_processor_as_a_pipeline_node(tmp_path):
    from sklearn.model_selection import KFold
    from mllabs import Project
    project = Project(tmp_path / 'p')
    project.datasets.set('d', pl.DataFrame({'a': [1., 2., 3., 4.]}))
    p = project.pipeline
    p.set_datasource({'a': 'numerical'})
    p.set_grp('g', method='transform')
    p.set_node('e', grp='g', processor='mllabs.processor.ExprProcessor', edges={'X': '{a}'},
               params={'dict_expr': {'b': 'a * 2 + 1'}})
    p.build()
    e = project.set_experimenter('cv', 'd', sp=KFold(2))
    e.build()
    assert e.error_nodes() == []
    out = e.get_test_data({'X': 'e:(*)'})['X'].data
    assert out['e__b'].to_list() == [v * 2 + 1 for v in out['e__a'].to_list()]


@requires_polars
def test_type_functions_are_public():
    from mllabs.processor import get_type_df, get_type_pd, get_type_pl, merge_type_df
