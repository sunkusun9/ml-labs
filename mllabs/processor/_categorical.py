from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

try:
    import pandas as pd
except Exception:
    pd = None

try:
    import polars as pl
except Exception:
    pl = None

from ._util import (
    category_label, detect_kind, is_missing, is_nan, output_columns, pandas_categorical,
    pandas_labels, polars_label_expr, resolve_columns,
)


class FrequencyEncoder(BaseEstimator, TransformerMixin):

    def __init__(self, normalize=True):
        self.normalize = normalize

    def fit(self, X, y=None):
        kind = detect_kind(X)
        self.freq_ = {}

        if kind == "pandas_df":
            self.columns_ = list(X.columns)
            for col in self.columns_:
                self.freq_[col] = X[col].value_counts(normalize=self.normalize).to_dict()
        elif kind == "polars_df":
            self.columns_ = list(X.columns)
            for col in self.columns_:
                s = X.get_column(col).drop_nulls().alias("value")
                if s.dtype.is_float():
                    s = s.drop_nans()
                values, counts = s.value_counts(normalize=self.normalize).get_columns()
                self.freq_[col] = dict(zip(values.to_list(), counts.to_list()))
        elif kind == "numpy":
            arr = X if X.ndim > 1 else X.reshape(-1, 1)
            self.columns_ = list(range(arr.shape[1]))
            for i in self.columns_:
                counts = Counter(v for v in arr[:, i].tolist() if not is_missing(v))
                total = sum(counts.values()) if self.normalize else 1
                self.freq_[i] = {v: c / total if self.normalize else c for v, c in counts.items()}

        return self

    def transform(self, X):
        kind = detect_kind(X)
        if kind == "pandas_df":
            return self._transform_pandas(X)
        if kind == "polars_df":
            return self._transform_polars(X)
        return self._transform_numpy(X)

    def _transform_pandas(self, X):
        return pd.DataFrame(
            {str(col) + '_freq': X[col].map(self.freq_[col]).fillna(0) for col in self.columns_},
            index=X.index
        )

    def _transform_polars(self, X):
        exprs = []
        for col in self.columns_:
            freq_map = self.freq_[col]
            exprs.append(
                pl.col(col).replace_strict(
                    list(freq_map.keys()), list(freq_map.values()),
                    default=0.0, return_dtype=pl.Float64,
                ).fill_null(0.0).alias(str(col) + '_freq')
            )
        return X.select(exprs)

    def _transform_numpy(self, X):
        arr = X if X.ndim > 1 else X.reshape(-1, 1)
        if arr.shape[0] == 0:
            return np.zeros((0, len(self.columns_)), dtype=float)
        result = np.empty((arr.shape[0], len(self.columns_)), dtype=float)
        for j, col in enumerate(self.columns_):
            freq_map = self.freq_[col]
            result[:, j] = np.vectorize(lambda v: freq_map.get(v, 0.0), otypes=[float])(arr[:, j])
        return result

    def get_feature_names_out(self, input_features=None):
        cols = list(input_features) if input_features is not None else [str(c) for c in self.columns_]
        return [col + '_freq' for col in cols]

    def set_output(self, transform=None):
        pass


class CatPairCombiner(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        pairs,
        *,
        sep="__",
        treat_empty_string_as_missing=True,
        new_col_names=None,
    ):
        self.pairs = pairs
        self.sep = sep
        self.treat_empty_string_as_missing = treat_empty_string_as_missing
        self.new_col_names = new_col_names

        self._resolved_pairs_ = []
        self._new_names_ = []

    def _combine(self, *vals):
        if any(is_missing(v, self.treat_empty_string_as_missing) for v in vals):
            return None
        return self.sep.join(category_label(v) for v in vals)

    def _make_new_names(self):
        if self.new_col_names is not None:
            if len(self.new_col_names) != len(self._resolved_pairs_):
                raise ValueError("new_col_names length must match pairs length.")
            return list(self.new_col_names)
        return [self.sep.join(str(c) for c in group) for group in self._resolved_pairs_]

    def fit(self, X, y=None):
        kind = detect_kind(X)
        pairs = [list(p) for p in self.pairs]
        if kind == "numpy" and not all(isinstance(e, int) for p in pairs for e in p):
            raise ValueError("For numpy input, pair elements should be integer column indices.")
        self._resolved_pairs_ = [resolve_columns(X, p, kind) for p in pairs]
        self._new_names_ = self._make_new_names()
        return self

    def transform(self, X):
        if not self._resolved_pairs_:
            raise RuntimeError("This transformer is not fitted yet. Call fit() first.")

        kind = detect_kind(X)
        if kind == "pandas_df":
            return self._transform_pandas(X)
        if kind == "polars_df":
            return self._transform_polars(X)
        return self._transform_numpy(X)

    def _transform_pandas(self, X):
        empty = self.treat_empty_string_as_missing
        labels = {c: pandas_labels(X[c], empty) for c in {c for g in self._resolved_pairs_ for c in g}}
        new_cols = {}
        for group, new_name in zip(self._resolved_pairs_, self._new_names_):
            codes, names = labels[group[0]]
            for col in group[1:]:
                other_codes, other_names = labels[col]
                valid = (codes >= 0) & (other_codes >= 0)
                size = len(other_names)
                joint, pairs = pd.factorize(codes[valid].astype('int64') * size + other_codes[valid])
                names = [names[p // size] + self.sep + other_names[p % size] for p in pairs]
                codes = np.full(len(X), -1)
                codes[valid] = joint
            new_cols[new_name] = pandas_categorical(codes, names)
        return pd.DataFrame(new_cols, index=X.index)

    def _transform_polars(self, X):
        return X.select([
            pl.concat_str(
                [polars_label_expr(X, c, self.treat_empty_string_as_missing) for c in group],
                separator=self.sep,
            ).cast(pl.Categorical).alias(new_name)
            for group, new_name in zip(self._resolved_pairs_, self._new_names_)
        ])

    def _transform_numpy(self, X):
        arr = X if X.ndim > 1 else X.reshape(-1, 1)
        vcombine = np.vectorize(self._combine, otypes=[object])
        new_cols = [
            vcombine(*[arr[:, idx] for idx in group]).reshape(-1, 1)
            for group in self._resolved_pairs_
        ]
        return np.concatenate(new_cols, axis=1)

    def get_feature_names_out(self, input_features=None):
        return list(self._new_names_)

    def set_output(self, transform=None):
        pass


class CatConverter(BaseEstimator, TransformerMixin):

    def __init__(self, columns=None, safe_cast=True):
        self.columns = columns
        self.safe_cast = safe_cast

    def fit(self, X, y=None):
        kind = detect_kind(X)
        self.columns_ = resolve_columns(X, self.columns, kind)
        self.output_columns_ = output_columns(X, kind)
        self.int_columns_ = set()
        if kind == "pandas_df":
            self.int_columns_ = {c for c in self.columns_ if pd.api.types.is_integer_dtype(X[c])}
        self.kind_ = kind
        return self

    def transform(self, X):
        kind = detect_kind(X)
        if kind == "pandas_df":
            return self._transform_pandas(X)
        if kind == "polars_df":
            return self._transform_polars(X)
        return self._transform_numpy(X)

    def _to_category(self, s, as_int):
        # xgboost accepts only str/int category names, and a missing value turns
        # an int column into float: the names follow the dtype seen in fit().
        is_int = pd.api.types.is_integer_dtype(s)
        if not self.safe_cast or not (is_int or pd.api.types.is_float_dtype(s)):
            return s.astype('category')
        if as_int:
            s = s.astype('category')
            if is_int:
                return s
            names = np.asarray(s.cat.categories, dtype=float)
            if (np.isfinite(names) & (names == np.trunc(names))).all():
                return s.cat.rename_categories(names.astype('int64'))
        return pandas_categorical(*pandas_labels(s))

    def _transform_pandas(self, X):
        X_out = X.copy()
        for col in self.columns_:
            if col in X_out.columns:
                X_out[col] = self._to_category(X_out[col], col in self.int_columns_)
        return X_out

    def _transform_polars(self, X):
        exprs = []
        for col in self.columns_:
            if col in X.columns:
                expr = pl.col(col)
                dtype = X.schema[col]
                if self.safe_cast and (dtype.is_numeric() or dtype == pl.Boolean):
                    # polars casts only strings to Categorical
                    expr = polars_label_expr(X, col)
                exprs.append(expr.cast(pl.Categorical))
        if exprs:
            return X.with_columns(exprs)
        return X

    def _transform_numpy(self, X):
        arr = X.astype(object)
        if len(arr):
            for col_idx in self.columns_:
                arr[:, col_idx] = np.vectorize(category_label, otypes=[object])(X[:, col_idx])
        return arr

    def get_feature_names_out(self, X=None):
        return list(self.output_columns_) if hasattr(self, 'output_columns_') else None

    def set_output(self, transform=None):
        pass


class CatOOVFilter(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        columns=None,
        min_frequency=0,
        missing_value=None,
        treat_empty_string_as_missing=True,
    ):
        self.columns = columns
        self.min_frequency = min_frequency
        self.missing_value = missing_value
        self.treat_empty_string_as_missing = treat_empty_string_as_missing

    def _count(self, X, col, kind):
        empty = self.treat_empty_string_as_missing
        if kind == "pandas_df":
            codes, labels = pandas_labels(X[col], empty)
            return zip(labels, np.bincount(codes[codes >= 0], minlength=len(labels)).tolist())
        if kind == "polars_df":
            s = X.select(polars_label_expr(X, col, empty).alias("value")).to_series().drop_nulls()
            values, counts = s.value_counts().get_columns()
            return zip(values.to_list(), counts.to_list())
        return Counter(category_label(v) for v in X[:, col] if not is_missing(v, empty)).items()

    def fit(self, X, y=None):
        kind = detect_kind(X)
        self.columns_ = resolve_columns(X, self.columns, kind)
        self.output_columns_ = output_columns(X, kind)
        if kind == "numpy" and X.ndim == 1:
            X = X.reshape(-1, 1)
        self.categories_ = {
            col: sorted(k for k, c in self._count(X, col, kind) if c > max(self.min_frequency, 0))
            for col in self.columns_
        }
        return self

    def _missing_label(self):
        mv = self.missing_value
        return None if is_missing(mv) else str(mv)

    def _get_dtype_categories(self, col):
        cats = list(self.categories_[col])
        mv = self._missing_label()
        if mv is not None and mv not in cats:
            cats = [mv] + cats
        return cats

    def transform(self, X):
        if not hasattr(self, "categories_"):
            raise RuntimeError("This transformer is not fitted yet. Call fit() first.")
        kind = detect_kind(X)
        if kind == "pandas_df":
            return self._transform_pandas(X)
        if kind == "polars_df":
            return self._transform_polars(X)
        return self._transform_numpy(X)

    def _transform_pandas(self, X):
        X_out = X.copy()
        mv = self._missing_label()
        for col in self.columns_:
            codes, labels = pandas_labels(X[col], self.treat_empty_string_as_missing)
            categories = self._get_dtype_categories(col)
            position = {c: i for i, c in enumerate(categories)}
            missing = -1 if mv is None else position[mv]
            lookup = np.array([position.get(name, missing) for name in labels] + [missing])
            X_out[col] = pd.Categorical.from_codes(lookup[codes], categories=categories)
        return X_out

    def _transform_polars(self, X):
        mv = pl.lit(self._missing_label(), dtype=pl.Utf8)
        exprs = []
        for col in self.columns_:
            label = polars_label_expr(X, col, self.treat_empty_string_as_missing)
            exprs.append(
                pl.when(label.is_in(self.categories_[col])).then(label).otherwise(mv)
                .cast(pl.Enum(self._get_dtype_categories(col)))
                .alias(col)
            )
        return X.with_columns(exprs)

    def _transform_numpy(self, X):
        out = (X if X.ndim > 1 else X.reshape(-1, 1)).astype(object)
        mv = self.missing_value if is_nan(self.missing_value) else self._missing_label()
        for col in self.columns_:
            names = {c: c for c in self.categories_[col]}
            out[:, col] = [
                mv if is_missing(v, self.treat_empty_string_as_missing) else names.get(category_label(v), mv)
                for v in out[:, col]
            ]
        return out

    def get_feature_names_out(self, input_features=None):
        if hasattr(self, "output_columns_"):
            return [str(c) for c in self.output_columns_]
        if input_features is not None:
            return list(input_features)
        return None

    def set_output(self, transform=None):
        pass
