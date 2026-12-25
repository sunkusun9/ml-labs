import numpy as np

try:
    import pandas as pd
except Exception:
    pd = None

try:
    import polars as pl
except Exception:
    pl = None

_EXACT_FLOAT = 2 ** 53


def detect_kind(X):
    if pd is not None and isinstance(X, pd.DataFrame):
        return "pandas_df"
    if pl is not None and isinstance(X, pl.DataFrame):
        return "polars_df"
    if isinstance(X, np.ndarray):
        return "numpy"
    raise TypeError(f"Unsupported input type: {type(X)}")


def output_columns(X, kind):
    if kind == "numpy":
        return list(range(X.shape[1] if X.ndim > 1 else 1))
    return list(X.columns)


def resolve_columns(X, columns, kind):
    if columns is None:
        return output_columns(X, kind)
    if kind == "numpy":
        return list(columns)
    return [X.columns[c] if isinstance(c, int) else c for c in columns]


def is_nan(x):
    try:
        return isinstance(x, (float, np.floating)) and np.isnan(x)
    except Exception:
        return False


def is_missing(v, empty_is_missing=False):
    if v is None or is_nan(v) or (pd is not None and (v is pd.NA or v is pd.NaT)):
        return True
    return empty_is_missing and isinstance(v, str) and v == ""


def category_label(v):
    if isinstance(v, (float, np.floating)) and abs(v) < _EXACT_FLOAT and v == int(v):
        return str(int(v))
    return str(v)


def pandas_labels(s, empty_is_missing=False):
    c = s.astype('category')
    names = np.array([category_label(v) for v in np.asarray(c.cat.categories)], dtype=object)
    codes, labels = pd.factorize(names)
    if empty_is_missing:
        codes[names == ''] = -1
    return np.append(codes, -1)[c.cat.codes.to_numpy()], list(labels)


def pandas_categorical(codes, names):
    used = np.unique(codes[codes >= 0])
    categories, position = np.unique(
        np.array([names[i] for i in used], dtype=object), return_inverse=True)
    lookup = np.full(len(names) + 1, -1)
    lookup[used] = position
    return pd.Categorical.from_codes(lookup[codes], categories=list(categories))


def polars_label_expr(X, col, empty_is_missing=False):
    expr = pl.col(col)
    label = expr.cast(pl.Utf8)
    if X.schema[col].is_float():
        expr = expr.fill_nan(None)
        whole = expr.is_finite() & (expr.abs() < _EXACT_FLOAT) & (expr == expr.round(0))
        label = (pl.when(whole).then(expr.cast(pl.Int64, strict=False).cast(pl.Utf8))
                 .otherwise(expr.cast(pl.Utf8)))
    if empty_is_missing:
        label = pl.when(label != "").then(label)
    return label.alias(col)
