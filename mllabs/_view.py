import json

import numpy as np
import pandas as pd

COLUMN_SETTINGS = ('x', 'y', 'hue', 'error', 'value')
SAMPLE_ROWS = 5000
SAMPLE_CELLS = 200_000
SAMPLE_COLUMNS = 200


class View:

    def __init__(self, value, kind, settings):
        self.value = value
        self.kind = kind
        self.settings = settings

    def __repr__(self):
        return f"<View {self.kind} of {type(self.value).__name__}>"


def view(value, kind, /, **settings):
    return View(value, kind, settings)


def _label(name):
    return ' / '.join(map(str, name)) if isinstance(name, tuple) else str(name)


def _to_pandas(value):
    if isinstance(value, np.ndarray):
        if value.ndim not in (1, 2):
            raise ValueError(f"An array of {value.ndim} dimensions cannot be drawn")
        return pd.DataFrame(value, columns=['value'] if value.ndim == 1 else None)
    module = type(value).__module__.partition('.')[0]
    if module == 'polars' and hasattr(value, 'to_dict'):
        return pd.DataFrame(value.to_dict(as_series=False))
    if module == 'polars' and hasattr(value, 'to_frame'):
        return _to_pandas(value.to_frame())
    if module == 'cudf':
        value = value.to_pandas()
    if isinstance(value, pd.Series):
        return value.to_frame('value' if value.name is None else value.name)
    if isinstance(value, pd.DataFrame):
        return value
    raise ValueError(f"{type(value).__name__} cannot be drawn")


def as_table(value):
    data = _to_pandas(value)
    names = [_label(c) for c in data.columns]
    index = []
    for level in range(data.index.nlevels):
        name = data.index.names[level]
        name = _label(name) if name is not None else 'index' if data.index.nlevels == 1 else f'level_{level}'
        index.append(f'({name})' if name in names else name)
    repeated = sorted({n for n in index + names if (index + names).count(n) > 1})
    if repeated:
        raise ValueError(f"Several columns are named {', '.join(repeated)}")
    table = data.copy(deep=False)
    table.columns = names
    for i, name in enumerate(index):
        table.insert(i, name, data.index.get_level_values(i))
    return table


def view_settings(view):
    if not isinstance(view.kind, str) or not view.kind:
        raise ValueError(f"The kind of a view is a name such as 'bar', got {view.kind!r}")
    columns = set(as_table(view.value).columns)
    settings = {}
    for key, given in view.settings.items():
        if given is None:
            continue
        if key == 'kind':
            raise ValueError("'kind' cannot be a setting of a view")
        if key in COLUMN_SETTINGS:
            given = [_label(c) for c in given] if isinstance(given, list) else _label(given)
            unknown = [c for c in (given if isinstance(given, list) else [given]) if c not in columns]
            if unknown:
                raise ValueError(f"{key}: no column {', '.join(unknown)}. It has {', '.join(sorted(columns))}")
        elif isinstance(given, np.generic):
            given = given.item()
        try:
            json.dumps(given, allow_nan=False)
        except (TypeError, ValueError):
            raise ValueError(f"{key} has to be plain data, got {given!r}") from None
        settings[key] = given
    return {'kind': view.kind, **settings}


def _column(values):
    dtype = values.dtype
    if (pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
            and not pd.api.types.is_complex_dtype(dtype)):
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        found = [float(v) if np.isfinite(v) else None for v in numbers]
        return True, [int(v) if v is not None and v.is_integer() else v for v in found]
    return False, [None if missing else str(v) for v, missing in zip(values, values.isna())]


def table_data(value):
    table = as_table(value)
    rows, columns = table.shape
    table = table.iloc[:, :SAMPLE_COLUMNS]
    limit = min(SAMPLE_ROWS, max(1, SAMPLE_CELLS // max(1, table.shape[1])))
    if rows > limit:
        chosen = np.sort(np.random.default_rng(0).choice(rows, limit, replace=False))
        table = table.iloc[chosen]
    found = []
    for name in table.columns:
        number, values = _column(table[name])
        found.append({'name': name, 'number': number, 'values': values})
    return {'columns': found, 'rows': rows, 'shown_rows': len(table),
            'all_columns': columns, 'shown_columns': table.shape[1]}
