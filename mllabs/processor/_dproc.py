import pandas as pd
import numpy as np
import polars as pl
import polars.selectors as cs

_INT = r'U?Int'

_POLARS_TYPES = {
    'datetime': pl.Datetime, 'f32': pl.Float32, 'f64': pl.Float64,
    'i8': pl.Int8, 'i16': pl.Int16, 'i32': pl.Int32, 'i64': pl.Int64, 'nullable_i64': pl.Int64,
    'category': pl.Categorical, 'string': pl.String,
}

_PANDAS_TYPES = {
    'datetime': 'datetime64[ns]', 'f32': 'float32', 'f64': 'float64',
    'i8': 'int8', 'i16': 'int16', 'i32': 'int32', 'i64': 'int64', 'nullable_i64': 'Int64',
    'category': 'category', 'string': 'string',
}


def get_type_df(df):
    """
    get data type of polars df
    Parameters:
        df: pl.DataFrame, pl.LazyFrame
            DataFrame to examine the proper data type
    Returns:
        pd.DataFrame
            DataFrame which contains the information about the types
    Examples:
        >>> df_type = pl.scan_csv('test.csv').pipe(get_type_df)
    """
    schema = df.collect_schema()
    stat = [
        ('na', cs.all().is_null().sum()),
        ('count', cs.all().count()),
        ('n_unique', cs.all().n_unique()),
    ]
    if any(t.is_numeric() for t in schema.dtypes()):
        stat = [('min', cs.numeric().min()), ('max', cs.numeric().max())] + stat
    df_type = df.select(
        **{k: pl.struct(v) for k, v in stat}
    ).unpivot().unnest('value').rename({'variable': 'stat'})\
    .unpivot(index='stat', variable_name='feature')
    if isinstance(df_type, pl.LazyFrame):
        df_type = df_type.collect()
    df_type = df_type.pivot(
        index='feature', on='stat', values='value'
    ).to_pandas().assign(
        feature = lambda x: x['feature'].astype(str)
    ).set_index('feature').reindex(columns=['min', 'max', 'na', 'count', 'n_unique']).join(
        pd.Series([str(i) for i in schema.dtypes()], index=schema.names(), name='dtype')
    )
    numeric = df_type['dtype'].str.match(f'{_INT}|Float')
    for i, info in [('f32', np.finfo(np.float32)), ('i32', np.iinfo(np.int32)),
                    ('i16', np.iinfo(np.int16)), ('i8', np.iinfo(np.int8))]:
        df_type[i] = numeric & (df_type['min'] >= info.min) & (df_type['max'] <= info.max)
    return df_type


def _merge_dtype(dtypes):
    floats = [d for d in dtypes if d.startswith('Float')]
    if floats and dtypes.str.match(f'{_INT}|Float').all():
        return max(floats)
    return dtypes.max()


def merge_type_df(dfs):
    """
    merge type data frame
    Parameters:
        dfs: list
            merge the type information of DataFrames
    Returns:
        df - return DataFrame
    Examples:
        >>> merge_type_df([pl.scan_csv(i).pipe(get_type_df) for i in glob(*.csv)])
    """
    return pd.concat(dfs, axis=0).pipe(lambda x: x.groupby(x.index).agg(
        {'min': 'min', 'max': 'max', 'na': 'sum', 'count': 'sum', 'n_unique': 'mean', 'dtype': _merge_dtype, 'f32': 'all', 'i32': 'all', 'i16': 'all', 'i8': 'all'})
    )


def _type_kind(row, name, f32, i64, cat_max, txt_cols):
    dtype = row['dtype']
    if dtype.startswith('Date'):
        return 'datetime'
    if dtype.startswith('Float'):
        return 'f32' if f32 and row['f32'] else 'f64'
    if dtype.startswith(('Int', 'UInt')):
        if row['na'] > 0:
            # a float holds the nulls, unless it cannot hold every integer in the range
            largest = max(abs(row['min']), abs(row['max']))
            if f32 and largest <= 2 ** 24:
                return 'f32'
            return 'nullable_i64' if largest >= 2 ** 53 else 'f64'
        if not i64:
            for kind in ('i8', 'i16', 'i32'):
                if row[kind]:
                    return kind
        return 'i64'
    if row['n_unique'] <= cat_max and name not in txt_cols:
        return 'category'
    return 'string'


def _get_types(names, df_type, predefine, *args):
    return {**(predefine or {}), **{
        i: names[_type_kind(row, i, *args)]
        for i, row in df_type.iterrows() if i not in (predefine or {})
    }}


def get_type_pl(df_type, predefine={}, f32=True, i64=False, cat_max=np.inf, txt_cols = []):
    """
    get datatype for Polars DataFrame
    Parameters:
        df_type: pd.DataFrame
            the DataFrame whichi contains type information
        predefine: dict
            the predefined data type
        f32: Boolean
            Use f32 if possible
        i64: Boolean
            use i64 for all integer types
        cat_max: Int
            maximum number of categories for categorical types
        txt_cols: list
            Text type columns
    Returns:
        dict
            the dictionary of type mapping for pl.DataFrame loading
    Examples:
        >>> df_type = pl.scan_csv('test.csv').pipe(get_type_df)
        >>> dt = get_type_pl(df_type, {'id': pl.Int64})
    """
    return _get_types(_POLARS_TYPES, df_type, predefine, f32, i64, cat_max, txt_cols)


def get_type_pd(df_type, predefine={}, f32=True, i64=False, cat_max=np.inf, txt_cols = []):
    """
    get data type for pandas DataFrame
    Parameters:
        df_type: pd.DataFrame
            the DataFrame whichi contains type information
        predefine: dict
            the predefined data type
        f32: Boolean
            Use f32 if possible
        i64: Boolean
            use i64 for all integer types
        cat_max: Int
            maximum category number for categorical types
        txt_cols: list
            Text type columns
    Examples:
        >>> df_type = pl.scan_csv('test.csv').pipe(get_type_df)
        >>> dt = get_type_pd(df_type, {'id': 'int64'})
    """
    return _get_types(_PANDAS_TYPES, df_type, predefine, f32, i64, cat_max, txt_cols)
