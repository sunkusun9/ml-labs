def agg_folds(folds, inner='mean', outer='mean'):
    if inner is None:
        if outer is not None:
            raise ValueError("outer aggregation needs inner aggregated first")
        return folds
    by_outer = folds.T.groupby(level=['outer', 'split']).agg(inner)
    if outer is None:
        return by_outer.T
    return by_outer.groupby(level='split').agg(outer).T
