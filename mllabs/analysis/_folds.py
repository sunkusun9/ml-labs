import pandas as pd


def agg_folds(folds, inner='mean', outer='mean'):
    if inner is None:
        if outer is not None:
            raise ValueError("outer aggregation needs inner aggregated first")
        return folds
    by_outer = folds.T.groupby(level=['outer', 'split']).agg(inner)
    if outer is None:
        return by_outer.T
    return by_outer.groupby(level='split').agg(outer).T


def compare_folds(scores, base):
    diff = scores - scores.loc[base]
    return pd.DataFrame({
        'diff_mean': diff.mean(axis=1),
        'diff_std': diff.std(axis=1),
        'folds_higher': (diff > 0).sum(axis=1),
    })
