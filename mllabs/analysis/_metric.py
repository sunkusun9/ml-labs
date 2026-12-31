import pandas as pd

from .._describer import compare_specs
from ..collector import MetricCollector
from ._folds import agg_folds, compare_folds


class MetricAnalyzer:
    def __init__(self, experimenter, collector):
        found = experimenter.collectors.resolve([collector])[0]
        if not isinstance(found, MetricCollector):
            raise TypeError(
                f"Collector '{collector}' is a {type(found).__name__}; "
                f"MetricAnalyzer reads a MetricCollector"
            )
        self.experimenter = experimenter
        self.collector = found

    def folds(self, trials=None):
        if isinstance(trials, str):
            trials = [trials]
        df = self.collector.get_metrics(None if trials is None else list(trials))
        if df is None:
            return pd.DataFrame(columns=pd.MultiIndex.from_arrays(
                [[], [], []], names=['outer', 'inner', 'split']), dtype=float)
        return df

    def summary(self, trials=None, inner='mean', outer='mean'):
        return agg_folds(self.folds(trials), inner=inner, outer=outer)

    def compare(self, base, trials=None, split='test', ascending=False):
        if trials is not None:
            trials = [base, *([trials] if isinstance(trials, str) else trials)]
        folds, defs, names = self._select(trials)
        if base not in folds.index and base not in defs:
            raise KeyError(f"No such Trial(s): {[base]}")
        missing = self._missing_folds(folds)
        lacking = int(missing.get(base, self._n_folds()))
        if lacking:
            raise ValueError(
                f"Trial '{base}' has {lacking} fold(s) without a score in "
                f"'{self.collector.name}', so nothing can be compared with it."
            )

        splits = list(folds.columns.unique('split'))
        if split not in splits:
            raise KeyError(f"split={split!r}: collected splits are {splits}")
        scores = agg_folds(folds, outer=None).xs(split, axis=1, level='split').reindex(names)
        result = scores.mean(axis=1).to_frame(split).join(compare_folds(scores, base))
        result['folds_higher'] = result['folds_higher'].astype('Int64')
        result['missing_folds'] = missing.reindex(names, fill_value=self._n_folds())
        incomplete = result['missing_folds'] > 0
        result.loc[incomplete, ['diff_mean', 'diff_std', 'folds_higher']] = pd.NA
        return self._ranked(result, split, ascending)

    def leaderboard(self, trials=None, sort='test', ascending=False, include_std=False,
                    params=False):
        folds, defs, names = self._select(trials)

        scores = agg_folds(folds)
        if scores.shape[1] == 0:
            scores = scores.reindex(columns=[sort])
        elif sort not in scores.columns:
            raise KeyError(f"sort={sort!r}: collected splits are {list(scores.columns)}")
        board = scores[[sort] + [c for c in scores.columns if c != sort]].reindex(names)
        splits = list(board.columns)

        if include_std:
            std = agg_folds(folds, outer='std').reindex(index=names, columns=splits)
            board = board.join(std.add_suffix('_std'))
        board['missing_folds'] = self._missing_folds(folds).reindex(
            names, fill_value=self._n_folds())
        if params:
            board = board.join(self._differing_params(names, defs))
        for field in ('processor', 'grp', 'desc', 'tag', 'pipeline_version'):
            board[field] = pd.Series(
                [getattr(defs.get(n), field, None) for n in names], index=names, dtype=object)
        data_versions = self._data_versions()
        board['data_version'] = [data_versions.get(n) for n in names]
        for field in ('pipeline_version', 'data_version'):
            board[field] = board[field].astype('Int64')
        reproducible = self._reproducible()
        board['reproducible'] = pd.array(
            [reproducible.get(n) for n in names], dtype='boolean')

        return self._ranked(board, sort, ascending)

    def _select(self, trials):
        if isinstance(trials, str):
            trials = [trials]
        elif trials is not None:
            trials = list(dict.fromkeys(trials))
        folds = self.folds(trials)
        defs = self._definitions()
        names = list(folds.index) if trials is None else trials
        unknown = [n for n in names if n not in folds.index and n not in defs]
        if unknown:
            raise KeyError(f"No such Trial(s): {unknown}")
        return folds, defs, names

    def _ranked(self, board, sort, ascending):
        board = board.sort_values(sort, ascending=ascending, na_position='last', kind='stable')
        incomplete = board['missing_folds'] > 0
        board = pd.concat([board[~incomplete], board[incomplete]])
        board.index.name = 'trial'
        board.columns.name = None
        return board

    def _differing_params(self, names, defs):
        specs = {n: defs[n].get_spec() for n in names if n in defs}
        keys = sorted({k for group in compare_specs(specs).values()
                       for k in group['diff']['params'].columns})
        return pd.DataFrame(
            {f'param:{k}': pd.Series([specs[n].params.get(k) if n in specs else None
                                      for n in names], index=names, dtype=object).infer_objects()
             for k in keys}, index=names)

    def _definitions(self):
        store = self.experimenter.trial_store
        return {} if store is None else {t.name: t for t in store.list_trials()}

    def _reproducible(self):
        store = self.experimenter.trial_store
        return {} if store is None else store.reproducible(self.experimenter.name)

    def _data_versions(self):
        rows = self.experimenter.collectors.hist.get_hist(
            collector_name=self.collector.name, status='collected')
        versions = {}
        for r in rows:
            if r['data_version'] is not None:
                versions[r['node_name']] = max(
                    r['data_version'], versions.get(r['node_name'], 0))
        return versions

    def _n_folds(self):
        return sum(len(f.train_data_flows) for f in self.experimenter.outer_folds)

    def _missing_folds(self, folds):
        scored = folds.T.groupby(level=['outer', 'inner']).count() > 0
        return self._n_folds() - scored.sum()
