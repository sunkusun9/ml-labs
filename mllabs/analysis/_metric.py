import pandas as pd

from ..collector import MetricCollector
from ._folds import agg_folds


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

    def leaderboard(self, trials=None, sort='test', ascending=False, include_std=False):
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

        board = board.sort_values(sort, ascending=ascending, na_position='last', kind='stable')
        incomplete = board['missing_folds'] > 0
        board = pd.concat([board[~incomplete], board[incomplete]])
        board.index.name = 'trial'
        board.columns.name = None
        return board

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
