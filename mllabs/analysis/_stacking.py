import numpy as np
import pandas as pd

from .._data_wrapper import unwrap
from ..collector import StackingCollector
from ._folds import compare_folds


class StackingAnalyzer:
    def __init__(self, experimenter, collector):
        found = experimenter.collectors.resolve([collector])[0]
        if not isinstance(found, StackingCollector):
            raise TypeError(
                f"Collector '{collector}' is a {type(found).__name__}; "
                f"StackingAnalyzer reads a StackingCollector"
            )
        self.experimenter = experimenter
        self.collector = found

    def score(self, metric, blends, base=None, extra=None, method=None):
        if base is not None and base not in blends:
            blends = {base: base, **blends}
        extra = self._extra(extra or {})
        blends = {name: self._expand_grps(self._weights(name, parts), extra)
                  for name, parts in blends.items()}

        used = dict.fromkeys(part for parts in blends.values() for part in parts)
        predictions, columns = {}, {}
        for name in used:
            if name in extra:
                predictions[name] = extra[name]
            else:
                predictions[name], columns[name] = self._collected(name, method)
        self._check_same_outputs(predictions, columns)

        target, _ = self.collector._build_target(self.experimenter)
        if target.ndim == 2 and target.shape[1] == 1:
            target = target[:, 0]
        fold = self.collector._build_fold(self.experimenter)
        masks = [fold == k for k in range(self.experimenter.get_n_splits())]

        rows = {}
        for name, parts in blends.items():
            blended = np.average(
                [predictions[p] for p in parts], axis=0, weights=list(parts.values()))
            if blended.shape[1] == 1:
                blended = blended[:, 0]
            rows[name] = [metric(target[m], blended[m]) for m in masks]
        scores = pd.DataFrame.from_dict(rows, orient='index', columns=range(len(masks)))
        scores.index.name = 'blend'

        result = scores.assign(mean=scores.mean(axis=1))
        return result if base is None else result.join(compare_folds(scores, base))

    def _weights(self, name, parts):
        if isinstance(parts, str):
            parts = [parts]
        if not isinstance(parts, dict):
            parts = list(parts)
            if len(set(parts)) != len(parts):
                raise ValueError(f"blend '{name}' names a prediction twice: {parts}")
            parts = dict.fromkeys(parts, 1.0)
        if not parts:
            raise ValueError(f"blend '{name}' is empty")
        if sum(parts.values()) <= 0:
            raise ValueError(f"blend '{name}': weights must add up to more than 0, got {parts}")
        return parts

    def _expand_grps(self, parts, extra):
        store = self.experimenter.trial_store
        grps = set() if store is None else {g.name for g in store.list_grps()}
        clash = grps & set(extra)
        if clash:
            raise ValueError(f"extra {sorted(clash)} has the name of a Trial group")
        expanded = {}
        for part, weight in parts.items():
            members = [part]
            if part in grps:
                members = [t.name for t in store.list_trials(grp=part)]
                if not members:
                    raise ValueError(f"Trial group '{part}' has no Trials")
            for name in members:
                expanded[name] = expanded.get(name, 0) + weight / len(members)
        return expanded

    def _collected(self, name, method):
        if not self.collector.has_node(name):
            raise KeyError(
                f"'{name}' is neither collected by '{self.collector.name}' nor given in extra")
        values, columns = self.collector._load_node(
            name, type(self.experimenter.data), self.experimenter.get_n_splits(),
            method or self.collector.method)
        prefix = f'{name}__'
        return values.astype(float), [str(c).removeprefix(prefix) for c in columns]

    def _extra(self, extra):
        if not extra:
            return {}
        n = self.experimenter.data.get_shape()[0]
        rows = self.collector._build_rows(self.experimenter)
        if len(np.unique(rows)) != len(rows):
            raise ValueError(
                "extra needs each row in at most one test fold: one prediction per "
                "row cannot be out-of-fold for several"
            )
        taken = {}
        for name, values in extra.items():
            if self.collector.has_node(name):
                raise ValueError(f"extra '{name}' has the name of a collected Trial")
            values = np.asarray(unwrap(values), dtype=float)
            if values.ndim == 1:
                values = values.reshape(-1, 1)
            if len(values) != n:
                raise ValueError(
                    f"extra '{name}' has {len(values)} rows; it needs one per row of "
                    f"the data ({n}), in the data's order"
                )
            taken[name] = values[rows]
            if np.isnan(taken[name]).any():
                raise ValueError(f"extra '{name}' has missing values in the test folds")
        return taken

    def _check_same_outputs(self, predictions, columns):
        widths = {name: p.shape[1] for name, p in predictions.items()}
        if len(set(widths.values())) > 1:
            raise ValueError(f"predictions differ in their number of columns: {widths}")
        if len({tuple(c) for c in columns.values()}) > 1:
            raise ValueError(f"Trials differ in their output columns: {columns}")
