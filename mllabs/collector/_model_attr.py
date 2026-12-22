import pickle
import re
import shutil

import pandas as pd

from ._base import Collector
from ..adapter import get_adapter


class ModelAttrCollector(Collector):
    def __init__(self, name, connector, result_key, adapter=None, params=None):
        super().__init__(name, connector)
        self.result_key = result_key
        if adapter is not None:
            self.adapter = adapter
        else:
            self.adapter = get_adapter(connector.processor)
            if self.result_key not in self.adapter.result_objs:
                raise RuntimeError(
                    f"{type(self.adapter).__name__} has no result '{self.result_key}'; "
                    f"available: {sorted(self.adapter.result_objs)}"
                )
        self.params = params or {}

    def collect(self, context):
        result_func = self.adapter.result_objs[self.result_key][0]
        return result_func(context['processor'], **self.params)

    def _is_mergeable(self):
        if self.adapter is None or self.result_key not in self.adapter.result_objs:
            return False
        return self.adapter.result_objs[self.result_key][1]

    def _flush_outer(self, node, outer_idx, inner_list):
        node_dir = self.path / node
        node_dir.mkdir(parents=True, exist_ok=True)
        with open(node_dir / f'{outer_idx}.pkl', 'wb') as f:
            pickle.dump(inner_list, f)

    def _load_results(self, node):
        if self.path is None:
            return None
        files = sorted((self.path / node).glob('*.pkl'), key=lambda f: int(f.stem))
        if not files:
            return None
        result = []
        for f in files:
            with open(f, 'rb') as fp:
                result.append(pickle.load(fp))
        return result

    def has_node(self, node):
        if self.path is None:
            return False
        p = self.path / node
        return p.is_dir() and any(p.glob('*.pkl'))

    def reset_nodes(self, nodes):
        super().reset_nodes(nodes)
        if self.path is None:
            return
        for node in nodes:
            p = self.path / node
            if p.exists():
                shutil.rmtree(p)

    def _get_saved_nodes(self):
        if self.path is None or not self.path.exists():
            return []
        return [p.name for p in self.path.iterdir()
                if p.is_dir() and any(p.glob('*.pkl'))]

    def _get_nodes(self, nodes, available):
        if nodes is None:
            return available
        if isinstance(nodes, list):
            return [n for n in nodes if n in set(available)]
        return [n for n in available if re.search(nodes, n)]

    def get_attr(self, node, idx=None):
        result = self._load_results(node)
        if result is None:
            return None
        if idx is not None:
            return result[idx]
        return result

    def get_attrs(self, nodes=None):
        node_names = self._get_nodes(nodes, self._get_saved_nodes())
        return {node: self.get_attr(node) for node in node_names}

    def get_attrs_agg(self, node, agg_inner=True, agg_outer=True):
        if agg_outer and not agg_inner:
            raise ValueError("agg_outer requires agg_inner to be True")
        if not self._is_mergeable():
            raise ValueError(f"Result '{self.result_key}' is not mergeable across folds")
        results = self.get_attr(node)
        if results is None:
            return None
        l = []
        for no, inner_list in enumerate(results):
            inner = [j.rename(no_i) for no_i, j in enumerate(inner_list) if j is not None]
            if inner:
                l.append(pd.concat(inner, axis=1).stack().rename(no))
        if not l:
            return None
        df = pd.concat(l, axis=1)
        if agg_inner:
            df = df.groupby(level=[i for i in range(len(df.index.levels) - 1)]).mean()
            if agg_outer:
                return df.mean(axis=1)
        return df
    
    def get_properties(self):
        return {
            'need_output_train': False,
            'need_output_test': False,
            'need_process_data': False,
        }