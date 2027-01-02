import numpy as np
import pandas as pd

from ._base import Collector, check_target
from .._common import open_db
from .._edge_dsl import parse, eval_expr


class ProbToLabel:
    def __init__(self, metric_func, var, thresholds=None):
        self.metric_func = metric_func
        self.var = var  # DSL string, e.g. '{target}' or 'node:(*)'
        self.thresholds = thresholds
        self._classes = None

    def on_attach(self, experimenter):
        edges = {'_y': self.var}
        parts = (
            experimenter.get_train_data(edges, o_idx=0, i_idx=0),
            experimenter.get_valid_data(edges, o_idx=0, i_idx=0),
            experimenter.get_test_data(edges, o_idx=0, i_idx=0),
        )
        y_arr = np.concatenate([d['_y'].to_array().ravel() for d in parts if '_y' in d])
        # Every row of fold (0, 0) — train, valid and test together are the
        # whole dataset — so a class too rare to land in one test split is
        # still here. np.unique is sorted, matching predict_proba's columns.
        self._classes = np.unique(y_arr)

    def _convert(self, y_prob):
        y_prob = np.asarray(y_prob)
        n_classes = len(self._classes)

        if n_classes == 2:
            if y_prob.ndim == 2:
                y_prob = y_prob[:, 1]
            threshold = self.thresholds if isinstance(self.thresholds, (int, float)) else 0.5
            indices = (y_prob >= threshold).astype(int)
        else:
            if self.thresholds is not None:
                thresholds = np.asarray(self.thresholds)  # shape (n_classes,)
                above = y_prob >= thresholds
                masked = np.where(above, y_prob, -np.inf)
                indices = np.where(
                    above.any(axis=1),
                    np.argmax(masked, axis=1),
                    np.argmax(y_prob, axis=1),
                )
            else:
                indices = np.argmax(y_prob, axis=1)

        return self._classes[indices]

    def __call__(self, y_true, y_prob):
        return self.metric_func(y_true, self._convert(y_prob))


class MetricCollector(Collector):
    def __init__(self, name, connector, output_var, metric_func, include_train=False, target=None):
        super().__init__(name, connector)
        self.target = check_target(target)
        self.output_var = output_var
        self.metric_func = metric_func
        self.include_train = include_train

    def _on_attach(self, experimenter):
        if hasattr(self.metric_func, 'on_attach'):
            self.metric_func.on_attach(experimenter)

    def collect(self, context):
        output_test = context['output_test']
        if self.output_var is None:
            cols = output_test.get_columns()
        else:
            cols = eval_expr(parse(self.output_var), output_test, processor=context['processor'])
        if len(cols) == 0:
            return None

        if self.target is not None:
            y_train, y_valid, y_test = context['targets'][self.target]
        else:
            y_train, y_valid, y_test = ((data or {}).get('y') for data in context['input'])
        if y_test is None:
            raise ValueError(
                f"Collector '{self.name}': '{context['node_spec'].name}' has no y edge to "
                f"score against. Give the Collector a target.")

        def score(y_true, output):
            return self.metric_func(y_true.data, output.select_columns(cols).data)

        result = {'test': score(y_test, output_test)}
        if self.include_train and context.get('output_train') is not None:
            result['train'] = score(y_train, context['output_train'])
            if context['output_valid'] is not None:
                result['valid'] = score(y_valid, context['output_valid'])
        return result

    @property
    def _db_path(self):
        return self.path / 'metrics.db'

    def push(self, node, outer_idx, inner_idx, result):
        if result is not None and self.path is not None:
            rows = [(node, outer_idx, inner_idx, split, float(value))
                    for split, value in result.items()]
            fresh = not self._db_path.exists()
            if fresh:
                self.path.mkdir(parents=True, exist_ok=True)
            with open_db(self._db_path) as conn:
                if fresh:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS metrics (
                            node TEXT, idx INTEGER, inner_idx INTEGER,
                            split TEXT, value REAL,
                            PRIMARY KEY (node, idx, inner_idx, split)
                        )
                    """)
                conn.executemany(
                    "INSERT OR REPLACE INTO metrics "
                    "(node, idx, inner_idx, split, value) VALUES (?,?,?,?,?)",
                    rows
                )

    def _load_results(self, nodes):
        if not nodes or self.path is None or not self._db_path.exists():
            return {}
        with open_db(self._db_path) as conn:
            rows = conn.execute(
                "SELECT node, idx, inner_idx, split, value FROM metrics "
                f"WHERE node IN ({','.join('?' * len(nodes))})", list(nodes)
            ).fetchall()
        result = {}
        for node, idx, inner_idx, split, value in rows:
            result.setdefault(node, {}).setdefault((idx, inner_idx), {})[split] = value
        return result

    def has_node(self, node):
        if self.path is None or not self._db_path.exists():
            return False
        with open_db(self._db_path) as conn:
            row = conn.execute(
                "SELECT 1 FROM metrics WHERE node = ? LIMIT 1", (node,)
            ).fetchone()
        return row is not None

    def reset_nodes(self, nodes):
        super().reset_nodes(nodes)
        if self.path is not None and self._db_path.exists():
            with open_db(self._db_path) as conn:
                conn.execute(
                    f"DELETE FROM metrics WHERE node IN ({','.join('?' * len(nodes))})",
                    list(nodes)
                )

    def _get_saved_nodes(self):
        if self.path is None or not self._db_path.exists():
            return []
        with open_db(self._db_path) as conn:
            rows = conn.execute("SELECT DISTINCT node FROM metrics").fetchall()
        return [r[0] for r in rows]

    @staticmethod
    def _to_series(node, data):
        values = {(outer, inner, split): value
                  for (outer, inner), splits in data.items()
                  for split, value in splits.items()}
        index = pd.MultiIndex.from_tuples(values, names=['outer', 'inner', 'split'])
        return pd.Series(list(values.values()), index=index, name=node, dtype=float).sort_index()

    def get_metric(self, node):
        data = self._load_results([node]).get(node)
        if data is None:
            return None
        return self._to_series(node, data)

    def get_metrics(self, nodes=None):
        node_names = self._get_nodes(nodes, self._get_saved_nodes())
        loaded = self._load_results(node_names)
        results = [self._to_series(n, loaded[n]) for n in node_names if n in loaded]
        if not results:
            return None
        return pd.concat(results, axis=1).sort_index().T

    def get_properties(self):
        return {
            'need_output_train': self.include_train,
            'need_output_test': True,
            'need_process_data': False,
            'need_target': self.target is not None,
        }