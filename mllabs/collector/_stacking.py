import pickle

import numpy as np

from ._base import Collector, aggregate
from .._edge_dsl import parse, eval_expr


class StackingCollector(Collector):
    def __init__(self, name, connector, output_var, method='mean'):
        super().__init__(name, connector)
        self.output_var = output_var
        self.method = method

    def _build_rows(self, experimenter):
        return np.concatenate([f.test_idx for f in experimenter.outer_folds])

    def _build_index(self, experimenter):
        return experimenter.data.iloc(self._build_rows(experimenter)).get_index()

    def _target_edge(self, experimenter):
        target_vars = self.connector.edges.get('y') if self.connector.edges else None
        if target_vars is not None:
            return target_vars
        targets = experimenter.pipeline.datasource.targets
        if targets:
            return '{' + ', '.join(targets) + '}'
        raise ValueError(
            f"Collector '{self.name}': no target to append — its Connector has "
            f"no 'y' edge and the Pipeline's DataSource declares no targets. "
            f"Add one of them, or call get_dataset(include_target=False)."
        )

    def _build_target(self, experimenter):
        target_list = []
        target_columns = None
        temp_edges = {'_target': self._target_edge(experimenter)}
        for idx in range(experimenter.get_n_splits()):
            data_dict = experimenter.get_test_data(temp_edges, o_idx=idx, i_idx=0)
            target_data = data_dict['_target']
            if target_columns is None:
                target_columns = target_data.get_columns()
            target_list.append(target_data.to_array())
        if type(target_columns) is str:
            target_columns = [target_columns]
        return np.concatenate(target_list, axis=0), target_columns

    def collect(self, context):
        output_test = context['output_test']
        if self.output_var is None:
            cols = output_test.get_columns()
        else:
            cols = eval_expr(parse(self.output_var), output_test, processor=context['processor'])
        if len(cols) == 0:
            return None
        return output_test.select_columns(cols)

    def _flush_outer(self, node, outer_idx, inner_list):
        valid_results = [r for r in inner_list if r is not None]
        if not valid_results:
            return
        node_dir = self.path / node
        node_dir.mkdir(parents=True, exist_ok=True)
        with open(node_dir / f'{outer_idx}.pkl', 'wb') as f:
            pickle.dump(valid_results, f)

    def has_node(self, node):
        return self._has_node_dir(node)

    def reset_nodes(self, nodes):
        super().reset_nodes(nodes)
        self._remove_node_dirs(nodes)

    def _load_node(self, node, data_cls, n_splits, method):
        outer_files = {int(f.stem): f for f in (self.path / node).glob('*.pkl')}
        if sorted(outer_files) != list(range(n_splits)):
            raise ValueError(
                f"Collector '{self.name}': node '{node}' has outer fold(s) "
                f"{sorted(outer_files)} collected, but this experimenter has "
                f"{n_splits} (0..{n_splits - 1})"
            )
        arrays, columns = [], None
        for outer_idx in range(n_splits):
            with open(outer_files[outer_idx], 'rb') as f:
                inner_list = pickle.load(f)
            agg = aggregate(data_cls, method, iter(inner_list))
            if columns is None:
                columns = agg.get_columns()
                if type(columns) is str:
                    columns = [columns]
            arrays.append(agg.to_array())
        return np.concatenate(arrays, axis=0), columns

    def _build_fold(self, experimenter):
        sizes = [len(f.test_idx) for f in experimenter.outer_folds]
        return np.repeat(np.arange(len(sizes)), sizes)

    def get_dataset(self, experimenter, nodes=None, include_target=True, method=None,
                    include_fold=False, include_row=False):
        method = self.method if method is None else method
        data_cls = type(experimenter.data)
        n_splits = experimenter.get_n_splits()
        node_names = self._get_nodes(nodes, self._get_saved_nodes())
        if not node_names:
            return None
        index = self._build_index(experimenter)

        arrays, columns = [], []
        for node in node_names:
            node_data, node_columns = self._load_node(node, data_cls, n_splits, method)
            arrays.append(node_data)
            columns.extend(node_columns)

        wrapped = data_cls.from_output(np.concatenate(arrays, axis=1), columns, index)

        if include_target:
            target, target_columns = self._build_target(experimenter)
            wrapped = data_cls.concat([
                wrapped,
                data_cls.from_output(target, target_columns, index)
            ], axis=1)

        for name, include, build in [('fold', include_fold, self._build_fold),
                                     ('row', include_row, self._build_rows)]:
            if not include:
                continue
            if name in wrapped.get_columns():
                raise ValueError(
                    f"Collector '{self.name}': the dataset already has a column "
                    f"named '{name}'; use Experimenter.get_split() instead of "
                    f"include_{name}=True"
                )
            wrapped = data_cls.concat([
                wrapped,
                data_cls.from_output(build(experimenter).reshape(-1, 1), [name], index)
            ], axis=1)

        return wrapped.to_native()

    def get_properties(self):
        return {
            'need_output_train': False,
            'need_output_test': True,
            'need_process_data': False,
        }
