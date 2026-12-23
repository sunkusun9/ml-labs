import pickle
import uuid

import numpy as np

from ._base import Collector, aggregate
from .._edge_dsl import parse, eval_expr
from .._data_wrapper import wrap

class ProcessCollector(Collector):
    data_param = 'ext_data'

    def __init__(self, name, connector, ext_data, output_var=None, method='mean'):
        super().__init__(name, connector)
        self.output_var = output_var
        self.method = method
        self._ext_source = ext_data
        self._ext_data = None
        self.ext_key = uuid.uuid4().hex

    def __getstate__(self):
        state = super().__getstate__()
        state.pop('_ext_data', None)
        state.pop('_ext_source', None)
        return state

    def get_ext_data(self):
        if self._ext_data is None:
            source = self._ext_source
            self._ext_data = wrap(source() if callable(source) else source)
            self._ext_source = None
        return self._ext_data

    @property
    def _data_cls(self):
        return type(self.get_ext_data())

    def collect(self, context):
        output = context['output_ext']
        if output is None:
            return None
        if self.output_var is None:
            cols = output.get_columns()
        else:
            cols = eval_expr(parse(self.output_var), output, processor=context['processor'])
        if not cols:
            return None
        return output.select_columns(cols)

    def _flush_outer(self, node, outer_idx, inner_list):
        valid_results = [r for r in inner_list if r is not None]
        if not valid_results:
            return
        aggregated = (valid_results[0] if len(valid_results) == 1
                      else aggregate(self._data_cls, self.method, iter(valid_results)))
        node_dir = self.path / node
        node_dir.mkdir(parents=True, exist_ok=True)
        with open(node_dir / f'{outer_idx}.pkl', 'wb') as f:
            pickle.dump({'data': aggregated.to_array(), 'columns': aggregated.get_columns()}, f)

    def has_node(self, node):
        return self._has_node_dir(node)

    def reset_nodes(self, nodes):
        super().reset_nodes(nodes)
        self._remove_node_dirs(nodes)

    def _load_node(self, node, agg):
        p = self.path / node
        outer_files = sorted(p.glob('*.pkl'), key=lambda x: int(x.stem))
        arrays, cols = [], None
        for f in outer_files:
            with open(f, 'rb') as fp:
                saved = pickle.load(fp)
            if cols is None:
                cols = saved['columns']
            arrays.append(saved['data'])
        if len(arrays) == 1:
            return self._data_cls.from_output(arrays[0], cols), cols
        wrapped = [self._data_cls.from_output(a, cols) for a in arrays]
        return aggregate(self._data_cls, agg, iter(wrapped)), cols

    def get_output(self, nodes=None, agg='mean'):
        node_names = self._get_nodes(nodes, self._get_saved_nodes())
        arrays, columns = [], []
        for node in node_names:
            result, cols = self._load_node(node, agg)
            arrays.append(result.to_array())
            columns.extend(cols if cols is not None else [])
        if not arrays:
            return None
        all_data = np.concatenate(arrays, axis=1)
        return self._data_cls.from_output(all_data, columns, self.get_ext_data().get_index()).to_native()

    def get_properties(self):
        return {
            'need_output_train': False,
            'need_output_test': False,
            'need_process_data': True,
        }