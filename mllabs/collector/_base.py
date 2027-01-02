import re
import shutil

from .._edge_dsl import parse


def check_target(target):
    if target is None:
        return None
    if not isinstance(target, str):
        raise TypeError(f"target must be an edges string such as '{{a, b}}', not {target!r}")
    parse(target)
    return target


def aggregate(data_cls, method, iterator):
    if method == 'mean':
        return data_cls.mean(iterator)
    if method == 'mode':
        return data_cls.mode(iterator)
    if method == 'simple':
        return data_cls.simple(iterator)
    raise ValueError(f"Unsupported method: {method}")


class Collector:
    _SAVE_EXCLUDE = {'_buf': dict}  # {attr: factory} — load 시 factory()로 초기화
    data_param = None

    def __init__(self, name, connector):
        self.name = name
        self.connector = connector
        self.path = None
        self._fold_counts = None
        self._buf = {}  # {node: {outer_idx: {inner_idx: result}}}
        self._experimenter = None

    def on_attach(self, experimenter):
        if experimenter is self._experimenter:
            return
        self._on_attach(experimenter)
        self._experimenter = experimenter

    def _on_attach(self, experimenter):
        pass

    def _setup(self, fold_counts):
        self._fold_counts = fold_counts

    def collect(self, context):
        return None

    def push(self, node, outer_idx, inner_idx, result):
        outer_buf = self._buf.setdefault(node, {}).setdefault(outer_idx, {})
        outer_buf[inner_idx] = result
        if self._fold_counts is not None and len(outer_buf) == self._fold_counts[outer_idx]:
            inner_list = [outer_buf[i] for i in sorted(outer_buf)]
            del self._buf[node][outer_idx]
            self._flush_outer(node, outer_idx, inner_list)

    def _flush_outer(self, node, outer_idx, inner_list):
        pass

    def has_node(self, node):
        return False

    def _get_nodes(self, nodes, available):
        if nodes is None:
            return available
        if isinstance(nodes, list):
            wanted = set(nodes)
            return [n for n in available if n in wanted]
        return [n for n in available if re.search(nodes, n)]

    def _get_saved_nodes(self):
        if self.path is None or not self.path.exists():
            return []
        return [p.name for p in self.path.iterdir()
                if p.is_dir() and any(p.glob('*.pkl'))]

    def _has_node_dir(self, node):
        if self.path is None:
            return False
        p = self.path / node
        return p.is_dir() and any(p.glob('*.pkl'))

    def _remove_node_dirs(self, nodes):
        if self.path is None:
            return
        for node in nodes:
            p = self.path / node
            if p.exists():
                shutil.rmtree(p)

    def abort_node(self, node, outer_idx):
        node_buf = self._buf.get(node)
        if node_buf is not None:
            node_buf.pop(outer_idx, None)

    def reset_nodes(self, nodes):
        node_set = set(nodes)
        self._buf = {k: v for k, v in self._buf.items() if k not in node_set}

    def __getstate__(self):
        exclude = set(self._SAVE_EXCLUDE.keys()) | {'_experimenter'}
        return {k: v for k, v in self.__dict__.items() if k not in exclude}

    def __setstate__(self, state):
        self.__dict__.update(state)
        for attr, factory in self._SAVE_EXCLUDE.items():
            setattr(self, attr, factory())
        self._experimenter = None

    def get_properties(self):
        return {
            'need_output_train': False,
            'need_output_test': False,
            'need_process_data': False,
        }