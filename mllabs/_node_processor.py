import numpy as np

from .adapter import resolve_node_adapter
from collections.abc import Iterable


class ProgressMonitor:
    def report(self, current, total, metrics=None):
        pass

    def message(self, msg, typ='info'):
        pass


def _resolve_col_selectors(params, data):
    if not params or data is None:
        return params
    from ._pipeline import ColSelector
    from ._edge_dsl import parse, eval_expr
    resolved = {}
    for k, v in params.items():
        resolved[k] = eval_expr(parse(v.dsl_string), data) if isinstance(v, ColSelector) else v
    return resolved


def _as_list(columns):
    if columns is None:
        return []
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Iterable):
        return [columns]
    return list(columns)


def _single_column(data):
    columns = _as_list(data.get_columns())
    if len(data.get_shape()) == 1 or len(columns) != 1:
        return data
    return type(data)(data._col(columns[0]))


class _Processor:
    def _prepare(self, train_data, valid_data, gpu_id_list, monitor, n_threads):
        params = dict(self.params or {})
        sampler = params.pop('mllab_sampler', None)
        X, y = train_data.get('X'), train_data.get('y')
        self.X_ = X.get_columns() if X is not None else []
        self.y_columns = y.get_columns() if y is not None else None

        params = _resolve_col_selectors(params, X if X is not None else y)
        self.obj = self._cls(**self.adapter.get_params(
            params, gpu_id_list=gpu_id_list, monitor=monitor, n_threads=n_threads))
        fit_params = self.adapter.get_fit_params(train_data, valid_data, params=params, monitor=monitor)
        return fit_params, sampler


class TransformProcessor(_Processor):
    def __init__(self, name, transformer, adapter = None, params = {}):
        """*transformer* and *params* arrive already resolved — a live class
        and plain-data-or-live-object params — the caller's job now
        (``_executor._process``, e.g.), not this
        constructor's. *adapter* is the one exception: ``resolve_node_adapter``
        stays here because its ``adapter=None`` default-lookup is genuine
        work (picks an adapter from *transformer*'s class name), not a
        passthrough resolve() would make idempotent."""
        self.name = name
        self.params = params
        self.adapter = resolve_node_adapter(transformer, adapter)
        self.transformer = transformer
        self.output_vars = None

    @property
    def _cls(self):
        return self.transformer

    def _names(self, columns):
        return [f"{self.name}__{col}" for col in _as_list(columns)]

    def _set_output_vars(self, result=None):
        if hasattr(self.obj, 'get_feature_names_out'):
            self.output_vars = self._names(self.obj.get_feature_names_out())
        elif hasattr(result, 'columns'):
            self.output_vars = self._names(result.columns)
        elif not self.X_ and self.y_columns is not None:
            self.output_vars = _as_list(self.y_columns)

    def fit(self, train_data, valid_data=None, gpu_id_list=None, monitor=None, n_threads=None):
        fit_params, sampler = self._prepare(train_data, valid_data, gpu_id_list, monitor, n_threads)
        if sampler is not None:
            fit_params = sampler.sample(fit_params)
        self.obj.fit(**fit_params)
        self._set_output_vars()
        return self

    def fit_process(self, train_data, valid_data=None, gpu_id_list=None, monitor=None, n_threads=None):
        fit_params, sampler = self._prepare(train_data, valid_data, gpu_id_list, monitor, n_threads)
        if sampler is not None:
            self.obj.fit(**sampler.sample(fit_params))
            result = self.obj.transform(fit_params['X'])
        else:
            result = self.obj.fit_transform(**fit_params)
        self._set_output_vars(result)
        source = train_data['X'] if 'X' in train_data else train_data['y']
        return type(source).from_output(result, self.output_vars, source.get_index())

    def process(self, data):
        data = data['X'] if 'X' in data else data['y']
        source = data if self.X_ else _single_column(data)
        result = self.obj.transform(self.adapter.get_process_data(source))
        output_vars = self.output_vars
        if output_vars is None and hasattr(result, 'columns'):
            output_vars = self._names(result.columns)
        return type(data).from_output(result, output_vars, data.get_index())


class PredictProcessor(_Processor):
    METHODS = ('predict', 'predict_proba', 'fit_predict')

    def __init__(self, name, estimator, method='predict', adapter = None, params = {}):
        """*estimator* and *params* arrive already resolved — see
        ``TransformProcessor.__init__`` for why, and why *adapter* is the
        exception that stays resolved here."""
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}. Use one of {', '.join(self.METHODS)}")
        if method == 'fit_predict' and not hasattr(estimator, 'predict'):
            raise ValueError(
                f"{estimator.__name__} has no predict(), so method='fit_predict' "
                f"could not score valid or test data")
        self.name = name
        self.params = params
        self.method = method
        self.output_vars = None
        self.adapter = resolve_node_adapter(estimator, adapter)
        self.estimator = estimator
        self.y_columns = None

    @property
    def _cls(self):
        return self.estimator

    def _set_output_vars(self, n_outputs=1):
        targets = _as_list(self.y_columns)
        prefix = f"{self.name}__{'_'.join(map(str, targets)) or 'prediction'}"
        if self.method == 'predict_proba':
            classes = self.obj.classes_
            if isinstance(classes, list) and len(classes) == len(targets) and np.ndim(classes[0]) == 1:
                self.output_vars = [f"{self.name}__{t}_{c}" for t, cs in zip(targets, classes) for c in cs]
            else:
                self.output_vars = [f"{prefix}_{c}" for c in classes]
        elif n_outputs == 1:
            self.output_vars = [prefix]
        elif n_outputs == len(targets):
            self.output_vars = [f"{self.name}__{t}" for t in targets]
        else:
            self.output_vars = [f"{prefix}_{i}" for i in range(n_outputs)]

    def _wrap(self, predictions, source):
        if isinstance(predictions, list):
            predictions = np.hstack(predictions)
        if self.method != 'predict_proba':
            shape = getattr(predictions, 'shape', ())
            self._set_output_vars(shape[1] if len(shape) > 1 else 1)
        return type(source).from_output(predictions, self.output_vars, source.get_index())

    def fit(self, train_data, valid_data=None, gpu_id_list=None, monitor=None, n_threads=None):
        fit_params, sampler = self._prepare(train_data, valid_data, gpu_id_list, monitor, n_threads)
        if sampler is not None:
            fit_params = sampler.sample(fit_params)
        self.obj.fit(**fit_params)
        self._set_output_vars()
        return self

    def fit_process(self, train_data, valid_data=None, gpu_id_list=None, monitor=None, n_threads=None):
        fit_params, sampler = self._prepare(train_data, valid_data, gpu_id_list, monitor, n_threads)
        if sampler is not None:
            self.obj.fit(**sampler.sample(fit_params))
            predictions = self.obj.predict(fit_params['X'])
        else:
            predictions = self.obj.fit_predict(**fit_params)
        return self._wrap(predictions, train_data['X'])

    def process(self, data):
        data = data['X'] if 'X' in data else data['y']
        native = self.adapter.get_process_data(data)
        if self.method == 'predict_proba':
            if not hasattr(self.obj, 'predict_proba'):
                raise ValueError(f"Model {self.estimator.__name__} does not support predict_proba")
            return self._wrap(self.obj.predict_proba(native), data)
        return self._wrap(self.obj.predict(native), data)
