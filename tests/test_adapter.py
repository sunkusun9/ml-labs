import numpy as np
import pandas as pd
import pytest

from mllabs.adapter._base import stack_evals_result


class TestStackEvalsResult:
    """CatBoost records a metric like AUC on a different cadence than the loss,
    so two curves in the same split can differ in length — which used to raise
    ValueError('All arrays must be of the same length') out of the collect
    call, killing that Collector for that fold."""

    def test_equal_length_curves(self):
        s = stack_evals_result({
            'learn': {'MultiClass': [1.0, 0.9, 0.8]},
            'validation': {'MultiClass': [1.1, 1.0, 0.95]},
        })
        assert s[(0, 'MultiClass', 'learn')] == 1.0
        assert s[(2, 'MultiClass', 'validation')] == 0.95
        assert len(s) == 6

    def test_ragged_curves_in_one_split(self):
        """The padded tail is dropped rather than left as NaN — whether
        .stack() itself drops it depends on the pandas version, so the helper
        settles it instead of inheriting that default."""
        s = stack_evals_result({
            'learn': {'MultiClass': [1.0, 0.9, 0.8]},
            'validation': {'MultiClass': [1.1, 1.0, 0.95], 'AUC': [0.5, 0.6]},
        })
        assert s[(1, 'AUC', 'validation')] == 0.6
        assert s[(2, 'MultiClass', 'validation')] == 0.95
        assert (2, 'AUC', 'validation') not in s.index
        assert not s.isna().any()

    def test_metric_absent_from_a_split_leaves_no_row(self):
        """CatBoost records AUC on validation only, so (iter, 'AUC', 'learn')
        is NaN for every iteration. Those rows were dropped before this helper
        existed, and get_attrs_agg's groupby/mean still assumes they are."""
        s = stack_evals_result({
            'learn': {'MultiClass': [1.0, 0.9]},
            'validation': {'MultiClass': [1.1, 1.0], 'AUC': [0.5, 0.6]},
        })
        assert [k for k in s.index if k[1] == 'AUC'] == [
            (0, 'AUC', 'validation'), (1, 'AUC', 'validation')
        ]

    def test_ragged_result_matches_the_equal_length_path(self):
        """Padding must not invent values: the rows a short curve does have are
        the same ones it would have had on its own."""
        ragged = stack_evals_result({'validation': {'a': [1.0, 2.0, 3.0], 'b': [9.0]}})
        alone = stack_evals_result({'validation': {'b': [9.0]}})
        assert ragged[(0, 'b', 'validation')] == alone[(0, 'b', 'validation')]

    def test_differing_metric_sets_between_splits(self):
        s = stack_evals_result({
            'learn': {'MultiClass': [1.0, 0.9]},
            'validation': {'MultiClass': [1.1, 1.0], 'AUC': [0.5, 0.6]},
        })
        assert np.isnan(s.get((0, 'AUC', 'learn'), np.nan))
        assert s[(0, 'AUC', 'validation')] == 0.5

    def test_empty_is_an_empty_series(self):
        s = stack_evals_result({})
        assert isinstance(s, pd.Series) and len(s) == 0


class TestAdaptersShareTheHelper:
    """All four adapters built the same frame the same way, so the ragged case
    was latent in every one of them, not just CatBoost's."""

    @pytest.mark.parametrize('module,cls_name,attr', [
        ('mllabs.adapter._xgboost', 'XGBoostAdapter', 'xgboost'),
        ('mllabs.adapter._lightgbm', 'LightGBMAdapter', 'lightgbm'),
        ('mllabs.adapter._catboost', 'CatBoostAdapter', 'catboost'),
    ])
    def test_evals_result_survives_ragged_curves(self, module, cls_name, attr):
        pytest.importorskip(attr, reason=f'{attr} not installed')
        import importlib
        adapter_cls = getattr(importlib.import_module(module), cls_name)

        class FakeEstimator:
            def evals_result(self):
                return self._er

            def get_evals_result(self):
                return self._er

            _er = {'learn': {'loss': [1.0, 0.9]},
                   'validation': {'loss': [1.1, 1.0], 'AUC': [0.5]}}
            evals_result_ = _er

        class FakeProcessor:
            obj = FakeEstimator()

        s = adapter_cls.result_objs['evals_result'][0](FakeProcessor())
        assert s[(0, 'AUC', 'validation')] == 0.5


class TestEvalWeightList:
    """ModelAdapter._eval_weight_list — positions eval weights to match the
    eval_set list eval_mode builds, for LightGBM/XGBoost (list-of-weights
    adapters; CatBoost folds weight into a Pool instead, tested per-adapter
    below)."""

    def test_neither_side_returns_none(self):
        from mllabs.adapter._base import ModelAdapter
        assert ModelAdapter._eval_weight_list(None, None, 'both') is None

    def test_valid_mode_returns_valid_weight_only(self):
        from mllabs.adapter._base import ModelAdapter
        assert ModelAdapter._eval_weight_list('train_w', 'valid_w', 'valid') == ['valid_w']

    def test_both_mode_returns_train_then_valid(self):
        from mllabs.adapter._base import ModelAdapter
        assert ModelAdapter._eval_weight_list('train_w', 'valid_w', 'both') == ['train_w', 'valid_w']

    def test_missing_side_is_none_not_dropped(self):
        """None stays in its position (uniform weight for just that eval
        set) rather than shrinking the list, which would desync it from
        eval_set's own length."""
        from mllabs.adapter._base import ModelAdapter
        assert ModelAdapter._eval_weight_list('train_w', None, 'both') == ['train_w', None]
        assert ModelAdapter._eval_weight_list(None, 'valid_w', 'both') == [None, 'valid_w']

    def test_unknown_mode_returns_none(self):
        from mllabs.adapter._base import ModelAdapter
        assert ModelAdapter._eval_weight_list('t', 'v', 'none') is None


class TestXGBoostEvalWeight:
    def _adapter(self, eval_mode='both'):
        pytest.importorskip('xgboost', reason='xgboost not installed')
        from mllabs.adapter._xgboost import XGBoostAdapter
        return XGBoostAdapter(eval_mode=eval_mode, verbose=0)

    def test_eval_sample_weight_both_mode(self):
        adapter = self._adapter('both')
        train_data = {'X': pd.DataFrame({'a': [1, 2, 3]}), 'y': pd.Series([0, 1, 0]),
                      'sample_weight': pd.Series([1.0, 1.0, 2.0])}
        valid_data = {'X': pd.DataFrame({'a': [4, 5, 6]}), 'y': pd.Series([1, 0, 1]),
                      'sample_weight': pd.Series([1.0, 2.0, 3.0])}
        fit_params = adapter.get_fit_params(train_data, valid_data, params={})
        weights = fit_params['sample_weight_eval_set']
        assert len(weights) == 2
        assert list(weights[0]) == [1.0, 1.0, 2.0]
        assert list(weights[1]) == [1.0, 2.0, 3.0]

    def test_no_weight_key_without_weight_edge(self):
        adapter = self._adapter('both')
        train_data = {'X': pd.DataFrame({'a': [1, 2, 3]}), 'y': pd.Series([0, 1, 0])}
        valid_data = {'X': pd.DataFrame({'a': [4, 5, 6]}), 'y': pd.Series([1, 0, 1])}
        fit_params = adapter.get_fit_params(train_data, valid_data, params={})
        assert 'sample_weight_eval_set' not in fit_params


class TestCatBoostEvalWeight:
    def _adapter(self, eval_mode='both'):
        pytest.importorskip('catboost', reason='catboost not installed')
        from mllabs.adapter._catboost import CatBoostAdapter
        return CatBoostAdapter(eval_mode=eval_mode, verbose=0)

    def test_eval_set_becomes_pool_when_weighted(self):
        adapter = self._adapter('both')
        from catboost import Pool
        train_data = {'X': pd.DataFrame({'a': [1, 2, 3]}), 'y': pd.Series([0, 1, 0]),
                      'sample_weight': pd.Series([1.0, 1.0, 2.0])}
        valid_data = {'X': pd.DataFrame({'a': [4, 5, 6]}), 'y': pd.Series([1, 0, 1]),
                      'sample_weight': pd.Series([1.0, 2.0, 3.0])}
        fit_params = adapter.get_fit_params(train_data, valid_data, params={})
        eval_set = fit_params['eval_set']
        assert len(eval_set) == 2
        assert all(isinstance(p, Pool) for p in eval_set)

    def test_eval_set_stays_plain_tuples_without_weight(self):
        adapter = self._adapter('both')
        train_data = {'X': pd.DataFrame({'a': [1, 2, 3]}), 'y': pd.Series([0, 1, 0])}
        valid_data = {'X': pd.DataFrame({'a': [4, 5, 6]}), 'y': pd.Series([1, 0, 1])}
        fit_params = adapter.get_fit_params(train_data, valid_data, params={})
        eval_set = fit_params['eval_set']
        assert len(eval_set) == 2
        assert all(isinstance(p, tuple) for p in eval_set)


class TestNNAdapterEvalWeight:
    """NNAdapter only ever builds one eval_set entry (no LightGBM/XGBoost
    'both' second slot for train), so its eval weight is a single array,
    not a positional list — no _eval_weight_list involved."""

    def _adapter(self, eval_mode='valid'):
        pytest.importorskip('tensorflow', reason='tensorflow not installed')
        from mllabs.adapter._nn import NNAdapter
        return NNAdapter(eval_mode=eval_mode, verbose=0)

    def test_eval_sample_weight_set_when_valid_has_weight(self):
        adapter = self._adapter()
        train_data = {'X': pd.DataFrame({'a': [1, 2, 3]}), 'y': pd.Series([0, 1, 0])}
        valid_data = {'X': pd.DataFrame({'a': [4, 5, 6]}), 'y': pd.Series([1, 0, 1]),
                      'sample_weight': pd.Series([1.0, 2.0, 3.0])}
        fit_params = adapter.get_fit_params(train_data, valid_data, params={})
        assert list(fit_params['eval_sample_weight']) == [1.0, 2.0, 3.0]

    def test_no_eval_sample_weight_without_weight_edge(self):
        adapter = self._adapter()
        train_data = {'X': pd.DataFrame({'a': [1, 2, 3]}), 'y': pd.Series([0, 1, 0])}
        valid_data = {'X': pd.DataFrame({'a': [4, 5, 6]}), 'y': pd.Series([1, 0, 1])}
        fit_params = adapter.get_fit_params(train_data, valid_data, params={})
        assert 'eval_sample_weight' not in fit_params


def _diverging_split(seed=0, n=400):
    """Train is learnable; valid's target is independent noise, so valid loss
    is best within the first few rounds while train loss keeps falling."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=list('abcde'))
    y = pd.Series(X['a'] * 3 + X['b'] + rng.normal(scale=0.1, size=n))
    Xv = pd.DataFrame(rng.normal(size=(n, 5)), columns=list('abcde'))
    yv = pd.Series(rng.normal(size=n))
    return {'X': X, 'y': y}, {'X': Xv, 'y': yv}


class TestEarlyStoppingWatchesValid:
    """With the default eval_mode='both', eval_set is [train, valid]. Early
    stopping must judge on valid — judged on train it never stops and the
    best iteration is simply the last one."""

    N_ROUNDS = 300

    def test_xgboost(self):
        pytest.importorskip('xgboost', reason='xgboost not installed')
        from xgboost import XGBRegressor
        from mllabs.adapter._xgboost import XGBoostAdapter
        train, valid = _diverging_split()
        fit_params = XGBoostAdapter(eval_mode='both', verbose=0).get_fit_params(train, valid, params={})
        model = XGBRegressor(n_estimators=self.N_ROUNDS, early_stopping_rounds=10)
        model.fit(**fit_params)
        assert model.best_iteration < self.N_ROUNDS // 2

    def test_lightgbm(self):
        lgb = pytest.importorskip('lightgbm', reason='lightgbm not installed')
        from mllabs.adapter._lightgbm import LightGBMAdapter
        train, valid = _diverging_split()
        fit_params = LightGBMAdapter(eval_mode='both', verbose=0).get_fit_params(train, valid, params={})
        fit_params['callbacks'] = list(fit_params.get('callbacks') or []) + [
            lgb.early_stopping(10, verbose=False)]
        model = lgb.LGBMRegressor(n_estimators=self.N_ROUNDS, verbose=-1)
        model.fit(**fit_params)
        assert model.best_iteration_ < self.N_ROUNDS // 2

    def test_catboost(self):
        pytest.importorskip('catboost', reason='catboost not installed')
        from catboost import CatBoostRegressor
        from mllabs.adapter._catboost import CatBoostAdapter
        train, valid = _diverging_split()
        fit_params = CatBoostAdapter(eval_mode='both', verbose=0).get_fit_params(train, valid, params={})
        model = CatBoostRegressor(iterations=self.N_ROUNDS, early_stopping_rounds=10, verbose=False)
        model.fit(**fit_params)
        assert model.get_best_iteration() < self.N_ROUNDS // 2


def _gpu_adapter(name):
    pytest.importorskip({'LightGBM': 'lightgbm', 'XGBoost': 'xgboost',
                         'CatBoost': 'catboost', 'NN': 'tensorflow'}[name])
    from mllabs import adapter
    return getattr(adapter, f'{name}Adapter')()


class TestGpuInjectionFollowsTheVerdict:
    @pytest.mark.parametrize('name, params', [
        ('LightGBM', {}),
        ('LightGBM', {'device': 'cpu'}),
        ('LightGBM', {'gpu': None, 'device': 'gpu'}),
        ('XGBoost', {}),
        ('XGBoost', {'device': 'cpu'}),
        ('XGBoost', {'gpu': None}),
        ('CatBoost', {}),
        ('CatBoost', {'task_type': 'CPU'}),
        ('CatBoost', {'gpu': None}),
        ('NN', {'gpu': None}),
        ('NN', {'device': '/CPU:0'}),
    ])
    def test_a_cpu_job_keeps_its_params(self, name, params):
        adapter = _gpu_adapter(name)
        assert adapter.get_gpu_usage(params) == 'no'
        given = adapter.get_params(params, gpu_id_list=[1])
        assert given == adapter.get_params(params)

    @pytest.mark.parametrize('name, params, injected', [
        ('LightGBM', {'gpu': 'yes'}, {'device': 'gpu', 'gpu_device_id': 1}),
        ('LightGBM', {'device': 'gpu'}, {'device': 'gpu', 'gpu_device_id': 1}),
        ('LightGBM', {'device': 'cuda'}, {'device': 'cuda', 'gpu_device_id': 1}),
        ('LightGBM', {'device_type': 'cuda'}, {'device_type': 'cuda', 'gpu_device_id': 1}),
        ('LightGBM', {'gpu': 'yes', 'device': 'cuda'}, {'device': 'cuda', 'gpu_device_id': 1}),
        ('XGBoost', {'gpu': 'yes'}, {'device': 'cuda:1'}),
        ('XGBoost', {'device': 'cuda'}, {'device': 'cuda:1'}),
        ('XGBoost', {'device': 'gpu'}, {'device': 'cuda:1'}),
        ('CatBoost', {'gpu': 'yes'}, {'task_type': 'GPU', 'devices': '1'}),
        ('CatBoost', {'task_type': 'GPU'}, {'task_type': 'GPU', 'devices': '1'}),
        ('NN', {}, {'device': '/GPU:1'}),
        ('NN', {'gpu': 'yes'}, {'device': '/GPU:1'}),
    ])
    def test_a_gpu_job_gets_the_id_it_was_handed(self, name, params, injected):
        adapter = _gpu_adapter(name)
        before = dict(params)
        assert adapter.get_gpu_usage(params) != 'no'
        given = adapter.get_params(params, gpu_id_list=[1])
        assert {k: v for k, v in given.items() if k != 'callbacks'} == injected
        assert params == before

    def test_a_gpu_nothing_asks_for_is_noted(self):
        from types import SimpleNamespace
        from mllabs._common import note_unused_gpu
        said = []
        logger = SimpleNamespace(info=said.append)
        cpu, gpu = SimpleNamespace(name='a', need_gpu=False), SimpleNamespace(name='b', need_gpu=True)
        note_unused_gpu([cpu, gpu], [0], logger)
        note_unused_gpu([cpu], None, logger)
        assert said == []
        note_unused_gpu([cpu, cpu], [0, 1], logger)
        assert 'GPU 0, 1 was given' in said[0] and '(1 checked)' in said[0]

    def test_an_auto_trial_runs_on_the_cpu_when_a_gpu_is_handed_out(self, tmp_path, capsys):
        pytest.importorskip('lightgbm')
        from sklearn.model_selection import KFold
        from mllabs import Project, Trial
        rng = np.random.default_rng(0)
        project = Project(tmp_path / 'proj')
        project.datasets.set('train', pd.DataFrame({
            'f1': rng.normal(size=60), 'target': rng.integers(0, 2, 60)}))
        project.set_experimenter('cv', 'train', sp=KFold(2))
        project.set_trial(Trial('lgb', 'lightgbm.LGBMClassifier',
                                {'X': '{f1}', 'y': '{target}'}, method='predict',
                                params={'n_estimators': 2, 'verbosity': -1}))
        project.exp('cv', ['lgb'], gpu_id_list=[0], os_log=False)
        assert project.error_trials() == []
        assert 'GPU 0 was given' in capsys.readouterr().out


_THREAD_MODELS = {
    'LightGBM': ('lightgbm.LGBMClassifier', 'n_jobs', {'n_estimators': 2, 'verbosity': -1}),
    'XGBoost': ('xgboost.XGBClassifier', 'n_jobs', {'n_estimators': 2}),
    'CatBoost': ('catboost.CatBoostClassifier', 'thread_count',
                 {'n_estimators': 2, 'verbose': 0, 'allow_writing_files': False}),
}


class TestGetGpus:
    SMI = b'0, GPU-aaa1, 100, 1000\n1, GPU-bbb2, 900, 1000\n'

    @pytest.fixture(params=['pynvml', 'nvidia-smi'])
    def source(self, request, monkeypatch):
        import sys
        from types import ModuleType, SimpleNamespace
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
        nvml = None
        if request.param == 'pynvml':
            nvml = ModuleType('pynvml')
            nvml.nvmlInit = nvml.nvmlShutdown = lambda: None
            nvml.nvmlDeviceGetCount = lambda: 2
            nvml.nvmlDeviceGetHandleByIndex = lambda i: i
            nvml.nvmlDeviceGetUUID = lambda i: ['GPU-aaa1', 'GPU-bbb2'][i]
            nvml.nvmlDeviceGetMemoryInfo = lambda i: SimpleNamespace(free=[100, 900][i], total=1000)
        monkeypatch.setitem(sys.modules, 'pynvml', nvml)
        monkeypatch.setattr('subprocess.check_output', lambda *a, **k: self.SMI)
        return request.param

    @pytest.mark.parametrize('visible, physical', [
        (None, [0, 1]), ('1,0', [1, 0]), ('1', [1]), ('GPU-bbb2,GPU-aaa1', [1, 0]),
        ('GPU-bbb', [1]), ('0,-1,1', [0]), ('-1', []), ('', []),
    ])
    def test_follows_cuda_visible_devices(self, source, monkeypatch, visible, physical):
        from mllabs.adapter import get_gpus
        if visible is not None:
            monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
        gpus = get_gpus()
        assert [g['physical_id'] for g in gpus] == physical
        assert [g['cuda_id'] for g in gpus] == list(range(len(physical)))

    def test_idle_gpu_is_named_by_its_cuda_id(self, source, monkeypatch):
        from mllabs.adapter import get_idle_gpu
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1,0')
        assert get_idle_gpu() == 0

    def test_pynvml_without_a_driver(self, monkeypatch):
        import sys
        from types import ModuleType
        from mllabs.adapter import get_gpus

        def fail(*args, **kwargs):
            raise RuntimeError('Driver Not Loaded')

        def missing(*args, **kwargs):
            raise FileNotFoundError

        nvml = ModuleType('pynvml')
        nvml.nvmlInit = fail
        monkeypatch.setitem(sys.modules, 'pynvml', nvml)
        monkeypatch.setattr('subprocess.check_output', missing)
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
        assert get_gpus() == []


class TestWorkersShareTheCores:
    def _threads(self, tmp_path, name, n_jobs):
        pytest.importorskip(name.lower())
        from mllabs import Predictor, Project
        processor, key, params = _THREAD_MODELS[name]
        rng = np.random.default_rng(0)
        project = Project(tmp_path / 'proj')
        project.datasets.set('train', pd.DataFrame({
            'f1': rng.normal(size=60), 'target': rng.integers(0, 2, 60)}))
        trainer = project.set_trainer('final', 'train')
        edges = {'X': '{f1}', 'y': '{target}'}
        trainer.train([
            Predictor('free', processor, edges, method='predict', params=params),
            Predictor('fixed', processor, edges, method='predict', params={**params, key: 3}),
        ], n_jobs=n_jobs)
        assert trainer.predictor_statuses() == {'free': 'trained', 'fixed': 'trained'}
        return {p: trainer.predictor_store.get_obj(p, 0, 0).obj.get_params().get(key)
                for p in ('free', 'fixed')}

    @pytest.mark.parametrize('name', list(_THREAD_MODELS))
    def test_each_worker_gets_its_share(self, tmp_path, name):
        import os
        share = max(1, len(os.sched_getaffinity(0)) // 2)
        assert self._threads(tmp_path, name, n_jobs=2) == {'free': share, 'fixed': 3}

    @pytest.mark.parametrize('name', list(_THREAD_MODELS))
    def test_a_single_process_is_not_limited(self, tmp_path, name):
        threads = self._threads(tmp_path, name, n_jobs=1)
        assert threads['free'] in (None, -1)
        assert threads['fixed'] == 3

    @pytest.mark.parametrize('name, params', [
        ('LightGBM', {'num_threads': 3}),
        ('LightGBM', {'nthread': 3}),
        ('XGBoost', {'nthread': 3}),
    ])
    def test_an_alias_counts_as_a_chosen_thread_count(self, name, params):
        given = _gpu_adapter(name).get_params(params, n_threads=8)
        assert {k: v for k, v in given.items() if k != 'callbacks'} == params
