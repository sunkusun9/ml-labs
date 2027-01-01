"""Params are stored, compared and resolved as they were given, in every kind of definition."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from mllabs import PipelineBuilder, Predictor, Project, Trial, TrialStore
from mllabs._predictor_store import PredictorStore
from mllabs._serialize import resolve_ref_values, same_value

SCALER = 'sklearn.preprocessing.StandardScaler'
LR = 'sklearn.linear_model.LogisticRegression'
EDGES = {'X': 'std:(*)', 'y': '{y}'}

AS_GIVEN = [
    {'hidden_layer_sizes': (4, 2)},
    {'class_weight': {0: 1, 1: 5}},
    {'nested': [('a', {1.5: (None, True)})]},
    {'max_features': 1.0},
    {'map': {'__type__': 'x'}},
]
DIFFERENT = [(1, 1.0), (1, True), (0, False), ((1, 2), [1, 2]), ({0: 1}, {'0': 1}), (None, 0)]


@pytest.fixture
def prj(tmp_path):
    rng = np.random.default_rng(0)
    prj = Project(tmp_path / 'prj')
    prj.datasets.set('d', pd.DataFrame({
        'a': rng.normal(size=60), 'b': rng.normal(size=60), 'y': [0, 1] * 30}))
    p = prj.pipeline
    p.set_datasource({'a': 'numerical', 'b': 'numerical', 'y': 'binary'}, ['y'])
    p.set_grp('g', processor=SCALER, method='transform', edges={'X': '{a, b}'})
    p.set_node('std', 'g')
    return prj


@pytest.fixture
def exp(prj):
    prj.pipeline.build()
    e = prj.set_experimenter('e', 'd', sp=KFold(3))
    e.build()
    return e


def _trial(name='t', processor=LR, **params):
    return Trial(name, processor, EDGES, params=params)


def _states(prj, name):
    return set(prj.trials.get_status(name, 'e').values())


class TestSameValue:
    @pytest.mark.parametrize('a, b', DIFFERENT)
    def test_different(self, a, b):
        assert not same_value({'v': [a]}, {'v': [b]})

    def test_same(self):
        assert same_value({'v': (float('nan'), {1: 'a', 2: 'b'})},
                          {'v': (np.float64('nan'), {2: 'b', 1: 'a'})})
        assert same_value({'v': 3}, {'v': np.int64(3)})


class TestStoredAsGiven:
    @pytest.mark.parametrize('params', AS_GIVEN)
    def test_node_and_group(self, tmp_path, params):
        p = PipelineBuilder(tmp_path)
        p.set_grp('g', processor=SCALER, method='transform', edges={'X': '{a}'}, params=params)
        p.set_node('n', 'g', params=params)
        assert same_value(p.grps['g'].params, params)
        assert same_value(p.nodes['n'].params, params)

    @pytest.mark.parametrize('params', AS_GIVEN)
    def test_trial_group_and_predictor(self, prj, tmp_path, params):
        prj.set_trial(_trial(**params))
        prj.set_trial_grp('tg', params=params)
        assert same_value(prj.trials.get_by_name('t').params, params)
        assert same_value(prj.trials.get_grp('tg').params, params)
        store = PredictorStore(tmp_path / 'preds')
        store.register(Predictor('m', LR, EDGES, params=params))
        assert same_value(store.get_by_name('m').params, params)

    def test_an_adapter_too(self, tmp_path):
        adapter = {'__ref__': 'mod.Adapter', '__params__': {'size': (1, 2)}}
        store = TrialStore(tmp_path)
        trial = Trial('t', LR, EDGES, adapter=adapter)
        store.register(trial)
        assert store.get_by_name('t').adapter == adapter and store.has(trial)


class TestChangeIsSeen:
    @pytest.mark.parametrize('old, new', DIFFERENT)
    def test_node(self, tmp_path, old, new):
        p = PipelineBuilder(tmp_path)
        p.set_grp('g', processor=SCALER, method='transform', edges={'X': '{a}'})
        p.set_node('n', 'g', params={'v': old})
        before = p.build()
        assert p.set_node('n', 'g', params={'v': new})['result'] == 'update'
        after = p.build()
        assert after.version == before.version + 1 and after.diff_from(before) == {'n'}

    def test_trial(self, prj):
        prj.set_trial(_trial(max_features=1))
        assert prj.set_trial(_trial(max_features=1.0)) == 't'

    def test_trial_group(self, prj):
        prj.set_trial_grp('tg', params={'max_features': 1})
        assert prj.set_trial_grp('tg', params={'max_features': 1.0}) == 'tg'


class TestNoChangeIsNoChange:
    def test_nan_makes_no_version(self, prj):
        p = prj.pipeline
        p.set_node('imp', 'g', processor='sklearn.impute.SimpleImputer',
                   params={'missing_values': np.nan})
        version = p.build().version
        assert p.set_node('imp', 'g', processor='sklearn.impute.SimpleImputer',
                          params={'missing_values': np.nan})['result'] == 'skip'
        assert p.build().version == version

    def test_nan_keeps_the_artifacts(self, prj):
        prj.pipeline.set_node('imp', 'g', processor='sklearn.impute.SimpleImputer',
                              params={'missing_values': np.nan})
        prj.pipeline.build()
        e = prj.set_experimenter('e', 'd', sp=KFold(3))
        e.build()
        prj.publish_pipeline()
        assert e.get_status('imp') == 'built'

    @pytest.mark.parametrize('params', [{'tol': float('nan')}, {'size': (4, 2)}])
    def test_trial(self, prj, params):
        prj.set_trial(_trial(**params))
        assert prj.set_trial(_trial(**params)) is None

    def test_a_finished_trial_registers_again(self, prj, exp):
        mlp = 'sklearn.neural_network.MLPClassifier'

        def trial():
            return _trial('mlp', mlp, hidden_layer_sizes=(4, 2), max_iter=5)
        prj.set_trial(trial())
        exp.exp(['mlp'])
        assert _states(prj, 'mlp') == {'built'}
        assert prj.set_trial(trial()) is None

    def test_a_trained_predictor_trains_again(self, prj):
        prj.pipeline.build()
        t = prj.set_trainer('tr', 'd')

        def predictor():
            return Predictor('mlp', 'sklearn.neural_network.MLPClassifier', EDGES,
                             params={'hidden_layer_sizes': (4, 2), 'max_iter': np.int64(5)})
        t.train([predictor()])
        t.train([predictor()])
        assert t.get_status('mlp') == 'built'


class TestUsedAsGiven:
    def test_integer_keys_reach_the_model(self, prj, exp):
        prj.set_trial(_trial('cw', class_weight={0: 1, 1: 5}))
        exp.exp(['cw'])
        assert _states(prj, 'cw') == {'built'}

    def test_a_ref_in_a_tuple_is_resolved(self):
        (name, scaler), = resolve_ref_values([('s', {'__ref__': SCALER})])
        assert name == 's' and isinstance(scaler, StandardScaler)

    def test_a_column_transformer_builds(self, prj):
        prj.pipeline.set_node('ct', 'g', processor='sklearn.compose.ColumnTransformer',
                              params={'transformers': [('s', {'__ref__': SCALER}, ['a'])]})
        prj.pipeline.build()
        e = prj.set_experimenter('e', 'd', sp=KFold(3))
        e.build()
        assert e.get_status('ct') == 'built'


class TestInsideARef:
    SPEC = {'__ref__': 'mod.C', '__params__': {'est': [Ridge()]}}

    @pytest.mark.parametrize('params', [{'x': SPEC}, {'x': {'__ref__': 'mod.D', '__params__': {'c': SPEC}}}])
    def test_a_live_object_is_refused(self, params):
        p = PipelineBuilder()
        with pytest.raises(TypeError, match=r"\['est'\]\[0\]"):
            p.set_grp('g', params=params)
        with pytest.raises(TypeError, match=r"\['est'\]\[0\]"):
            p.set_grp('g', adapter={'__ref__': 'mod.A', '__params__': params})


    @pytest.mark.parametrize('cls', [Trial, Predictor])
    @pytest.mark.parametrize('kwargs', [
        {'processor': LR, 'params': {'x': SPEC}},
        {'processor': LR, 'params': {'est': [Ridge()]}},
        {'processor': LR, 'adapter': Ridge()},
        {'processor': Ridge},
    ])
    def test_a_trial_and_a_predictor_refuse_it(self, cls, kwargs):
        with pytest.raises(TypeError):
            cls('t', edges=EDGES, **kwargs)


def test_schema_columns_are_strings():
    with pytest.raises(ValueError, match='string'):
        PipelineBuilder().set_datasource({0: 'numerical'})
