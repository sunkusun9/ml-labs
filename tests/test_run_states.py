import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut

from mllabs import Predictor, Project, Trial
from mllabs._logger import BaseLogger

SCALER = 'sklearn.preprocessing.StandardScaler'
LOGISTIC = 'sklearn.linear_model.LogisticRegression'
EDGES = {'X': '{a}', 'y': '{y}'}
STD, TWO = {'X': 'std:(*)', 'y': '{y}'}, {'X': 'two:(*)', 'y': '{y}'}


def frame(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame({'a': rng.normal(size=n), 'b': rng.normal(size=n),
                         'y': [0, 1] * (n // 2), 'g': np.arange(n) % 5})


@pytest.fixture
def prj(tmp_path):
    p = Project(tmp_path / 'prj')
    p.datasets.set('d', frame())
    b = p.pipeline
    b.set_datasource({'a': 'numerical', 'b': 'numerical', 'y': 'binary'}, ['y'])
    b.set_grp('g', processor=SCALER, method='transform', edges={'X': '{a}'})
    b.set_node('std', 'g')
    b.set_node('two', 'g', edges={'X': '{b}'})
    b.build()
    return p


def collect_all(e, name='oof'):
    e.collectors.set_collector(
        name, 'mllabs.collector.StackingCollector',
        {'__ref__': 'mllabs.Connector', '__params__': {}}, params={'output_var': None})


def change_std(prj):
    prj.pipeline.set_node('std', 'g', params={'with_std': False})


def rename_b(prj):
    prj.datasets.set('d', frame().rename(columns={'b': 'c'}))
    prj.pipeline.set_datasource({'a': 'numerical', 'c': 'numerical', 'y': 'binary'}, ['y'])
    prj.pipeline.set_node('two', 'g', edges={'X': '{c}'})


def test_outer_folds_with_different_numbers_of_inner_folds(prj):
    e = prj.set_experimenter('e', 'd', sp=GroupKFold(2), sp_v=LeaveOneGroupOut(),
                             splitter_params={'groups': 'g'})
    assert e._fold_counts == [2, 3]
    collect_all(e)
    prj.set_trial(Trial('t', LOGISTIC, EDGES))
    e.exp(['t'])
    kept = {p.stem: len(pickle.loads(p.read_bytes()))
            for p in (e.path / 'collectors' / 'oof' / 't').glob('*.pkl')}
    assert kept == {'0': 2, '1': 3}


class TestDataMoveThatCannotSplit:
    def _move(self, prj, run, **options):
        prj.datasets.set('d', frame(20))
        folds = len(run._flows)
        with pytest.raises(ValueError, match='n_splits'):
            prj.update_data(**options)
        assert run.data_version == run._store.fetch()['data_version'] == 1
        assert run.get_status('std') == 'built'
        assert (len(run._flows), run.data.get_shape()[0]) == (folds, 60)

    def test_experimenter(self, prj):
        e = prj.set_experimenter('e', 'd', sp=KFold(40))
        e.build()
        self._move(prj, e)

    def test_trainer(self, prj):
        t = prj.set_trainer('t', 'd', splitter=KFold(40))
        t.train()
        self._move(prj, t, trainers=True)


class TestPredictorsOfAChangedNode:
    @pytest.fixture
    def trainer(self, prj):
        t = prj.set_trainer('t', 'd')
        t.train([Predictor('old', LOGISTIC, STD), Predictor('ok', LOGISTIC, TWO)])
        return t

    @pytest.mark.parametrize('change', [change_std, lambda p: p.pipeline.remove_node('std')])
    def test_are_removed(self, prj, trainer, change):
        change(prj)
        report = prj.publish_pipeline(trainers=True)
        assert report['trainers']['t'] == {'nodes': ['std'], 'removed': ['old']}
        assert trainer.predictor_statuses() == {'ok': 'trained'}
        assert trainer.predictor_store.get_hist(node_name='old') == []
        assert not list(trainer.predictor_path.glob('*/*/old'))
        assert trainer.selected_nodes == ['two']
        assert trainer.to_inferencer().selected_predictors == ['ok']
        assert prj.status()['trainers']['t']['predictors_trained'] == 1

    def test_the_name_is_free_again(self, prj, trainer):
        change_std(prj)
        prj.publish_pipeline(trainers=True)
        trainer.train([Predictor('old', LOGISTIC, STD)])
        assert trainer.predictor_statuses() == {'ok': 'trained', 'old': 'trained'}

    def test_a_column_read_directly(self, prj, trainer):
        trainer.train([Predictor('raw', LOGISTIC, {'X': '{b}', 'y': '{y}'})])
        rename_b(prj)
        candidate = prj.pipeline.draft()
        assert trainer.stale_predictors(candidate) == ['ok', 'raw']
        assert trainer.stale_nodes(candidate) == ['two']


@pytest.mark.parametrize('kind', ['experimenter', 'trainer'])
def test_a_renamed_column(prj, kind):
    if kind == 'trainer':
        run = prj.set_trainer('r', 'd')
        fill = run.train
    else:
        run = prj.set_experimenter('r', 'd', sp=KFold(2))
        fill = run.build
    fill()
    rename_b(prj)
    prj.publish_pipeline(trainers=True)
    with pytest.raises(ValueError, match="missing columns.*'c'"):
        fill()
    prj.update_data(trainers=True)
    fill()
    assert run.get_status('two') == 'built'


def test_process_needs_every_predictor(prj):
    t = prj.set_trainer('t', 'd', splitter=KFold(2))
    t.train([Predictor('p1', LOGISTIC, EDGES), Predictor('p2', LOGISTIC, TWO)])
    t.predictor_store.reset_node('p2', 1, 0)
    with pytest.raises(RuntimeError, match='p2'):
        t.process(frame())
    t.remove_predictor('p2')
    assert len(list(t.process(frame()))) == 2


def test_a_node_built_in_some_folds(prj):
    e = prj.set_experimenter('e', 'd', sp=KFold(3))
    e.build()
    e._flows[0].reset_node('std')
    assert e.get_status('std') == 'inconsistent'


def test_status_after_an_interruption(prj, monkeypatch):
    t = prj.set_trainer('t', 'd')
    fit, calls = LogisticRegression.fit, []

    def interrupted(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return fit(self, *args, **kwargs)
    monkeypatch.setattr(LogisticRegression, 'fit', interrupted)
    with pytest.raises(KeyboardInterrupt):
        t.train([Predictor('p1', LOGISTIC, EDGES), Predictor('p2', LOGISTIC, EDGES)])
    assert t.predictor_statuses() == {'p1': 'trained', 'p2': 'init'}


class TestErrorsOfAChangedNode:
    @pytest.fixture
    def failed(self, prj):
        prj.pipeline.set_node('bad', 'g', params={'nope': 1})
        prj.publish_pipeline()
        e = prj.set_experimenter('e', 'd', sp=KFold(2))
        e.build()
        assert {r['node_name'] for r in e.error_nodes('bad')} == {'bad'}
        return e

    def test_changed(self, prj, failed):
        prj.pipeline.set_node('bad', 'g')
        prj.publish_pipeline()
        assert failed.error_nodes() == []
        assert prj.status()['experimenters']['e']['nodes_error'] == 0

    def test_removed(self, prj, failed):
        prj.pipeline.remove_node('bad')
        prj.publish_pipeline()
        assert failed.error_nodes() == []

    def test_trainer(self, prj):
        t = prj.set_trainer('t', 'd')
        t.train([Predictor('p', LOGISTIC, EDGES, params={'nope': 1})])
        assert t.predictor_status('p') == 'error'
        t.reset_nodes('p')
        assert t.predictor_status('p') == 'init' and t.get_node_error('p') is None


class TestNames:
    def test_one_name_as_a_string(self, prj):
        e = prj.set_experimenter('e', 'd', sp=KFold(2))
        e.build()
        assert e.reset_nodes('std') == ['std']
        assert (e.get_status('std'), e.get_status('two')) == (None, 'built')
        collect_all(e)
        prj.set_trial(Trial('t', LOGISTIC, EDGES))
        e.exp('t', collectors='oof')
        assert e.uncollected_trials() == {'oof': []}

    def test_unknown(self, prj):
        e = prj.set_experimenter('e', 'd', sp=KFold(2))
        t = prj.set_trainer('t', 'd')
        for remove in (e.reset_nodes, t.reset_nodes, t.remove_predictor,
                       e.remove_trial_result, e.collectors.remove_collector):
            with pytest.raises(KeyError, match='typo'):
                remove('typo')

    def test_results_of_a_trial_without_its_definition(self, prj):
        e = prj.set_experimenter('e', 'd', sp=KFold(2))
        collect_all(e)
        prj.set_trials([Trial('t', LOGISTIC, EDGES), Trial('new', LOGISTIC, EDGES)])
        e.exp(['t'])
        e.remove_trial_result('new')
        prj.trials.remove('t')
        e.remove_trial_result('t')
        assert not e.collectors.get_collector('oof').has_node('t')
        with pytest.raises(KeyError):
            e.remove_trial_result('t')


class TestRefusedDefinitionsStayAsGiven:
    def test_train(self, prj):
        t = prj.set_trainer('t', 'd')
        t.train([Predictor('old', LOGISTIC, EDGES)])
        new = Predictor('new', LOGISTIC, EDGES)
        with pytest.raises(ValueError, match='different definition'):
            t.train([new, Predictor('old', LOGISTIC, TWO)])
        assert new.pipeline_version is None and t.predictor_names() == ['old']

    def test_a_node_that_does_not_exist(self, prj):
        t = prj.set_trainer('t', 'd')
        with pytest.raises(KeyError):
            t.train([Predictor('p', LOGISTIC, {'X': 'typo:(*)', 'y': '{y}'})])
        assert t.predictor_names() == []

    def test_set_trials(self, prj):
        new = Trial('new', LOGISTIC, EDGES)
        with pytest.raises(ValueError, match='published'):
            prj.set_trials([new, Trial('t', LOGISTIC, EDGES, pipeline_version=9)])
        assert new.pipeline_version is None


def test_a_logger_by_position_hears_of_a_reopening(prj):
    heard = []

    class Logger(BaseLogger):
        def info(self, message):
            heard.append(message)

        def warning(self, message):
            heard.append(message)

    e = prj.set_experimenter('e', 'd', sp=KFold(2))
    e.build()
    Project(prj.path).experimenters['e'].reset_nodes('std')
    e.build(None, False, 1, None, Logger())
    assert any('reopened' in m for m in heard)
