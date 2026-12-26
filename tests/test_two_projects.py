import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ShuffleSplit

from mllabs import Predictor, Project, Trial

TREE = 'sklearn.tree.DecisionTreeClassifier'
SCALER = 'sklearn.preprocessing.StandardScaler'
EDGES = {'X': 'std:(*)', 'y': '{target}'}
CONNECTOR = {'__ref__': 'mllabs.Connector', '__params__': {}}


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({'f1': rng.normal(size=40), 'f2': rng.normal(size=40),
                         'target': np.arange(40) % 2})


@pytest.fixture
def pair(tmp_path, data):
    a = Project(tmp_path / 'prj')
    a.datasets.set('train', data)
    p = a.pipeline
    p.set_datasource({'f1': 'numerical', 'target': 'binary'})
    p.set_grp('scale', processor=SCALER, method='transform', edges={'X': '{f1}'})
    p.set_node('std', grp='scale')
    p.build()
    a.set_experimenter('cv', 'train', sp=ShuffleSplit(2, random_state=0))
    a.set_trainer('final', 'train')
    a.build('cv')
    b = Project(tmp_path / 'prj')
    b.experimenters, b.trainers
    return a, b


def _acc(project, name='acc', include_train=False):
    return project.set_collector(
        'cv', name, 'mllabs.collector.MetricCollector', CONNECTOR,
        params={'output_var': None, 'include_train': include_train,
                'metric_func': {'__callable__': 'sklearn.metrics.accuracy_score'}},
        exist='replace')


def _new_scaler(project):
    project.pipeline.set_grp('scale', processor=SCALER, method='transform',
                             edges={'X': '{f1}'}, params={'with_std': False})


def _splits(e):
    return [f.test_idx.tolist() for f in e.outer_folds]


def test_nothing_reloads_when_nothing_changed(pair):
    a, b = pair
    e, t = b.experimenters['cv'], b.trainers['final']
    folds = e.outer_folds, t.train_folds
    assert e.refresh() == [] and t.refresh() == []
    assert b.experimenters['cv'] is e and e.outer_folds is folds[0]
    assert b.trainers['final'] is t and t.train_folds is folds[1]


def test_adopted_pipeline(pair, capsys):
    a, b = pair
    e, t, splits = b.experimenters['cv'], b.trainers['final'], _splits(b.experimenters['cv'])
    old_model = e.get_objs('std')
    assert old_model is not None
    _new_scaler(a)
    a.publish_pipeline(trainers=True)
    a.set_trial(Trial('dt', TREE, EDGES))

    e.build()
    assert 'changed elsewhere' in capsys.readouterr().out
    assert e.pipeline_version == 2 and _splits(e) == splits
    assert e.pipeline.get_node_spec('std').params == {'with_std': False}
    assert e.outer_folds[0].train_data_flows[0].get_obj('std').obj.with_std is False
    e.exp(['dt'])
    assert set(b.trials.get_status('dt', 'cv').values()) == {'built'}

    t.train([Predictor('dt', TREE, EDGES)])
    assert t.pipeline_version == 2 and t.predictor_status('dt') == 'trained'


def test_data_version(pair, data):
    a, b = pair
    e, t = b.experimenters['cv'], b.trainers['final']
    collector = _acc(b)
    a.set_trial(Trial('dt', TREE, EDGES))
    a.datasets.set('train', data.assign(f1=data['f1'] * 2))
    a.update_data(trainers=True)

    e.exp(['dt'])
    assert e.data_version == 2
    assert {r['data_version'] for r in b.trials.get_hist(trial_name='dt')} == {2}
    assert e.data.data['f1'].equals(data['f1'] * 2)
    assert e.collectors.get_collector('acc') is collector
    t.reset_nodes(['std'])
    assert t.data_version == 2


def test_collectors(pair):
    a, b = pair
    e = b.experimenters['cv']
    registry = e.collectors
    _acc(a), _acc(a, 'other')
    assert b.get_collector('cv', 'acc') is not None and e.collectors is registry
    kept, replaced = registry.get_collector('other'), registry.get_collector('acc')
    _acc(a, include_train=True)
    b.experimenters
    assert registry.get_collector('other') is kept
    assert registry.get_collector('acc') is not replaced
    assert registry.get_collector('acc').include_train is True

    a.set_trial(Trial('dt', TREE, EDGES))
    a.experimenters['cv'].collectors.remove_collector('other')
    e.exp(['dt'])
    assert registry.names() == ['acc'] and registry.get_collector('acc').has_node('dt')


def test_register_what_the_other_already_registered(pair):
    a, b = pair
    registry = b.experimenters['cv'].collectors
    _acc(a)
    with pytest.raises(RuntimeError, match='already'):
        registry.set_collector('acc', 'mllabs.collector.MetricCollector', CONNECTOR,
                               params={}, exist='error')


def test_removed(pair):
    a, b = pair
    e, t = b.experimenters['cv'], b.trainers['final']
    a.remove_experimenter('cv')
    a.remove_trainer('final')
    assert b.experimenters == {} and b.trainers == {}
    for run in (e.build, t.train):
        with pytest.raises(RuntimeError, match='no longer exists'):
            run()
    assert not e.path.exists() and not t.path.exists()


def test_recreated_under_the_same_name(pair):
    a, b = pair
    e, t = b.experimenters['cv'], b.trainers['final']
    a.set_experimenter('cv', 'train', sp=ShuffleSplit(3, random_state=1), exist='replace')
    a.set_trainer('final', 'train', splitter=ShuffleSplit(2, random_state=1), exist='replace')
    assert b.experimenters['cv'] is e and b.trainers['final'] is t
    assert _splits(e) == _splits(a.experimenters['cv']) and e.get_n_splits() == 3
    assert t.get_n_splits() == 2


def test_adopting_does_not_undo_the_other(pair):
    a, b = pair
    e = b.experimenters['cv']
    _new_scaler(a)
    a.publish_pipeline()
    a.build('cv')
    assert e.set_pipeline(b.load_pipeline()).version == 2
    assert e.get_status('std') == 'built'
