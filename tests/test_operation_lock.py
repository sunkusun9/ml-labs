import gc
import multiprocessing as mp
import os
import threading
from contextlib import suppress

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ShuffleSplit

import mock
from mllabs import ListTrials, LockedError, Predictor, Project, Trial
from mllabs._experimenter import Experimenter
from mllabs._experimenter_store import ExperimenterStore
from mllabs._lock import OperationLock
from mllabs._trainer_store import TrainerStore

TREE = 'sklearn.tree.DecisionTreeClassifier'
SCALER = 'mock.HookScaler'
EDGES = {'X': 'std:(*)', 'y': '{target}'}
CONNECTOR = {'__ref__': 'mllabs.Connector', '__params__': {}}


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({'f1': rng.normal(size=40), 'f2': rng.normal(size=40),
                         'target': np.arange(40) % 2})


@pytest.fixture
def project(tmp_path, data):
    a = Project(tmp_path / 'prj')
    a.datasets.set('train', data)
    a.pipeline.set_datasource({'f1': 'numerical', 'target': 'binary'})
    a.pipeline.set_grp('scale', processor=SCALER, method='transform', edges={'X': '{f1}'})
    a.pipeline.set_node('std', grp='scale')
    a.pipeline.build()
    a.set_experimenter('cv', 'train', sp=ShuffleSplit(2, random_state=0))
    a.set_trainer('final', 'train')
    a.set_trial(Trial('dt', TREE, EDGES))
    return a


@pytest.fixture
def hook():
    calls = []

    def run_once(fn):
        def fire():
            mock.HookScaler.hook = None
            calls.append(fn())
        mock.HookScaler.hook = fire
        return calls
    yield run_once
    mock.HookScaler.hook = None


def _edit(project):
    project.pipeline.set_grp('scale', processor=SCALER, method='transform',
                             edges={'X': '{f1}'}, params={'with_std': False})


def _refused(fn):
    with pytest.raises(LockedError) as e:
        fn()
    return str(e.value)


def _files(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes())
            for p in root.rglob('*') if p.is_file()}


def test_publish_during_a_build(project, hook):
    other = Project(project.path)
    _edit(other)
    calls = hook(lambda: _refused(other.publish_pipeline))
    project.build('cv', os_log=False)

    assert "'cv'" in calls[0] and "'build'" in calls[0] and str(os.getpid()) in calls[0]
    assert other.load_pipeline().version == 1
    assert other.publish_pipeline()['version'] == 2
    assert Project(project.path).experimenters['cv'].get_status('std') is None


def test_changes_during_a_run_are_refused(project, hook, data):
    other = Project(project.path)
    project.datasets.set('train', data.assign(f1=data['f1'] * 2))
    e = other.experimenters['cv']

    def attempts():
        return [_refused(fn) for fn in (
            lambda: e.set_pipeline(other.load_pipeline(0)),
            e.rebind_data, e.build, lambda: e.exp(['dt']), e.recollect,
            lambda: e.reset_nodes(['std']), lambda: e.remove_trial_result('dt'),
            lambda: e.collectors.remove_collector('acc'),
            lambda: other.set_collector('cv', 'acc', 'mllabs.collector.MetricCollector', CONNECTOR),
            lambda: other.remove_trial('dt'), lambda: other.remove_experimenter('cv'),
            lambda: other.set_trial(Trial('dt', TREE, EDGES, params={'max_depth': 2})),
            other.update_data)]
    calls = hook(attempts)
    project.build('cv', os_log=False)
    assert len(calls[0]) == 13
    assert other.trials.get_by_name('dt') is not None
    assert e.get_status('std') == 'built' and e.data_version == 1


def test_changes_during_training_are_refused(project, hook):
    other = Project(project.path)
    t = other.trainers['final']

    def attempts():
        return [_refused(fn) for fn in (
            lambda: t.set_pipeline(other.load_pipeline(0)), t.rebind_data, t.train,
            lambda: t.reset_nodes(['std']), lambda: t.remove_predictor('dt'),
            t.purge_retired, t.save, lambda: other.remove_trainer('final'))]
    calls = hook(attempts)
    project.train('final', [Predictor('dt', TREE, EDGES)], os_log=False)
    assert len(calls[0]) == 8 and t.predictor_status('dt') == 'trained'


def test_what_stays_possible_during_a_run(project, hook):
    other = Project(project.path)

    def use():
        other.set_trial(Trial('new', TREE, EDGES))
        other.train('final', [Predictor('dt', TREE, EDGES)], os_log=False)
        return other.status(), other.pending_trials('cv')
    calls = hook(use)
    project.build('cv', os_log=False)
    status, pending = calls[0]
    assert status['experimenters']['cv']['trials_not_started'] == 2
    assert pending == ['dt', 'new']


def test_a_proxy_refused_by_the_lock_leaves_the_log_alone(project, hook):
    other = Project(project.path)
    log = project.exp_path('cv') / '__worker_logs' / 'master.log'
    log.parent.mkdir()
    log.write_text('running')
    calls = hook(lambda: _refused(lambda: other.build('cv')))
    project.build('cv', os_log=False)
    assert calls and log.read_text() == 'running'


def test_opening_and_queries_write_nothing(project):
    project.build('cv', os_log=False)
    project.exp('cv', ['dt'], os_log=False)
    project.train('final', [Predictor('dt', TREE, EDGES)], os_log=False)
    before = _files(project.path)
    other = Project(project.path)
    other.status(), other.pending_trials('cv'), other.stale_nodes()
    other.publish_pipeline(dry_run=True, trainers=True)
    assert other.experimenters['cv'].pipeline_version == 1
    assert other.trainers['final'].predictor_status('dt') == 'trained'
    assert _files(project.path) == before


def test_opening_keeps_a_rebind_made_meanwhile(project, data, monkeypatch):
    project.datasets.set('train', data.assign(f2=0.0))
    load = ExperimenterStore.load_pipeline

    def rebind_first(store):
        monkeypatch.setattr(ExperimenterStore, 'load_pipeline', load)
        project.experimenters['cv'].rebind_data()
        return load(store)
    held = project.experimenters['cv']
    monkeypatch.setattr(ExperimenterStore, 'load_pipeline', rebind_first)
    opened = Experimenter.load_experimenter(held.path, project.datasets)
    assert ExperimenterStore(held.path).fetch()['data_version'] == 2
    assert opened.data_version == 1
    opened.build()
    assert opened.data_version == 2


def test_opened_during_an_operation_reopens_later(project, hook):
    opened = []
    hook(lambda: opened.append(Project(project.path).experimenters['cv']))
    e = project.experimenters['cv']
    e.build()
    assert e._is_current() and not opened[0]._is_current()
    opened[0].build()
    assert opened[0]._is_current() and not e._is_current()


def test_a_run_that_died_leaves_nothing_current(project):
    e = project.experimenters['cv']
    e._store.set('cv', 'change_id', None)
    assert not e._is_current()
    e.build()
    assert e._is_current()


def test_node_rebuilt_elsewhere_under_the_same_version(project):
    other = Project(project.path)
    project.build('cv', os_log=False)
    e = project.experimenters['cv']
    flow = e.outer_folds[0].train_data_flows[0]
    e.get_train_data({'X': 'std:(*)'})
    other.build('cv', rebuild=True, os_log=False)
    e.build()
    assert e.outer_folds[0].train_data_flows[0] is not flow


def test_reopening_keeps_unseeded_folds(project):
    e = project.set_experimenter('free', 'train', sp=ShuffleSplit(2))
    splits = [f.test_idx.tolist() for f in e.outer_folds]
    e._store.set('free', 'change_id', None)
    e.build()
    assert [f.test_idx.tolist() for f in e.outer_folds] == splits


def test_project_queries_follow_the_disk(project):
    held = project.experimenters['cv']
    other = Project(project.path)
    _edit(other)
    other.publish_pipeline()
    other.set_collector('cv', 'acc', 'mllabs.collector.MetricCollector', CONNECTOR,
                        params={'output_var': None,
                                'metric_func': {'__callable__': 'sklearn.metrics.accuracy_score'}})
    assert held.pipeline_version == 1
    assert project.status()['experimenters']['cv']['pipeline_version'] == 2
    assert project.mismatched_trials('cv') == ['dt'] and project.pending_trials('cv') == []
    assert project.get_collector('cv', 'acc') is not None
    assert project.experimenters['cv'] is held


def test_publish_takes_every_lock_first(project):
    project.set_experimenter('cv2', 'train')
    _edit(project)
    with OperationLock(project.exp_path('cv2')).hold('exp', "Experimenter 'cv2'"):
        assert "'cv2'" in _refused(project.publish_pipeline)
        assert "'cv2'" in _refused(lambda: project.remove_trial('dt'))
    assert project.load_pipeline().version == 1
    assert project.experimenters['cv'].pipeline_version == 1
    assert project.trials.get_by_name('dt') is not None


def test_released_after_a_failure(project):
    e = project.experimenters['cv']
    with pytest.raises(KeyError):
        e.exp(['nope'])
    Project(project.path).build('cv', os_log=False)


def test_promote_is_an_operation(project):
    project.exp('cv', project.make_trials('p', ListTrials(
        [{'params': {'max_depth': 1}}], processor=TREE, edges={'X': '{f1}', 'y': '{target}'})),
        os_log=False)
    name = [t.name for t in project.trials.list_trials() if t.name != 'dt'][0]
    with OperationLock(project.trainer_path('final')).hold('train', "Trainer 'final'"):
        _refused(lambda: project.promote('final', name, 'cv'))
    assert project.promote('final', name, 'cv') == [name]


@pytest.mark.skipif(not os.path.isdir('/proc/self/fd'), reason='needs /proc')
def test_no_database_stays_open(project):
    def open_dbs():
        links = []
        for fd in os.listdir('/proc/self/fd'):
            with suppress(OSError):
                links.append(os.readlink(f'/proc/self/fd/{fd}'))
        return [p for p in links if p.startswith(str(project.path)) and p.endswith('.db')]

    gc.disable()
    try:
        project.set_collector('cv', 'acc', 'mllabs.collector.MetricCollector', CONNECTOR,
                              params={'output_var': None, 'metric_func': {
                                  '__callable__': 'sklearn.metrics.accuracy_score'}})
        project.build('cv', os_log=False)
        project.exp('cv', ['dt'], os_log=False)
        project.train('final', [Predictor('dt', TREE, EDGES)], os_log=False)
        project.analysis.metric('cv', 'acc').leaderboard()
        Project(project.path).status()
        assert open_dbs() == []
    finally:
        gc.enable()


def test_removed_directory(project):
    other = Project(project.path)
    e, t = other.experimenters['cv'], other.trainers['final']
    project.remove_experimenter('cv')
    project.remove_trainer('final')
    assert not e.path.exists() and not t.path.exists()
    for run in (e.build, t.train):
        with pytest.raises(RuntimeError, match='no longer exists'):
            run()
    assert not ExperimenterStore.stored_at(e.path) and not TrainerStore.stored_at(t.path)


def test_lock_is_reentrant_in_one_thread_only(tmp_path):
    lock = OperationLock(tmp_path)
    refused = []
    with lock.hold('a', 'x') as outer, lock.hold('b', 'x') as inner:
        assert (outer, inner) == (True, False)

        def enter():
            refused.append(_refused(lambda: lock.hold('c', 'x').__enter__()))
        thread = threading.Thread(target=enter)
        thread.start()
        thread.join()
    assert "'a'" in refused[0]
    with OperationLock(tmp_path).hold('d', 'x') as outer:
        assert outer


def _hold_until_killed(path, conn):
    with OperationLock(path).hold('exp', 'x'):
        conn.send(os.getpid())
        conn.recv()


def test_another_process_and_its_death(tmp_path):
    ctx = mp.get_context('spawn')
    conn, child = ctx.Pipe()
    process = ctx.Process(target=_hold_until_killed, args=(tmp_path, child))
    process.start()
    try:
        assert conn.poll(60)
        message = _refused(lambda: OperationLock(tmp_path).hold('build', 'x').__enter__())
        assert str(conn.recv()) in message and "'exp'" in message
    finally:
        process.kill()
        process.join(30)
    with OperationLock(tmp_path).hold('build', 'x') as outer:
        assert outer
