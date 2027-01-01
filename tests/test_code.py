import gc
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ShuffleSplit

from mllabs import (CodeStore, Connector, DataStore, Experimenter, Inferencer, Predictor, Project,
                    ProcessorSpec, Trainer, Trial)

UTIL = '''
def scaled(X, by):
    return X * by
'''

SHIFT = '''
from sklearn.base import BaseEstimator, TransformerMixin
from project.util import scaled


class Shift(BaseEstimator, TransformerMixin):
    def __init__(self, by=2):
        self.by = by

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        return scaled(X, self.by)

    def get_feature_names_out(self, names=None):
        return ['a', 'b']
'''

MODEL = '''
from sklearn.tree import DecisionTreeClassifier


class Tree(DecisionTreeClassifier):
    pass
'''

METRIC = '''
from mllabs import MetricCollector


def hits(y, p):
    return float((y.to_numpy().ravel() == p.to_numpy().ravel()).mean())


class MyMetric(MetricCollector):
    pass
'''

SPLIT = '''
from sklearn.model_selection import ShuffleSplit


class MySplit(ShuffleSplit):
    pass
'''

EDGES = {'X': 'shift:(*)', 'y': '{target}'}
ANY = {'__ref__': 'mllabs.Connector', '__params__': {}}


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({'f1': rng.normal(size=60), 'f2': rng.normal(size=60),
                         'target': np.arange(60) % 2})


def _fill(prj, data):
    prj.datasets.set('train', data)
    prj.code.set('util', UTIL)
    prj.code.set('shift', SHIFT)
    prj.code.set('model', MODEL)
    prj.code.set('metric', METRIC)
    prj.pipeline.set_datasource({'f1': 'numerical', 'f2': 'numerical', 'target': 'binary'})
    _define(prj)
    prj.pipeline.build()
    prj.set_experimenter('cv', 'train', sp=ShuffleSplit(2, random_state=0))
    prj.set_collector('cv', 'hits', 'project.metric.MyMetric', ANY, params={
        'output_var': None, 'metric_func': {'__callable__': 'project.metric.hits'}})
    return prj


def _define(prj):
    prj.pipeline.set_grp('pre', processor='project.shift.Shift', method='transform',
                         edges={'X': '{f1, f2}'})
    prj.pipeline.set_node('shift', 'pre')


def _trial(name='t1', **kwargs):
    return Trial(name, 'project.model.Tree', EDGES, params={'max_depth': 2, 'random_state': 0},
                 **kwargs)


@pytest.fixture
def prj(tmp_path, data):
    return _fill(Project(tmp_path / 'prj'), data)


def _run_python(tmp_path, code, *args):
    script = tmp_path / 'script.py'
    script.write_text(code)
    done = subprocess.run([sys.executable, str(script), *map(str, args)], cwd=tmp_path,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().splitlines()


class TestStore:

    def test_the_same_content_is_the_same_version(self, tmp_path):
        code = CodeStore(tmp_path / 'code')
        assert code.set('util', UTIL) == 1
        assert code.set('util', UTIL) == 1
        assert code.set('util', UTIL + '\nONE = 1\n') == 2
        assert code.versions('util') == [1, 2]
        assert code.get('util', 1) == UTIL
        assert code.list() == [{'name': 'util', 'version': 2, 'versions': [1, 2]}]
        assert 'util' in code and 'other' not in code

    def test_a_file(self, tmp_path):
        (tmp_path / 'u.py').write_bytes(UTIL.replace('\n', '\r\n').encode())
        code = CodeStore(tmp_path / 'code')
        code.set('util', tmp_path / 'u.py')
        assert code.set('util', UTIL) == 1

    @pytest.mark.parametrize('name', ['Util', 'a-b', '1a', '', 'class', '../x'])
    def test_bad_names(self, tmp_path, name):
        with pytest.raises(ValueError, match='Invalid code name'):
            CodeStore(tmp_path / 'code').set(name, UTIL)

    def test_bad_sources(self, tmp_path):
        code = CodeStore(tmp_path / 'code')
        with pytest.raises(ValueError, match='not valid Python'):
            code.set('util', 'def f(:\n')
        with pytest.raises(TypeError, match='path of a .py file'):
            code.set('util', 'util')
        with pytest.raises(ValueError, match='local files: mock'):
            code.set('util', 'import mock\n')
        with pytest.raises(ValueError, match='local files: .other'):
            code.set('util', 'from .other import f\n')
        assert code.names() == []

    def test_missing(self, tmp_path):
        code = CodeStore(tmp_path / 'code')
        with pytest.raises(KeyError, match='no code named'):
            code.get('util')
        code.set('util', UTIL)
        with pytest.raises(KeyError, match='no version 2'):
            code.get('util', 2)

    def test_imports_are_pinned(self, tmp_path):
        code = CodeStore(tmp_path / 'code')
        code.set('util', UTIL)
        code.set('other', UTIL)
        code.set('util', UTIL + '\nONE = 1\n')
        code.set('user', '''
# é
from project.util import (
    scaled,
    ONE as one,
)
from project import util as u, other  # kept
import numpy as np, project.other as o
from project.util.v1 import scaled as old
def f(): return 'é'; from project.other import scaled
''')
        assert code.get('user') == '''
# é
from project.util.v2 import scaled, ONE as one
from project.util import v2 as u; from project.other import v1 as other  # kept
import numpy as np, project.other.v1 as o
from project.util.v1 import scaled as old
def f(): return 'é'; from project.other.v1 import scaled
'''
        assert code.set('user', code.get('user')) == 1
        user = code.load('user')
        assert user.one == 1 and user.u.ONE == 1 and user.o.scaled(2, 3) == 6
        assert not hasattr(code.load('util', 1), 'ONE')

    def test_new_content_of_an_import_is_new_content(self, tmp_path):
        code = CodeStore(tmp_path / 'code')
        code.set('util', UTIL)
        assert code.set('shift', SHIFT) == 1
        code.set('util', UTIL + '\nONE = 1\n')
        assert code.set('shift', SHIFT) == 2
        assert 'project.util.v1' in code.get('shift', 1)

    @pytest.mark.parametrize('line, message', [
        ('import project.util', 'Cannot tell the version'),
        ('import project', 'Cannot tell the version'),
        ('from project import *', 'does not name code'),
        ('from project.user import f', 'imports itself'),
    ])
    def test_refused_imports(self, tmp_path, line, message):
        code = CodeStore(tmp_path / 'code')
        code.set('util', UTIL)
        with pytest.raises(ValueError, match=message):
            code.set('user', line + '\n')
        with pytest.raises(KeyError, match='no code named'):
            code.set('user', 'from project.nothing import f\n')

    def test_a_version_next_to_a_name_is_refused(self, tmp_path):
        code = CodeStore(tmp_path / 'code')
        code.set('util', UTIL)
        with pytest.raises(ValueError, match='mixes versions'):
            code.set('user', 'from project.util import v1, scaled\n')

    def test_code_that_cannot_be_compiled(self, tmp_path):
        code = CodeStore(tmp_path / 'code')
        with pytest.raises(ValueError, match='not valid Python'):
            code.set('util', 'x = 1\nreturn x\n')
        assert code.names() == []

    def test_a_script_named_project(self, tmp_path):
        script = '''
from mllabs import CodeStore
print(__name__)
store = CodeStore('code')
store.set('util', 'ONE = 1\\n')
print(store.load('util').ONE)
'''
        (tmp_path / 'project.py').write_text(script)
        assert _run_python(tmp_path, script) == ['__main__', '1']

    def test_a_package_named_project_without_project_code(self, tmp_path):
        (tmp_path / 'project.py').write_text('ONE = 1\n')
        assert _run_python(tmp_path, '''
from mllabs import CodeStore
store = CodeStore('code')
import project
print(project.ONE)
''') == ['1']

    def test_remove_version(self, tmp_path):
        code = CodeStore(tmp_path / 'code')
        code.set('util', UTIL)
        code.set('shift', SHIFT)
        with pytest.raises(ValueError, match='latest'):
            code.remove_version('util', 1)
        code.set('util', UTIL + '\n')
        with pytest.raises(ValueError, match='imported by shift/v1'):
            code.remove_version('util', 1)
        code.set('shift', SHIFT)
        code.remove_version('shift', 1)
        code.remove_version('util', 1)
        assert code.versions('util') == [2]


class TestDefinitions:

    def test_nodes_and_groups_are_pinned(self, prj):
        assert prj.pipeline.nodes['shift'].processor is None
        assert prj.pipeline.grps['pre'].processor == 'project.shift.v1.Shift'
        prj.pipeline.set_node('own', 'pre', processor='project.shift.Shift', params={
            'by': {'__callable__': 'project.util.scaled'}, 'text': 'project.util.scaled'})
        node = prj.pipeline.nodes['own']
        assert node.processor == 'project.shift.v1.Shift'
        assert node.params == {'by': {'__callable__': 'project.util.v1.scaled'},
                               'text': 'project.util.scaled'}

    def test_unknown_code(self, prj):
        with pytest.raises(KeyError, match="no code named 'nope'"):
            prj.pipeline.set_node('x', 'pre', processor='project.nope.X')
        with pytest.raises(KeyError, match='no version 9'):
            prj.set_trial(Trial('x', 'project.model.v9.Tree', EDGES))

    @pytest.mark.parametrize('name', ['project.shift', 'project.Shift.Shift',
                                      'project.shift.Shift.Inner', 'project.shift.v1'])
    def test_names_of_no_class(self, prj, name):
        with pytest.raises(ValueError, match='does not name a class or function'):
            prj.pipeline.set_grp('new', processor=name, method='transform')
        with pytest.raises(ValueError, match='does not name a class or function'):
            prj.set_trial(Trial('new', 'project.model.Tree', EDGES,
                                params={'f': {'__callable__': name}}))

    def test_trials_by_processor(self, prj):
        prj.set_trial(_trial())
        prj.code.set('model', MODEL + '\n')
        prj.set_trial(_trial('t2'))
        prj.set_trial(Trial('other', 'project.shift.Shift', EDGES))

        def named(processor):
            return [t.name for t in prj.trials.list_trials(processor=processor)]

        assert named('project.model.Tree') == ['t1', 't2']
        assert named('project.model.v1.Tree') == ['t1']
        assert named('project.model.Other') == []

    def test_new_code_rebuilds_the_node(self, prj):
        prj.build('cv')
        before = prj.experimenters['cv'].get_objs('shift')
        _define(prj)
        assert prj.publish_pipeline(dry_run=True)['experimenters']['cv'] is not None
        assert prj.stale_nodes()['experimenters'] == {'cv': []}
        prj.code.set('shift', SHIFT.replace('by=2', 'by=3'))
        assert prj.stale_nodes()['experimenters'] == {'cv': []}
        _define(prj)
        assert prj.stale_nodes()['experimenters'] == {'cv': ['shift']}
        prj.publish_pipeline()
        prj.build('cv')
        after = prj.experimenters['cv'].get_objs('shift')
        assert type(before[0].obj).__module__ == 'project.shift.v1'
        assert type(after[0].obj).__module__ == 'project.shift.v2'

    def test_a_finished_trial_keeps_its_code(self, prj):
        prj.set_trial(_trial())
        prj.build('cv')
        prj.exp('cv', ['t1'])
        assert prj.set_trial(_trial()) is None
        prj.code.set('model', MODEL + '\n\nTWO = 2\n')
        with pytest.raises(ValueError, match='cannot be redefined'):
            prj.set_trial(_trial())
        prj.set_trial(_trial('t2'))
        assert prj.trials.get_by_name('t1').processor == 'project.model.v1.Tree'
        assert prj.trials.get_by_name('t2').processor == 'project.model.v2.Tree'

    def test_a_connector_without_version_matches_every_version(self, prj):
        def spec(processor):
            return ProcessorSpec('t', processor, {}, 'predict', None, {})

        every = Connector(processor='project.model.Tree')
        one = Connector(processor='project.model.v1.Tree')
        assert every.match(spec('project.model.v1.Tree'))
        assert every.match(spec('project.model.v2.Tree'))
        assert not every.match(spec('project.model.v1.Forest'))
        assert not every.match(spec('project.other.v1.Tree'))
        assert one.match(spec('project.model.v1.Tree'))
        assert not one.match(spec('project.model.v2.Tree'))
        prj.set_collector('cv', 'trees', 'mllabs.OutputCollector', {
            '__ref__': 'mllabs.Connector', '__params__': {'processor': 'project.model.Tree'}},
            params={'output_var': None})
        assert prj.get_collector('cv', 'trees').connector.processor == 'project.model.Tree'

    def test_trial_groups(self, prj):
        prj.set_trial_grp('trees', processor='project.model.Tree', method='predict', edges=EDGES)
        prj.set_trial(Trial('t1', grp='trees'))
        assert prj.trials.get_by_name('t1').processor == 'project.model.v1.Tree'
        assert prj.set_trial_grp('trees', processor='project.model.Tree', method='predict',
                                 edges=EDGES) is None


class TestRun:

    @pytest.mark.parametrize('n_jobs', [1, 2])
    def test_build_exp_and_collect(self, prj, n_jobs):
        prj.set_trials([_trial('t1'), _trial('t2')])
        prj.build('cv', n_jobs=n_jobs)
        prj.exp('cv', ['t1', 't2'], n_jobs=n_jobs)
        assert prj.error_trials() == [] and prj.collect_errors() == []
        assert prj.uncollected_trials() == {'cv': {'hits': []}}
        assert type(prj.get_collector('cv', 'hits')).__module__ == 'project.metric.v1'

    def test_splitter(self, prj):
        prj.code.set('split', SPLIT)
        prj.set_experimenter('own', 'train', sp=prj.code.load('split').MySplit(2, random_state=0))
        uses = {(u['kind'], u['name']) for u in prj.code_uses('split')}
        assert uses == {('experimenter', 'own')}

    def test_reopening_in_a_new_process_after_a_move(self, prj, tmp_path):
        prj.code.set('split', SPLIT)
        prj.set_experimenter('own', 'train', sp=prj.code.load('split').MySplit(2, random_state=0))
        prj.set_trial(_trial())
        prj.build('cv')
        prj.exp('cv', ['t1'])
        shutil.move(tmp_path / 'prj', tmp_path / 'moved')
        out = _run_python(tmp_path, '''
import sys
from mllabs import Project
if __name__ == '__main__':
    prj = Project(sys.argv[1])
    e = prj.experimenters['cv']
    print(type(e.get_objs('shift')[0].obj).__module__)
    print(type(prj.experimenters['own'].sp).__module__)
    prj.set_trial(prj.trials.get_by_name('t1').chain('t2'))
    prj.exp('cv', ['t2'], n_jobs=2)
    print(prj.error_trials() + prj.collect_errors(), prj.uncollected_trials('cv'))
''', tmp_path / 'moved')
        assert 'project.shift.v1' in out and 'project.split.v1' in out
        assert "[] {'cv': {'hits': []}}" in out

    def test_without_a_project(self, prj, tmp_path):
        prj.build('cv')
        prj.set_trainer('final', 'train')
        out = _run_python(tmp_path, '''
import sys
from mllabs import CodeStore, DataStore, Experimenter, Predictor, Trainer
root = sys.argv[1]
data = DataStore(root + '/data')
try:
    Experimenter.load_experimenter(root + '/exp/cv', data)
except ModuleNotFoundError as e:
    print(e)
code = CodeStore(root + '/code')
e = Experimenter.load_experimenter(root + '/exp/cv', data, code=code)
print(type(e.get_objs('shift')[0].obj).__module__)
t = Trainer.load_trainer(root + '/trainers/final', data, code=code)
t.train([Predictor('p', 'project.model.Tree', {'X': 'shift:(*)', 'y': '{target}'})])
print(t.predictors[0].processor, t.predictor_status('p'))
''', tmp_path / 'prj')
        assert 'Open its Project, or give code=CodeStore' in out[0]
        assert 'project.shift.v1' in out
        assert out[-1] == 'project.model.v1.Tree trained'


class TestTwoProjects:

    def test_different_code_under_one_name_is_an_error(self, tmp_path):
        a, b = CodeStore(tmp_path / 'a'), CodeStore(tmp_path / 'b')
        a.set('util', UTIL)
        a.set('shift', SHIFT)
        shift = a.load('shift').Shift()
        b.set('util', UTIL)
        b.set('shift', SHIFT)
        assert b.load('shift') is a.load('shift')
        b.set('util', UTIL + '\nONE = 1\n')
        assert a.load('util', 1) is b.load('util', 1)
        b.set('shift', SHIFT + '\n')
        a.set('shift', SHIFT + '\n\n')
        for store in (a, b):
            with pytest.raises(ImportError, match='different code in projects'):
                store.load('shift', 2)
        assert type(pickle.loads(pickle.dumps(shift))) is type(shift)

    def test_code_that_imports_different_code(self, tmp_path):
        a, b = CodeStore(tmp_path / 'a'), CodeStore(tmp_path / 'b')
        a.set('util', UTIL)
        a.set('shift', SHIFT)
        a.load('shift')
        b.set('util', UTIL.replace('*', '+'))
        b.set('shift', SHIFT)
        for name in ('util', 'shift'):
            with pytest.raises(ImportError, match='different code in projects'):
                a.load(name)

    def test_a_closed_project_is_not_in_the_way(self, tmp_path):
        a = CodeStore(tmp_path / 'a')
        a.set('util', UTIL)
        assert a.load('util').scaled(2, 3) == 6
        del a
        gc.collect()
        b = CodeStore(tmp_path / 'b')
        b.set('util', UTIL.replace('*', '+'))
        assert b.load('util').scaled(2, 3) == 5

    def test_a_project_made_again_in_its_folder(self, tmp_path):
        a = CodeStore(tmp_path / 'a')
        a.set('util', UTIL)
        a.load('util')
        shutil.rmtree(tmp_path / 'a')
        b = CodeStore(tmp_path / 'a')
        b.set('util', UTIL.replace('*', '+'))
        assert b.load('util').scaled(2, 3) == 5


class TestInferencer:

    def test_it_carries_its_code(self, prj, tmp_path, data):
        prj.set_trainer('final', 'train')
        prj.train('final', [Predictor('p', 'project.model.Tree', EDGES, params={'random_state': 0})])
        inf = prj.trainers['final'].to_inferencer()
        assert sorted(inf.code.files) == [('model', 1), ('shift', 1), ('util', 1)]
        inf.save(tmp_path / 'inf')
        data.to_pickle(tmp_path / 'data.pkl')
        shutil.move(tmp_path / 'prj', tmp_path / 'away')
        out = _run_python(tmp_path, '''
import pickle
import pandas as pd
from mllabs import Inferencer
inf = Inferencer.load('inf')
data = pd.read_pickle('data.pkl').drop(columns='target')
first = inf.process(data)
again = pickle.loads(pickle.dumps(inf)).process(data)
inf.save('inf2')
assert first.equals(again) and first.equals(Inferencer.load('inf2').process(data))
first.to_pickle('out.pkl')
''')
        assert out == []
        assert pd.read_pickle(tmp_path / 'out.pkl').equals(inf.process(data.drop(columns='target')))

    def test_a_string_that_looks_like_project_code(self, prj):
        prj.code.set('model', MODEL.replace('    pass', '''
    def __init__(self, log_dir=None):
        super().__init__()
        self.log_dir = log_dir
'''))
        prj.set_trainer('final', 'train')
        prj.train('final', [Predictor('p', 'project.model.Tree', EDGES,
                                      params={'log_dir': 'logs/myproject.util.v7'})])
        inf = prj.trainers['final'].to_inferencer()
        assert sorted(inf.code.files) == [('model', 2), ('shift', 1), ('util', 1)]
        assert {u['kind'] for u in prj.code_uses('util')} == {'code'}

    def test_nothing_to_carry(self, tmp_path, data):
        prj = Project(tmp_path / 'plain')
        prj.datasets.set('train', data)
        prj.set_trainer('final', 'train')
        prj.train('final', [Predictor('p', 'sklearn.tree.DecisionTreeClassifier',
                                      {'X': '{f1}', 'y': '{target}'})])
        assert prj.trainers['final'].to_inferencer().code is None


class TestProbes:

    def test_the_record_keeps_the_version(self, prj):
        def scale(prj, by):
            from project.util import scaled
            return {'x': scaled(2, by)}

        first = prj.probes.run('scale', scale, by=3)
        assert first['x'] == 6
        assert 'from project.util.v1 import scaled' in first.code
        prj.code.set('util', UTIL.replace('*', '+'))
        assert prj.probes.run('scale', by=3)['x'] == 6
        assert prj.probes.run('scale', scale, by=3)['x'] == 5

    @pytest.mark.parametrize('call', ["prj.code.load('util')", "prj.code.load('util', None)",
                                      "prj.code.load(name='util')"])
    def test_loading_without_a_version_is_refused(self, prj, call):
        with pytest.raises(ValueError, match='from project import util'):
            prj.probes.run('scale', f'def scale(prj):\n    return {call}.scaled(2, 3)\n')
        assert prj.probes.names() == []

    @pytest.mark.parametrize('call', ["prj.code.load('util', 1)",
                                      "prj.code.load('util', version=1)"])
    def test_loading_a_version_is_a_use(self, prj, call):
        probe = prj.probes.run('scale', f'def scale(prj):\n    return {call}.scaled(2, 3)\n')
        assert probe['result'] == 6
        assert ('probe', ('scale', 1)) in {(u['kind'], u['name']) for u in prj.code_uses('util', 1)}


class TestUses:

    def test_where_code_is_used(self, prj):
        prj.set_trial_grp('trees', processor='project.model.Tree')
        prj.set_trial(_trial())
        prj.set_trainer('final', 'train')
        prj.train('final', [Predictor('p', 'project.model.Tree', EDGES)])

        def uses(name):
            return {(u['kind'], u['name']) for u in prj.code_uses(name)}

        assert uses('model') == {('trial_grp', 'trees'), ('trial', 't1'),
                                 ('predictor', ('final', 'p'))}
        assert uses('shift') == {('grp', 'pre'), ('pipeline', 1), ('experimenter', 'cv'),
                                 ('trainer', 'final')}
        assert uses('metric') == {('collector', ('cv', 'hits'))}
        assert uses('util') == {('code', ('shift', 1))}
        prj.code.set('model', MODEL + '\n')
        assert {u['latest'] for u in prj.code_uses('model')} == {False}
        assert prj.code_uses('model', 2) == []
        with pytest.raises(KeyError):
            prj.code_uses('nope')

    def test_asking_does_not_bring_back_a_deleted_folder(self, prj):
        prj.set_trainer('final', 'train')
        folders = [prj.exp_path('cv'), prj.trainer_path('final')]
        for folder in folders:
            shutil.rmtree(folder)
        assert {u['kind'] for u in prj.code_uses()} == {'grp', 'pipeline', 'code'}
        assert prj.data_bindings() == {}
        assert not any(folder.exists() for folder in folders)

    def test_a_used_version_cannot_be_removed(self, prj):
        prj.set_trial(_trial())
        prj.code.set('model', MODEL + '\n')
        with pytest.raises(ValueError, match="used by trial 't1'"):
            prj.remove_code_version('model', 1)
        prj.remove_trial('t1')
        prj.remove_code_version('model', 1)
        assert prj.code.versions('model') == [2]

    def test_update_code(self, prj):
        prj.set_trial_grp('trees', processor='project.model.Tree', method='predict', edges=EDGES)
        prj.set_trial(Trial('t1', grp='trees'))
        prj.pipeline.set_node('own', 'pre', processor='project.shift.Shift', desc='kept')
        assert prj.update_code() == {'grps': [], 'nodes': [], 'trial_grps': []}
        prj.code.set('shift', SHIFT + '\n')
        prj.code.set('model', MODEL + '\n')
        moves = {'grps': ['pre'], 'nodes': ['own'], 'trial_grps': ['trees']}
        assert prj.update_code(dry_run=True) == moves
        assert prj.pipeline.grps['pre'].processor == 'project.shift.v1.Shift'
        assert prj.update_code('model') == {'grps': [], 'nodes': [], 'trial_grps': ['trees']}
        assert prj.update_code() == {**moves, 'trial_grps': []}
        own = prj.pipeline.nodes['own']
        assert (own.processor, own.desc) == ('project.shift.v2.Shift', 'kept')
        assert prj.trials.get_grp('trees').processor == 'project.model.v2.Tree'
        assert prj.trials.get_by_name('t1').processor == 'project.model.v1.Tree'
        with pytest.raises(KeyError):
            prj.update_code('nope')
