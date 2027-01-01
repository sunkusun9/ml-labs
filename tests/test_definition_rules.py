"""What a group, a node, a Trial name and an edge may say, and what it then means."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from mllabs import Experimenter, PipelineBuilder, Predictor, Project, Trainer, Trial
from mllabs._data_wrapper import unwrap
from mllabs._edge_dsl import parse, unparse

SCALER = 'sklearn.preprocessing.StandardScaler'
LR = 'sklearn.linear_model.LogisticRegression'


@pytest.fixture
def p(tmp_path):
    p = PipelineBuilder(tmp_path / 'pipeline')
    p.set_grp('g', processor=SCALER, method='transform', edges={'X': '{a, b}'}, desc='group')
    p.set_node('std', 'g', desc='node')
    return p


@pytest.fixture
def prj(tmp_path):
    rng = np.random.default_rng(0)
    prj = Project(tmp_path / 'prj')
    prj.datasets.set('d', pd.DataFrame({
        'a': rng.normal(size=60), 'b': rng.normal(size=60), 'y': [0, 1] * 30}))
    prj.pipeline.set_datasource({'a': 'numerical', 'b': 'numerical', 'y': 'binary'}, ['y'])
    prj.pipeline.set_grp('g', processor=SCALER, method='transform', edges={'X': '{a, b}'})
    prj.pipeline.set_node('std', 'g')
    return prj


def _exp(prj):
    prj.pipeline.build()
    e = prj.set_experimenter('e', 'd', sp=KFold(3))
    e.build()
    return e


class TestGroupKeepsItsNodesWhole:
    @pytest.mark.parametrize('kwargs, field', [
        ({'params': {'with_std': False}}, 'processor'),
        ({'processor': SCALER, 'edges': {'X': '{a}'}}, 'method'),
        ({'processor': SCALER, 'method': 'transform'}, 'edges'),
    ])
    def test_a_node_left_without(self, p, kwargs, field):
        with pytest.raises(ValueError, match=f"'std'.*{field}"):
            p.set_grp('g', **kwargs)
        assert p.get_node_spec('std').edges == {'X': '{a, b}'}

    def test_through_the_parent(self, p):
        p.set_grp('sub', parent='g')
        p.set_node('n', 'sub')
        with pytest.raises(ValueError, match='edges'):
            p.set_grp('sub', processor=SCALER, method='transform')

    def test_a_node_with_its_own_values_is_fine(self, p):
        p.set_node('std', 'g', processor=SCALER, method='transform', edges={'X': '{a}'})
        assert p.set_grp('g', params={'with_std': False})['result'] == 'update'


class TestNames:
    @pytest.mark.parametrize('name', ['', '.', '..', ' ', 'my-node', '1st', 'a b', 'a.b', '스케일', None, 3])
    def test_node_names_are_what_edges_can_name(self, p, name):
        with pytest.raises(ValueError, match='node name'):
            p.set_node(name, 'g')

    @pytest.mark.parametrize('name', ['a', '_x', 'Std_2'])
    def test_node_names_that_can(self, p, name):
        p.set_node(name, 'g')
        p.set_node('down', 'g', edges={'X': f'{name}:(*)'})
        assert p.nodes[name].output_edges == ['down']

    @pytest.mark.parametrize('name', ['', None, 3])
    def test_group_names(self, p, name):
        with pytest.raises(ValueError):
            p.set_grp(name)
        with pytest.raises(ValueError):
            p.rename_grp('g', name)

    @pytest.mark.parametrize('cls', [Trial, Predictor])
    @pytest.mark.parametrize('name', [
        '', '.', '..', 'a/b', 'a\\b', None, 'LGB', 'lgB', '1st', '_a', 'a-b', 'a b', '한글', 'a\n', 'a' * 101])
    def test_trial_and_predictor_names_refused(self, cls, name):
        with pytest.raises(ValueError, match=f'Invalid {cls.__name__} name'):
            cls(name, LR, {'X': '{a}', 'y': '{y}'})

    @pytest.mark.parametrize('cls', [Trial, Predictor])
    @pytest.mark.parametrize('name', ['a', 'lgb_12', 'a' * 100])
    def test_trial_and_predictor_names_accepted(self, cls, name):
        assert cls(name, LR, {'X': '{a}', 'y': '{y}'}).name == name

    def test_the_datasource_group_stays(self, p):
        with pytest.raises(ValueError, match='__datasource__'):
            p.rename_grp('__datasource__', 'other')
        with pytest.raises(ValueError, match='__datasource__'):
            p.remove_grp('__datasource__')
        assert '__datasource__' in p.grps


class TestExist:
    def test_unknown_mode(self, p):
        for call in (lambda: p.set_grp('g', processor=SCALER, exist='skp'),
                     lambda: p.set_grp('new', exist='skp'),
                     lambda: p.set_node('std', 'g', params={'with_std': False}, exist='skp'),
                     lambda: p.set_node('new', 'g', exist='skp')):
            with pytest.raises(ValueError, match="Unknown exist mode: 'skp'"):
                call()
        assert 'new' not in p.grps and p.nodes['std'].params == {}

    def test_the_same_definition_keeps_its_desc(self, p):
        p.set_grp('g', processor=SCALER, method='transform', edges={'X': '{a, b}'})
        p.set_node('std', 'g')
        assert (p.grps['g'].desc, p.nodes['std'].desc) == ('group', 'node')

    def test_a_new_desc_alone_is_stored(self, p):
        assert p.set_node('std', 'g', desc='other')['result'] == 'skip'
        assert p.nodes['std'].desc == 'other'


class TestSliceIsNoContinuation:
    def test_group_and_node(self, p):
        p.set_grp('h', processor=SCALER, method='transform', edges={'X': '{a}', 'y': '-1:'})
        p.set_node('n', 'h', edges={'X': '-2:-1'})
        assert p.get_node_spec('n').edges == {'X': '-2:-1', 'y': '-1:'}

    def test_taking_away_still_works(self, p):
        p.set_node('n', 'g', edges={'X': '- {a}'})
        assert p.get_node_spec('n').edges == {'X': '{a, b} - {a}'}


class TestAColumnIsTakenOnce:
    @pytest.mark.parametrize('edge, columns', [
        ('{a, b} + {b}', ['a', 'b']),
        ('{b, a, b}', ['b', 'a']),
        ('* - {y} + {a}', ['a', 'b']),
        ('std:(*) + std:(.*a)', ['std__a', 'std__b']),
        ('{a} + std:(.*a) + {a, b}', ['a', 'std__a', 'b']),
    ])
    def test_in_the_data(self, prj, edge, columns):
        e = _exp(prj)
        assert list(unwrap(e.get_train_data({'X': edge})['X']).columns) == columns

    def test_through_training_and_inference(self, prj):
        prj.pipeline.set_node('down', 'g', edges={'X': '+ {b}'})
        prj.pipeline.build()
        t = prj.set_trainer('t', 'd')
        t.train([Predictor('m', LR, {'X': 'down:(*) + down:(.*b)', 'y': '{y}'})])
        new = prj.datasets.get('d').drop(columns='y')
        assert t.get_status('m') == 'built'
        assert len(t.to_inferencer().process(new)) == len(new)
        assert t.to_inferencer().node_objs['m'][0].obj.n_features_in_ == 2


class TestBuild:
    def test_an_unknown_node(self, prj):
        e = _exp(prj)
        with pytest.raises(KeyError, match='stdd'):
            e.build(nodes=['std', 'stdd'])

    def test_order_follows_the_longest_path(self, p):
        p.set_node('c', 'g', edges={'X': 'std:(*)'})
        p.set_node('d', 'g', edges={'X': 'c:(*) + {a}'})
        p.set_node('first', 'g')
        p.set_node('last', 'g', edges={'X': 'd:(*) + std:(*) + first:(*)'})
        assert p.draft().topo_order() == ['std', 'first', 'c', 'd', 'last']


@pytest.mark.parametrize('text', ['* - ({a} + {b})', '{a} + ({b} & *)', 'n:(* - (A.* + {b}))', '* - {a} + {b}'])
def test_unparse_keeps_the_meaning(text):
    assert unparse(parse(text)) == text


BAD_NAMES = ['', '.', '..', 'a/b', 'CV', '1st', 'a-b', 'a b', '한글', 'a\n', 'a' * 101]


class TestNamesOfFolders:
    @pytest.mark.parametrize('name', BAD_NAMES)
    def test_refused_before_anything_is_written(self, prj, name):
        before = sorted(prj.path.rglob('*'))
        with pytest.raises(ValueError, match='Invalid Experimenter name'):
            prj.set_experimenter(name, 'd', sp=KFold(3))
        with pytest.raises(ValueError, match='Invalid Trainer name'):
            prj.set_trainer(name, 'd')
        with pytest.raises(ValueError, match='Invalid dataset name'):
            prj.datasets.set(name, pd.DataFrame({'a': [1]}))
        assert [p for p in sorted(prj.path.rglob('*')) if p.name not in ('exp', 'trainers')] == before

    @pytest.mark.parametrize('name', BAD_NAMES)
    def test_collector(self, prj, name):
        e = _exp(prj)
        with pytest.raises(ValueError, match='Invalid Collector name'):
            e.collectors.set_collector(name, 'mllabs.collector.StackingCollector', None,
                                       params={'output_var': '*'})
        assert e.collectors.names() == []

    def test_without_a_project(self, prj, tmp_path):
        for cls in (Experimenter, Trainer):
            with pytest.raises(ValueError, match=f'Invalid {cls.__name__} name'):
                cls(tmp_path / 'run', 'CV', prj.datasets, 'd')
        assert not (tmp_path / 'run').exists()
