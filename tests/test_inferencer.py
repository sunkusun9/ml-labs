import json
import pickle as pkl

import pytest
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import KFold

from mllabs._pipeline import PipelineBuilder
from mllabs._trainer import Trainer
from mllabs._inferencer import Inferencer
from mllabs import Predictor, DataStore
from mllabs._cache import DataCache
from mllabs._data_wrapper import unwrap, wrap
from mllabs._serialize import _ref_to_obj


DT = 'sklearn.tree.DecisionTreeClassifier'
DT_EDGES = {'X': 'scaler:(*)', 'y': '{target}'}


def _make_trainer(pipeline, name, data, path, splitter=None):
    ds = DataStore(path.parent / '__data')
    ds.set('train', data)
    return Trainer(path, name, ds, 'train',
                   splitter=splitter, splitter_params={}, cache=DataCache())


def _dt(name='dt', method='predict'):
    return Predictor(name, DT, DT_EDGES, method=method,
                     params={'max_depth': 3, 'random_state': 42})


@pytest.fixture
def sample_data():
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        'f1': np.random.randn(n),
        'f2': np.random.randn(n),
        'f3': np.random.randn(n),
        'target': np.random.randint(0, 2, n),
    })


@pytest.fixture
def pipeline(tmp_path):
    """Nodes only — the predicting end is a Predictor, outside the Pipeline."""
    p = PipelineBuilder(path=tmp_path / 'pipeline')
    p.set_datasource({'f1': 'numerical', 'f2': 'numerical', 'f3': 'numerical', 'target': 'binary'})
    p.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
              method='transform', edges={'X': '{f1, f2, f3}'})
    p.set_node('scaler', grp='scale')
    return p


@pytest.fixture
def trained_trainer(tmp_path, pipeline, sample_data):
    trainer = _make_trainer(pipeline, 't1', sample_data, tmp_path / 'trainer_t1',
                            splitter=KFold(n_splits=2, shuffle=True, random_state=0))
    trainer.set_pipeline(pipeline.build())
    trainer.train([_dt()])
    return trainer


class TestToInferencer:
    def test_basic_creation(self, trained_trainer):
        inf = trained_trainer.to_inferencer()
        assert isinstance(inf, Inferencer)
        assert inf.n_splits == trained_trainer.get_n_splits()
        assert inf.selected_nodes == trained_trainer.selected_nodes
        assert inf.selected_predictors == trained_trainer.predictor_names()

    def test_node_objs_are_processor_lists(self, trained_trainer):
        inf = trained_trainer.to_inferencer()
        for name, objs in inf.node_objs.items():
            assert isinstance(objs, list)
            assert len(objs) == inf.n_splits
            assert hasattr(objs[0], 'process')

    def test_carries_specs_not_a_pipeline(self, trained_trainer):
        """Only ``edges`` is needed at serve time, so an Inferencer holds
        ProcessorSpecs for both kinds rather than a whole Pipeline."""
        inf = trained_trainer.to_inferencer()
        assert set(inf.node_specs) == {'scaler', 'dt'}
        assert inf.node_specs['dt'].edges == DT_EDGES
        assert not hasattr(inf, 'pipeline')

    def test_not_trained_raises(self, tmp_path, pipeline, sample_data):
        trainer = _make_trainer(pipeline, 't_no_train', sample_data, tmp_path / 'trainer_t_no_train')
        trainer.set_pipeline(pipeline.build())
        # Registered but never trained — train() is the only path that does
        # both, so the definition goes in directly.
        trainer.predictor_defs.register_all([_dt()])
        with pytest.raises(RuntimeError, match="not built"):
            trainer.to_inferencer()

    def test_v_stored(self, trained_trainer):
        inf = trained_trainer.to_inferencer(v='0')
        assert inf.v == '0'

    def test_trainer_spec_stamped(self, trained_trainer):
        spec = trained_trainer.to_inferencer().trainer_spec
        assert spec['name'] == 't1'
        assert spec['pipeline_version'] == trained_trainer.pipeline_version
        assert spec['n_splits'] == trained_trainer.get_n_splits()
        assert _ref_to_obj(spec['splitter']) is KFold
        assert spec['splitter_params'] == {}

    def test_trainer_spec_is_json_serializable(self, trained_trainer):
        """Strings and primitives only — a deployed pickle says where it came
        from without carrying a Trainer or a splitter object."""
        spec = trained_trainer.to_inferencer().trainer_spec
        assert json.loads(json.dumps(spec)) == spec

    def test_trainer_spec_without_splitter(self, tmp_path, pipeline, sample_data):
        trainer = _make_trainer(pipeline, 't_full', sample_data, tmp_path / 'trainer_t_full')
        trainer.set_pipeline(pipeline.build())
        trainer.train([_dt()])
        spec = trainer.to_inferencer().trainer_spec
        assert spec['splitter'] is None
        assert spec['n_splits'] == 1


class TestProcess:
    def test_mean_agg(self, trained_trainer, sample_data):
        inf = trained_trainer.to_inferencer()
        result = inf.process(sample_data, agg='mean')
        assert result.shape[0] == len(sample_data)

    def test_mode_agg(self, trained_trainer, sample_data):
        inf = trained_trainer.to_inferencer()
        result = inf.process(sample_data, agg='mode')
        assert result.shape[0] == len(sample_data)

    def test_callable_agg(self, trained_trainer, sample_data):
        inf = trained_trainer.to_inferencer()
        result = inf.process(sample_data, agg=lambda results: results[0])
        assert result.shape[0] == len(sample_data)

    def test_none_agg(self, trained_trainer, sample_data):
        inf = trained_trainer.to_inferencer()
        results = inf.process(sample_data, agg=None)
        assert isinstance(results, list)
        assert len(results) == inf.n_splits

    def test_v_parameter(self, tmp_path, pipeline, sample_data):
        trainer = _make_trainer(pipeline, 't_proba', sample_data, tmp_path / 'trainer_t_proba')
        trainer.set_pipeline(pipeline.build())
        trainer.train([_dt('dt_proba', method='predict_proba')])
        inf = trainer.to_inferencer(v='-1:')
        result = inf.process(sample_data)
        assert result.shape[1] == 1

    def test_single_split(self, tmp_path, pipeline, sample_data):
        trainer = _make_trainer(pipeline, 't_nosplit', sample_data,
                                tmp_path / 'trainer_nosplit', splitter=None)
        trainer.set_pipeline(pipeline.build())
        trainer.train([_dt()])
        inf = trainer.to_inferencer()
        result = inf.process(sample_data)
        assert result.shape[0] == len(sample_data)

    def test_unknown_agg_raises(self, trained_trainer, sample_data):
        inf = trained_trainer.to_inferencer()
        with pytest.raises(ValueError, match="Unknown agg"):
            inf.process(sample_data, agg='unknown')

    def test_unknown_predictor_names_what_exists(self, trained_trainer, sample_data):
        inf = trained_trainer.to_inferencer()
        with pytest.raises(ValueError, match=r"Unknown Predictor\(s\): \['nope'\]; this Inferencer has"):
            inf.process(sample_data, nodes='nope')


    def test_x_less_node_matches_the_trainer(self, tmp_path, pipeline, sample_data):
        data = sample_data.assign(cat=np.where(sample_data['f1'] > 0, 'a', 'b'))
        pipeline.set_grp('label', processor='sklearn.preprocessing.LabelEncoder',
                         method='transform', edges={'y': '{cat}'})
        pipeline.set_node('le', grp='label')
        trainer = _make_trainer(pipeline, 't_le', data, tmp_path / 'trainer_t_le',
                                splitter=KFold(n_splits=2, shuffle=True, random_state=0))
        trainer.set_pipeline(pipeline.build())
        trainer.train([Predictor('dt_le', DT, {'X': 'scaler:(*) + le:(*)', 'y': '{target}'},
                                 params={'random_state': 42})])

        new_data = data.drop(columns='target')
        expected = [unwrap(o) for o in trainer.process(new_data)]
        result = trainer.to_inferencer().process(new_data, agg=None)
        assert len(result) == len(expected) == 2
        for a, b in zip(result, expected):
            pd.testing.assert_frame_equal(a, b)


class TestBlends:
    @pytest.fixture
    def trainer(self, tmp_path, pipeline, sample_data):
        trainer = _make_trainer(pipeline, 't_blend', sample_data, tmp_path / 'trainer_blend',
                                splitter=KFold(n_splits=2, shuffle=True, random_state=0))
        trainer.set_pipeline(pipeline.build())
        trainer.train([
            Predictor(f'p{d}', DT, DT_EDGES, method='predict_proba',
                      params={'max_depth': d, 'random_state': 0}) for d in (1, 2, 3)
        ] + [
            _dt('labels'),
            Predictor('reg', 'sklearn.tree.DecisionTreeRegressor', DT_EDGES, method='predict',
                      params={'max_depth': 2, 'random_state': 0}),
        ])
        return trainer

    def test_weighted_means_of_predictors(self, trainer, sample_data):
        inf = trainer.to_inferencer()
        p1, p2, p3 = (inf.process(sample_data, nodes=n).to_numpy() for n in ('p1', 'p2', 'p3'))
        result = inf.process(sample_data, blends={'even': ['p3', 'p1'], 'own': {'p1': 1, 'p2': 3},
                                                  'one': 'p3'})
        assert list(result.columns) == ['even__target_0', 'even__target_1', 'own__target_0',
                                        'own__target_1', 'one__target_0', 'one__target_1']
        np.testing.assert_allclose(
            result, np.hstack([(p1 + p3) / 2, (p1 + 3 * p2) / 4, p3]))
        assert result.index.equals(sample_data.index)

    def test_each_split_is_blended_before_agg(self, trainer, sample_data):
        inf = trainer.to_inferencer(v='-1:')
        parts = [inf.process(sample_data, agg=None, nodes=n) for n in ('p1', 'p2')]
        result = inf.process(sample_data, agg=None, blends={'b': ['p1', 'p2']})
        assert len(result) == 2 and list(result[0].columns) == ['b__target_1']
        for r, a, b in zip(result, *parts):
            np.testing.assert_allclose(r, (a.to_numpy() + b.to_numpy()) / 2)

    def test_regression_predictions_have_a_mean(self, trainer, sample_data):
        inf = trainer.to_inferencer()
        assert list(inf.process(sample_data, blends={'b': 'reg'}).columns) == ['b__target']

    @pytest.mark.parametrize('blends, match', [
        ({}, 'blends is empty'),
        ({'b': []}, "blend 'b' is empty"),
        ({'b': ['p1', 'p1']}, 'twice'),
        ({'b': {'p1': 0}}, 'more than 0'),
        ({'b': ['p1', 'nope']}, r"Unknown Predictor\(s\): \['nope'\]"),
        ({'b': ['p1', 'reg']}, 'differ in their output columns'),
        ({'b': ['labels', 'p1']}, r"\['labels'\] give class labels"),
    ])
    def test_refused(self, trainer, sample_data, blends, match):
        with pytest.raises(ValueError, match=match):
            trainer.to_inferencer().process(sample_data, blends=blends)

    def test_nodes_and_blends_are_exclusive(self, trainer, sample_data):
        with pytest.raises(ValueError, match='either nodes or blends'):
            trainer.to_inferencer().process(sample_data, nodes='p1', blends={'b': 'p1'})

    @pytest.mark.parametrize('kind', ['polars', 'numpy'])
    def test_other_data_libraries(self, tmp_path, sample_data, kind):
        if kind == 'polars':
            data = pytest.importorskip('polars').from_pandas(sample_data)
            edges = {'X': '{f1, f2, f3}', 'y': '{target}'}
        else:
            data = sample_data.to_numpy()
            edges = {'X': ':3', 'y': '3:'}
        trainer = _make_trainer(None, 't', data, tmp_path / 'trainer_other')
        trainer.train([Predictor(f'p{d}', DT, edges, method='predict_proba',
                                 params={'max_depth': d, 'random_state': 0}) for d in (1, 2)])
        inf = trainer.to_inferencer()
        p1, p2 = (np.asarray(inf.process(data, nodes=n)) for n in ('p1', 'p2'))
        result = inf.process(data, blends={'b': ['p1', 'p2']})
        assert type(result) is type(data)
        np.testing.assert_allclose(np.asarray(result), (p1 + p2) / 2)


class TestSaveLoad:
    def test_save_load_roundtrip(self, trained_trainer, tmp_path):
        inf = trained_trainer.to_inferencer()
        save_path = tmp_path / 'inferencer'
        inf.save(save_path)

        loaded = Inferencer.load(save_path)
        assert loaded.n_splits == inf.n_splits
        assert loaded.selected_nodes == inf.selected_nodes
        assert loaded.selected_predictors == inf.selected_predictors
        assert set(loaded.node_objs.keys()) == set(inf.node_objs.keys())

    def test_loaded_process_matches(self, trained_trainer, sample_data, tmp_path):
        inf = trained_trainer.to_inferencer()
        save_path = tmp_path / 'inferencer'
        inf.save(save_path)

        loaded = Inferencer.load(save_path)
        original = inf.process(sample_data, agg=None)
        loaded_result = loaded.process(sample_data, agg=None)

        assert len(original) == len(loaded_result)
        for orig, load in zip(original, loaded_result):
            np.testing.assert_array_equal(unwrap(orig), unwrap(load))

    def test_save_creates_file(self, trained_trainer, tmp_path):
        inf = trained_trainer.to_inferencer()
        save_path = tmp_path / 'inferencer'
        inf.save(save_path)
        assert (save_path / '__inferencer.pkl').exists()

    def test_save_load_with_v(self, trained_trainer, tmp_path):
        inf = trained_trainer.to_inferencer(v='0')
        save_path = tmp_path / 'inferencer_v'
        inf.save(save_path)

        loaded = Inferencer.load(save_path)
        assert loaded.v == '0'

    def test_save_load_with_trainer_spec(self, trained_trainer, tmp_path):
        inf = trained_trainer.to_inferencer()
        save_path = tmp_path / 'inferencer_spec'
        inf.save(save_path)

        loaded = Inferencer.load(save_path)
        assert loaded.trainer_spec == inf.trainer_spec

    def test_load_without_trainer_spec(self, trained_trainer, tmp_path):
        """Pickles written before provenance existed still load."""
        inf = trained_trainer.to_inferencer()
        save_path = tmp_path / 'inferencer_old'
        inf.save(save_path)
        with open(save_path / '__inferencer.pkl', 'rb') as f:
            save_data = pkl.load(f)
        del save_data['trainer_spec']
        with open(save_path / '__inferencer.pkl', 'wb') as f:
            pkl.dump(save_data, f)

        assert Inferencer.load(save_path).trainer_spec is None
