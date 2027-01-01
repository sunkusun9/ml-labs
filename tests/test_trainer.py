import pytest
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import KFold

from mllabs._trainer import Trainer
from mllabs._pipeline import PipelineBuilder
from mllabs import Trial, Predictor, DataStore
from mllabs._cache import DataCache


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
    p = PipelineBuilder(path=tmp_path / 'pipeline')
    p.set_datasource({'f1': 'numerical', 'f2': 'numerical', 'f3': 'numerical', 'target': 'binary'})
    p.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
              method='transform', edges={'X': '{f1, f2, f3}'})
    p.set_node('scaler', grp='scale')
    return p


DT = 'sklearn.tree.DecisionTreeClassifier'
DT_EDGES = {'X': 'scaler:(*)', 'y': '{target}'}


def _dt(name='dt', params=None, method='predict'):
    return Predictor(name, DT, DT_EDGES, method=method,
                     params=params if params is not None else {'max_depth': 3, 'random_state': 42})


def _bad_dt(name='bad_dt'):
    """Predictor reading the 'bad_node' node, so that node gets selected/trained."""
    return Predictor(name, DT, {'X': 'bad_node:(*)', 'y': '{target}'})


def _predictors(*predictors):
    return list(predictors) or [_dt()]


@pytest.fixture
def sp_v():
    return KFold(n_splits=3, shuffle=True, random_state=42)


def _trainer_path(pipeline, name):
    return pipeline._store.db_path.parent / '__trainers' / name


def _ds(pipeline, sample_data):
    ds = DataStore(pipeline._store.db_path.parent / '__data')
    ds.set('train', sample_data)
    return ds


def _make_trainer(pipeline, sample_data, splitter, name='t1', path=None):
    if path is None:
        path = _trainer_path(pipeline, name)
    return Trainer(path, name, _ds(pipeline, sample_data), 'train',
                   splitter=splitter, splitter_params={}, cache=DataCache())


def _build_ids(trainer, name):
    """Per-split ``build_id`` for *name*, from whichever store holds it.

    History is per-store now, so a Predictor's rows live in
    ``predictor_store`` and a node's in ``node_store`` — the flow itself
    carries no history.
    """
    info = trainer._store_for(name).get_info(name)
    return [info[(fold.split_idx, 0)]['build_id'] for fold in trainer.train_folds]


def _add_bad_node(pipeline):
    pipeline.set_grp('bad', processor='mock.BadProcessor', method='transform',
                     edges={'X': '{f1}'})
    pipeline.set_node('bad_node', grp='bad')


class TestTrainerConstruction:
    def test_no_splitter(self, pipeline, sample_data):
        trainer = _make_trainer(pipeline, sample_data, None)
        assert trainer.splitter is None
        assert trainer.get_n_splits() == 1

    def test_binds_the_named_dataset(self, pipeline, sample_data):
        trainer = _make_trainer(pipeline, sample_data, None)
        assert (trainer.data_name, trainer.data_version) == ('train', 1)
        assert trainer.data.get_shape()[0] == len(sample_data)

    def test_splitter_params_read_the_bound_data(self, pipeline, sample_data, sp_v):
        trainer = Trainer(_trainer_path(pipeline, 'sp'), 'sp', _ds(pipeline, sample_data),
                          'train', splitter=sp_v, splitter_params={'y': 'target'},
                          cache=DataCache())
        assert trainer.get_n_splits() == sp_v.get_n_splits()

    def test_two_stores_at_separate_paths(self, pipeline, sample_data, sp_v):
        """Predictors get their own NodeStore — same class, own directory, so
        the two ``__node_hist.db`` files cannot collide."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        assert trainer.predictor_store.path == trainer.node_store.path / '__predictors'
        assert trainer.predictor_store.db_path != trainer.node_store.db_path


class TestSelection:
    def test_nodes_default_to_all_without_predictors(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        assert trainer.selected_nodes == ['scaler']
        assert trainer.predictor_names() == []

    def test_training_registers_the_predictors(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        assert trainer.predictor_names() == ['dt']

    def test_selection_collects_upstream_nodes(self, pipeline, sample_data, sp_v):
        pipeline.set_grp('extra', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1}'})
        pipeline.set_node('unused', grp='extra')
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        assert trainer.selected_nodes == ['scaler']   # 'unused' is not referenced
        assert trainer.get_status('unused') is None   # ...so it is never trained

    def test_predictors_filter_by_name(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train([_dt('b')])
        assert trainer.predictor_names() == ['b']

    def test_predictor_specs_carry_the_definition(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        spec = trainer.predictor_specs()['dt']
        assert spec.processor == DT
        assert spec.edges == DT_EDGES
        assert spec.params == {'max_depth': 3, 'random_state': 42}

    def test_train_rejects_a_trial(self, pipeline, sample_data, sp_v):
        """A Trial must be promoted explicitly, so the provenance it came
        from is recorded rather than guessed."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        with pytest.raises(TypeError, match='from_trial'):
            trainer.train([Trial('dt', DT, DT_EDGES)])

    def test_no_pipeline_is_nothing_to_train(self, pipeline, sample_data, sp_v):
        """The default is the empty Pipeline, so no nodes are selected and
        train() has nothing to do — not an error."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        assert trainer.pipeline.is_empty
        assert trainer.selected_nodes == []
        trainer.train()

    def test_no_pipeline_gives_an_empty_inferencer(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        inferencer = trainer.to_inferencer()
        assert inferencer.selected_nodes == []

    def test_set_pipeline_keeps_a_copy_and_the_pointer(self, pipeline, sample_data, sp_v):
        """The Trainer owns the Pipeline it trains against; the pointer stays
        in its own store as provenance."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        built = pipeline.build()
        trainer.set_pipeline(built)
        assert (trainer.path / 'pipeline.pkl').exists()
        assert trainer._store.fetch()['pipeline_version'] == built.version

    def test_it_refuses_a_draft(self, pipeline, sample_data, sp_v):
        """What a Trainer produces is what gets deployed, so it has to be able
        to say what it trained against — and a draft carries no number to say
        it with."""
        bare = PipelineBuilder()
        bare.set_datasource({'f1': 'numerical', 'f2': 'numerical',
                             'f3': 'numerical', 'target': 'binary'})
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        with pytest.raises(ValueError, match='draft'):
            trainer.set_pipeline(bare.draft())

    def test_an_older_version_is_fine(self, pipeline, sample_data, sp_v):
        """Nothing is demoted, so an older version is as adoptable as the
        newest — which is what training a Predictor evaluated against it needs."""
        first = pipeline.build()
        pipeline.set_node('scaler', grp='scale', edges={'X': '{f1}'}, exist='replace')
        latest = pipeline.build()
        assert latest.version != first.version
        assert pipeline._store.load_version(first.version).status == 'published'

        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline._store.load_version(first.version))
        assert trainer.pipeline_version == first.version

    def test_load_restores_the_pipeline_without_being_given_one(
            self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        built = pipeline.build()
        trainer.set_pipeline(built)
        trainer.train(_predictors())

        reopened = Trainer.load_trainer(trainer.path, _ds(pipeline, sample_data))
        assert reopened.pipeline is not None
        assert reopened.pipeline.get_node_names() == built.get_node_names()
        assert reopened.selected_nodes == trainer.selected_nodes

    def test_set_pipeline_resets_stale_nodes(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        assert trainer.get_status('scaler') == 'built'
        pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1, f2, f3}'},
                         params={'with_std': False})
        trainer.set_pipeline(pipeline.build())
        assert trainer.get_status('scaler') is None


class TestTrain:
    def test_train_basic(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        assert trainer.get_status('scaler') == 'built'
        assert trainer.get_status('dt') == 'built'

    def test_train_skips_built(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())

        before = {name: _build_ids(trainer, name) for name in ['scaler', 'dt']}
        trainer.train(_predictors())
        for name in ['scaler', 'dt']:
            assert _build_ids(trainer, name) == before[name]

    def test_train_without_predictors_resumes_the_registered_ones(
            self, pipeline, sample_data, sp_v):
        """Omitting the argument means 'carry on with what is registered',
        not 'train nothing'."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        trainer.reset_nodes(['dt'])

        trainer.train()
        assert trainer.get_status('dt') == 'built'

    def test_adding_a_predictor_leaves_the_earlier_one_trained(
            self, pipeline, sample_data, sp_v):
        """Registration is an upsert, so a second train() call is additive —
        it trains the new Predictor and keeps the first one's artifacts."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train([_dt('a')])
        before = _build_ids(trainer, 'a')

        trainer.train([_dt('b')])
        assert trainer.predictor_names() == ['a', 'b']
        assert trainer.get_status('b') == 'built'
        assert _build_ids(trainer, 'a') == before

    def test_train_no_splitter(self, pipeline, sample_data):
        trainer = _make_trainer(pipeline, sample_data, None, name='t_nosplit')
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        assert trainer.get_status('scaler') == 'built'
        assert trainer.get_status('dt') == 'built'

    def test_train_error(self, pipeline, sample_data, sp_v):
        """A failed node has no artifact, so its *status* is None — 'error'
        exists only in history, which is what get_node_error reads."""
        _add_bad_node(pipeline)
        trainer = _make_trainer(pipeline, sample_data, sp_v, name='t_err')
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors(_bad_dt()))
        assert trainer.get_status('bad_node') is None
        err = trainer.get_node_error('bad_node')
        assert err['type'] == 'ValueError'
        assert 'intentional error' in err['message']

    def test_train_records_predictor_errors(self, pipeline, sample_data, sp_v):
        """Predictor failures are recorded too, now that they have a store of
        their own — a Trainer used to have nowhere to put them."""
        _add_bad_node(pipeline)
        trainer = _make_trainer(pipeline, sample_data, sp_v, name='t_perr')
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors(_bad_dt()))
        assert trainer.get_status('bad_dt') is None
        assert trainer.get_node_error('bad_dt') is not None

    def test_train_error_continues_other_nodes(self, pipeline, sample_data, sp_v):
        _add_bad_node(pipeline)
        trainer = _make_trainer(pipeline, sample_data, sp_v, name='t_mixed')
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors(_dt(), _bad_dt()))
        assert trainer.get_status('dt') == 'built'
        assert trainer.get_status('bad_node') is None
        assert trainer.get_node_error('bad_node') is not None

    def test_train_n_splits(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        assert trainer.get_n_splits() == 3
        trainer.train(_predictors())
        for fold in trainer.train_folds:
            assert trainer.predictor_store.status('dt', fold.split_idx, 0) == 'built'

    def test_history_records_the_pipeline_version(self, pipeline, sample_data, sp_v):
        """What a run was made against is recorded as the Pipeline's integer
        version — there is no serial/hash anymore."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        built = pipeline.build()
        trainer.set_pipeline(built)
        trainer.train(_predictors())
        for store in (trainer.node_store, trainer.predictor_store):
            for row in store.get_hist():
                assert row['pipeline_version'] == built.version

    @pytest.mark.parametrize('redefined', [
        Predictor('dt', DT, DT_EDGES, params={'max_depth': 5, 'random_state': 42}),
        Predictor('dt', DT, {**DT_EDGES, 'X': '{f1}'}, params={'max_depth': 3, 'random_state': 42}),
    ], ids=['params', 'edges'])
    def test_redefining_a_trained_predictor_is_refused(
            self, pipeline, sample_data, sp_v, redefined):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        before = _build_ids(trainer, 'dt')
        spec = trainer.predictor_defs.get_by_name('dt').get_spec()

        with pytest.raises(ValueError, match='different definition'):
            trainer.train([_dt('other'), redefined])
        assert _build_ids(trainer, 'dt') == before
        assert trainer.predictor_defs.get_by_name('dt').get_spec() == spec
        assert trainer.predictor_names() == ['dt']

        trainer.reset_nodes(['dt'])
        trainer.train([redefined])
        assert _build_ids(trainer, 'dt') != before
        assert trainer.predictor_defs.get_by_name('dt').get_spec() == redefined.get_spec()

    def test_redefining_a_partly_trained_predictor_is_refused(
            self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        trainer.predictor_store.reset_node('dt', 1, 0)
        with pytest.raises(ValueError, match='different definition'):
            trainer.train([_dt(params={'max_depth': 5, 'random_state': 42})])

    def test_two_definitions_under_one_name_are_refused(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        with pytest.raises(ValueError, match='two different definitions'):
            trainer.train([_dt(), _dt(params={'max_depth': 5})])
        assert trainer.predictor_names() == []
        trainer.train([_dt(), _dt()])
        assert trainer.predictor_status('dt') == 'trained'

    def test_an_untrained_predictor_can_be_redefined(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train([_dt(params={'max_depth': 'bad'})])
        assert trainer.predictor_status('dt') == 'error'
        trainer.train(_predictors())
        assert trainer.predictor_status('dt') == 'trained'

    def test_passing_the_same_definition_again_keeps_the_model(
            self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        before = _build_ids(trainer, 'dt')
        again = _dt()
        again.desc = 'renamed'
        trainer.train([again])
        assert _build_ids(trainer, 'dt') == before
        assert trainer.predictor_defs.get_by_name('dt').desc == 'renamed'

    def test_node_edit_rebuilds_the_node_and_retires_the_predictor(
            self, pipeline, sample_data, sp_v):
        """The two halves of a version switch part company here. The node is
        reset — its definition changed, and rebuilding it is what the new
        version asks for. The Predictor reading it is retired: the inputs that
        produced its model are gone, so there is nothing to rebuild it to."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        before = _build_ids(trainer, 'scaler')

        pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1, f2, f3}'},
                         params={'with_std': False})
        trainer.set_pipeline(pipeline.build())
        assert trainer.get_status('scaler') is None
        assert trainer.get_status('dt') is None
        assert trainer.predictor_status('dt') == 'retired'

        trainer.train()
        assert _build_ids(trainer, 'scaler') != before   # node came back
        assert trainer.get_status('dt') is None          # the Predictor did not

    def test_a_retired_predictor_is_refused_by_name(self, pipeline, sample_data, sp_v):
        """Resuming skips it silently; naming it says the caller believes it is
        still trainable, and that is worth an error rather than a no-op."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())

        pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1, f2, f3}'},
                         params={'with_std': False})
        trainer.set_pipeline(pipeline.build())
        with pytest.raises(ValueError, match='retired'):
            trainer.train([_dt()])

    def test_retiring_predictors_previews_the_same_names(
            self, pipeline, sample_data, sp_v):
        """Asked before adopting, answered by the code adoption acts on."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())

        pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1, f2, f3}'},
                         params={'with_std': False})
        nxt = pipeline.build()
        assert trainer.retiring_predictors(nxt) == ['dt']
        trainer.set_pipeline(nxt)
        assert trainer.predictor_status('dt') == 'retired'
        # Nothing is retired twice, and there is nothing left to retire.
        assert trainer.retiring_predictors(nxt) == []

    def test_reset_nodes_initialises_rather_than_retires(
            self, pipeline, sample_data, sp_v):
        """Asking for a rebuild leaves the definition alone, so the Predictor
        would train to the same model — it goes back to init and does."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        before = _build_ids(trainer, 'dt')

        trainer.reset_nodes(['scaler'])
        assert trainer.predictor_status('dt') == 'init'
        trainer.train()
        assert trainer.predictor_status('dt') == 'trained'
        assert _build_ids(trainer, 'dt') != before

    def test_purge_retired_clears_the_tombstones(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())

        pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1, f2, f3}'},
                         params={'with_std': False})
        trainer.set_pipeline(pipeline.build())
        assert trainer.predictor_defs.get_by_name('dt') is not None   # tombstone stands

        assert trainer.purge_retired() == ['dt']
        assert trainer.predictor_defs.get_by_name('dt') is None
        assert trainer.predictor_store.get_hist(node_name='dt') == []

    def test_unrelated_node_edit_leaves_the_predictor_alone(self, pipeline, sample_data, sp_v):
        pipeline.set_grp('other', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1}'})
        pipeline.set_node('unused', grp='other')
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        before = _build_ids(trainer, 'dt')

        pipeline.set_grp('other', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1}'},
                         params={'with_mean': False})
        trainer.set_pipeline(pipeline.build())
        trainer.train()
        assert _build_ids(trainer, 'dt') == before


class TestNodesNoPredictorReads:
    """Training without Predictors builds every node, so nodes that no
    registered Predictor reads can have artifacts too."""

    def _other(self, pipeline, **params):
        pipeline.set_grp('others', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1}'}, params=params)

    def _trained(self, pipeline, sample_data, sp_v):
        self._other(pipeline)
        pipeline.set_node('other', grp='others')
        pipeline.set_grp('lower', processor='sklearn.preprocessing.MinMaxScaler',
                         method='transform', edges={'X': 'other:(*)'})
        pipeline.set_node('below', grp='lower')
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train()
        trainer.train([_dt()])
        assert trainer.selected_nodes == ['scaler']
        assert trainer.get_status('below') == 'built'
        return trainer

    def _assert_only_others_dropped(self, trainer):
        assert trainer.get_status('other') is None
        assert trainer.get_status('below') is None
        assert trainer.get_status('scaler') == 'built'
        assert trainer.predictor_status('dt') == 'trained'

    def test_adopting_a_new_definition_drops_them(self, pipeline, sample_data, sp_v):
        trainer = self._trained(pipeline, sample_data, sp_v)
        self._other(pipeline, with_mean=False)
        changed = pipeline.build()
        assert trainer.stale_nodes(changed) == ['below', 'other']
        trainer.set_pipeline(changed)
        self._assert_only_others_dropped(trainer)

        reader = Predictor('reader', DT, {'X': 'other:(*)', 'y': '{target}'})
        trainer.train([reader])
        for flow in trainer._flows:
            assert flow._processor('other').obj.with_mean is False

    def test_a_node_removed_from_the_pipeline_is_dropped(self, pipeline, sample_data, sp_v):
        trainer = self._trained(pipeline, sample_data, sp_v)
        pipeline.remove_node('below')
        trainer.set_pipeline(pipeline.build())
        assert trainer.get_status('below') is None
        assert trainer.get_status('other') == 'built'

    def test_a_new_node_is_not_reported(self, pipeline, sample_data, sp_v):
        trainer = self._trained(pipeline, sample_data, sp_v)
        pipeline.set_node('added', grp='others')
        assert trainer.stale_nodes(pipeline.build()) == []

    def test_moving_the_data_drops_them(self, pipeline, sample_data, sp_v):
        pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f2, f3}'})
        trainer = self._trained(pipeline, sample_data, sp_v)
        version = trainer.datastore.set('train', sample_data.assign(f1=sample_data['f1'] + 1))
        assert trainer.data_stale(version)['nodes'] == ['below', 'other']
        trainer._move_data(version)
        self._assert_only_others_dropped(trainer)

    def test_reset_nodes_drops_them(self, pipeline, sample_data, sp_v):
        trainer = self._trained(pipeline, sample_data, sp_v)
        trainer.reset_nodes(['other'])
        self._assert_only_others_dropped(trainer)


class TestPredictorVersion:
    """A Predictor is defined against a Pipeline version, like a Trial. What
    differs is where the stamp comes from: a Trainer knows what it adopted, so
    it fills its own in rather than asking a registry it cannot reach."""

    def test_an_unstamped_predictor_takes_the_adopted_version(
            self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        version = pipeline.build().version
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        assert trainer.predictor_defs.get_by_name('dt').pipeline_version == version

    def test_from_trial_carries_the_trial_s_version(self):
        """The version rides along with the rest of the definition, so a
        promoted candidate requires what it was actually evaluated on."""
        trial = Trial('dt', DT, DT_EDGES, params={'max_depth': 3},
                      pipeline_version=1)
        predictor = Predictor.from_trial(trial, experimenter='run_a')
        assert predictor.pipeline_version == 1
        assert (predictor.src_trial, predictor.src_experimenter) == ('dt', 'run_a')

    def test_a_predictor_from_another_version_is_refused(
            self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        latest = pipeline.build()
        trainer.set_pipeline(latest)
        stale = _dt()
        stale.pipeline_version = latest.version + 1
        with pytest.raises(ValueError, match='never evaluated'):
            trainer.train([stale])
        assert trainer.predictor_names() == []

    def test_adopting_brings_the_survivors_along(self, pipeline, sample_data, sp_v):
        """A Predictor whose artifact came through the switch reads nodes
        defined identically in both versions, so it would train to the same
        model there — naming the adopted version is accurate."""
        pipeline.set_grp('other', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1}'})
        pipeline.set_node('unused', grp='other')
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        assert trainer.predictor_defs.get_by_name('dt').pipeline_version == 1

        pipeline.set_grp('other', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1}'},
                         params={'with_mean': False})
        trainer.set_pipeline(pipeline.build())
        assert trainer.pipeline_version == 2
        assert trainer.predictor_status('dt') == 'trained'
        assert trainer.predictor_defs.get_by_name('dt').pipeline_version == 2

    def test_a_retired_predictor_keeps_the_version_it_trained_under(
            self, pipeline, sample_data, sp_v):
        """The opposite case: its inputs did change, so the version it was
        actually trained against is the only true thing left to say."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        assert trainer.predictor_defs.get_by_name('dt').pipeline_version == 1

        pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                         method='transform', edges={'X': '{f1, f2, f3}'},
                         params={'with_std': False})
        trainer.set_pipeline(pipeline.build())
        assert trainer.pipeline_version == 2
        assert trainer.predictor_status('dt') == 'retired'
        assert trainer.predictor_defs.get_by_name('dt').pipeline_version == 1

        # A stranded version no longer blocks the healthy work around it.
        trainer.train()


class TestPredictorStorage:
    def test_artifacts_land_in_the_predictor_store(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        for fold in trainer.train_folds:
            assert trainer.predictor_store.status('dt', fold.split_idx, 0) == 'built'
            assert trainer.node_store.status('dt', fold.split_idx, 0) is None
            assert trainer.node_store.status('scaler', fold.split_idx, 0) == 'built'

    def test_predictor_is_not_loaded_into_the_flow(self, pipeline, sample_data, sp_v):
        """Its artifact is in the other store, so the node flow's lazy load
        can't reach it — which is what keeps the fitted model out of memory.
        Resolving the nodes it was trained on doesn't drag it in either."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())

        flow = trainer.train_folds[0].train_data_flows[0]
        flow.node_objs.clear()
        flow.get_train({'X': 'scaler:(*)'})
        assert 'scaler' in flow.node_objs
        assert 'dt' not in flow.node_objs
        with pytest.raises(KeyError):
            flow._processor('dt')

    def test_definitions_are_persisted(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        stored = trainer.predictor_defs.list_predictors()
        assert [p.name for p in stored] == ['dt']
        assert stored[0].edges == DT_EDGES
        assert stored[0].params == {'max_depth': 3, 'random_state': 42}

    def test_a_later_train_does_not_drop_earlier_predictors(self, pipeline, sample_data, sp_v):
        """Registration is an upsert, not a replace — dropping 'a' here would
        leave its trained artifacts behind with no definition to read them."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors(_dt('a'), _dt('b')))
        trainer.train(_predictors(_dt('b')))
        assert [p.name for p in trainer.predictor_defs.list_predictors()] == ['a', 'b']

    def test_provenance_round_trips(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trial = Trial('dt', DT, DT_EDGES, params={'max_depth': 3}, tag=['x'])
        trainer.train([Predictor.from_trial(trial, experimenter='exp1')])

        stored = trainer.predictor_defs.get_by_name('dt')
        assert stored.src_trial == 'dt'
        assert stored.src_experimenter == 'exp1'
        assert stored.tag == ['x']

    def test_from_trial_copies_the_definition(self):
        trial = Trial('dt', DT, DT_EDGES, method='predict_proba',
                      params={'max_depth': 3}, desc='best so far')
        predictor = Predictor.from_trial(trial, name='final', experimenter='exp1')
        assert predictor.name == 'final'
        assert predictor.src_trial == 'dt'          # recorded even when renamed
        assert predictor.get_spec().edges == trial.get_spec().edges
        assert predictor.get_spec().params == trial.get_spec().params
        assert predictor.method == 'predict_proba'
        assert predictor.desc == 'best so far'


class TestProcess:
    def test_process_yields_per_split(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        results = list(trainer.process(sample_data))
        assert len(results) == trainer.get_n_splits()

    def test_process_output_shape(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        for output in trainer.process(sample_data):
            assert output.get_shape()[0] == len(sample_data)

    def test_process_without_target(self, pipeline, sample_data, sp_v):
        pipeline.set_grp('enc', processor='sklearn.preprocessing.TargetEncoder',
                         method='fit_transform', edges={'X': '{f1}', 'y': '{target}'})
        pipeline.set_node('te', grp='enc')
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train([_dt(), Predictor('dt_te', DT, {'X': 'scaler:(*) + te:(*)', 'y': '{target}'},
                                        params={'random_state': 42})])

        labeled = [o.to_array() for o in trainer.process(sample_data)]
        unlabeled = [o.to_array() for o in trainer.process(sample_data.drop(columns='target'))]
        assert len(unlabeled) == trainer.get_n_splits()
        for a, b in zip(labeled, unlabeled):
            np.testing.assert_array_equal(a, b)

    def test_process_keeps_y_for_an_x_less_node(self, pipeline, sample_data, sp_v):
        data = sample_data.assign(cat=np.where(sample_data['f1'] > 0, 'a', 'b'))
        pipeline.set_grp('label', processor='sklearn.preprocessing.LabelEncoder',
                         method='transform', edges={'y': '{cat}'})
        pipeline.set_node('le', grp='label')
        trainer = _make_trainer(pipeline, data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train([Predictor('dt_le', DT, {'X': 'scaler:(*) + le:(*)', 'y': '{target}'})])
        outputs = list(trainer.process(data.drop(columns='target')))
        assert len(outputs) == trainer.get_n_splits()

    def test_process_after_reload(self, pipeline, sample_data, sp_v):
        """Regression: a reloaded flow has no edges for a Predictor (neither
        the artifact nor this flow's history carries them), so process() used
        to resolve every Predictor to None and yield nothing at all."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())

        loaded = Trainer.load_trainer(trainer.path, _ds(pipeline, sample_data), cache=DataCache())
        results = list(loaded.process(sample_data))
        assert len(results) == loaded.get_n_splits()
        for output in results:
            assert output.get_shape()[0] == len(sample_data)


class TestResetNodes:
    def test_reset_clears_node_objs(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        trainer.reset_nodes(['scaler'])
        assert trainer.get_status('scaler') is None
        assert trainer.get_status('dt') is None

    def test_reset_allows_retrain(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        trainer.reset_nodes(['dt'])
        assert trainer.get_status('dt') is None
        trainer.train(_predictors())
        assert trainer.get_status('dt') == 'built'

    def test_reset_predictor_leaves_nodes_built(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        trainer.train(_predictors())
        trainer.reset_nodes(['dt'])
        assert trainer.get_status('scaler') == 'built'


class TestSaveLoad:
    def _trained(self, pipeline, sample_data, sp_v):
        built = pipeline.build()
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(built)
        trainer.train(_predictors())
        return trainer, built

    def test_save_creates_the_store(self, pipeline, sample_data, sp_v):
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        assert (trainer.path / '__trainer.db').exists()

    def test_splits_live_in_the_store(self, pipeline, sample_data, sp_v):
        """Splitter and the resolved indices are one blob — a Trainer may have
        no splitter at all, and reopening must land on the trained folds."""
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        splits = trainer._store.load_splits()
        assert set(splits) == {'splitter', 'splitter_params', 'split_indices'}
        assert len(splits['split_indices']) == trainer.get_n_splits()

    def test_load_unknown_path_raises(self, tmp_path, pipeline, sample_data):
        with pytest.raises(KeyError, match='No trainer'):
            Trainer.load_trainer(tmp_path / 'nope', _ds(pipeline, sample_data))
        assert not (tmp_path / 'nope' / '__trainer.db').exists()

    def test_load_restores_the_data_binding(self, pipeline, sample_data):
        trainer = _make_trainer(pipeline, sample_data, None, name='bind')
        reopened = Trainer.load_trainer(trainer.path, _ds(pipeline, sample_data))
        assert (reopened.data_name, reopened.data_version) == ('train', trainer.data_version)
        assert reopened.data.get_shape()[0] == len(sample_data)

    def test_save_load_roundtrip(self, pipeline, sample_data, sp_v):
        trainer, _ = self._trained(pipeline, sample_data, sp_v)
        loaded = Trainer.load_trainer(trainer.path, _ds(pipeline, sample_data), cache=DataCache())
        assert loaded.name == 't1'
        assert loaded.get_status('scaler') == 'built'
        assert loaded.get_status('dt') == 'built'

    def test_load_restores_predictors(self, pipeline, sample_data, sp_v):
        """Predictors come back from PredictorStore, so nothing needs
        re-supplying and nothing is reset by reopening."""
        trainer, _ = self._trained(pipeline, sample_data, sp_v)
        loaded = Trainer.load_trainer(trainer.path, _ds(pipeline, sample_data), cache=DataCache())
        assert loaded.predictor_names() == ['dt']
        assert loaded.predictors[0].params == {'max_depth': 3, 'random_state': 42}
        assert loaded.get_status('dt') == 'built'

    def test_load_restores_pipeline_and_splits(self, pipeline, sample_data, sp_v):
        trainer, _ = self._trained(pipeline, sample_data, sp_v)
        loaded = Trainer.load_trainer(trainer.path, _ds(pipeline, sample_data), cache=DataCache())
        assert loaded.pipeline is not None
        assert 'scaler' in loaded.pipeline.nodes
        assert loaded.selected_nodes == ['scaler']
        assert loaded.get_n_splits() == trainer.get_n_splits()
        loaded.reset_nodes(['scaler'])  # uses the restored pipeline
        assert loaded.get_status('scaler') is None


class TestTrainerOsLog:
    def _chatty(self, pipeline, sample_data, sp_v):
        pipeline.set_grp('nc', processor='mock.NativeChatterStage',
                         method='transform', edges={'X': '{f1}'})
        pipeline.set_node('nc_node', grp='nc')
        trainer = _make_trainer(pipeline, sample_data, sp_v)
        trainer.set_pipeline(pipeline.build())
        return trainer

    def test_single_worker_goes_to_the_master_log(self, pipeline, sample_data, sp_v, capfd):
        trainer = self._chatty(pipeline, sample_data, sp_v)
        with trainer.os_log():
            trainer.train(n_jobs=1)
        out, err = capfd.readouterr()
        assert 'NATIVE_STDOUT_XYZ' not in out
        assert 'NATIVE_STDERR_XYZ' not in err
        master = trainer.get_worker_logs('master')
        assert 'NATIVE_STDOUT_XYZ' in master
        assert 'NATIVE_STDERR_XYZ' in master

    def test_workers_are_captured_without_opening(self, pipeline, sample_data, sp_v, capfd):
        trainer = self._chatty(pipeline, sample_data, sp_v)
        trainer.train(n_jobs=2)
        out, _ = capfd.readouterr()
        assert 'NATIVE_STDOUT_XYZ' not in out
        logs = trainer.get_worker_logs()
        assert 'master' not in logs
        assert 'NATIVE_STDOUT_XYZ' in '\n'.join(logs.values())

    def test_predictor_logs_do_not_replace_node_logs(self, pipeline, sample_data, sp_v):
        trainer = self._chatty(pipeline, sample_data, sp_v)
        trainer.train([Predictor('p', 'mock.NativeChatterPredictor',
                                 {'X': 'nc_node:(*)', 'y': '{target}'})], n_jobs=2)
        assert trainer.predictor_status('p') == 'trained'
        logs = trainer.get_worker_logs()
        node_logs = '\n'.join(v for k, v in logs.items() if isinstance(k, int))
        predictor_logs = '\n'.join(v for k, v in logs.items() if str(k).startswith('predictor_'))
        assert node_logs.count('NATIVE_STDOUT_XYZ') == 3
        assert 'NATIVE_PREDICTOR_XYZ' not in node_logs
        assert predictor_logs.count('NATIVE_PREDICTOR_XYZ') == 3
        assert trainer.get_worker_logs('predictor_0') == logs['predictor_0']

    def test_a_reopened_trainer_can_capture(self, pipeline, sample_data, sp_v):
        trainer = self._chatty(pipeline, sample_data, sp_v)
        loaded = Trainer.load_trainer(trainer.path, trainer.datastore)
        with loaded.os_log():
            with pytest.raises(RuntimeError, match='already open'):
                loaded.open_os_log()
        assert 'master' in loaded.get_worker_logs()
