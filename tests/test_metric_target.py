import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from mllabs import Project, StackingCollector, Trial

COLUMNS = ['day', 'event', 'kind']
TARGET = '{day, event, kind}'


def weighted_error(y_true, y_pred):
    day, event, kind = (np.asarray(y_true[c], dtype=float) for c in COLUMNS)
    return float(np.mean(np.abs(day - np.asarray(y_pred).ravel()) * (1 + event) * kind))


def mean_error(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true).ravel() - np.asarray(y_pred).ravel())))


def _data(n=60, library='pandas'):
    rng = np.random.default_rng(0)
    f1 = rng.normal(size=n)
    data = pd.DataFrame({
        'f1': f1, 'log_day': f1 + rng.normal(size=n), 'day': rng.integers(1, 50, n),
        'event': rng.integers(0, 2, n), 'kind': rng.integers(1, 3, n)})
    return pytest.importorskip('polars').from_pandas(data) if library == 'polars' else data


def _project(path, sp_v=None, library='pandas'):
    project = Project(path)
    project.datasets.set('train', _data(library=library))
    project.set_experimenter(
        'cv', 'train', sp=KFold(n_splits=3, shuffle=True, random_state=0), sp_v=sp_v)
    project.set_trials([
        Trial('one', 'sklearn.linear_model.LinearRegression', {'X': '{f1}', 'y': '{log_day}'}),
        Trial('two', 'sklearn.tree.DecisionTreeRegressor', {'X': '{f1}', 'y': '{day}'},
              params={'max_depth': 2, 'random_state': 0})])
    return project


def _metric(project, name='err', metric='weighted_error', target=TARGET, **params):
    return project.set_collector(
        'cv', name, 'mllabs.MetricCollector', 'mllabs.Connector',
        params={'output_var': None, 'target': target,
                'metric_func': {'__callable__': f'test_metric_target.{metric}'}, **params})


def _stacking(project, **params):
    return project.set_collector(
        'cv', 'oof', 'mllabs.StackingCollector', 'mllabs.Connector',
        params={'output_var': None, **params})


def _by_hand(project, trial, split='test'):
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    data, e = project.datasets.get('train'), project.experimenters['cv']
    model, y = {'one': (LinearRegression(), 'log_day'),
                'two': (DecisionTreeRegressor(max_depth=2, random_state=0), 'day')}[trial]
    out = {}
    for o, fold in enumerate(e.outer_folds):
        for i in range(len(fold.train_data_flows)):
            rows = e.get_split(o, i)
            train, scored = data.iloc[rows['train']], data.iloc[rows[split]]
            out[o, i] = weighted_error(scored, model.fit(train[['f1']], train[y]).predict(scored[['f1']]))
    return out


def _stored(collector, trial, split='test'):
    scores = collector.get_metric(trial).xs(split, level='split')
    return {k: v for k, v in scores.items()}


class TestMetricTarget:
    @pytest.mark.parametrize('n_jobs', [1, 2])
    def test_trials_with_their_own_y_share_a_metric(self, tmp_path, n_jobs):
        project = _project(tmp_path / 'p')
        mc = _metric(project)
        project.exp('cv', ['one', 'two'], n_jobs=n_jobs)
        assert project.error_trials() == [] and project.collect_errors() == []
        for trial in ('one', 'two'):
            assert _stored(mc, trial) == pytest.approx(_by_hand(project, trial))

    @pytest.mark.parametrize('n_jobs', [1, 2])
    def test_inner_folds_and_include_train(self, tmp_path, n_jobs):
        project = _project(tmp_path / 'p', sp_v=KFold(n_splits=2))
        with_train = _metric(project, include_train=True)
        test_only = _metric(project, 'test_only')
        project.exp('cv', ['one'], n_jobs=n_jobs)
        for split in ('train', 'valid', 'test'):
            assert _stored(with_train, 'one', split) == pytest.approx(_by_hand(project, 'one', split))
        assert _stored(test_only, 'one') == _stored(with_train, 'one')
        assert set(test_only.get_metric('one').index.get_level_values('split')) == {'test'}

    def test_include_train_without_inner_folds(self, tmp_path):
        project = _project(tmp_path / 'p')
        mc = _metric(project, include_train=True)
        project.exp('cv', ['one'])
        assert project.collect_errors() == []
        assert set(mc.get_metric('one').index.get_level_values('split')) == {'train', 'test'}

    def test_without_target_the_y_edge_is_scored(self, tmp_path):
        project = _project(tmp_path / 'p')
        plain = _metric(project, 'plain', 'mean_error', target=None)
        same = _metric(project, 'same', 'mean_error', target='{log_day}')
        other = _metric(project, 'other', 'mean_error', target='{day}')
        project.exp('cv', ['one'])
        assert _stored(plain, 'one') == _stored(same, 'one') != _stored(other, 'one')

    def test_target_can_read_a_node(self, tmp_path):
        project = _project(tmp_path / 'p')
        p = project.pipeline
        p.set_grp('scale', processor='sklearn.preprocessing.StandardScaler', method='transform')
        p.set_node('scaled', grp='scale', edges={'X': '{day}'})
        project.publish_pipeline()
        project.build('cv')
        mc = _metric(project, metric='mean_error', target='scaled:(*)')
        project.set_trial(Trial('new', 'sklearn.linear_model.LinearRegression',
                                {'X': '{f1}', 'y': '{log_day}'}))
        project.exp('cv', ['new'])
        e, o = project.experimenters['cv'], 1
        y = e.get_test_data({'y': 'scaled:(*)'}, o)['y'].to_array().ravel()
        data, rows = project.datasets.get('train'), e.get_split(o)
        from sklearn.linear_model import LinearRegression
        train, test = data.iloc[rows['train']], data.iloc[rows['test']]
        pred = LinearRegression().fit(train[['f1']], train['log_day']).predict(test[['f1']])
        assert mc.get_metric('new')[(o, 0, 'test')] == pytest.approx(mean_error(y, pred))

    @pytest.mark.parametrize('n_jobs', [1, 2])
    def test_recollect_uses_the_target(self, tmp_path, n_jobs):
        project = _project(tmp_path / 'p')
        project.exp('cv', ['one'])
        mc = _metric(project)
        project.recollect('cv', n_jobs=n_jobs)
        assert _stored(mc, 'one') == pytest.approx(_by_hand(project, 'one'))

    def test_target_survives_reopening(self, tmp_path):
        _metric(_project(tmp_path / 'p'))
        project = Project(tmp_path / 'p')
        project.exp('cv', ['one'])
        assert _stored(project.get_collector('cv', 'err'), 'one') == pytest.approx(_by_hand(project, 'one'))

    def test_bad_target_is_refused_at_registration(self, tmp_path):
        project = _project(tmp_path / 'p')
        with pytest.raises(ValueError):
            _metric(project, target='{day')
        with pytest.raises(TypeError, match='target'):
            _metric(project, target=['day', 'event'])
        with pytest.raises(TypeError, match='target'):
            _stacking(project, target=['day'])
        assert project.get_collector('cv', 'err') is None

    def test_a_refused_replacement_keeps_the_results(self, tmp_path):
        project = _project(tmp_path / 'p')
        mc = _metric(project)
        project.exp('cv', ['one'])
        before = _stored(mc, 'one')
        with pytest.raises(ValueError):
            project.set_collector(
                'cv', 'err', 'mllabs.MetricCollector', 'mllabs.Connector', exist='replace',
                params={'output_var': None, 'target': '{day',
                        'metric_func': {'__callable__': 'test_metric_target.weighted_error'}})
        kept = project.get_collector('cv', 'err')
        assert kept is mc and _stored(kept, 'one') == before

    def test_unknown_column_fails_before_the_fit(self, tmp_path):
        project = _project(tmp_path / 'p')
        _metric(project, target='{nope}')
        project.exp('cv', ['one'])
        errors = project.error_trials()
        assert len(errors) == 3
        assert all('nope' in e['message'] for e in errors)

    def test_no_y_and_no_target_says_what_to_do(self, tmp_path):
        project = _project(tmp_path / 'p')
        _metric(project, 'plain', 'mean_error', target=None)
        mc = _metric(project, 'given', 'mean_error', target='{day}')
        project.set_trial(Trial('no_y', 'sklearn.cluster.KMeans', {'X': '{f1}'},
                                params={'n_clusters': 2, 'random_state': 0}))
        project.exp('cv', ['no_y'])
        assert len(mc.get_metric('no_y')) == 3
        errors = project.collect_errors()
        assert {e['collector_name'] for e in errors} == {'plain'}
        assert all('target' in e['message'] for e in errors)


class TestStackingTarget:
    def _both(self, path, library='pandas', target=TARGET):
        project = _project(path, library=library)
        _metric(project)
        _stacking(project, target=target)
        project.exp('cv', ['one', 'two'])
        return project

    def test_dataset_carries_the_target(self, tmp_path):
        project = self._both(tmp_path / 'p')
        e = project.experimenters['cv']
        ds = project.get_collector('cv', 'oof').get_dataset(e, include_row=True)
        data = project.datasets.get('train')
        np.testing.assert_array_equal(
            ds[COLUMNS].to_numpy(float), data.iloc[ds['row'].astype(int)][COLUMNS].to_numpy(float))

    def test_target_comes_before_the_connector(self):
        class _Connector:
            edges = {'y': '{a}'}
        assert StackingCollector('s', _Connector(), None, target='{b}')._target_edge(None) == '{b}'
        assert StackingCollector('s', _Connector(), None)._target_edge(None) == '{a}'

    @pytest.mark.parametrize('library', ['pandas', 'polars'])
    def test_blend_score_matches_the_metric_collector(self, tmp_path, library):
        project = self._both(tmp_path / 'p', library)
        scores = project.analysis.stacking('cv', 'oof').score(weighted_error, {'one': 'one', 'two': 'two'})
        mc = project.get_collector('cv', 'err')
        for trial in ('one', 'two'):
            assert scores.loc[trial, [0, 1, 2]].tolist() == pytest.approx(list(_stored(mc, trial).values()))

    def test_trials_of_another_y_are_scored_side_by_side_not_mixed(self, tmp_path):
        project = self._both(tmp_path / 'p')
        sa = project.analysis.stacking('cv', 'oof')
        with pytest.raises(ValueError, match='output columns'):
            sa.score(weighted_error, {'mix': ['one', 'two']})
        plain = self._both(tmp_path / 'q', target=None)
        plain.set_collector(
            'cv', 'by_y', 'mllabs.StackingCollector',
            {'__ref__': 'mllabs.Connector', '__params__': {}}, params={'output_var': None})
        plain.recollect('cv')
        with pytest.raises(ValueError, match='output columns'):
            plain.analysis.stacking('cv', 'by_y').score(mean_error, {'one': 'one', 'two': 'two'})

    def test_several_columns_arrive_as_in_the_metric_collector(self, tmp_path):
        project = self._both(tmp_path / 'p')
        seen = []

        def metric(y, p):
            seen.append(y)
            return 0.0
        project.analysis.stacking('cv', 'oof').score(metric, {'one': 'one'})
        data, e = project.datasets.get('train'), project.experimenters['cv']
        for o, y in enumerate(seen):
            pd.testing.assert_frame_equal(y, data.iloc[e.get_split(o)['test']][COLUMNS])

    def test_one_column_stays_a_flat_array(self, tmp_path):
        project = self._both(tmp_path / 'p', target='{day}')
        seen = []

        def metric(y, p):
            seen.append((type(y), y.ndim))
            return 0.0
        project.analysis.stacking('cv', 'oof').score(metric, {'one': 'one'})
        assert set(seen) == {(np.ndarray, 1)}
