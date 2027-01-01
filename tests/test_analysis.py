import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, ShuffleSplit

from mllabs import Project, Trial
from mllabs.analysis import MetricAnalyzer, StackingAnalyzer, agg_folds

TREE = 'sklearn.tree.DecisionTreeClassifier'


def accuracy_metric(y, pred):
    return (y.values == pred.values).mean()


@pytest.fixture
def project(tmp_path):
    np.random.seed(0)
    n = 60
    project = Project(tmp_path / 'proj')
    project.datasets.set('train', pd.DataFrame({
        'f1': np.random.randn(n), 'target': np.random.randint(0, 2, n)}))
    e = project.set_experimenter(
        'cv', 'train',
        sp=ShuffleSplit(n_splits=2, test_size=0.2, random_state=0),
        sp_v=KFold(n_splits=2))
    e.collectors.set_collector(
        'acc', 'mllabs.MetricCollector', 'mllabs.Connector',
        params={'output_var': None, 'include_train': True,
                'metric_func': {'__callable__': 'test_analysis.accuracy_metric'}})
    e.collectors.set_collector(
        'out', 'mllabs.OutputCollector', 'mllabs.Connector', params={'output_var': None})
    return project


def _define(project, *names):
    project.set_trials([
        Trial(n, TREE, {'X': '{f1}', 'y': '{target}'}, params={'max_depth': 2},
              desc=f'about {n}', tag=['t']) for n in names])


def _score(project, name, values):
    mc = project.get_collector('cv', 'acc')
    for (outer, inner), value in values.items():
        mc.push(name, outer, inner, {'test': value, 'train': 1 - value})


def _full(value):
    return {(o, i): value for o in range(2) for i in range(2)}


@pytest.fixture
def analyzer(project):
    return project.analysis.metric('cv', 'acc')


class TestAggFolds:
    @pytest.fixture
    def folds(self):
        columns = pd.MultiIndex.from_tuples(
            [(0, 0, 'test'), (0, 1, 'test'), (1, 0, 'test')],
            names=['outer', 'inner', 'split'])
        return pd.DataFrame([[1.0, 3.0, 6.0]], index=['a'], columns=columns)

    def test_inner_first_then_outer(self, folds):
        assert agg_folds(folds).loc['a', 'test'] == 4.0

    def test_std_is_between_outer_means(self, folds):
        assert agg_folds(folds, outer='std').loc['a', 'test'] == pytest.approx(np.std([2, 6], ddof=1))

    def test_outer_none_keeps_outer_folds(self, folds):
        result = agg_folds(folds, outer=None)
        assert result.loc['a', (0, 'test')] == 2.0
        assert result.loc['a', (1, 'test')] == 6.0

    def test_both_none_returns_the_folds(self, folds):
        pd.testing.assert_frame_equal(agg_folds(folds, inner=None, outer=None), folds)

    def test_outer_without_inner_is_refused(self, folds):
        with pytest.raises(ValueError, match='inner'):
            agg_folds(folds, inner=None)


class TestMetricAnalyzer:
    def test_project_entry_gives_what_the_experimenter_gives(self, project, analyzer):
        assert isinstance(analyzer, MetricAnalyzer)
        held = MetricAnalyzer(project.experimenters['cv'], 'acc')
        pd.testing.assert_frame_equal(analyzer.leaderboard(), held.leaderboard())

    def test_unknown_names(self, project):
        with pytest.raises(KeyError):
            project.analysis.metric('nope', 'acc')
        with pytest.raises(KeyError):
            project.analysis.metric('cv', 'nope')

    def test_other_collector_is_refused(self, project):
        with pytest.raises(TypeError, match='OutputCollector'):
            project.analysis.metric('cv', 'out')

    def test_string_is_one_name_not_a_pattern(self, project, analyzer):
        _score(project, 'b1', _full(0.5))
        _score(project, 'b11', _full(0.6))
        assert list(analyzer.folds('b1').index) == ['b1']
        assert list(analyzer.summary('b1').index) == ['b1']

    def test_leaderboard_after_a_real_run(self, project, analyzer):
        _define(project, 'a', 'b')
        project.exp('cv', ['a', 'b'], os_log=False)
        board = analyzer.leaderboard()
        assert set(board.index) == {'a', 'b'}
        assert list(board.columns) == [
            'test', 'train', 'valid', 'missing_folds', 'processor', 'grp', 'desc', 'tag',
            'pipeline_version', 'data_version', 'reproducible']
        assert (board['missing_folds'] == 0).all() and board['reproducible'].all()
        project.trials.mark_not_reproducible(['b'], 'cv')
        _define(project, 'waiting')
        marked = analyzer.leaderboard(['a', 'b', 'waiting'])['reproducible']
        assert marked['a'] and not marked['b'] and pd.isna(marked['waiting'])
        row = board.loc['a']
        assert (row['processor'], row['desc'], row['tag']) == (TREE, 'about a', ['t'])
        assert (row['pipeline_version'], row['data_version']) == (0, 1)
        assert row['test'] == pytest.approx(analyzer.summary().loc['a', 'test'])

    def test_sort_direction_and_column(self, project, analyzer):
        _score(project, 'lo', _full(0.2))
        _score(project, 'hi', _full(0.8))
        assert list(analyzer.leaderboard().index) == ['hi', 'lo']
        assert list(analyzer.leaderboard(ascending=True).index) == ['lo', 'hi']
        by_train = analyzer.leaderboard(sort='train')
        assert list(by_train.index) == ['lo', 'hi']
        assert by_train.columns[0] == 'train'

    def test_unknown_sort_column(self, project, analyzer):
        _score(project, 'a', _full(0.2))
        with pytest.raises(KeyError, match='valid'):
            analyzer.leaderboard(sort='valid')

    @pytest.mark.parametrize('ascending', [False, True])
    def test_incomplete_trials_rank_below_complete_ones(self, project, analyzer, ascending):
        _score(project, 'full', _full(0.5))
        _score(project, 'high', {(0, 0): 0.9})
        _score(project, 'low', {(0, 0): 0.1, (1, 1): 0.1})
        board = analyzer.leaderboard(ascending=ascending)
        assert board.index[0] == 'full'
        assert board['missing_folds'].to_dict() == {'full': 0, 'high': 3, 'low': 2}

    def test_named_trial_without_scores_is_listed_last(self, project, analyzer):
        _define(project, 'waiting')
        _score(project, 'part', {(0, 0): 0.1})
        board = analyzer.leaderboard(['waiting', 'part'])
        assert list(board.index) == ['part', 'waiting']
        assert pd.isna(board.loc['waiting', 'test'])
        assert board.loc['waiting', 'missing_folds'] == 4
        assert 'waiting' not in analyzer.leaderboard().index

    def test_unknown_trial(self, project, analyzer):
        with pytest.raises(KeyError, match='typo'):
            analyzer.leaderboard(['typo'])

    def test_repeated_names_are_listed_once(self, project, analyzer):
        _score(project, 'a', _full(0.5))
        assert list(analyzer.leaderboard(['a', 'a']).index) == ['a']

    def test_scores_outlive_the_definition(self, project, analyzer):
        _score(project, 'gone', _full(0.5))
        board = analyzer.leaderboard()
        assert board.loc['gone', 'test'] == 0.5
        assert board.loc['gone', 'processor'] is None

    def test_include_std(self, project, analyzer):
        _score(project, 'a', {(0, 0): 0.2, (0, 1): 0.4, (1, 0): 0.7, (1, 1): 0.7})
        board = analyzer.leaderboard(include_std=True)
        assert list(board.columns[:4]) == ['test', 'train', 'test_std', 'train_std']
        assert board.loc['a', 'test_std'] == pytest.approx(np.std([0.3, 0.7], ddof=1))

    def test_compare_is_made_outer_fold_by_outer_fold(self, project, analyzer):
        _score(project, 'base', {(0, 0): 0.4, (0, 1): 0.6, (1, 0): 0.7, (1, 1): 0.7})
        _score(project, 'up', {(0, 0): 0.6, (0, 1): 0.6, (1, 0): 0.8, (1, 1): 1.0})
        _score(project, 'mixed', {(0, 0): 0.6, (0, 1): 0.6, (1, 0): 0.5, (1, 1): 0.5})
        _score(project, 'part', {(0, 0): 0.99})
        result = analyzer.compare('base')
        assert list(result.columns) == [
            'test', 'diff_mean', 'diff_std', 'folds_higher', 'missing_folds']
        assert list(result.index) == ['up', 'base', 'mixed', 'part']
        assert result.loc['up', 'diff_mean'] == pytest.approx(0.15)
        assert result.loc['up', 'diff_std'] == pytest.approx(np.std([0.1, 0.2], ddof=1))
        assert result['folds_higher'].tolist()[:3] == [2, 0, 1]
        assert result.loc['base', 'diff_mean'] == 0
        assert result.loc['part', ['diff_mean', 'diff_std', 'folds_higher']].isna().all()
        assert result.loc['part', 'missing_folds'] == 3

    def test_compare_names_split_and_direction(self, project, analyzer):
        for name, value in (('a', 0.5), ('b', 0.6), ('c', 0.7)):
            _score(project, name, _full(value))
        assert list(analyzer.compare('a', 'c').index) == ['c', 'a']
        assert list(analyzer.compare('a', ['a', 'b']).index) == ['b', 'a']
        by_train = analyzer.compare('a', split='train', ascending=True)
        assert list(by_train.index) == ['c', 'b', 'a']
        assert by_train.loc['c', 'diff_mean'] == pytest.approx(-0.2)

    def test_compare_refusals(self, project, analyzer):
        _define(project, 'waiting')
        with pytest.raises(ValueError, match="'waiting' has 4 fold"):
            analyzer.compare('waiting')
        _score(project, 'a', _full(0.5))
        _score(project, 'part', {(0, 0): 0.9})
        with pytest.raises(ValueError, match="'part' has 3 fold"):
            analyzer.compare('part', ['a'])
        for args in (('typo',), ('typo', ['a']), ('a', ['typo'])):
            with pytest.raises(KeyError, match='typo'):
                analyzer.compare(*args)
        with pytest.raises(KeyError, match='valid'):
            analyzer.compare('a', split='valid')

    def test_leaderboard_params_that_differ_within_a_processor(self, project, analyzer):
        edges = {'X': '{f1}', 'y': '{target}'}
        project.set_trials([
            Trial('t2', TREE, edges, params={'max_depth': 2, 'random_state': 0}),
            Trial('t3', TREE, edges, params={'max_depth': 3, 'random_state': 0,
                                             'min_samples_leaf': 5}),
            Trial('f', 'sklearn.ensemble.RandomForestClassifier', edges,
                  params={'max_depth': 9, 'n_estimators': 10}),
        ])
        for name in ('t2', 't3', 'f', 'gone'):
            _score(project, name, _full(0.5))
        board = analyzer.leaderboard(params=True)
        assert [c for c in board.columns if c.startswith('param:')] == [
            'param:max_depth', 'param:min_samples_leaf']
        assert board.loc[['t2', 't3', 'f'], 'param:max_depth'].tolist() == [2, 3, 9]
        assert pd.isna(board.loc['gone', 'param:max_depth'])
        assert board['param:min_samples_leaf'].isna().to_dict() == {
            't2': True, 't3': False, 'f': True, 'gone': True}
        assert not any(c.startswith('param:') for c in analyzer.leaderboard().columns)
        same = analyzer.leaderboard(['t2', 'f'], params=True)
        assert list(same.columns) == list(analyzer.leaderboard(['t2', 'f']).columns)

    def test_nothing_collected(self, project, analyzer):
        assert analyzer.leaderboard([], params=True).empty
        _define(project, 'a')
        assert analyzer.folds().empty
        assert analyzer.summary().empty
        assert analyzer.leaderboard().empty
        assert analyzer.leaderboard([]).empty
        assert analyzer.leaderboard(include_std=True).empty
        board = analyzer.leaderboard(['a'])
        assert board.loc['a', 'missing_folds'] == 4
        assert pd.isna(board.loc['a', 'test'])

    def test_a_trial_with_only_nan_scores_keeps_the_scores_numeric(self, project, analyzer):
        _define(project, 'a', 'b', 'c')
        for name, value in (('a', 0.5), ('b', float('nan')), ('c', 0.7)):
            _score(project, name, _full(value))
        assert (analyzer.folds().dtypes == float).all()
        board = analyzer.leaderboard()
        assert list(board.index) == ['c', 'a', 'b']
        assert board['missing_folds'].tolist() == [0, 0, 4]

    def test_without_a_trial_store(self, project):
        from mllabs import Experimenter
        _define(project, 'a')
        project.exp('cv', ['a'], os_log=False)
        alone = Experimenter.load_experimenter(
            project.exp_path('cv'), project.datasets)
        board = MetricAnalyzer(alone, 'acc').leaderboard()
        assert board.loc['a', 'missing_folds'] == 0
        assert board.loc['a', 'data_version'] == 1
        assert board.loc['a', 'processor'] is None


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


class TestStackingAnalyzer:
    LIBRARIES = ['pandas', 'polars']

    def _build(self, path, library='pandas', sp=None, output_var='.*_1$', sp_v=None):
        rng = np.random.default_rng(0)
        n = 90
        f1, f2 = rng.normal(size=n), rng.normal(size=n)
        data = pd.DataFrame({
            'f1': f1, 'f2': f2, 'target': (f1 + f2 + rng.normal(size=n) > 0).astype(int)})
        if library == 'polars':
            data = pytest.importorskip('polars').from_pandas(data)
        project = Project(path)
        project.datasets.set('train', data)
        e = project.set_experimenter(
            'cv', 'train', sp=sp or KFold(n_splits=3, shuffle=True, random_state=0), sp_v=sp_v)
        e.collectors.set_collector(
            'oof', 'mllabs.StackingCollector',
            {'__ref__': 'mllabs.Connector', '__params__': {'edges': {'y': '{target}'}}},
            params={'output_var': output_var})
        e.collectors.set_collector(
            'out', 'mllabs.OutputCollector', 'mllabs.Connector', params={'output_var': None})
        project.set_trials([
            Trial(name, 'sklearn.linear_model.LogisticRegression',
                  {'X': '{' + col + '}', 'y': '{target}'}, method='predict_proba')
            for name, col in [('a', 'f1'), ('b', 'f2')]])
        project.exp('cv', ['a', 'b'])
        return project

    def _by_hand(self, project, weights):
        e = project.experimenters['cv']
        ds = project.get_collector('cv', 'oof').get_dataset(e, include_fold=True)
        y, fold = ds['target'].to_numpy(), ds['fold'].to_numpy()
        p = sum(w * ds[f'{n}__target_1'].to_numpy() for n, w in weights.items())
        return [_auc(y[fold == k], p[fold == k]) for k in range(e.get_n_splits())]

    @pytest.mark.parametrize('library', LIBRARIES)
    def test_scores_each_fold_of_a_blend(self, tmp_path, library):
        project = self._build(tmp_path / 'p', library)
        sa = project.analysis.stacking('cv', 'oof')
        assert isinstance(sa, StackingAnalyzer)
        scores = sa.score(_auc, {'a': 'a', 'equal': ['a', 'b'], 'weighted': {'a': 3, 'b': 1}})
        assert list(scores.index) == ['a', 'equal', 'weighted']
        assert list(scores.columns) == [0, 1, 2, 'mean']
        for name, weights in [('a', {'a': 1}), ('equal', {'a': .5, 'b': .5}),
                              ('weighted', {'a': .75, 'b': .25})]:
            expected = self._by_hand(project, weights)
            np.testing.assert_allclose(scores.loc[name, [0, 1, 2]].astype(float), expected)
            assert scores.loc[name, 'mean'] == pytest.approx(np.mean(expected))

    def test_base_compares_fold_by_fold(self, tmp_path):
        project = self._build(tmp_path / 'p')
        scores = project.analysis.stacking('cv', 'oof').score(_auc, {'mix': ['a', 'b']}, base='a')
        assert list(scores.index) == ['a', 'mix']
        diff = np.subtract(self._by_hand(project, {'a': 1, 'b': 1}), self._by_hand(project, {'a': 1}))
        assert scores.loc['mix', 'diff_mean'] == pytest.approx(diff.mean())
        assert scores.loc['mix', 'diff_std'] == pytest.approx(diff.std(ddof=1))
        assert scores.loc['mix', 'folds_higher'] == (diff > 0).sum()
        assert scores.loc['a', ['diff_mean', 'folds_higher']].tolist() == [0, 0]

    @pytest.mark.parametrize('library', LIBRARIES)
    def test_extra_predictions_are_matched_by_row(self, tmp_path, library):
        project = self._build(tmp_path / 'p', library)
        ds = project.get_collector('cv', 'oof').get_dataset(project.experimenters['cv'], include_row=True)
        same_as_a = np.full(90, np.nan)
        same_as_a[ds['row'].to_numpy()] = ds['a__target_1'].to_numpy()
        scores = project.analysis.stacking('cv', 'oof').score(
            _auc, {'x': 'x', 'x+b': ['x', 'b'], 'a+b': ['a', 'b']}, base='a', extra={'x': same_as_a})
        assert scores.loc['x', 'diff_mean'] == 0
        pd.testing.assert_series_equal(scores.loc['x+b'], scores.loc['a+b'], check_names=False)

    def test_extra_is_checked(self, tmp_path):
        project = self._build(tmp_path / 'p')
        sa = project.analysis.stacking('cv', 'oof')
        with pytest.raises(ValueError, match='has 10 rows'):
            sa.score(_auc, {'x': 'x'}, extra={'x': np.zeros(10)})
        with pytest.raises(ValueError, match='missing values'):
            sa.score(_auc, {'x': 'x'}, extra={'x': np.full(90, np.nan)})
        with pytest.raises(ValueError, match='name of a collected Trial'):
            sa.score(_auc, {'a': 'a'}, extra={'a': np.zeros(90)})
        with pytest.raises(ValueError, match='number of columns'):
            sa.score(_auc, {'m': ['a', 'x']}, extra={'x': np.zeros((90, 2))})

    def test_extra_needs_rows_tested_once(self, tmp_path):
        project = self._build(
            tmp_path / 'p', sp=ShuffleSplit(n_splits=3, test_size=0.5, random_state=0))
        sa = project.analysis.stacking('cv', 'oof')
        np.testing.assert_allclose(
            sa.score(_auc, {'m': ['a', 'b']}).loc['m', [0, 1, 2]].astype(float),
            self._by_hand(project, {'a': 1, 'b': 1}))
        with pytest.raises(ValueError, match='at most one test fold'):
            sa.score(_auc, {'x': 'x'}, extra={'x': np.zeros(90)})

    def test_all_probability_columns_reach_the_metric_together(self, tmp_path):
        from sklearn.metrics import log_loss
        project = self._build(tmp_path / 'p', output_var=None)
        shapes = []

        def metric(y, p):
            shapes.append((y.ndim, p.shape[1]))
            return log_loss(y, p)
        scores = project.analysis.stacking('cv', 'oof').score(metric, {'m': ['a', 'b']})
        assert set(shapes) == {(1, 2)}
        assert np.isfinite(scores.loc['m', 'mean'])

    def test_method_chooses_the_inner_aggregation(self, tmp_path):
        project = self._build(tmp_path / 'p', sp_v=KFold(n_splits=2))
        e = project.experimenters['cv']
        sa = project.analysis.stacking('cv', 'oof')

        def total(y, p):
            return p.sum()
        for method in ['mean', 'mode']:
            ds = project.get_collector('cv', 'oof').get_dataset(e, ['a'], method=method, include_fold=True)
            got = sa.score(total, {'a': 'a'}, method=method).loc['a', [0, 1, 2]].astype(float)
            np.testing.assert_allclose(got, ds.groupby('fold')['a__target_1'].sum())

    def test_a_group_name_means_the_average_of_its_trials(self, tmp_path):
        project = self._build(tmp_path / 'p')
        project.set_trial_grp('both')
        project.set_trial_grp('empty')
        sa = project.analysis.stacking('cv', 'oof')
        with pytest.raises(ValueError, match='has no Trials'):
            sa.score(_auc, {'m': 'empty'})
        project.add_to_trial_grp('both', ['a', 'b'])
        scores = sa.score(_auc, {
            'by hand': ['a', 'b'], 'nested': ['a', 'both'], 'same': {'a': .75, 'b': .25}}, base='both')
        assert list(scores.index) == ['both', 'by hand', 'nested', 'same']
        assert scores.loc['by hand', 'diff_mean'] == 0
        pd.testing.assert_series_equal(scores.loc['nested'], scores.loc['same'], check_names=False)
        with pytest.raises(ValueError, match='name of a Trial group'):
            sa.score(_auc, {'m': 'both'}, extra={'both': np.zeros(90)})

    def test_a_group_with_an_uncollected_trial_is_refused(self, tmp_path):
        project = self._build(tmp_path / 'p')
        project.set_trial_grp('g')
        project.add_to_trial_grp('g', 'a')
        project.chain_trial('a', 'waiting', grp='g')
        with pytest.raises(KeyError, match='waiting'):
            project.analysis.stacking('cv', 'oof').score(_auc, {'m': 'g'})

    def test_names_and_blends_are_checked(self, tmp_path):
        project = self._build(tmp_path / 'p')
        sa = project.analysis.stacking('cv', 'oof')
        with pytest.raises(KeyError, match='nope'):
            sa.score(_auc, {'m': ['a', 'nope']})
        with pytest.raises(KeyError, match='nope'):
            sa.score(_auc, {'a': 'a'}, base='nope')
        with pytest.raises(ValueError, match='twice'):
            sa.score(_auc, {'m': ['a', 'a']})
        with pytest.raises(ValueError, match='empty'):
            sa.score(_auc, {'m': []})
        with pytest.raises(ValueError, match='add up'):
            sa.score(_auc, {'m': {'a': 1, 'b': -1}})
        with pytest.raises(TypeError, match='StackingCollector'):
            project.analysis.stacking('cv', 'out')
