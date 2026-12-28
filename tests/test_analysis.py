import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, ShuffleSplit

from mllabs import Project, Trial
from mllabs.analysis import MetricAnalyzer, agg_folds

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
    def test_project_entry_uses_the_managed_experimenter(self, project, analyzer):
        assert isinstance(analyzer, MetricAnalyzer)
        assert analyzer.experimenter is project.experimenters['cv']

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
            'test', 'train', 'valid', 'missing_folds', 'processor', 'desc', 'tag',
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

    def test_nothing_collected(self, project, analyzer):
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
