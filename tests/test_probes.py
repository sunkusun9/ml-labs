import functools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mllabs import Project, view
from mllabs._view import table_data, view_settings

OUTSIDE = [1, 2]


@pytest.fixture
def project(tmp_path):
    project = Project(tmp_path / 'prj')
    project.datasets.set('train', pd.DataFrame({'f1': np.arange(6.0)}))
    return project


def summary(prj, scale=1):
    import numpy as np
    df = prj.datasets.get('train') * scale
    return {'table': df, 'array': np.arange(3), 'total': df['f1'].sum(),
            'note': 'ok', 'counts': {'a': 1}, 'pair': (1, 2)}


def failing(prj, at=0):
    if at == 1:
        raise RuntimeError('broke')
    return {'at': at}


def interrupted(prj):
    raise KeyboardInterrupt


class TestRun:
    def test_nothing_is_created_until_the_first_run(self, project):
        assert project.probes.list() == [] and project.probes.names() == []
        assert not (project.path / 'probes').exists()

    def test_results_code_and_arguments_are_kept(self, project):
        project.probes.run('sum', summary, scale=2)
        r = Project(project.path).probes.get('sum')
        assert (r.name, r.number, r.status, r.error) == ('sum', 1, 'done', None)
        assert r.params == {'scale': 2} and r.elapsed >= 0
        assert r.code.startswith('def summary(prj, scale=1):')
        assert r.keys() == ['table', 'array', 'total', 'note', 'counts', 'pair']
        pd.testing.assert_frame_equal(r['table'], pd.DataFrame({'f1': np.arange(6.0) * 2}))
        np.testing.assert_array_equal(r['array'], np.arange(3))
        assert (r['total'], r['note'], r['counts'], r['pair']) == (30.0, 'ok', {'a': 1}, (1, 2))
        with pytest.raises(KeyError, match='nope'):
            r['nope']

    def test_each_run_gets_its_own_record(self, project):
        project.probes.run('sum', summary)
        assert project.probes.run('sum', scale=3).number == 2
        assert [project.probes.get('sum', i)['total'] for i in (1, 2)] == [15.0, 45.0]
        assert project.probes.get('sum').number == 2

        def summary2(prj):
            return {'total': 0}

        project.probes.run('sum', summary2)
        assert 'summary2' in project.probes.get('sum', 3).code
        assert 'summary2' not in project.probes.get('sum', 1).code
        assert project.probes.run('sum')['total'] == 0

    def test_listing(self, project):
        project.probes.run('sum', summary, scale=2)
        project.probes.run('a', failing)
        rows = project.probes.list()
        assert [(r['name'], r['number']) for r in rows] == [('a', 1), ('sum', 1)]
        assert rows[1]['values']['total'] == 30.0 and rows[1]['values']['table'] == '<DataFrame>'
        assert [r['name'] for r in project.probes.list('sum')] == ['sum']
        assert 'sum' in project.probes and 'nope' not in project.probes
        assert project.probes.list('nope') == []

    def test_listing_looks_through_each_folder_once(self, project, monkeypatch):
        for _ in range(3):
            project.probes.run('a', failing)
        project.probes.run('b', failing)
        looked, numbers = [], project.probes._numbers
        monkeypatch.setattr(project.probes, '_numbers', lambda name: looked.append(name) or numbers(name))
        assert [(r['name'], r['number']) for r in project.probes.list()] == [('a', 1), ('a', 2), ('a', 3), ('b', 1)]
        assert looked == ['a', 'b']

    def test_a_failure_is_raised_and_recorded(self, project):
        with pytest.raises(RuntimeError, match='broke'):
            project.probes.run('f', failing, at=1)
        r = project.probes.get('f')
        assert (r.status, r.error['type'], r.error['message']) == ('error', 'RuntimeError', 'broke')
        assert "raise RuntimeError('broke')" in r.error['traceback']
        with pytest.raises(KeyboardInterrupt):
            project.probes.run('i', interrupted)
        assert project.probes.get('i').error['type'] == 'KeyboardInterrupt'

    def test_a_running_record_shows_as_running(self, project):
        def look(prj):
            return {'status': prj.probes.get('look').status}

        assert project.probes.run('look', look)['status'] == 'running'


class TestRunMany:
    def test_one_record_for_each_set_of_arguments(self, project):
        records = project.probes.run_many('sum', summary, [{'scale': 1}, {'scale': 2}, {}])
        assert [r.number for r in records] == [1, 2, 3]
        assert [r['total'] for r in records] == [15.0, 30.0, 15.0]
        again = project.probes.run_many('sum', params=[{'scale': 4}])
        assert (again[0].number, again[0]['total']) == (4, 60.0)

    def test_one_failure_does_not_stop_the_rest(self, project):
        records = project.probes.run_many('f', failing, [{'at': i} for i in range(3)])
        assert [r.status for r in records] == ['done', 'error', 'done']

    def test_all_arguments_are_checked_before_the_first_run(self, project):
        with pytest.raises(TypeError, match='typo'):
            project.probes.run_many('sum', summary, [{'scale': 1}, {'typo': 2}])
        with pytest.raises(ValueError, match='list of arguments'):
            project.probes.run_many('sum', summary, [])
        assert project.probes.names() == []


class TestSelfContained:
    def _refused(self, project, func, match, error=ValueError, **params):
        with pytest.raises(error, match=match):
            project.probes.run('x', func, **params)
        assert project.probes.names() == []

    def test_names_from_outside_are_listed_before_running(self, project):
        ran = []

        def uses(prj):
            ran.append(1)

            def helper():
                return [np.sum(v) for v in OUTSIDE]
            return helper()

        self._refused(project, uses, 'function: OUTSIDE, np, ran')
        assert ran == []

    def test_defaults_and_annotations_count_too(self, project):
        def default(prj, cols=OUTSIDE):
            return cols

        def annotated(prj: Project):
            return 1

        self._refused(project, default, 'OUTSIDE')
        self._refused(project, annotated, 'Project')

    def test_what_is_defined_inside_is_fine(self, project):
        def inside(prj, n=3):
            import math as m
            from os import path

            class Box:
                size = 2
                double = size * 2

            def fact(k):
                return 1 if k == 0 else k * fact(k - 1)
            total = sum(x for x in range(n))
            return {'v': [fact(n), Box.double, total, m.floor(1.5), path.basename('a/b')]}

        assert project.probes.run('x', inside)['v'] == [6, 4, 3, 1, 'b']

    def test_a_probe_may_call_itself(self, project):
        def down(prj, n=2):
            return {'n': n} if n == 0 else down(prj, n - 1)

        assert project.probes.run('x', down)['n'] == 0

    def test_a_module_loaded_already_is_shared(self, project):
        import json as outer
        outer.probe_marker = 7
        try:
            def shared(prj):
                import json
                return {'marker': json.probe_marker}
            assert project.probes.run('x', shared)['marker'] == 7
        finally:
            del outer.probe_marker

    def test_local_files_are_not_imported(self, project):
        def local(prj):
            import mock
            return mock

        def main(prj):
            import __main__
            return __main__

        def relative(prj):
            from . import things
            return things

        self._refused(project, local, 'local files: mock')
        self._refused(project, main, 'local files: __main__')
        self._refused(project, relative, 'local files')

    def test_installed_packages_are_imported(self, project):
        def installed(prj):
            import mllabs
            import sklearn.metrics
            return {'v': [mllabs.__name__, sklearn.metrics.__name__]}

        assert project.probes.run('x', installed)['v'] == ['mllabs', 'sklearn.metrics']

    def test_only_a_plain_function_is_taken(self, project):
        @functools.lru_cache
        def cached(prj):
            return 1

        def wrap(f):
            @functools.wraps(f)
            def inner(*a):
                return f(*a)
            return inner

        @wrap
        def decorated(prj):
            return 1

        self._refused(project, lambda prj: 1, 'defined with def', TypeError)
        self._refused(project, cached, 'defined with def', TypeError)
        self._refused(project, decorated, 'decorator')
        self._refused(project, eval('print'), 'defined with def', TypeError)

    def test_arguments_are_plain_data_that_fit(self, project):
        self._refused(project, summary, 'params', TypeError, scale=pd.DataFrame())
        self._refused(project, summary, 'typo', TypeError, typo=1)
        with pytest.raises(ValueError, match='Invalid probe name'):
            project.probes.run('a b', summary)
        with pytest.raises(KeyError, match='No probe named'):
            project.probes.run('never')


class TestStoredValues:
    def _one(self, project, func):
        return project.probes.run('x', func)

    def test_figures_and_files(self, project):
        pytest.importorskip('matplotlib')

        def draw(prj):
            from matplotlib.figure import Figure
            fig = Figure()
            ax = fig.subplots()
            ax.plot([1, 2])
            made = prj.path / 'made.csv'
            made.write_text('a\n1\n')
            return {'fig': fig, 'axes': ax, 'made': made}

        r = self._one(project, draw)
        (project.path / 'made.csv').unlink()
        assert r['fig'].read_bytes().startswith(b'\x89PNG')
        assert r['axes'].suffix == '.png'
        assert r['made'].read_text() == 'a\n1\n'
        assert 'data:image/png;base64,' in r._repr_markdown_()

    def test_a_value_that_cannot_be_stored_does_not_lose_the_rest(self, project):
        def mixed(prj):
            return {'bad': lambda: 1, 'good': 1}

        with pytest.warns(UserWarning, match="could not store 'bad'"):
            r = self._one(project, mixed)
        assert r.status == 'done' and r['good'] == 1
        with pytest.raises(KeyError, match='could not be stored'):
            r['bad']

    def test_other_shapes_of_return(self, project):
        def single(prj):
            return 3

        def nothing(prj):
            pass

        def odd(prj):
            import pandas as pd
            return {'a/b': pd.Series([1]), 0: {1: 'int key'}, 'nan': float('nan')}

        assert self._one(project, single)['result'] == 3
        assert self._one(project, nothing).keys() == []
        r = self._one(project, odd)
        assert list(r['a/b']) == [1] and r['0'] == {1: 'int key'} and math.isnan(r['nan'])

    def test_records_are_plain_files(self, project):
        project.probes.run('sum', summary)
        path = project.path / 'probes' / 'sum' / '1'
        assert {p.name for p in path.iterdir()} == {'code.py', 'record.json', 'files'}
        assert json.loads((path / 'record.json').read_text())['values']['note']['value'] == 'ok'


class TestReferences:
    def test_an_issue_refers_to_one_record(self, project):
        project.probes.run('sum', summary)
        i = project.issues.add('t', 'see @probe:sum')
        project.probes.run('sum', scale=2)
        assert project.issues.get(i).refs == ['@probe:sum/1']
        assert [x['id'] for x in project.issues.list(ref='@probe:sum')] == [i]
        assert project.issues.list(ref='@probe:sum/2') == []
        assert project.resolve('@probe:sum/1')['total'] == 15.0
        assert project.resolve('@probe:sum').number == 2
        assert project.issues.check() == []

    def test_a_reference_names_one_result(self, project):
        project.probes.run('sum', summary)
        project.probes.run('odd', "def odd(prj, bad=False):\n    if bad:\n        raise ValueError\n"
                                  "    return {'a/b c': 1, '0': 2}")
        with pytest.raises(ValueError):
            project.probes.run('odd', bad=True)
        i = project.issues.add('t', '@probe:sum/total\n\n@probe:{odd/a/b c} @probe:odd/0')
        project.probes.run('sum', scale=2)
        assert project.issues.get(i).refs == ['@probe:sum/1/total', '@probe:{odd/1/a/b c}', '@probe:odd/1/0']
        for ref in ('@probe:sum', '@probe:sum/1', '@probe:sum/1/total'):
            assert [x['id'] for x in project.issues.list(ref=ref)] == [i]
        for ref in ('@probe:sum/2', '@probe:sum/1/note'):
            assert project.issues.list(ref=ref) == []
        assert project.resolve('@probe:sum/1/total') == 15.0 and project.resolve('@probe:{odd/a/b c}') == 1
        assert project.issues.check() == []

    def test_missing_records_are_refused(self, project):
        project.probes.run('sum', summary)
        for ref in ('@probe:nope', '@probe:sum/9', '@probe:sum/x', '@probe:sum/1/x', '@probe:sum/9/total'):
            with pytest.raises(KeyError):
                project.issues.add('t', ref)


def viewed(prj):
    import matplotlib.figure
    import numpy as np
    import pandas as pd
    from mllabs import view
    wide = pd.DataFrame([[1, 2]], index=['lgb'], columns=pd.MultiIndex.from_tuples([('mean', 'a'), ('mean', 'b')]))
    return {'curve': view(pd.DataFrame({'trees': [1, 2], 'auc': [.5, .6], 0: [1, 2]}), 'line', x='trees', y=['auc', 0], hue=None),
            'wide': view(wide, 'bar', x=('mean', 'a'), y='index', bins=np.int64(3)),
            'array': view(np.zeros((2, 3)), 'heatmap', x=[0, 1, 2], y='index'),
            'typo': view(pd.DataFrame({'a': [1]}), 'bar', x='b'),
            'number': view(0.5, 'bar'),
            'figure': view(matplotlib.figure.Figure(), 'bar'),
            'cube': view(np.zeros((2, 2, 2)), 'heatmap'),
            'plain': pd.DataFrame({'a': [1]})}


class TestViews:
    def test_kept_beside_the_result(self, project):
        pytest.importorskip('matplotlib')
        with pytest.warns(UserWarning, match='without its view') as warned:
            project.probes.run('v', viewed)
        r = Project(project.path).probes.get('v')
        assert r.views == {'curve': {'kind': 'line', 'x': 'trees', 'y': ['auc', '0']},
                           'wide': {'kind': 'bar', 'x': 'mean / a', 'y': 'index', 'bins': 3},
                           'array': {'kind': 'heatmap', 'x': ['0', '1', '2'], 'y': 'index'}}
        assert list(r['curve'].columns) == ['trees', 'auc', 0] and r['number'] == 0.5
        assert r.status == 'done' and r['cube'].shape == (2, 2, 2) and list(r['typo']) == ['a']
        said = [str(w.message) for w in warned if 'without its view' in str(w.message)]
        assert len(said) == 4 and 'x: no column b. It has a, index' in said[0]

    @pytest.mark.parametrize('settings', [{'bins': np.zeros(2)}, {'bins': float('nan')}, {'kind': 'bar'}])
    def test_settings_are_plain_data(self, settings):
        with pytest.raises(ValueError):
            view_settings(view(pd.DataFrame({'a': [1]}), 'bar', **settings))

    def test_data_for_a_chart(self):
        df = pd.DataFrame({'n': [1.0, np.nan, np.inf], 'flag': [True, False, True], 'i': pd.array([1, None, 3], 'Int64'),
                           'c': pd.Categorical(['x', None, 'y']), 'index': [1, 2, 3]})
        found = table_data(df)
        json.dumps(found, allow_nan=False)
        assert [(c['name'], c['number'], c['values']) for c in found['columns']] == [
            ('(index)', True, [0, 1, 2]), ('n', True, [1, None, None]), ('flag', False, ['True', 'False', 'True']),
            ('i', True, [1, None, 3]), ('c', False, ['x', None, 'y']), ('index', True, [1, 2, 3])]
        assert [c['name'] for c in table_data(np.arange(3))['columns']] == ['index', 'value']
        pairs = pd.Series([1, 2], pd.MultiIndex.from_tuples([('a', 'b'), ('a', 'c')]))
        assert [c['name'] for c in table_data(pairs)['columns']] == ['level_0', 'level_1', 'value']
        with pytest.raises(ValueError, match='named a'):
            table_data(pd.DataFrame([[1, 2]], columns=['a', 'a']))

    def test_large_data_is_sampled(self):
        found = table_data(pd.DataFrame({'a': np.arange(20_000)}))
        values = found['columns'][1]['values']
        assert (found['rows'], found['shown_rows'], len(values)) == (20_000, 5000, 5000)
        assert values == sorted(values) and values[-1] > 15_000
        wide = table_data(np.zeros((3000, 1000)))
        assert (wide['shown_rows'], wide['shown_columns'], wide['all_columns']) == (1000, 200, 1001)

    def test_polars(self):
        pl = pytest.importorskip('polars')
        df = pl.DataFrame({'a': [1, None], 'b': ['x', 'y']})
        assert view_settings(view(df, 'bar', x='a', y='b')) == {'kind': 'bar', 'x': 'a', 'y': 'b'}
        assert [c['values'] for c in table_data(df)['columns']] == [[0, 1], [1, None], ['x', 'y']]
        assert [c['name'] for c in table_data(df['a'])['columns']] == ['index', 'a']
