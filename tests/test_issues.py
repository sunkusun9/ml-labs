import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ShuffleSplit

import mllabs
from mllabs import Issue, Pipeline, Predictor, Project, Trial
from mllabs import _issues
from mllabs._refs import KINDS, parse_ref

TREE = 'sklearn.tree.DecisionTreeClassifier'
EDGES = {'X': '{f1}', 'y': '{target}'}
PNG = b'\x89PNG fake'


class FakeFigure:
    def savefig(self, path, **kw):
        path.write_bytes(PNG)


@pytest.fixture
def data():
    return pd.DataFrame({'f1': np.arange(40.0), 'target': np.arange(40) % 2})


@pytest.fixture
def project(tmp_path, data):
    project = Project(tmp_path / 'prj')
    project.datasets.set('train', data)
    project.pipeline.set_datasource({'f1': 'numerical', 'target': 'binary'})
    project.pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                             method='transform', edges={'X': '{f1}'})
    project.pipeline.set_node('std', grp='scale')
    project.pipeline.build()
    project.set_trial(Trial('b16', TREE, EDGES))
    return project


@pytest.fixture
def full(project):
    e = project.set_experimenter('explore', 'train', sp=ShuffleSplit(1, random_state=0))
    e.collectors.set_collector(
        'acc', 'mllabs.collector.MetricCollector',
        {'__ref__': 'mllabs.Connector', '__params__': {}},
        params={'output_var': None,
                'metric_func': {'__callable__': 'sklearn.metrics.accuracy_score'}})
    t = project.set_trainer('final', 'train')
    t.predictor_defs.register(Predictor.from_trial(project.trials.get_by_name('b16')))
    return project


def _source(project, id):
    return (project.path / 'issues' / str(id) / 'issue.md').read_text(encoding='utf-8')


class TestLifecycle:
    def test_nothing_is_created_until_the_first_issue(self, project):
        assert project.issues.list() == [] and project.issues.check() == []
        assert not (project.path / 'issues').exists()

    def test_add_note_close_reopen(self, project):
        i = project.issues.add('소득 인코딩: "효과"', '본문')
        assert i == 1 and project.issues.add('second') == 2
        project.issues.note(i, 'a note')
        project.issues.close(i, 'supported', 'adopt it')
        issue = project.issues.get(i)
        assert (issue.title, issue.status) == ('소득 인코딩: "효과"', 'supported')
        assert issue.meta['closed']
        assert issue.text.index('본문') < issue.text.index('a note') < issue.text.index('adopt it')
        assert [r['id'] for r in project.issues.list(status='open')] == [2]
        project.issues.reopen(i, 'new data')
        issue = project.issues.get(i)
        assert issue.status == 'open' and 'closed' not in issue.meta
        assert 'adopt it' in issue.text

    def test_survives_a_new_project_object(self, project):
        project.issues.add('t', 'body')
        assert Project(project.path).issues.get(1).text == 'body'

    def test_refusals(self, project):
        issues = project.issues
        i = issues.add('t')
        with pytest.raises(ValueError):
            issues.add('  ')
        with pytest.raises(ValueError):
            issues.note(i, ' ')
        with pytest.raises(ValueError):
            issues.close(i, 'open', 'x')
        with pytest.raises(ValueError):
            issues.close(i, 'rejected', ' ')
        with pytest.raises(ValueError):
            issues.reopen(i, 'x')
        with pytest.raises(ValueError):
            issues.list(status='done')
        with pytest.raises(KeyError):
            issues.get(9)
        issues.close(i, 'rejected', 'x')
        with pytest.raises(ValueError):
            issues.close(i, 'supported', 'x')

    def test_hand_edits_survive_a_note(self, project):
        i = project.issues.add('t', 'body')
        path = project.path / 'issues' / '1' / 'issue.md'
        path.write_text('---\ntitle: plain title\nstatus: open\nowner: me\n---\nedited\n\n---\n\nrule\n')
        project.issues.note(i, 'more')
        issue = project.issues.get(i)
        assert issue.title == 'plain title' and issue.meta['owner'] == 'me'
        assert issue.text.startswith('edited\n\n---\n\nrule')


class TestReferences:
    def test_resolve_every_kind(self, full, data):
        full.issues.add('t', files={'a.csv': data})
        full.findings.add('f', 'text')
        full.content.add('eda', 'T', 'S', 'text')
        full.probes.run('p', 'def p(prj):\n    return {"a": 1}\n')
        full.code.set('tree', 'x = 1\n')
        full.artifacts.publish({'a': data}, title='t')
        found = {
            '@trial:b16': lambda o: o.name == 'b16',
            '@issue:1': lambda o: isinstance(o, Issue),
            '@data:train': lambda o: o.equals(data),
            '@pipeline:v1': lambda o: isinstance(o, Pipeline),
            '@node:std': lambda o: o.name == 'std',
            '@exp:explore': lambda o: o is full.experimenters['explore'],
            '@trainer:final': lambda o: o is full.trainers['final'],
            '@collector:explore/acc': lambda o: o.name == 'acc',
            '@predictor:final/b16': lambda o: o.name == 'b16',
            '@file:1/a.csv': lambda o: o.is_file(),
            '@finding:1': lambda o: o.conclusion == 'f',
            '@section:eda': lambda o: o.title == 'T',
            '@probe:p': lambda o: o['a'] == 1,
            '@code:tree': lambda o: o == 'x = 1\n',
            '@artifact:1': lambda o: o.version == 1,
        }
        assert {parse_ref(ref)[0] for ref in found} == set(KINDS)
        for ref, right in found.items():
            assert right(full.resolve(ref)), ref
            id = full.issues.add('mentions', ref)
            assert id in [i['id'] for i in full.issues.list(ref=ref)], ref

    def test_every_kind_has_a_page(self):
        refs = Path(mllabs.__file__).parents[1] / 'mllabd' / 'frontend' / 'src' / 'refs.js'
        assert set(re.findall(r"case '([a-z]+)':", refs.read_text())) == set(KINDS)

    @pytest.mark.parametrize('ref', [
        '@trial:no', '@issue:9', '@issue:x', '@data:no', '@data:train/v9', '@pipeline:v9',
        '@pipeline:x', '@node:no', '@node:std/v0', '@node:std/v9', '@exp:no', '@trainer:no',
        '@collector:explore/no', '@collector:explore', '@predictor:final/no', '@file:9/a',
        '@finding:9', '@section:no', '@probe:no', '@probe:no/x', '@artifact:9', '@artifact:x', '@code:no'])
    def test_missing_target(self, full, ref):
        with pytest.raises(KeyError):
            full.resolve(ref)
        with pytest.raises(KeyError):
            full.issues.add('t', f'see {ref}')
        assert len(full.issues) == 0

    @pytest.mark.parametrize('ref', ['b16', '@b16', '@trail:b16', '@trial:', 'x @trial:b16'])
    def test_malformed(self, project, ref):
        with pytest.raises(ValueError):
            project.resolve(ref)

    def test_versions_are_pinned_on_write(self, project, data):
        project.issues.add('on @data:train', '@node:std')
        project.datasets.set('train', data.assign(f2=1))
        project.issues.note(1, '@data:train')
        issue = project.issues.get(1)
        assert issue.title == 'on @data:train/v1'
        assert issue.refs == ['@data:train/v1', '@node:std/v1', '@data:train/v2']

    def test_code(self, project):
        project.code.set('tree', 'x = 1\n')
        project.issues.add('t', 'made with @code:tree')
        project.code.set('tree', 'x = 2\n')
        project.issues.note(1, 'then @code:tree')
        assert project.issues.get(1).refs == ['@code:tree/v1', '@code:tree/v2']
        assert project.resolve('@code:tree/v1') == 'x = 1\n' and project.resolve('@code:tree') == 'x = 2\n'
        assert len(project.issues.list(ref='@code:tree')) == len(project.issues.list(ref='@code:tree/v2')) == 1
        assert project.issues.list(ref='@code:tree/v3') == []
        for ref in ('@code:no', '@code:tree/v9', '@code:tree/x', '@code:../code/tree'):
            with pytest.raises((KeyError, ValueError)):
                project.issues.add('t', ref)
        project.remove_code_version('tree', 1)
        assert [p['target'] for p in project.issues.check()] == ['@code:tree/v1']

    def test_list_by_ref(self, project):
        project.issues.add('a', '@trial:b16, @data:train')
        project.issues.add('b')
        project.issues.close(2, 'supported', 'see @issue:1.')

        def ids(ref):
            return [r['id'] for r in project.issues.list(ref=ref)]

        assert ids('@trial:b16') == [1] and ids('@trial:b1') == []
        assert ids('@data:train') == [1] and ids('@data:train/v2') == []
        assert ids('@issue:1') == [2]

    def test_what_is_and_is_not_a_reference(self, project):
        project.set_experimenter('한글 이름', 'train', sp=ShuffleSplit(1, random_state=0))
        text = ('@trial:b16이 좋다. @someone me@trial:zzz `@trial:zzz`\n\n'
                '```python\n@trial:zzz\n```\n\n@exp:{한글 이름}')
        project.issues.add('t', text)
        issue = project.issues.get(1)
        assert issue.refs == ['@trial:b16', '@exp:{한글 이름}']
        assert issue.text == text
        with pytest.raises(ValueError, match='braces'):
            project.issues.note(1, '@trial:한글')

    def test_check_reports_what_broke_later(self, project):
        project.issues.add('t', '@trial:b16', files={'a.png': FakeFigure()})
        assert project.issues.check() == []
        project.remove_trial('b16')
        project.issues.file(1, 'a.png').unlink()
        assert [p['target'] for p in project.issues.check()] == ['@trial:b16', 'files/a.png']
        assert [r['id'] for r in project.issues.list(ref='@trial:b16')] == [1]


def results(prj, n=2):
    import pandas as pd
    table = pd.DataFrame({'auc': [0.123456789] * n, 'a|b': ['x\ny'] * n})
    return {'t': table, 'named': table.set_axis([f'm{i}' for i in range(n)]).rename_axis('model'),
            's': table['auc'], 'best': 0.987654321, 'n': 12, 'list': [1, 2], 'obj': {1, 2}}


class TestProbeValues:
    def test_a_table_is_written_with_its_source(self, project):
        project.probes.run('r', results)
        project.issues.add('t', 'Scores:\n{{probe:r/named}}\nend')
        project.probes.run('r', results)
        assert project.issues.get(1).text == (
            'Scores:\n\n| model | auc | a\\|b |\n| --- | --- | --- |\n'
            '| m0 | 0.123457 | x y |\n| m1 | 0.123457 | x y |\n\nFrom @probe:r/1, `named`\n\nend')
        project.issues.note(1, '{{probe:r/1/t}}')
        assert '| auc | a\\|b |\n| --- | --- |\n| 0.123457 | x y |' in project.issues.get(1).text
        project.issues.note(1, '{{probe:r/s}}')
        assert '| auc |\n| --- |\n| 0.123457 |' in project.issues.get(1).text
        assert project.issues.get(1).refs == ['@probe:r/1', '@probe:r/2']

    def test_a_polars_table(self, project):
        pytest.importorskip('polars')
        project.probes.run('pl', "def f(prj):\n    import polars as pl\n"
                                 "    return {'t': pl.DataFrame({'a': [1, None], 'b': ['x', 'y']})}\n")
        project.issues.add('t', '{{probe:pl/t}}')
        assert project.issues.get(1).text.startswith('| a | b |\n| --- | --- |\n| 1 | x |\n|  | y |')

    def test_a_number_goes_into_the_sentence(self, project):
        project.probes.run('r', results)
        project.issues.add('t', 'AUC {{probe:r/best}} of {{probe:r/1/n}}, `{{probe:no/x}}`')
        assert project.issues.get(1).text == (
            'AUC 0.987654 (@probe:r/1) of 12 (@probe:r/1), `{{probe:no/x}}`')

    @pytest.mark.parametrize('text,error,why', [
        ('see {{probe:r/t}}', ValueError, 'line of its own'), ('{{probe:r/list}}', ValueError, 'not a table'),
        ('{{probe:r/obj}}', ValueError, 'it is a set'), ('{{probe:r}}', ValueError, 'name a value'),
        ('{{probe:r/no}}', KeyError, "no 'no'"), ('{{probe:x/t}}', KeyError, 'No probe'),
        ('{{probe:r/2/t}}', ValueError, '60 rows')])
    def test_refused(self, project, text, error, why):
        project.probes.run('r', results)
        project.probes.run('r', results, n=60)
        with pytest.raises(error, match=why):
            project.issues.add('t', text.replace('r/t', 'r/1/t'))
        assert len(project.issues) == 0


class TestEdit:
    def test_replaces_one_piece(self, project):
        project.issues.add('t', 'AUC is 0.91 with @trial:b16')
        project.issues.close(1, 'supported', 'done')
        before = project.issues.get(1)
        project.remove_trial('b16')
        project.issues.edit(1, '0.91', '0.92 on @data:train')
        after = project.issues.get(1)
        assert after.text == before.text.replace('0.91', '0.92 on @data:train/v1')
        assert after.meta == before.meta

    def test_refusals_change_nothing(self, project):
        project.issues.add('t', 'a b a')
        before = _source(project, 1)
        for old, new, why in [('a', 'x', 'found 2 times'), ('z', 'x', 'found 0 times'),
                              ('', 'x', 'needs the text'), ('b', '@trial:no', '@trial:no')]:
            with pytest.raises((ValueError, KeyError), match=why):
                project.issues.edit(1, old, new)
        with pytest.raises(KeyError):
            project.issues.edit(9, 'a', 'b')
        assert _source(project, 1) == before


class TestFiles:
    def test_every_source(self, project, data, tmp_path):
        source = tmp_path / 'sol.txt'
        source.write_text('hi')
        project.issues.add('t', '[scores](folds.csv) and ![auc](auc.png) `[x](sol.txt)`', files={
            'folds.csv': data, 'auc.png': FakeFigure(), 'sol.txt': source, 'extra.png': FakeFigure()})
        issue = project.issues.get(1)
        assert issue.files == ['auc.png', 'extra.png', 'folds.csv', 'sol.txt']
        assert issue.text == ('[scores](files/folds.csv) and ![auc](files/auc.png) `[x](sol.txt)`\n\n'
                              '[sol.txt](files/sol.txt)\n\n![extra.png](files/extra.png)')
        assert pd.read_csv(project.issues.file(1, 'folds.csv'), index_col=0).shape == data.shape
        assert source.exists()

    def test_later_note_links_an_earlier_file(self, project):
        project.issues.add('t', files={'a.png': FakeFigure()})
        project.issues.note(1, 'again ![a](a.png), @file:1/b.png', files={'b.png': FakeFigure()})
        assert project.issues.get(1).text.count('](files/a.png)') == 2
        assert project.issues.check() == []

    def test_name_reuse_is_refused_and_keeps_the_original(self, project, data):
        project.issues.add('t', files={'a.csv': data})
        before = _source(project, 1)
        with pytest.raises(ValueError, match='already has'):
            project.issues.note(1, 'x', files={'a.csv': data.head(1)})
        assert _source(project, 1) == before
        assert len(pd.read_csv(project.issues.file(1, 'a.csv'))) == len(data)

    @pytest.mark.parametrize('name,value,error', [
        ('../a.csv', pd.DataFrame(), ValueError), ('a b.csv', pd.DataFrame(), ValueError),
        ('.hidden', pd.DataFrame(), ValueError), ('a.txt', pd.DataFrame(), ValueError),
        ('fig', FakeFigure(), ValueError), ('a.bin', object(), TypeError),
        ('a.bin', '/no/such/file', FileNotFoundError)])
    def test_bad_attachment_writes_nothing(self, project, name, value, error):
        with pytest.raises(error):
            project.issues.add('t', files={name: value})
        assert not (project.path / 'issues').exists()

    def test_failed_write_leaves_nothing_behind(self, project, data):
        class Broken:
            def savefig(self, path, **kw):
                path.write_bytes(b'half')
                raise RuntimeError('boom')

        with pytest.raises(RuntimeError):
            project.issues.add('t', files={'a.png': Broken()})
        assert len(project.issues) == 0 and project.issues.add('t') == 1
        with pytest.raises(RuntimeError):
            project.issues.note(1, 'x', files={'a.csv': data, 'b.png': Broken()})
        assert project.issues.get(1).files == [] and project.issues.get(1).text == ''

    def test_large_file_warns(self, project, monkeypatch):
        monkeypatch.setattr(_issues, 'LARGE_FILE', 1)
        with pytest.warns(UserWarning, match='large'):
            project.issues.add('t', files={'a.png': FakeFigure()})

    def test_notebook_rendering_embeds_images_only(self, project, data):
        project.issues.add('t', files={'a.png': FakeFigure(), 'b.csv': data})
        md = project.issues.get(1)._repr_markdown_()
        assert '![a.png](data:image/png;base64,' in md
        assert '[b.csv](files/b.csv)' in md

    def test_real_figure(self, project):
        figure = pytest.importorskip('matplotlib.figure')
        fig = figure.Figure()
        fig.subplots().plot([1, 2])
        project.issues.add('t', files={'a.png': fig})
        assert project.issues.file(1, 'a.png').read_bytes().startswith(b'\x89PNG')
