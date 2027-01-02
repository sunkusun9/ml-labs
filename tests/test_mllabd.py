import io
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

pytest.importorskip('fastapi')
pytest.importorskip('httpx')
pytest.importorskip('markdown_it')
pytest.importorskip('multipart')
uvicorn = pytest.importorskip('uvicorn')

from fastapi.testclient import TestClient

from mllabd import environment, jobs
from mllabd.__main__ import announced, main
from mllabd.app import SHOWN, create_app, open_project
from mllabd.markdown import render
from mllabs import LockedError, Project, Trial, _findings, _issues, _probes
from mllabs._lock import OperationLock
from mllabs._records import TRIAL_STATES
from mllabs._refs import KINDS
from mllabs_client import (
    LISTS as client_lists, STATUSES as client_statuses, _print_status, _print_values, main as client_main,
)

URL = 'http://127.0.0.1:8765'
PNG = b'\x89PNG fake'


@pytest.fixture
def project(tmp_path):
    project = Project(tmp_path / 'prj')
    project.set_trial(Trial('b16', 'sklearn.tree.DecisionTreeClassifier', {'X': '{f1}', 'y': '{t}'}))
    return project


@pytest.fixture
def client(project):
    return TestClient(create_app(project), base_url=URL, headers={'origin': URL})


def probe(prj, n=2):
    import pandas as pd
    return {'auc': 0.5, 'nan': float('nan'), 'table': pd.DataFrame({'<b>': range(n)}), 'arr': pd.array([1])}


def drawn(prj):
    import numpy as np
    import pandas as pd
    from mllabs import view
    return {'a b': view(pd.DataFrame({'name': ['x', 'y'], 'n': [1, None]}), 'bar', x='n', y='name'),
            'wide': np.zeros((2, 40)), 'cube': np.zeros((2, 2, 2)), 'number': 1}


def broken(prj):
    raise RuntimeError('boom')


class TestIssues:
    def test_write_and_read(self, client, project):
        r = client.post('/api/issues', data={'title': '첫 이슈', 'text': '@trial:b16 ![a](그림.png)'},
                        files=[('files', ('그림.png', PNG)), ('files', ('x.svg', b'<svg/>'))])
        assert r.json() == {'id': 1}
        client.post('/api/issues/1/note', data={'text': '**more**'})
        client.post('/api/issues/1/close', data={'text': 'done', 'status': 'supported'})
        issue = client.get('/api/issues/1').json()
        assert issue['status'] == 'supported' and issue['refs'] == ['@trial:b16']
        [part] = issue['parts']
        assert '<strong>more</strong>' in part['html']
        assert '/api/issues/1/files/%EA%B7%B8%EB%A6%BC.png' in part['html']
        client.post('/api/issues/1/reopen', data={'text': 'again'})
        assert project.issues.get(1).status == 'open'
        image = client.get('/api/issues/1/files/그림.png')
        assert image.content == PNG and image.headers['content-type'] == 'image/png'
        svg = client.get('/api/issues/1/files/x.svg')
        assert svg.headers['content-disposition'].startswith('attachment')

    def test_findings(self, client, project):
        project.probes.run('p', probe)
        project.issues.add('t', 'x')
        project.findings.add('a', '**so** @probe:p @issue:1 <script>x</script>', tags=['m'])
        project.findings.add('b', '@finding:1')
        assert [f['id'] for f in client.get('/api/findings').json()] == [2, 1]
        assert [f['id'] for f in client.get('/api/findings?ref=@finding:1').json()] == [2]
        found = client.get('/api/findings/1').json()
        assert found['conclusion'] == 'a' and found['refs'] == ['@probe:p/1', '@issue:1']
        [part] = found['parts']
        assert '<strong>so</strong>' in part['html'] and '<script>' not in part['html']
        assert [f['id'] for f in found['findings']] == [2] and found['mentioned_by'] == []
        for path in ('/api/probes/p/1', '/api/issues/1'):
            assert [f['id'] for f in client.get(path).json()['findings']] == [1]
        assert client.get('/api/findings/9').status_code == 404

    def test_a_result_of_a_probe_on_its_own_line_is_a_part(self, client, project, capsys):
        project.probes.run('c', drawn)
        text = ('**a**\n@probe:{c/a b}  \nb @probe:c/wide\n@probe:c\n\n- x\n  @probe:c/wide\n\n'
                '```\n@probe:c/wide\n```\n\n@probe:c/wide')
        project.findings.add('a', text)
        project.issues.add('t', text)
        project.findings.add('empty')
        for path in ('/api/findings/1', '/api/issues/1'):
            before, chart, between, last = client.get(path).json()['parts']
            assert before == {'html': '<p><strong>a</strong></p>\n'}
            assert chart == {'ref': '@probe:{c/1/a b}'} and last == {'ref': '@probe:c/1/wide'}
            assert 'b @probe:c/1/wide\n@probe:c/1</p>' in between['html'] and '<code>@probe:c/wide' in between['html']
        assert client.get('/api/findings/2').json()['parts'] == []
        assert [i['id'] for i in client.get('/api/probes/c/1').json()['mentioned_by']] == [1]
        shown = client.get('/api/show', params={'ref': 'probe:{c/a b}'}).json()
        assert shown['ref'] == '@probe:{c/1/a b}' and [v['key'] for v in shown['values']] == ['a b']
        assert [f['id'] for f in shown['findings']] == [1]
        assert client.get('/api/show?ref=probe:c/no').status_code == 404
        assert 'parts' not in client.get('/api/show?ref=finding:1').json()

    def test_list_and_mentions(self, client, project):
        project.issues.add('a', '@trial:b16')
        project.issues.add('b', 'see @issue:1')
        assert [i['id'] for i in client.get('/api/issues').json()] == [2, 1]
        assert [i['id'] for i in client.get('/api/issues?ref=@trial:b16').json()] == [1]
        assert [i['id'] for i in client.get('/api/issues/1').json()['mentioned_by']] == [2]

    def test_errors_say_why_and_write_nothing(self, client, project):
        assert client.get('/api/issues/9').status_code == 404
        r = client.post('/api/issues', data={'title': 't', 'text': '@trial:no'})
        assert r.status_code == 404 and '@trial:no' in r.json()['detail']
        assert client.post('/api/issues', data={'title': ''}).status_code == 400
        same = [('files', ('a.txt', b'1')), ('files', ('a.txt', b'2'))]
        assert client.post('/api/issues', data={'title': 't'}, files=same).status_code == 400
        bad = [('files', ('../a.txt', b'1'))]
        assert client.post('/api/issues', data={'title': 't'}, files=bad).status_code == 400
        assert len(project.issues) == 0

    def test_html_in_a_body_is_not_run(self, client, project):
        project.issues.add('t', '<script>x</script> [a](javascript:x)')
        html = client.get('/api/issues/1').json()['parts'][0]['html']
        assert '<script' not in html and 'href="javascript' not in html


class TestFormulas:
    @pytest.mark.parametrize('text, formula', [
        ('$a_1 * b * c$', 'a_1 * b * c'), ('so $x<1$, and', 'x&lt;1'), ('$h$ is 5', 'h'), ('($x$)', 'x'),
        (r'$\{a\}$', r'\{a\}'), (r'$5\$ + x$', r'5\$ + x'), ('위험비 $r$은', 'r'), ('a\n$x$\nb', 'x'),
    ])
    def test_in_a_sentence(self, text, formula):
        assert f'<code class="math">{formula}</code>' in render(text)

    @pytest.mark.parametrize('text', [
        'from $5 to $10', '$5/$10', 'US$5 and US$7', '10$ or 20$', r'\$a$', '$ a $', '$$', '$', 'a $b', '`$a$`', 'to $10, `$x$`',
        '```\n$$\na\n$$\n```', '    $$a$$', '$$\na', '$$\na\n\nb\n$$', '$a\n\nb$',
    ])
    def test_other_dollars_stay(self, text):
        html = render(text)
        assert 'math' not in html and '$' in html

    @pytest.mark.parametrize('text', [
        '$$a\n= b$$', '$$\na\n= b\n$$', 'before\n$$\na\n= b\n$$\nafter', '- x\n\n  $$\n  a\n  = b\n  $$',
        '> $$\n> a\n> = b\n> $$',
    ])
    def test_on_its_own_lines(self, text):
        assert '<div class="math"><code class="math">a\n= b</code></div>' in render(text)

    def test_a_large_one_inside_a_sentence(self):
        assert render('so $$a$$ here') == '<p>so <code class="math display">a</code> here</p>\n'

    def test_html_is_not_run(self):
        for text in ('$<script>x</script>$', '$$\n<script>x</script>\n$$', 'a $$<script>x</script>$$'):
            assert '<script' not in render(text) and '&lt;script&gt;' in render(text)

    def test_every_text_is_read_the_same_way(self, client, project):
        project.findings.add('a', '$x$')
        project.content.add('s', 'S', 'sum', text='$x$')
        project.describe(description='$x$')
        for html in (client.get('/api/findings/1').json()['parts'][0]['html'],
                     client.get('/api/content/read?html=true&name=s').json()['blocks'][0]['html'],
                     client.get('/api/project').json()['html']):
            assert html == '<p><code class="math">x</code></p>\n'


def notebook(*outputs, **code):
    cells = [{'cell_type': 'markdown', 'source': ['# 제목\n', '<script>x</script> ![p](attachment:a.png)'],
              'attachments': {'a.png': {'image/png': 'QUJD'}}},
             {'cell_type': 'raw', 'source': 'raw'},
             {'cell_type': 'code', 'source': ['a = 1\n', 'a'], 'execution_count': 2, 'outputs': list(outputs), **code}]
    return json.dumps({'cells': cells, 'metadata': {}, 'nbformat': 4}).encode()


def result(**data):
    return {'output_type': 'execute_result', 'data': {k.replace('_', '/'): v for k, v in data.items()}}


class TestFiles:
    @pytest.fixture
    def view(self, client, project):
        def view(name, content):
            id = project.issues.add('t', '')
            client.post(f'/api/issues/{id}/note', data={'text': 'x'}, files=[('files', (name, content))])
            r = client.get(f'/api/issues/{id}/files/{name}/view')
            assert r.status_code == 200 and r.json()['name'] == name and r.json()['size'] == len(content)
            return r.json()
        return view

    def test_text(self, view):
        assert view('a.py', 'x = "가"\n'.encode()) == {
            'name': 'a.py', 'size': 10, 'cut': False, 'kind': 'text', 'text': 'x = "가"\n'}
        for name in ('a.html', 'a.svg', 'Makefile'):
            assert view(name, b'<script>x</script>')['text'] == '<script>x</script>'
        assert view('a.txt', b'\xef\xbb\xbfbom')['text'] == 'bom'
        assert view('a.txt', b'')['text'] == ''
        for content in (b'a\0b', b'\xff\xfe\x00', '가'.encode('cp949')):
            assert view('b.txt', content)['kind'] == 'binary'
        assert view('a.png', PNG)['kind'] == 'image'
        shown = view('a.md', b'**b** <script>x</script>')
        assert shown['kind'] == 'markdown' and '<strong>b' in shown['html'] and '<script' not in shown['html']

    def test_long_text_is_cut_at_a_line(self, view, monkeypatch):
        monkeypatch.setattr('mllabd.viewer.TEXT_BYTES', 10)
        shown = view('a.txt', '가나\n다라\n'.encode())
        assert shown['cut'] and shown['text'] == '가나\n'
        assert view('a.txt', '가나다라마'.encode())['text'] == '가나다'
        assert not view('a.txt', b'0123456789')['cut']

    def test_csv(self, view):
        shown = view('a.csv', 'id,v\n007,"a, b\nc"\n\n1.50,\n'.encode())
        assert shown['rows'] == [['id', 'v'], ['007', 'a, b\nc'], ['1.50', '']]
        assert (shown['n_rows'], shown['n_columns']) == (2, 2)
        wide = view('a.tsv', ('\t'.join('x' * 40) + '\n').encode() * 200)
        assert len(wide['rows']) == 31 and len(wide['rows'][0]) == 30 and (wide['n_rows'], wide['n_columns']) == (199, 40)
        assert view('a.csv', b'')['rows'] == []
        assert view('a.csv', b'"' + b'x' * 200_000)['kind'] == 'text'

    def test_notebook(self, view):
        table = '<div><style>td{}</style><table border="1" onclick="x"><tr><td colspan="2" onclick="x">&lt;b&gt;' \
                '<img src=x onerror=y>1</td></tr></table><p>1 rows</p></div>'
        shown = view('n.ipynb', notebook(
            {'output_type': 'stream', 'name': 'stdout', 'text': ['a\n', 'b']},
            result(text_html=[table], text_plain='plain'),
            result(text_html='<div><script>draw()</script></div>', text_plain='Figure'),
            result(text_html='<input><table><tr><td>1</td></tr></table>', text_plain='Model()'),
            result(image_png='QU\nJD\n', text_plain='<Figure>'),
            result(application_x='1'),
            {'output_type': 'error', 'ename': 'E', 'evalue': 'v', 'traceback': ['\x1b[0;31mE\x1b[0m: v']}))
        text, raw, code = shown['cells']
        assert 'src="data:image/png;base64,QUJD"' in text['html'] and '<script' not in text['html']
        assert raw == {'kind': 'raw', 'text': 'raw'} and code['text'] == 'a = 1\na' and code['count'] == 2
        outputs = code['outputs']
        assert outputs[0]['text'] == 'a\nb'
        assert outputs[1]['html'] == '<table><tr><td colspan="2">&lt;b&gt;1</td></tr></table><p>1 rows</p>'
        assert [o.get('text') for o in outputs[2:4]] == ['Figure', 'Model()']
        assert outputs[4] == {'kind': 'image', 'src': 'data:image/png;base64,QUJD'}
        assert outputs[5]['text'] == 'Not shown: application/x'
        assert outputs[6] == {'kind': 'error', 'text': 'E: v', 'cut': False}

    def test_what_is_not_a_notebook_is_text(self, view):
        for content in (b'{', b'[]', b'{"cells": [{}]}', b'{"worksheets": []}', b'{"cells": 1}'):
            assert view('n.ipynb', content)['kind'] == 'text'

    def test_files_of_probes_and_artifacts(self, client, project, tmp_path):
        (tmp_path / 'a.py').write_text('a')
        project.probes.run('f', "def f(prj, path):\n    from pathlib import Path\n    return {'kept': Path(path)}",
                           path=str(tmp_path / 'a.py'))
        file = client.get('/api/probes').json()[0]['opens']['kept']['file']
        project.artifacts.publish([tmp_path / 'a.py'], title='t')
        for base, name in (('/api/probes/f/1', file), ('/api/artifacts/1/1', 'a.py')):
            assert client.get(f'{base}/files/{name}/view').json()['text'] == 'a'
            assert client.get(f'{base}/files/no/view').status_code == 404
        assert client.get('/api/probes/f/1/files/record.json/view').status_code == 404


class TestProbes:
    def test_read(self, client, project):
        project.probes.run('p', probe, n=150)
        with pytest.raises(RuntimeError):
            project.probes.run('q', broken)
        project.issues.add('t', '@probe:p')
        assert {p['name'] for p in client.get('/api/probes').json()} == {'p', 'q'}
        p = client.get('/api/probes/p/1').json()
        values = {v['key']: v for v in p['values']}
        assert values['auc']['text'] == '0.5' and values['nan']['text'] == 'NaN'
        assert values['table']['rows'] == 150 and '<b>' not in values['table']['html']
        assert p['params'] == {'n': '150'} and 'def probe' in p['code']
        assert [i['id'] for i in p['mentioned_by']] == [1]
        assert client.get(f"/api/probes/p/1/files/{values['arr']['file']}").status_code == 200
        assert client.get('/api/probes/p/1/files/code.py').status_code == 404
        assert client.get('/api/probes/q/1').json()['error']['message'] == 'boom'

    def test_charts(self, client, project, capsys):
        project.probes.run('c', drawn)
        shown = client.get('/api/show?ref=probe:c').json()['values']
        _print_values('probe:c', shown)
        assert '  view: bar, x=n, y=name\n' in capsys.readouterr().out
        values = {v['key']: v for v in client.get('/api/probes/c/1').json()['values']}
        assert values['a b']['view'] == {'kind': 'bar', 'x': 'n', 'y': 'name'}
        assert (values['wide']['rows'], values['wide']['columns']) == (2, 40) and '<th>30</th>' not in values['wide']['html']
        assert 'html' not in values['cube'] and '(2, 2, 2)' in values['cube']['text']
        listed = client.get('/api/probes').json()[0]
        assert listed['opens'] == {'a b': {'kind': 'DataFrame', 'chart': 'bar'}, 'wide': {'kind': 'ndarray', 'chart': None},
                                   'cube': {'kind': 'ndarray', 'chart': None}}
        assert client.get('/api/probes/c/1/value', params={'key': 'a b'}).json() == values['a b']
        assert client.get('/api/probes/c/1/value?key=no').status_code == 404
        data = client.get('/api/probes/c/1/data', params={'key': 'a b'}).json()
        assert [c['name'] for c in data['columns']] == ['index', 'name', 'n']
        assert data['columns'][2]['values'] == [1, None]
        assert client.get('/api/probes/c/1/data?key=no').status_code == 404
        assert client.get('/api/probes/c/1/data?key=cube').status_code == 400
        assert client.get('/api/probes/c/1/data?key=number').status_code == 400


TREE = 'sklearn.tree.DecisionTreeClassifier'


@pytest.fixture(scope='class')
def worked(tmp_path_factory):
    project = Project(tmp_path_factory.mktemp('worked') / 'prj')
    df = pd.DataFrame({'f1': range(40), 'f2': [i % 7 for i in range(40)],
                       't': [i % 2 for i in range(40)]})
    project.datasets.set('train', df)
    project.datasets.set('train', df.assign(f2=0.5), note='flat f2')
    project.pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                             method='transform')
    project.pipeline.set_node('std', 'scale', edges={'X': '{f1, f2}'})
    project.pipeline.set_node('std2', 'scale', edges={'X': 'std:(*)'})
    project.pipeline.build()
    project.set_experimenter('cv', 'train', sp=KFold(4))
    project.set_experimenter('idle', 'train', data_version=1, sp=KFold(3), sp_v=KFold(2))
    project.set_collector('cv', 'acc', 'mllabs.collector.MetricCollector', 'mllabs.Connector',
                          params={'output_var': None,
                                  'metric_func': {'__callable__': 'sklearn.metrics.accuracy_score'}})
    edges = {'X': 'std2:(*)', 'y': '{t}'}
    project.set_trials([
        Trial('good', TREE, edges, params={'max_depth': 2}, desc='shallow'),
        Trial('bad', TREE, edges, params={'max_depth': -1}),
        Trial('waiting', TREE, edges),
    ])
    project.build('cv')
    project.exp('cv', ['good', 'bad'])
    project.set_trainer('full', 'train')
    project.promote('full', ['good'], 'cv')
    return project


class TestRecords:
    @pytest.fixture
    def client(self, worked, monkeypatch):
        reopened = Project(worked.path)

        def no_data(*args):
            raise AssertionError('read a dataset')
        monkeypatch.setattr(reopened.datasets, 'get', no_data)
        return TestClient(create_app(reopened), base_url=URL)

    def test_trials(self, client):
        found = client.get('/api/trials').json()
        assert found['experimenters'] == ['cv', 'idle'] and found['folds'] == 4
        assert found['experimenter']['metrics'] == ['acc']
        trials = {t['name']: t for t in found['trials']}
        assert {n: t['state'] for n, t in trials.items()} == {
            'good': 'done', 'bad': 'error', 'waiting': 'not_started'}
        assert {n: t['ran'] for n, t in trials.items()} == {'good': True, 'bad': True, 'waiting': False}
        assert trials['good']['scores']['acc']['folds'] == 4
        assert 0 <= trials['good']['scores']['acc']['test'] <= 1
        idle = client.get('/api/trials?experimenter=idle').json()
        assert idle['folds'] == 6 and {t['state'] for t in idle['trials']} == {'not_started'}
        assert client.get('/api/trials?experimenter=no').status_code == 404

    def test_a_stopped_run_is_partial(self, client, worked):
        worked.trials.record('waiting', 'idle', 0, 0, 1, 'built')
        try:
            found = client.get('/api/trials?experimenter=idle').json()['trials']
        finally:
            worked.trials.remove_hist('waiting', 'idle')
        assert {t['name']: t['state'] for t in found}['waiting'] == 'partial'

    def test_trials_of_another_version_are_mismatched(self, tmp_path):
        project = Project(tmp_path / 'prj')
        project.datasets.set('train', pd.DataFrame({'f1': range(20), 't': [0, 1] * 10}))
        project.set_experimenter('cv', 'train', sp=KFold(2))
        edges = {'X': '{f1}', 'y': '{t}'}
        project.set_trials([Trial('ok', TREE, edges), Trial('half', TREE, edges), Trial('never', TREE, edges),
                            Trial('bad', TREE, edges, params={'max_depth': -1})])
        project.exp('cv', ['ok', 'bad'])
        project.trials.record('half', 'cv', 0, 0, 0, 'built')
        project.pipeline.set_grp('g', processor='sklearn.preprocessing.StandardScaler', method='transform')
        project.pipeline.set_node('std', 'g', edges={'X': '{f1}'})
        project.publish_pipeline()
        client = TestClient(create_app(project), base_url=URL)
        found = {t['name']: (t['state'], t['ran']) for t in client.get('/api/trials').json()['trials']}
        assert found == {'ok': ('done', True), 'half': ('mismatched', True),
                         'never': ('mismatched', False), 'bad': ('mismatched', True)}
        cv = client.get('/api/experimenters/cv').json()
        assert cv['trials']['mismatched'] == ['bad', 'half', 'never'] == sorted(project.mismatched_trials('cv'))
        assert [t['name'] for t in cv['unfinished']] == ['bad', 'half']
        assert {e['name'] for e in client.get('/api/errors').json()} == {'bad'}

    def test_experimenters(self, client):
        cv, idle = client.get('/api/experimenters').json()
        assert (cv['folds'], cv['outer_folds'], idle['folds'], idle['outer_folds']) == (4, 4, 6, 3)
        assert cv['trials'] == {'done': ['good'], 'partial': [], 'error': ['bad'], 'not_started': ['waiting'],
                                'mismatched': []}
        assert cv['unfinished'] == [{'name': 'bad', 'state': 'error'}]
        assert [(n['name'], n['state'], n['folds']) for n in cv['nodes']] == [
            ('std', 'built', 4), ('std2', 'built', 4)]
        assert {n['state'] for n in idle['nodes']} == {'not_built'}
        assert (idle['data_version'], idle['data_latest']) == (1, 2)
        assert client.get('/api/experimenters/no').status_code == 404

    def test_experimenter_problems(self, client, worked):
        e = worked.experimenters['cv']
        e.collectors.hist.record('acc', 'bad', 0, 0, status='error',
                                 info={'phase': 'collect', 'type': 'E', 'message': 'm', 'traceback': 't'})
        e.reset_nodes(['std2'])
        e.node_store.record('std2', 1, 0, status='error', info={'error': {'type': 'E', 'message': 'n'}})
        try:
            found = client.get('/api/experimenters/cv').json()
        finally:
            e.collectors.hist.remove_hist('acc', 'bad')
            e.node_store.remove_hist('std2')
            e.build()
        assert 'KFold(n_splits=4' in found['splitters']['sp'] and found['splitters']['sp_v'] is None
        acc, = found['collected']
        assert acc['trials'] == 1 and acc['params']['metric_func'] == 'sklearn.metrics.accuracy_score'
        assert acc['matches'] == {}
        assert [(p['trial'], p['status'], p['folds'], p['message']) for p in acc['problems']] == [
            ('bad', 'error', 1, 'm')]
        assert [(n['state'], len(n['errors'])) for n in found['nodes']] == [('built', 0), ('error', 1)]

    def test_trial(self, client):
        good = client.get('/api/trials/good').json()
        assert good['params'] == {'max_depth': '2'} and good['desc'] == 'shallow'
        assert good['promoted'] == [{'trainer': 'full', 'predictor': 'good', 'status': 'init'}]
        folds = good['runs'][0]['folds']
        listed = client.get('/api/trials').json()['trials']
        mean = next(t for t in listed if t['name'] == 'good')['scores']['acc']['test']
        assert sum(f['scores']['acc'] for f in folds) / 4 == pytest.approx(mean)
        bad = client.get('/api/trials/bad').json()['runs'][0]['folds'][0]
        assert 'max_depth' in bad['error']['message'] and bad['error']['traceback']
        assert client.get('/api/trials/waiting').json()['runs'] == []
        assert client.get('/api/trials/no').status_code == 404

    def test_pipeline(self, client):
        assert client.get('/api/pipeline').json() == [1, 0]
        nodes = client.get('/api/pipeline/1').json()['nodes']
        assert [(n['name'], n['grp'], n['depth'], n['reads']) for n in nodes] == [
            ('std', 'scale', 1, [None]), ('std2', 'scale', 2, ['std'])]
        assert client.get('/api/pipeline/1').json()['groups'] == {'scale': None}
        empty = client.get('/api/pipeline/0').json()
        assert empty['nodes'] == [] and empty['groups'] == {}
        assert client.get('/api/pipeline/9').status_code == 404

    def test_groups_are_those_of_the_version(self, tmp_path):
        project = Project(tmp_path / 'prj')
        p = project.pipeline
        for name, parent in (('outer', None), ('middle', 'outer'), ('inner', 'middle'), ('unused', None)):
            p.set_grp(name, processor='sklearn.preprocessing.StandardScaler', method='transform', parent=parent)
        p.set_node('a', 'inner', edges={'X': '{f1}'})
        p.build()
        p.rename_grp('outer', 'later')
        client = TestClient(create_app(project), base_url=URL)
        assert client.get('/api/pipeline/1').json()['groups'] == {'inner': 'middle', 'middle': 'outer', 'outer': None}
        (project.path / 'pipeline' / 'v1_builder.db').unlink()
        assert client.get('/api/pipeline/1').json()['groups'] == {'inner': None}
        assert not (project.path / 'pipeline' / 'v1_builder.db').exists()

    def test_datasets(self, client):
        train, = client.get('/api/datasets').json()
        assert (train['version'], train['n_rows'], train['columns']) == (2, 40, 3)
        assert {(u['name'], u['version']) for u in train['used_by']} == {
            ('cv', 2), ('idle', 1), ('full', 2)}
        latest = client.get('/api/datasets/train').json()
        assert {c['col']: c['since'] for c in latest['columns']} == {'f1': 1, 'f2': 2, 't': 1}
        assert client.get('/api/datasets/train?version=1').json()['version'] == 1
        assert client.get('/api/datasets/train?version=7').status_code == 404
        assert client.get('/api/datasets/no').status_code == 404

    def test_dataset_descriptions(self, client):
        path = '/api/datasets/train/describe'
        assert client.get('/api/datasets/train').json()['description'] == ''
        origin = {'origin': URL}
        sent = client.post(path, json={'text': 'Patients', 'columns': {'f1': 'age'}}, headers=origin)
        assert sent.json() == {'ref': '@data:train'}
        assert client.get('/api/datasets').json()[0]['description'] == 'Patients'
        found = client.get('/api/datasets/train?version=1').json()
        assert found['description'] == 'Patients'
        assert {c['col']: c['description'] for c in found['columns'] if c['description']} == {'f1': 'age'}
        for body in ({'columns': {'nope': 'x'}}, {'columns': ['f1']}, {'columns': {'f1': 3}}, {'text': 3}, {'x': 'y'}):
            assert client.post(path, json=body, headers=origin).status_code == 400
        assert client.post('/api/datasets/no/describe', json={'text': 'x'}, headers=origin).status_code == 404
        assert client.post(path, json={'text': 'x'}, headers={'origin': 'http://evil.test'}).status_code == 403
        client.post(path, json={'text': '', 'columns': {'f1': ''}}, headers=origin)
        assert client.get('/api/datasets/train').json()['description'] == ''

    def test_trainers(self, client):
        full, = client.get('/api/trainers').json()
        assert (full['data_version'], full['pipeline_version']) == (2, 1)
        predictor, = full['predictors']
        assert (predictor['src_trial'], predictor['src_experimenter']) == ('good', 'cv')

    def test_without_the_module_of_a_metric(self, tmp_path, monkeypatch):
        (tmp_path / 'gone_metric.py').write_text('def score(y, p):\n    return 1.0\n\ndef fail(y, p):\n    raise ValueError("no")\n')
        monkeypatch.syspath_prepend(tmp_path)
        project = Project(tmp_path / 'prj')
        project.datasets.set('train', pd.DataFrame({'f1': range(20), 't': [0, 1] * 10}))
        project.set_experimenter('cv', 'train', sp=KFold(2))
        for name, func, path in (('score', 'score', tmp_path / 'elsewhere'), ('fail', 'fail', None)):
            project.set_collector('cv', name, 'mllabs.collector.MetricCollector', 'mllabs.Connector', path=path,
                                  params={'output_var': None, 'metric_func': {'__callable__': f'gone_metric.{func}'}})
        project.set_trial(Trial('a', TREE, {'X': '{f1}', 'y': '{t}'}))
        project.exp('cv', ['a'])

        (tmp_path / 'gone_metric.py').unlink()
        monkeypatch.delitem(sys.modules, 'gone_metric')
        reopened = Project(project.path)
        with pytest.raises(ModuleNotFoundError):
            reopened.uncollected_trials()
        assert {(r['collector_name'], r['message']) for r in reopened.collect_errors()} == {('fail', 'no')}
        client = TestClient(create_app(reopened), base_url=URL)
        found = client.get('/api/experimenters/cv').json()
        assert found['metrics'] == ['score']
        assert {c['name']: (c['trials'], len(c['problems'])) for c in found['collected']} == {
            'score': (1, 0), 'fail': (0, 1)}
        trial, = client.get('/api/trials').json()['trials']
        assert trial['scores'] == {'score': {'test': 1.0, 'folds': 2}}
        assert {(e['kind'], e['collector'], e['message']) for e in client.get('/api/errors').json()} == {
            ('collector', 'fail', 'no')}

    def test_empty_project(self, tmp_path):
        client = TestClient(create_app(Project(tmp_path / 'prj')), base_url=URL)
        assert client.get('/api/trials').json()['trials'] == []
        assert client.get('/api/datasets').json() == client.get('/api/trainers').json() == []


class TestWhatIsGone:
    @pytest.fixture
    def project(self, project):
        project.datasets.set('d', pd.DataFrame({'f1': np.arange(40.), 't': [0, 1] * 20}))
        for name in ('kept', 'gone'):
            project.set_experimenter(name, 'd', sp=KFold(4))
            project.set_trainer(name, 'd')
            project.trials.record('b16', name, 0, 0, 0, 'built', data_version=1)
        return project

    def test_a_folder(self, client, project, capsys):
        shutil.rmtree(project.exp_path('gone'))
        shutil.rmtree(project.trainer_path('gone'))
        status = client.get('/api/status').json()
        assert list(status['experimenters']) == list(status['trainers']) == ['kept']
        assert status['missing'] == ['@exp:gone', '@trainer:gone']
        _print_status(status)
        assert 'the folder is gone: @exp:gone, @trainer:gone' in capsys.readouterr().out
        for path in ('experimenters', 'trainers', 'trials', 'trials/b16', 'errors', 'datasets', 'code'):
            r = client.get(f'/api/{path}')
            assert r.status_code == 200, path
        assert [e['name'] for e in client.get('/api/experimenters').json()] == ['kept']
        assert client.get('/api/trials').json()['experimenters'] == ['kept']
        assert {r['experimenter']: r['total'] for r in client.get('/api/trials/b16').json()['runs']} == {
            'kept': 4, 'gone': None}
        assert client.get('/api/experimenters/gone').status_code == 404
        assert list(project.experimenters) == list(project.trainers) == ['kept']
        with pytest.raises(KeyError, match='No experimenter saved at'):
            project.set_experimenter('gone', 'd', sp=KFold(4), exist='skip')
        project.remove_experimenter('gone')
        project.remove_trainer('gone')
        assert project.status()['missing'] == []

    def test_a_file(self, client, project):
        project.artifacts.publish({'m': {'a': 1}, 'n': {'b': 2}}, title='t').file('m').unlink()
        project.probes.run('p', drawn)
        (project.path / 'probes/p/1/files' / 'wide.pkl').unlink()
        project.issues.add('t', '', files={'a.txt': project.path / 'project.db'})
        project.issues.file(1, 'a.txt').unlink()
        gone, there = client.get('/api/artifacts/1').json()['items']
        assert 'is gone' in gone['error'] and 'b' in there['text']
        for path in ('artifacts/1/1/files/m', 'artifacts/1/1/files/m/view', 'probes/p/1/data?key=wide',
                     'issues/1/files/a.txt'):
            r = client.get(f'/api/{path}')
            assert r.status_code == 404, path


class TestSizes:
    def test_a_wide_result(self, client, project):
        def wide(prj):
            import numpy as np
            import pandas as pd
            return {'t': pd.DataFrame(np.zeros((150, 400)))}

        project.probes.run('w', wide)
        value = client.get('/api/probes/w/1').json()['values'][0]
        assert (value['rows'], value['columns']) == (150, 400) and 'table' not in value
        assert value['html'].count('<tr') == 31 and value['html'].count('<td') == 900
        asked = client.get('/api/probes/w/1/value?key=t&rows=100&columns=300').json()
        assert asked['html'].count('<tr') == 101 and asked['html'].count('<td') == 30_000
        assert client.get('/api/probes/w/1/value?key=t&rows=1001').status_code == 422
        text = client.get('/api/show?ref=probe:w').json()['values'][0]
        assert 'html' not in text and len(text['table'].split('\n')) == 101 and text['shown_columns'] == 30

    def test_polars(self, client, project):
        pytest.importorskip('polars')

        def frame(prj):
            import polars as pl
            return {'t': pl.DataFrame({f'c{i}': range(50) for i in range(40)})}

        project.probes.run('w', frame)
        html = client.get('/api/probes/w/1').json()['values'][0]['html']
        assert html.count('<tr') == 31 and html.count('<td') == 900

    def test_files(self, client, project, tmp_path):
        pytest.importorskip('pyarrow')
        frame = pd.DataFrame(np.zeros((150, 40)))
        frame.to_csv(tmp_path / 'f.csv', index=False)
        project.artifacts.publish({'t': frame, 'f': tmp_path / 'f.csv'}, title='t')
        item = client.get('/api/artifacts/1').json()['items'][0]
        assert item['html'].count('<tr') == 31
        asked = client.get('/api/artifacts/1/1/table/t?rows=100&columns=100').json()
        assert asked['html'].count('<tr') == 101 and asked['html'].count('<td') == 4000
        assert client.get('/api/artifacts/1/1/table/f').status_code == 404
        file = client.get('/api/artifacts/1/1/files/f/view').json()
        assert (len(file['rows']), len(file['rows'][0])) == (31, 30)
        file = client.get('/api/artifacts/1/1/files/f/view?rows=100&columns=100').json()
        assert (len(file['rows']), len(file['rows'][0])) == (101, 40)


class TestCode:
    def test_versions_and_users(self, client, project):
        assert client.get('/api/code').json() == []
        project.code.set('base', 'class Base:\n    pass\n')
        project.code.set('tree', 'from project.base import Base\n\nclass Tree(Base):\n    pass\n')
        project.pipeline.set_grp('g')
        project.pipeline.set_node('n', 'g', processor='project.tree.Tree', method='transform',
                                  edges={'X': '{f1}'})
        project.pipeline.build()
        project.set_trial(Trial('mine', 'project.tree.Tree', {'X': '{f1}', 'y': '{t}'}))
        project.code.set('tree', 'class Tree:\n    """<b>"""\n')
        project.probes.run('p', 'def p(prj):\n    from project.tree import Tree\n    return {"a": 1}\n')

        base, tree = client.get('/api/code').json()
        assert (base['name'], base['version'], base['uses'], base['outdated']) == ('base', 1, 1, 0)
        assert (tree['version'], tree['uses'], tree['outdated']) == (2, 4, 3)

        new = client.get('/api/code/tree').json()
        assert new['version'] == 2 and '<b>' in new['code'] and new['imports'] == []
        assert new['versions'] == [{'version': 2, 'uses': 1}, {'version': 1, 'uses': 3}]
        assert new['used_by'] == [{'kind': 'probe', 'name': 'p/1'}]
        old = client.get('/api/code/tree?version=1').json()
        assert 'project.base.v1' in old['code'] and old['imports'] == [{'name': 'base', 'version': 1}]
        assert {(u['kind'], u['name']) for u in old['used_by']} == {
            ('node', 'n'), ('pipeline', '1'), ('trial', 'mine')}
        assert client.get('/api/code/base').json()['used_by'] == [{'kind': 'code', 'name': 'tree/1'}]

    def test_what_is_not_there(self, client, project):
        project.code.set('tree', 'x = 1\n')
        assert client.get('/api/code/no').status_code == 404
        assert client.get('/api/code/tree?version=9').status_code == 404

    def test_code_is_not_run(self, client, project):
        project.code.set('bad', 'raise RuntimeError("ran")\n')
        assert client.get('/api/code/bad').status_code == client.get('/api/code').status_code == 200


class TestOtherVersions:
    @pytest.mark.parametrize('column', ['grp', 'desc'])
    def test_records_of_another_version_say_so(self, client, project, column):
        with sqlite3.connect(project.trials.db_path) as conn:
            conn.execute(f'ALTER TABLE trials DROP COLUMN {column}')
        for r in (client.get('/api/trials'),
                  client.post('/api/issues', data={'title': 't', 'text': '@trial:b16'})):
            assert r.status_code == 500 and 'another version' in r.json()['detail']
        assert len(project.issues) == 0


class TestAccess:
    @pytest.mark.parametrize('origin', [None, 'http://evil.example', 'null'])
    def test_other_sites_cannot_write(self, project, origin):
        client = TestClient(create_app(project), base_url=URL,
                            headers={'origin': origin} if origin else {})
        assert client.post('/api/issues', data={'title': 't'}).status_code == 403
        assert len(project.issues) == 0

    def test_a_token_allows_writing(self, project):
        for token, given, code in [('t', 'Bearer t', 200), ('t', 'Bearer x', 401),
                                   (None, 'Bearer None', 401)]:
            client = TestClient(create_app(project, token), base_url=URL,
                                headers={'authorization': given})
            assert client.post('/api/issues', data={'title': 't'}).status_code == code
        assert len(project.issues) == 1

    def test_other_host_names_are_refused(self, project):
        client = TestClient(create_app(project), base_url='http://evil.example')
        assert client.get('/api/issues').status_code == 400

    def test_a_missing_project_is_not_created(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            open_project(tmp_path / 'no')
        with pytest.raises(SystemExit):
            main([str(tmp_path / 'no')])
        assert not (tmp_path / 'no').exists()

    def test_create_makes_a_project_and_keeps_one(self, tmp_path):
        open_project(tmp_path / 'new', create=True).issues.add('kept')
        assert (tmp_path / 'new' / 'project.db').is_file()
        assert len(open_project(tmp_path / 'new', create=True).issues) == 1


    def test_a_port_in_use(self, tmp_path, monkeypatch):
        static = tmp_path / 'static'
        static.mkdir()
        monkeypatch.setattr('mllabd.app.STATIC', static)
        monkeypatch.setattr('signal.signal', lambda *_: None)
        with socket.socket() as taken:
            taken.bind(('127.0.0.1', 0))
            taken.listen()
            port = taken.getsockname()[1]
            with pytest.raises(SystemExit, match=f'port {port}.*--port 0'):
                main([str(tmp_path / 'prj'), '--create', '--port', str(port)])


class TestEnvironment:
    def test_without_a_gpu(self, client, monkeypatch):
        monkeypatch.setenv('PATH', '')
        env = client.get('/api/env').json()
        assert env['gpus'] == [] and env['cpu']['threads'] >= 1 and 'pandas' in env['packages']

    def test_gpus(self, monkeypatch):
        out = '0, NVIDIA RTX, 8192, 100, 7\n1, NVIDIA RTX, 8192, [N/A], [N/A]\n'
        monkeypatch.setattr(environment.subprocess, 'run',
                            lambda *a, **kw: subprocess.CompletedProcess(a, 0, out, ''))
        assert environment.environment()['gpus'] == [
            {'id': 0, 'name': 'NVIDIA RTX', 'memory_mb': 8192, 'used_mb': 100, 'busy_percent': 7},
            {'id': 1, 'name': 'NVIDIA RTX', 'memory_mb': 8192, 'used_mb': None, 'busy_percent': None}]


class TestIssueLock:
    def test_concurrent_notes_are_all_kept(self, project):
        project.issues.add('t')
        others = [Project(project.path) for _ in range(4)]

        def write(p, k):
            for n in range(5):
                p.issues.note(1, f'note-{k}-{n}.')

        threads = [threading.Thread(target=write, args=(p, k)) for k, p in enumerate(others)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        text = project.issues.get(1).text
        assert all(f'note-{k}-{n}.' in text for k in range(4) for n in range(5))

    def test_gives_up_when_it_stays_locked(self, project, client, monkeypatch):
        monkeypatch.setattr(_issues, 'LOCK_WAIT', 0.05)
        project.issues.add('t')
        with OperationLock(project.issues.path).hold('test', 'x'):
            with pytest.raises(LockedError):
                Project(project.path).issues.note(1, 'x')
            assert client.post('/api/issues/1/note', data={'text': 'x'}).status_code == 409
        assert project.issues.get(1).text == ''


@pytest.fixture(scope='class')
def serve():
    running = []

    def start(project, token='secret'):
        config = uvicorn.Config(create_app(project, token), host='127.0.0.1', port=0,
                                log_level='warning', lifespan='off')
        sock = config.bind_socket()
        sock.listen()
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]})
        thread.start()
        running.append((server, thread))
        return f'http://127.0.0.1:{sock.getsockname()[1]}'
    yield start
    for server, thread in running:
        server.should_exit = True
        thread.join(10)


class TestClientCommand:
    @pytest.fixture(scope='class')
    def path(self, worked, serve):
        worked.issues.add('Depth', '@trial:good 얕은 트리')
        worked.issues.add('Other', '')
        worked.probes.run('p', probe)
        worked.findings.add('Shallow wins', '@trial:good', tags=['model'])
        worked.artifacts.publish({'a': 1}, title='t')
        worked.code.set('util', 'def scaled(x):\n    return x\n')
        e = worked.experimenters['cv']
        e.collectors.hist.record('acc', 'good', 0, 0, status='error', info={
            'phase': 'collect', 'type': 'E', 'message': 'm', 'traceback': 'T'})
        reopened = Project(worked.path)

        def no_data(*args):
            raise AssertionError('read a dataset')
        reopened.datasets.get = no_data
        with announced(worked.path, serve(reopened), 'secret'):
            yield str(worked.path)

    @pytest.fixture
    def run(self, path, capsys):
        def run(*args):
            client_main([*args, '--project', path])
            return capsys.readouterr().out
        return run

    @pytest.fixture
    def answer(self, run):
        return lambda *args: json.loads(run(*args, '--json'))

    def test_status(self, run, answer, worked):
        assert answer('status') == worked.status()
        shown = run('status')
        assert 'experimenter idle: train v1 (latest v2), pipeline v1' in shown
        assert 'trials: 1 done, 1 error, 1 not started' in shown

    @pytest.mark.parametrize('kind', [k for k in client_lists if k != 'jobs'])
    def test_ls(self, run, answer, kind):
        assert answer('ls', kind)
        assert len(run('ls', kind).splitlines()) >= 2

    def test_ls_filters(self, run, answer):
        assert [t['name'] for t in answer('ls', 'trials', '--status', 'error')['trials']] == ['bad']
        assert answer('ls', 'trials', '--exp', 'idle')['folds'] == 6
        assert [i['id'] for i in answer('ls', 'issues', '--ref', 'trial:good')] == [1]
        assert run('ls', 'issues', '--status', 'supported') == 'No issues\n'
        with pytest.raises(SystemExit, match='--ref is for issues'):
            run('ls', 'trials', '--ref', 'trial:good')
        with pytest.raises(SystemExit, match="No status 'failed' of trials. There is: done, error,"):
            run('ls', 'trials', '--status', 'failed')
        with pytest.raises(SystemExit, match='--status is for trials'):
            run('ls', 'datasets', '--status', 'done')

    def test_the_statuses_are_those_of_the_library(self):
        assert {kind: set(names) for kind, names in client_statuses.items()} == {
            'trials': set(TRIAL_STATES), 'issues': set(_issues.STATUSES), 'findings': set(_findings.STATUSES),
            'probes': {_probes.RUNNING, _probes.DONE, _probes.ERROR},
            'jobs': {jobs.QUEUED, jobs.RUNNING, jobs.DONE, jobs.FAILED, jobs.STOPPED, jobs.INTERRUPTED}}

    @pytest.mark.parametrize('ref, expected', [
        ('trial:good', 'max_depth: 2'), ('@trial:good', 'Depth'), ('trial:{waiting}', 'waiting'),
        ('issue:1', '@trial:good 얕은 트리'), ('probe:p', 'def probe'), ('probe:p/1', '<b>'),
        ('exp:cv', 'KFold(n_splits=4'), ('node:std2', 'std:(*)'), ('node:std2/v1', 'std:(*)'),
        ('data:train', 'flat f2'), ('data:train/v1', 'version: 1'), ('pipeline:v1', 'std2'),
        ('trainer:full', 'good'), ('collector:cv/acc', 'accuracy_score'),
        ('predictor:full/good', 'src_trial: good'),
        ('code:util', 'def scaled(x)'), ('code:util/v1', 'version: 1')])
    def test_show(self, run, ref, expected):
        assert expected in run('show', ref)

    def test_every_kind_has_a_way_to_be_shown(self):
        assert set(SHOWN) == set(KINDS)

    @pytest.mark.parametrize('ref', ['trial:no', 'issue:9', 'issue:x', 'probe:no', 'probe:p/x', 'exp:no',
                                     'node:no', 'node:std/v9', 'data:no', 'pipeline:v9', 'pipeline:1',
                                     'trainer:no', 'collector:cv/no', 'collector:no/a',
                                     'predictor:full/no', 'code:no', 'code:util/v9', 'code:util/x', 'file:1/x', 'nokind:x', 'plain'])
    def test_show_what_is_not_there(self, run, ref, capsys):
        with pytest.raises(SystemExit) as e:
            run('show', ref)
        assert str(e.value.code).startswith('mllabs: ') and 'server failed' not in e.value.code

    def test_leaderboard(self, run, answer, worked):
        found = answer('leaderboard', 'cv', 'acc', '--params')
        board = worked.analysis.metric('cv', 'acc').leaderboard(params=True)
        assert [(t['trial'], t['test']) for t in found['trials']] == list(board['test'].items())
        assert 'DecisionTreeClassifier' in run('leaderboard', 'cv')
        for args, why in [((), 'cv, idle'), (('no',), "No Experimenter 'no'"), (('idle',), 'there is none'),
                          (('cv', '--trial', 'no'), 'No such Trial'), (('cv', '--sort', 'x'), 'collected splits')]:
            with pytest.raises(SystemExit, match=why):
                run('leaderboard', *args)

    def test_errors(self, run, answer):
        found = answer('errors')
        assert {(r['kind'], r['name']) for r in found} == {('trial', 'bad'), ('collector', 'good')}
        assert answer('errors', 'idle') == []
        shown = run('errors')
        assert 'trial bad in @exp:cv, fold 0/0, 1/0, 2/0, 3/0' in shown
        assert 'collector acc on good in @exp:cv, fold 0/0' in shown and 'Traceback' not in shown
        assert 'Traceback' in run('errors', '--traceback')

    def test_a_server_of_another_project_is_not_used(self, path, tmp_path, serve):
        other = Project(tmp_path / 'prj')
        url = json.loads((Path(path) / '__server.json').read_text())['url']
        with announced(other.path, url, 'stale'):
            with pytest.raises(SystemExit, match='No server is running'):
                client_main(['status', '--project', str(other.path)])

    def test_without_a_server(self, project, tmp_path):
        with pytest.raises(SystemExit, match='Start one with: mllabd'):
            client_main(['status', '--project', str(project.path)])
        with announced(project.path, 'http://127.0.0.1:9', 'x'):
            with pytest.raises(SystemExit, match='No server is running'):
                client_main(['status', '--project', str(project.path)])
        with pytest.raises(SystemExit, match='No mllabs project'):
            client_main(['status', '--project', str(tmp_path / 'no')])
        assert not (tmp_path / 'no').exists()

    @pytest.fixture
    def write(self, project, serve, capsys, monkeypatch):
        with announced(project.path, serve(Project(project.path)), 'secret'):
            def write(*args, stdin='', command='issue'):
                monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(stdin.encode())))
                client_main([command, *args, '--project', str(project.path)])
                return capsys.readouterr().out
            yield write

    def test_code_from_start_to_end(self, project, write, tmp_path):
        def run(*args, **kw):
            return write(*args, command='code', **kw)

        file = tmp_path / 'tree.py'
        file.write_text('\ufeffclass Tree:\n    pass\n', encoding='utf-8')
        assert run('set', 'tree', str(file)) == '@code:tree/v1\n'
        assert run('set', 'tree', str(file)) == '@code:tree/v1  has this code already\n'
        assert run('set', 'one', '-', stdin='x = 1') == '@code:one/v1\n'
        assert run('update') == 'Nothing uses an older version\n'

        project.pipeline.set_grp('g', processor='project.tree.Tree', method='transform')
        project.pipeline.set_node('n', 'g', edges={'X': '{f1}'})
        project.set_trial_grp('tg', processor='project.tree.Tree')
        assert run('set', 'tree', '-', stdin='class Tree:\n    depth = 2\n') == '@code:tree/v2\n'
        with pytest.raises(SystemExit, match="is used by grp 'g'"):
            run('remove', 'tree', '1')
        moved = '  groups: g\n  Trial groups: tg\n'
        assert run('update', '--dry-run') == 'Would move to the latest version:\n' + moved
        assert project.pipeline.grps['g'].processor == 'project.tree.v1.Tree'
        assert run('update', 'one') == 'Nothing uses an older version\n'
        assert run('update', 'tree') == 'Moved to the latest version:\n' + moved
        assert project.pipeline.grps['g'].processor == 'project.tree.v2.Tree'
        assert run('remove', 'tree', '1') == '@code:tree/v1  removed\n'
        assert project.code.versions('tree') == [2]
        assert write('code', command='ls').splitlines()[1:] == ['one   v1       0     0', 'tree  v2       2     0']

        for args, why in ((('remove', 'one', '1'), 'the latest one'), (('update', 'no'), "no code named 'no'"),
                          (('set', 'Bad', str(file)), 'Invalid code name'), (('set', 'x', 'no.py'), 'Cannot read'),
                          (('remove', '../code/tree', '2'), 'no version')):
            with pytest.raises(SystemExit, match=why):
                run(*args)
        with pytest.raises(SystemExit, match='not valid Python'):
            run('set', 'tree', '-', stdin='/etc/passwd.py')

    def test_writing_code_needs_the_token(self, client, project):
        r = client.post('/api/code/set', json={'name': 'a', 'code': 'x = 1\n'})
        assert r.status_code == 403 and project.code.names() == []
        client = TestClient(create_app(project, 't'), base_url=URL, headers={'authorization': 'Bearer t'})
        for action, body in (('set', {'name': 1, 'code': 'x'}), ('set', {'name': 'a'}), ('update', {'names': 'a'}),
                             ('update', {'names': [1]}), ('remove', {'name': 'a', 'version': '../v1'})):
            assert client.post(f'/api/code/{action}', json=body).status_code == 400
        assert client.post('/api/code/no', json={}).status_code == 404

    def test_a_finding_from_start_to_end(self, project, write, capsys):
        def run(*args, **kw):
            return write(*args, command='finding', **kw)

        assert run('add', '얕은 트리가 낫다', '--tag', 'model', stdin='@trial:b16\n열린 질문: 깊이 1\n') == '@finding:1\n'
        assert run('update', '1', '--status', 'confirmed', stdin='not read') == '@finding:1\n'
        finding = project.findings.get(1)
        assert (finding.status, finding.tags) == ('confirmed', ['model'])
        assert finding.text == '@trial:b16\n열린 질문: 깊이 1'
        run('edit', '1', '--old', '깊이 1', '--new', '깊이 2')
        assert run('search', '깊이', '질문') == '1  confirmed  얕은 트리가 낫다\n  열린 질문: 깊이 2\n'
        assert run('search', 'nothing') == 'Nothing found\n'
        run('update', '1', '-m', '-', '--status', 'overturned', stdin='@trial:b16 was worse')
        assert project.findings.get(1).text == '@trial:b16 was worse'
        assert run('check') == 'No problems\n'
        for args, why in ((('update', '1'), 'Nothing to update'), (('update', '9', '-m', 'x'), 'No finding 9'),
                          (('add', 'x', '--status', 'confirmed'), 'name its evidence')):
            with pytest.raises(SystemExit, match=why):
                run(*args)
        client_main(['show', 'finding:1', '--project', str(project.path)])
        assert '1. 얕은 트리가 낫다\noverturned, updated' in capsys.readouterr().out
        client_main(['show', 'trial:b16', '--project', str(project.path)])
        assert 'findings:' in capsys.readouterr().out
        client_main(['ls', 'findings', '--tag', 'other', '--project', str(project.path)])
        assert capsys.readouterr().out == 'No findings\n'

    def test_describe(self, project, write, capsys):
        write('--title', 'S6E11', '-m', '-', command='describe', stdin='사기를 **맞힌다**.\n')
        assert write('--title', 'Fraud', command='describe', stdin='not read') == 'Fraud\n'
        client_main(['status', '--project', str(project.path)])
        assert capsys.readouterr().out.startswith('Fraud\npipeline v0')
        assert write(command='describe', stdin='not read') == 'Fraud\n\n사기를 **맞힌다**.\n'
        found = TestClient(create_app(Project(project.path)), base_url=URL).get('/api/project').json()
        assert found['name'] == 'Fraud' and '<strong>맞힌다</strong>' in found['html']

    def test_describe_a_dataset(self, project, write, tmp_path):
        def run(*args, **kw):
            return write(*args, command='describe', **kw)

        name, first, second = 'people', 'age', 'weight'
        project.datasets.set(name, pd.DataFrame({first: [30, 40], second: [60.0, 70.0]}))
        ref = f'data:{name}'
        assert run(ref, '-m', '-', '--column', f'{first}=나이 = 만 나이', stdin='환자마다 한 행\n') == f'@{ref}\n'
        assert project.datasets.description(name) == '환자마다 한 행'
        table = tmp_path / 'columns.csv'
        table.write_text(f'\ufeffcolumn,description\n{second},"몸무게, kg"\n', encoding='utf-8')
        run(ref, '--columns', str(table))
        described = {first: '나이 = 만 나이', second: '몸무게, kg'}
        assert project.datasets.column_descriptions(name) == described
        shown = run(ref, stdin='not read')
        assert '환자마다 한 행' in shown and '몸무게, kg' in shown
        assert '환자마다 한 행' in write('datasets', command='ls')
        table = tmp_path / 'columns.json'
        table.write_text(json.dumps({first: ''}))
        run('@' + ref, '--columns', str(table))
        assert project.datasets.column_descriptions(name) == {second: '몸무게, kg'}

        bad = tmp_path / 'bad.csv'
        bad.write_text('name,text\na,b\n')
        for args, message in [
                ((ref, '--column', 'nope=x'), 'no column'), ((ref, '--column', first), 'NAME=TEXT'),
                ((ref, '--columns', str(bad)), 'headers'), ((ref, '--columns', 'missing.csv'), 'Cannot read'),
                (('--column', 'a=b'), 'Name the dataset'), ((ref + '/v1', '-m', 'x'), 'without a version'),
                ((ref, '--title', 'x'), 'for the project'), (('trial:b16', '-m', 'x'), 'Expected a dataset')]:
            with pytest.raises(SystemExit, match=message):
                run(*args)

    def test_content_from_start_to_end(self, project, write):
        def run(*args, **kw):
            return write(*args, command='content', **kw)

        assert run('toc') == 'No sections\n'
        run('title', 'S6E11')
        assert run('add', 'eda', '살펴보기', '--summary', '나이의 효과',
                   stdin='나이\n\n```python\nx = 1\n```\n') == 'eda  blocks changed: 1, 2\n'
        run('add', 'age', '나이', '--summary', 's', '--under', 'eda', '-m', '@trial:b16')
        run('add', 'intro', '소개', '--summary', 's', '--before', 'eda')
        shown = run('toc')
        assert shown.startswith('S6E11\n\n1 intro') and '\n  2.1 age' in shown and '1 text, 1 code, 5 lines' in shown
        assert ' 1 ref, 1 lines' in shown and '[1] ref\n@trial:b16' in run('read', 'age')
        assert 'age' not in run('toc', '--depth', '1') and run('toc', 'age').splitlines()[-1].startswith('2.1 age')
        assert '[2] code\n```python\nx = 1\n```' in run('read', 'eda')
        assert run('read', 'eda', '2') == '```python\nx = 1\n```\n'
        assert run('search', 'x', '1') == 'eda [2]  살펴보기\n  1: x = 1\n'
        assert run('edit', 'eda', '--old', 'x = 1', '--new', 'x = 2') == 'eda  blocks changed: 2\n'
        run('insert', 'eda', '--after', '0', stdin='처음')
        run('replace', 'eda', '2', stdin='```python\ny = 1\n```')
        run('insert', 'eda', '-m', '끝')
        assert run('drop', 'eda', '3') == 'eda  written\n'
        assert project.content.read('eda').source == '처음\n\n나이\n\n```python\ny = 1\n```'
        run('update', 'eda', '--title', 'EDA')
        run('move', 'age', '--after', 'eda')
        run('write', 'age', '-m', 'new')
        run('remove', 'intro')
        assert [(r['number'], r['name'], r['title']) for r in project.content.toc()] == [
            ('1', 'eda', 'EDA'), ('2', 'age', '나이')]
        assert run('check') == 'No problems\n'
        for args, why in ((('read', 'no'), "No section 'no'"), (('read', 'eda', '9'), 'it has 2'),
                          (('write', 'eda'), 'nothing to write'), (('update', 'eda'), 'Nothing to update'),
                          (('replace', 'eda', '2', '-m', '```python\nx =\n```'), 'not valid Python')):
            with pytest.raises(SystemExit, match=why):
                run(*args)

    def test_an_artifact_from_start_to_end(self, project, write, tmp_path):
        def run(command, *args, **kw):
            return write(*args, command=command, **kw)

        files = [tmp_path / '1. 데이터.ipynb', tmp_path / 'b.bin']
        files[0].write_text('{"v": 1}')
        files[1].write_bytes(bytes(range(256)))
        project.content.add('data', '데이터', 's', '처음')
        assert run('publish', *map(str, files), '--title', '노트북 묶음', '--source', 'section:data',
                   '--source', '@trial:b16', '-m', '-', stdin='두 챕터') == '@artifact:1/v1\n'
        files[0].write_text('{"v": 2}')
        assert run('publish', str(files[0]), '--to', '1') == '@artifact:1/v2\n'
        first = project.artifacts.get(1, 1)
        assert (first.title, first.note, first.sources) == ('노트북 묶음', '두 챕터', ['@section:data', '@trial:b16'])
        project.content.write('data', '다시')
        assert '노트북 묶음' in run('ls', 'artifacts')
        shown = run('show', 'artifact:1/v1')
        assert 'b.bin' in shown and '@section:data' in shown.partition('outdated')[2]
        assert '다시' in run('show', 'section:data')

        out = tmp_path / 'out'
        assert run('get', 'artifact:1/v1', '--to', str(out)).splitlines() == [str(out / f.name) for f in files]
        assert (out / 'b.bin').read_bytes() == bytes(range(256)) and (out / files[0].name).read_text() == '{"v": 1}'
        with pytest.raises(SystemExit, match='Use --force'):
            run('get', '1', '--to', str(out))
        run('get', '1', '--to', str(out), '--force')
        assert (out / files[0].name).read_text() == '{"v": 2}' and len(list(out.iterdir())) == 2
        for args, why in ((('get', 'artifact:1', 'no'), 'has no no'), (('get', 'trial:b16'), 'Only the files'),
                          (('get', 'artifact:7'), 'No artifact 7'), (('publish', str(files[0])), 'needs a title'),
                          (('publish', str(files[0]), '--title', 't', '--source', 'section:no'), '@section:no')):
            with pytest.raises(SystemExit, match=why):
                run(*args)
        assert len(project.artifacts) == 1

        part = out / 'b.bin.part'
        part.mkdir()
        with pytest.raises(SystemExit, match='Cannot write to'):
            run('get', '1/v1', 'b.bin', '--to', str(out), '--force')

    def test_a_large_file_is_not_held_in_memory(self, project, write, tmp_path, monkeypatch):
        sent = bytes(range(256)) * 20
        (tmp_path / 'm.bin').write_bytes(sent)
        monkeypatch.setattr(Path, 'read_bytes', lambda path: pytest.fail(f'read all of {path}'))
        monkeypatch.setattr('mllabs_client.CHUNK', 1000)
        monkeypatch.setattr('mllabd.app.CHUNK', 1000)
        write(str(tmp_path / 'm.bin'), '--title', 'm', command='publish')
        with open(project.artifacts.get(1).file('m.bin'), 'rb') as f:
            assert f.read() == sent
        with pytest.raises(SystemExit, match='Cannot attach'):
            write(str(tmp_path), '--title', 'm', command='publish')

    def test_artifacts_for_the_screen(self, project):
        pytest.importorskip('pyarrow')
        wide = pd.DataFrame(np.zeros((150, 40)))
        ids = wide.set_axis(pd.Index([f'user{i}' for i in range(150)], name='user_id'))
        steps = wide.set_axis(pd.RangeIndex(7000, 7300, 2, name='step_id'))
        project.artifacts.publish({'wide': wide, 'none': wide[:0], 'data': {'<b>': 1}, 'ids': ids, 'steps': steps},
                                  title='t', note='**n**')
        client = TestClient(create_app(project), base_url=URL)
        found = client.get('/api/artifacts/1').json()
        table, empty, data, ids, steps = found['items']
        assert 'user_id' in ids['html'] and 'user29<' in ids['html']
        assert 'step_id' in steps['html'] and '7058<' in steps['html'] and '7060<' not in steps['html']
        assert table['html'].count('<tr') == 31 and table['html'].count('<th>') == 61 and table['shape'] == [150, 40]
        assert 'error' not in empty and '<b>' in data['text'] and found['html'] == '<p><strong>n</strong></p>\n'
        assert client.get('/api/artifacts').json()[0]['version'] == 1
        sent = client.get('/api/artifacts/1/1/files/data')
        assert sent.headers['content-type'] == 'application/octet-stream' and 'data.json' in sent.headers['content-disposition']
        for path in ('/api/artifacts/2', '/api/artifacts/1?version=2', '/api/artifacts/1/1/files/no'):
            assert client.get(path).status_code == 404

    def test_content_loaded_from_a_file(self, project, write, tmp_path):
        draft = tmp_path / 'draft.md'
        draft.write_text('# [a] 가\n> s\n\n@trial:b16\n\n## [b] 나\n> s\n', encoding='utf-8')
        assert write('load', str(draft), command='content', stdin='not read') == '2 sections added: a, b\n'
        assert write('load', command='content', stdin='# [c] 다\n> s') == '1 sections added: c\n'
        assert [r['number'] for r in project.content.toc()] == ['1', '1.1', '2']
        for args, why in (((str(draft),), "already a section 'a'"), ((str(tmp_path / 'no.md'),), 'no.md')):
            with pytest.raises(SystemExit, match=why):
                write('load', *args, command='content')

    def test_content_for_the_screen(self, project):
        project.content.add('eda', 'EDA', 's', '**굵게** @trial:b16 <script>x</script>\n\n@trial:b16\n\n```python\nx\n```')
        client = TestClient(create_app(project), base_url=URL)
        text, ref, code = client.get('/api/content/read?name=eda&html=true').json()['blocks']
        assert '<strong>굵게</strong>' in text['html'] and '<script' not in text['html']
        assert text['refs'] == ['@trial:b16'] and (ref['kind'], ref['text']) == ('ref', '@trial:b16')
        assert 'html' not in ref and 'html' not in code
        assert not any('html' in b for b in client.get('/api/content/read?name=eda').json()['blocks'])

    def test_an_issue_from_start_to_end(self, project, write, tmp_path, capsys):
        image, table = tmp_path / '그림.png', tmp_path / 'a.csv'
        image.write_bytes(PNG + b'\r\n--x\r\n')
        table.write_text('a,b\n')
        assert write('add', '첫 이슈', '--file', str(image), '--file', str(table),
                     stdin='@trial:b16\n\n![p](그림.png)\n') == '@issue:1\n'
        issue = project.issues.get(1)
        assert (issue.title, issue.files) == ('첫 이슈', ['a.csv', '그림.png'])
        assert issue.text.startswith('@trial:b16\n\n![p](files/그림.png)')
        assert project.issues.file(1, '그림.png').read_bytes() == PNG + b'\r\n--x\r\n'
        write('close', '1', 'supported', '-m', 'it holds', stdin='not read')
        write('note', '1', '-m', 'after closing')
        issue = project.issues.get(1)
        assert issue.status == 'supported' and 'after closing' in issue.text
        assert 'not read' not in issue.text
        assert json.loads(write('reopen', '1', '-m', 'new data', '--json')) == {'id': 1}
        assert project.issues.get(1).status == 'open'
        client_main(['show', 'issue:1', '--project', str(project.path)])
        assert f"folder: {(project.path / 'issues/1/files').resolve()}" in capsys.readouterr().out

    def test_a_refused_issue_writes_nothing(self, project, write, tmp_path):
        project.issues.add('t', 'x')
        before = project.issues.get(1).text
        for args, why in [(('add', 't', '-m', '@trial:no'), '@trial:no'), (('add', ' '), 'title'),
                          (('add', 't', '--file', str(tmp_path / 'no')), 'Cannot attach'),
                          (('note', '1'), 'nothing to write'), (('note', '9', '-m', 'x'), 'No issue 9'),
                          (('close', '1', 'supported'), 'conclusion'),
                          (('reopen', '1', '-m', 'x'), 'already open')]:
            with pytest.raises(SystemExit, match=why):
                write(*args)
        with pytest.raises(SystemExit):
            write('close', '1', 'done', '-m', 'x')
        assert len(project.issues) == 1 and project.issues.get(1).text == before

    def test_edit(self, project, write):
        project.issues.add('t', '- 한글 one\n- two')
        assert write('edit', '1', '--old', '- 한글 one\n', '--new', '') == '@issue:1\n'
        assert project.issues.get(1).text == '- two'
        with pytest.raises(SystemExit, match='found 0 times'):
            write('edit', '1', '--old', 'three', '--new', 'x')

    def test_env(self, run, answer):
        assert 'threads' in run('env') and 'pandas: ' in run('env')
        assert answer('env')['cpu']['threads'] >= 1

    def test_check(self, project, write):
        project.issues.add('t', '@trial:b16')
        assert write('check') == 'No problems\n'
        project.remove_trial('b16')
        assert '@issue:1  @trial:b16: ' in write('check')

    def test_references_to_a_collector_and_a_predictor_load_no_data(self, path, worked, run):
        id = worked.issues.add('refs', '@collector:cv/acc @predictor:full/good')
        run('issue', 'note', str(id), '-m', '@collector:cv/acc @predictor:full/good')
        assert 'collector' not in run('issue', 'check')
        for ref in ('@collector:cv/no', '@predictor:full/no'):
            with pytest.raises(SystemExit, match=ref):
                run('issue', 'note', str(id), '-m', ref)

    def test_a_missing_module_is_named(self, project, serve):
        project.datasets.set('train', pd.DataFrame({'f1': range(8), 't': [0, 1] * 4}))
        e = project.set_experimenter('cv', 'train', sp=KFold(2))
        e.collectors.set_collector('m', 'mllabs.collector.MetricCollector', 'mllabs.Connector', params={
            'output_var': None, 'metric_func': {'__callable__': 'sklearn.metrics.accuracy_score'}})
        with sqlite3.connect(e.collectors.path / 'collectors.db') as conn:
            conn.execute("UPDATE collectors SET params = replace(params, 'sklearn.metrics', 'no_such_module')")
        with announced(project.path, serve(Project(project.path)), 'secret'):
            with pytest.raises(SystemExit, match='no_such_module.*Start mllabd in the folder'):
                client_main(['status', '--project', str(project.path)])
            client_main(['errors', '--project', str(project.path)])

    def test_the_server_file(self, project):
        path = project.path / '__server.json'
        with announced(project.path, 'u', 't'):
            if os.name == 'posix':
                assert path.stat().st_mode & 0o777 == 0o600
            with announced(project.path, 'u2', 't2'):
                assert json.loads(path.read_text())['url'] == 'u2'
        assert not path.exists()

    def test_the_client_does_not_import_the_library(self):
        code = ("import sys, mllabs_client; "
                "sys.exit(bool({'mllabs', 'pandas', 'numpy'} & set(sys.modules)))")
        assert subprocess.run([sys.executable, '-c', code]).returncode == 0
