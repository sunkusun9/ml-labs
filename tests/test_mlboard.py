import threading

import pandas as pd
import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')
pytest.importorskip('markdown_it')
pytest.importorskip('multipart')

from fastapi.testclient import TestClient

from mlboard.__main__ import main
from mlboard.app import create_app, open_project
from mllabs import LockedError, Project, Trial, _issues
from mllabs._lock import OperationLock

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
        assert '<strong>more</strong>' in issue['html']
        assert '/api/issues/1/files/%EA%B7%B8%EB%A6%BC.png' in issue['html']
        client.post('/api/issues/1/reopen', data={'text': 'again'})
        assert project.issues.get(1).status == 'open'
        image = client.get('/api/issues/1/files/그림.png')
        assert image.content == PNG and image.headers['content-type'] == 'image/png'
        svg = client.get('/api/issues/1/files/x.svg')
        assert svg.headers['content-disposition'].startswith('attachment')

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
        html = client.get('/api/issues/1').json()['html']
        assert '<script' not in html and 'href="javascript' not in html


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


class TestAccess:
    @pytest.mark.parametrize('origin', [None, 'http://evil.example', 'null'])
    def test_other_sites_cannot_write(self, project, origin):
        client = TestClient(create_app(project), base_url=URL,
                            headers={'origin': origin} if origin else {})
        assert client.post('/api/issues', data={'title': 't'}).status_code == 403
        assert len(project.issues) == 0

    def test_other_host_names_are_refused(self, project):
        client = TestClient(create_app(project), base_url='http://evil.example')
        assert client.get('/api/issues').status_code == 400

    def test_a_missing_project_is_not_created(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            open_project(tmp_path / 'no')
        with pytest.raises(SystemExit):
            main([str(tmp_path / 'no')])
        assert not (tmp_path / 'no').exists()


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
