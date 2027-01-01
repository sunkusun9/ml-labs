import io
import json
import os
import sys
import threading
import time

import pandas as pd
import pytest
from sklearn.model_selection import KFold

pytest.importorskip('fastapi')
pytest.importorskip('markdown_it')
pytest.importorskip('multipart')
uvicorn = pytest.importorskip('uvicorn')

from mllabd.__main__ import announced
from mllabd.app import create_app
from mllabd.jobs import Jobs
from mllabs import Project, Trial
from mllabs_client import main as client_main

TREE = 'sklearn.tree.DecisionTreeClassifier'
EDGES = {'X': 'std:(*)', 'y': '{t}'}
SLEEP = 'def f(prj, s=60):\n    import time\n    print("started")\n    time.sleep(s)\n'
PID = 'def f(prj):\n    import os\n    return {"pid": os.getpid(), "id": id(prj)}\n'
IGNORE = ('def f(prj):\n    import signal, time\n    signal.signal(signal.SIGINT, signal.SIG_IGN)\n'
          '    print("started")\n    time.sleep(60)\n')


@pytest.fixture(scope='module')
def project(tmp_path_factory):
    project = Project(tmp_path_factory.mktemp('jobs') / 'prj')
    project.datasets.set('train', pd.DataFrame({'f1': range(40), 't': [i % 2 for i in range(40)]}))
    project.pipeline.set_grp('scale', processor='sklearn.preprocessing.StandardScaler',
                             method='transform')
    project.pipeline.set_node('std', 'scale', edges={'X': '{f1}'})
    project.pipeline.build()
    project.set_experimenter('cv', 'train', sp=KFold(3))
    project.set_trials([Trial('good', TREE, EDGES), Trial('later', TREE, EDGES),
                        Trial('bad', TREE, EDGES, params={'max_depth': -1})])
    return project


@pytest.fixture(scope='module')
def jobs(project):
    app = create_app(Project(project.path), 'secret')
    config = uvicorn.Config(app, host='127.0.0.1', port=0, log_level='warning', lifespan='off')
    sock = config.bind_socket()
    sock.listen()
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]})
    thread.start()
    with announced(project.path, f'http://127.0.0.1:{sock.getsockname()[1]}', 'secret'):
        yield app.state.jobs
    server.should_exit = True
    thread.join(10)
    app.state.jobs.close()


@pytest.fixture
def run(project, jobs, capsys, monkeypatch):
    def run(*args, stdin='', code=0):
        monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(stdin.encode())))
        try:
            client_main([*args, '--project', str(project.path)])
            found = 0
        except SystemExit as e:
            found = e.code
        assert found == code or (isinstance(found, str) and isinstance(code, str) and code in found), found
        return capsys.readouterr().out
    return run


def wait_for(check, seconds=30):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, 'timed out'
        time.sleep(0.05)


def start_sleeping(run, jobs, code=SLEEP):
    number = int(run('probe', 'run', 'sleep', '--code', '-', '--detach', stdin=code).strip()[4:])
    wait_for(lambda: 'started' in jobs.get(number)['log'])
    return number


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class TestRuns:
    def test_build_and_exp(self, run, project):
        shown = run('build', 'cv', '--jobs', '2')
        assert 'Build complete: 3 job(s)' in shown and shown.endswith(' done\n')
        assert 'Exp complete: 3 job(s)' in run('exp', 'cv', 'good')
        assert project.status()['experimenters']['cv']['trials_done'] == 1
        shown = run('exp', 'cv', '--pending', code=1)
        assert 'failed, JobFailed: 1 Trial(s) failed: bad.' in shown and 'mllabs errors cv' in shown
        assert project.pending_trials('cv') == ['bad']
        project.remove_trial('bad')
        assert 'No Trial is pending' in run('exp', 'cv', '--pending')

    def test_new_code_needs_no_restart(self, run):
        code = 'def f(prj):\n    import os\n    from project.num import n\n    return {"n": n, "pid": os.getpid()}\n'
        found = []
        for n in (1, 2):
            run('code', 'set', 'num', '-', stdin=f'n = {n}\n')
            run('probe', 'run', 'num', '--code', '-', stdin=code)
            found.append({v['key']: v['text'] for v in json.loads(run('show', 'probe:num', '--json'))['values']})
        assert [f['n'] for f in found] == ['1', '2'] and found[0]['pid'] == found[1]['pid']

    def test_probe(self, run, project):
        code = 'def f(prj, n, who="x"):\n    print("한글", who)\n    return {"n": n * 2, "t": prj.status()["datasets"]}\n'
        shown = run('probe', 'run', 'double', '--code', '-', '-p', 'n=3', '-p', 'who=me', stdin=code)
        assert '한글 me\n' in shown and 'n: 6' in shown and 'probe: probe:double/1' in shown
        found = json.loads(run('probe', 'run', 'double', '-p', 'n=4', '--json'))
        assert found['result']['values'] == {'n': '8', 't': '{"train": 1}'}
        assert found['log'] == '한글 x\n'
        assert json.loads(run('wait', str(found['number']), '--json'))['log'] == '한글 x\n'
        assert project.probes.get('double', 2).params == {'n': 4}

    @pytest.mark.parametrize('value', ['NaN', '[1, -Infinity]', '1e999'])
    def test_a_number_that_json_does_not_have_is_refused(self, run, jobs, value):
        before = len(jobs.list())
        run('probe', 'run', 'nan', '--code', '-', '-p', f'n={value}', stdin='def f(prj, n):\n    return {"n": 1}\n',
            code="Argument 'n' cannot be")
        assert len(jobs.list()) == before
        run('ls', 'jobs')

    def test_a_probe_shows_its_tables(self, run):
        code = ('def f(prj, n=3):\n    import pandas as pd\n'
                '    return {"t": pd.DataFrame({"score": range(100, 100 + n)}), "s": {1}, "x": "a\\nb"}\n')
        shown = run('probe', 'run', 'table', '--code', '-', stdin=code)
        assert 't (3 rows):' in shown and '102' in shown and 'more with' not in shown
        assert 's: <set>' in shown and '  b\n' in shown
        shown = run('probe', 'run', 'table', '-p', 'n=50')
        assert '119' in shown and '120' not in shown
        assert 'more with: mllabs show probe:table/2' in shown
        assert '120' in run('show', 'probe:table/2')

    def test_a_gpu_nothing_asks_for_is_noted(self, run):
        assert 'GPU 0 was given, but nothing to run asks for one' in run(
            'build', 'cv', '--rebuild', '--gpu', '0')
        assert 'was given' not in run('build', 'cv', '--rebuild')

    def test_the_project_stays_open_until_a_restart(self, run):
        def pid(*args, **kwargs):
            return json.loads(run('probe', 'run', 'pid', *args, '--json', **kwargs))['result']['values']
        first = pid('--code', '-', stdin=PID)
        assert pid() == first
        run('restart')
        second = pid()
        assert second['pid'] != first['pid'] and not alive(int(first['pid']))

    def test_a_failure_says_why(self, run):
        shown = run('probe', 'run', 'boom', '--code', '-', code=1,
                    stdin='def f(prj):\n    raise RuntimeError("no luck")\n')
        assert 'Traceback' in shown and 'failed, RuntimeError: no luck' in shown
        shown = run('probe', 'run', 'bad', '--code', '-', code=1, stdin='import os\n')
        assert 'one function defined with def' in shown

    def test_refused_before_it_is_queued(self, run, jobs):
        before = len(jobs.list())
        run('build', 'no', code="No Experimenter 'no'")
        run('build', 'cv', '--node', 'no', code='No node no')
        run('build', 'cv', '--jobs', '0', code='1 or more')
        run('exp', 'cv', 'no', code='No Trial no')
        run('exp', 'cv', code='--pending')
        run('exp', 'cv', 'good', '--pending', code='--pending')
        run('probe', 'run', 'never', code='its code has to be given')
        run('show', 'job:999', code='No job 999')
        run('stop', '999', code='No job 999')
        assert len(jobs.list()) == before


class TestStopping:
    def test_the_queue_and_stop(self, run, jobs):
        first = start_sleeping(run, jobs)
        second = int(run('probe', 'run', 'pid', '--code', '-', '--detach', stdin=PID).strip()[4:])
        third = int(run('probe', 'run', 'pid', '--detach').strip()[4:])
        assert [jobs.get(n)['status'] for n in (first, second, third)] == ['running', 'queued', 'queued']
        assert f'{first}' in run('ls', 'jobs', '--status', 'running')
        run('restart', code=f'Job {first} is running')
        run('stop', str(second))
        pid = jobs._process.pid
        run('stop', str(first))
        assert run('wait', str(first), code=1).endswith(f'job:{first} stopped\n')
        run('wait', str(third))
        assert [jobs.get(n)['status'] for n in (first, second)] == ['stopped', 'stopped']
        assert jobs._process.pid == pid
        run('stop', str(first), code='is not running')
        assert 'KeyboardInterrupt' not in run('show', f'job:{first}')

    @pytest.mark.skipif(os.name != 'posix', reason='signals')
    def test_a_job_that_ignores_the_stop_is_killed(self, run, jobs, monkeypatch):
        monkeypatch.setattr('mllabd.jobs.STOP_WAIT', 0.3)
        number = start_sleeping(run, jobs, IGNORE)
        run('stop', str(number))
        run('wait', str(number), code=1)
        assert jobs.get(number)['status'] == 'stopped'
        run('probe', 'run', 'pid', '--code', '-', stdin=PID)

    def test_a_dead_process_fails_its_job_only(self, run, jobs):
        shown = run('probe', 'run', 'die', '--code', '-', code=1,
                    stdin='def f(prj):\n    import os\n    os._exit(3)\n')
        assert 'The job process died (exit code 3)' in shown
        run('probe', 'run', 'pid', '--code', '-', stdin=PID)

    def test_stopping_an_experiment_keeps_what_is_finished(self, run, jobs, project):
        project.set_trial(Trial('slow', 'mock.SlowTree', EDGES))
        number = int(run('exp', 'cv', 'slow', '--jobs', '2', '--detach').strip()[4:])
        wait_for(lambda: (jobs.get(number)['progress'] or {}).get('done') == 1)
        started = time.monotonic()
        run('stop', str(number))
        run('wait', str(number), code=1)
        assert time.monotonic() - started < 8
        assert project.trials.get_status('slow', 'cv') == {(0, 0): 'built'}
        assert project.pending_trials('cv') == ['slow']


@pytest.mark.skipif(os.name != 'posix', reason='process groups')
class TestServerEnd:
    def _running(self, project):
        jobs = Jobs(project.path)
        number = jobs.submit('probe', 'x', {'name': 'end', 'code': SLEEP, 'params': {}})
        later = jobs.submit('probe', 'y', {'name': 'end', 'code': None, 'params': {}})
        wait_for(lambda: 'started' in jobs.get(number)['log'])
        return jobs, number, later

    def test_close_interrupts(self, tmp_path):
        jobs, number, later = self._running(Project(tmp_path / 'prj'))
        pid = jobs._process.pid
        jobs.close()
        assert [jobs.get(n)['status'] for n in (number, later)] == ['interrupted'] * 2
        assert not alive(pid)
        with pytest.raises(RuntimeError, match='stopping'):
            jobs.submit('probe', 'x', {})

    def test_a_server_that_died_leaves_nothing_running(self, tmp_path):
        project = Project(tmp_path / 'prj')
        jobs, number, later = self._running(project)
        for name in (number, later):
            assert jobs.get(name)['status'] in ('running', 'queued')
        assert [j['status'] for j in Jobs(project.path).list()] == ['interrupted'] * 2
        jobs.close()

    def test_the_process_ends_with_its_pipe(self, tmp_path):
        import multiprocessing
        from mllabd.process import serve
        context = multiprocessing.get_context('spawn')
        ours, theirs = context.Pipe()
        process = context.Process(target=serve, args=(theirs, str(tmp_path / 'prj')))
        process.start()
        theirs.close()
        ours.send((1, 'probe', {'name': 'p', 'code': SLEEP, 'params': {}}, str(tmp_path / 'log.txt')))
        wait_for(lambda: (tmp_path / 'log.txt').is_file() and 'started' in (tmp_path / 'log.txt').read_text())
        ours.close()
        process.join(10)
        assert not process.is_alive()


def test_running_needs_the_token(tmp_path):
    pytest.importorskip('httpx')
    from fastapi.testclient import TestClient
    url = 'http://127.0.0.1:8765'
    client = TestClient(create_app(Project(tmp_path / 'prj'), 't'), base_url=url, headers={'origin': url})
    body = {'name': 'p', 'code': PID}
    for path in ('/api/jobs/probe', '/api/jobs/1/stop', '/api/restart'):
        assert client.post(path, json=body).status_code == 403
        assert client.post(path, json=body, headers={'authorization': 'Bearer x'}).status_code == 401
    assert client.get('/api/jobs').json() == []
