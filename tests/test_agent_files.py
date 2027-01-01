import json
import re
import signal
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import KFold

import mllabs_client
from mllabs import Project, Trial
from mllabs._refs import KINDS
from mllabs_client import main

NAMES = {'agents/ml-agent.md', 'skills/write-findings/SKILL.md', 'skills/write-content/SKILL.md',
         'skills/publish-notebooks/SKILL.md', 'skills/publish-notebooks/scripts/notebooks.py',
         'skills/publish-notebooks/scripts/compare_projects.py'}


@pytest.fixture
def install(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def install(*args):
        main(['agent', 'install', '--json', *args])
        return json.loads(capsys.readouterr().out)
    return install


@pytest.fixture
def release(monkeypatch):
    def release(**files):
        monkeypatch.setattr(mllabs_client, '_agent_files', lambda: {k: v.encode() for k, v in files.items()})
    return release


def test_installed_to_the_folder_one_works_in(install, tmp_path):
    found = install()
    assert set(found['written']) == NAMES and found['folder'] == '.claude'
    assert all((tmp_path / '.claude' / n).read_bytes() == mllabs_client._agent_files()[n] for n in NAMES)
    again = install()
    assert set(again['same']) == NAMES and not again['written'] and not again['kept']


def test_a_new_release_replaces_only_what_was_not_changed(install, release, tmp_path):
    release(a='1', b='1', gone='1', mine='1')
    install()
    folder = tmp_path / '.claude'
    (folder / 'b').write_text('changed here')
    (folder / 'mine').write_text('changed here')
    release(a='2', b='2', new='2')
    found = install()
    assert found['written'] == ['a', 'new'] and found['removed'] == ['gone'] and found['kept'] == ['b', 'mine']
    assert (folder / 'b').read_text() == 'changed here' and not (folder / 'gone').exists()
    assert install()['kept'] == ['b', 'mine']
    forced = install('--force')
    assert forced['written'] == ['b'] and forced['removed'] == ['mine']
    assert (folder / 'b').read_text() == '2' and install()['same'] == ['a', 'b', 'new']


def test_a_file_that_was_there_before_is_kept(install, release, tmp_path):
    release(a='1')
    (tmp_path / 'x').mkdir()
    (tmp_path / 'x' / 'a').write_text('not ours')
    assert install('--to', 'x')['kept'] == ['a']
    (tmp_path / 'x' / 'a').unlink()
    assert install('--to', 'x')['written'] == ['a']


def test_what_is_printed(release, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    release(a='1', b='1')
    main(['agent', 'install'])
    assert 'written  .claude/a' in capsys.readouterr().out
    (tmp_path / '.claude' / 'a').write_text('x')
    main(['agent', 'install'])
    out = capsys.readouterr().out
    assert '1 files are up to date' in out and 'kept     .claude/a' in out and '--force' in out


@pytest.mark.skipif(not hasattr(signal, 'SIGPIPE'), reason='no SIGPIPE here')
def test_only_the_command_itself_changes_how_a_closed_pipe_is_handled(install):
    before = signal.getsignal(signal.SIGPIPE)
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    try:
        install()
        assert signal.getsignal(signal.SIGPIPE) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGPIPE, before)
    command = subprocess.Popen([sys.executable, mllabs_client.__file__, 'agent', 'install', '--json'],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    command.stdout.close()
    assert command.stderr.read() == b''
    command.stderr.close()
    assert command.wait() == -signal.SIGPIPE


def test_a_broken_record_is_named(install, tmp_path):
    (tmp_path / '.claude').mkdir()
    (tmp_path / '.claude' / 'mllabs-agent.json').write_text('{')
    with pytest.raises(SystemExit, match='mllabs-agent.json'):
        install()


def test_the_commands_in_the_texts_exist(capsys):
    texts = [v.decode() for k, v in mllabs_client._agent_files().items() if k.endswith('.md')]
    lines = {m for t in texts for m in re.findall(r'(?:^|[`;] ?)mllabs ([a-z][a-z |]*)', t, re.M)}
    groups = {'content', 'finding', 'issue', 'probe', 'agent', 'code'}
    asked = set()
    for line in lines:
        for part in line.split('|'):
            words = part.split()
            asked.add(tuple(words[:2] if words[0] in groups else words[:1]))
    assert {('status',), ('probe', 'run'), ('content', 'load'), ('finding', 'update'), ('publish',),
            ('code', 'set'), ('code', 'update')} <= asked
    for words in asked:
        with pytest.raises(SystemExit) as stopped:
            main([*words, '--help'])
        assert not stopped.value.code, words
        capsys.readouterr()


SCRIPTS = Path(mllabs_client.__file__).parent / 'mllabd/agent/skills/publish-notebooks/scripts'
METRIC = 'def hits(y, p):\n    return float((y.squeeze() == p.squeeze()).mean())\n'
TREE = ('from sklearn.tree import DecisionTreeClassifier\nfrom project.util import DEPTH\n\n\n'
        'class Tree(DecisionTreeClassifier):\n    def __init__(self, max_depth=DEPTH):\n'
        '        super().__init__(max_depth=max_depth, random_state=0)\n')


def _project(path, util, earlier=()):
    project = Project(path)
    for code in earlier:
        project.code.set('tree', code)
    project.code.set('util', util)
    project.code.set('tree', TREE)
    project.code.set('metric', METRIC)
    project.datasets.set('train', pd.DataFrame({'f1': range(20), 't': [0, 1] * 10}))
    project.set_experimenter('cv', 'train', sp=KFold(2))
    project.set_collector('cv', 'hits', 'mllabs.collector.MetricCollector', 'mllabs.Connector',
                          params={'output_var': None, 'metric_func': {'__callable__': 'project.metric.hits'}})
    project.set_trial(Trial('t', 'project.tree.Tree', {'X': '{f1}', 'y': '{t}'}))
    project.exp('cv', ['t'])
    return str(path)


def test_projects_are_compared_by_their_code_not_its_version(tmp_path):
    def compare(*paths):
        done = subprocess.run([sys.executable, str(SCRIPTS / 'compare_projects.py'), *paths],
                              capture_output=True, text=True, timeout=120)
        assert done.stderr == ''
        return done.returncode, done.stdout

    original = _project(tmp_path / 'a', 'DEPTH = 1\n', earlier=['class Tree:\n    pass\n'])
    code, out = compare(original, _project(tmp_path / 'b', '\nDEPTH = 1\n'))
    assert code == 0 and '1 trial' in out and '1 scores' in out and '0 differences' in out
    code, out = compare(original, _project(tmp_path / 'c', 'DEPTH = 2\n'))
    assert code == 1 and 'trial t: not the same' in out


def test_a_notebook_takes_no_reference_to_code(tmp_path, monkeypatch):
    pytest.importorskip('nbformat')
    monkeypatch.syspath_prepend(SCRIPTS)
    from notebooks import Book
    with pytest.raises(ValueError, match='cannot open this reference'):
        Book(tmp_path, tmp_path / 'out').md('See @code:tree/v1')


def test_the_notebook_script_knows_every_kind_of_reference():
    source = (Path(SCRIPTS) / 'notebooks.py').read_text()
    known, = re.findall(r'^REF = .*@\(\?:([a-z|]+)\):', source, re.M)
    assert set(known.split('|')) == set(KINDS)


def test_the_skills_name_themselves():
    for name, data in mllabs_client._agent_files().items():
        if name.endswith('.md'):
            path = Path(name)
            own = path.parent.name if path.name == 'SKILL.md' else path.stem
            assert re.match(rf'---\nname: {own}\ndescription: \S', data.decode())
