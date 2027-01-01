import json
import pickle
import threading

import numpy as np
import pandas as pd
import pytest

from mllabs import Project

pytest.importorskip('pyarrow')


@pytest.fixture
def project(tmp_path):
    project = Project(tmp_path / 'prj')
    project.content.add('data', '데이터', 's', '처음')
    project.content.add('prepare', '준비', 's', '나누기', under='data')
    project.content.add('models', '모델', 's', '얕은 트리')
    return project


@pytest.fixture
def artifacts(project):
    return project.artifacts


@pytest.fixture
def notebooks(tmp_path):
    paths = [tmp_path / '1. 데이터.ipynb', tmp_path / '2. 모델.ipynb']
    for p in paths:
        p.write_text('{}')
    return paths


def test_a_table_for_others_to_read(artifacts):
    df = pd.DataFrame(np.arange(12, dtype='float32').reshape(3, 4), index=pd.Index([7, 8, 9], name='user_id'))
    a = artifacts.publish({'사용자 임베딩': df}, title='임베딩', note=' 64차원 ')
    assert (a.id, a.version, a.ref, a.title, a.note) == (1, 1, '@artifact:1/v1', '임베딩', '64차원')
    pd.testing.assert_frame_equal(a['사용자 임베딩'], df)
    assert a.file('사용자 임베딩').name == '사용자_임베딩.parquet'
    assert a._summary()['items'][0]['shape'] == [3, 4]


def test_each_kind_of_value(artifacts, tmp_path):
    plt = pytest.importorskip('matplotlib.figure')
    model = tmp_path / 'model.bin'
    model.write_bytes(b'\x00\x01')
    a = artifacts.publish({'vectors': np.eye(3), 'scores': {'auc': 0.5, '이름': [1, None]}, 'plot': plt.Figure(),
                           'series': pd.Series([1, 2], name='s'), 'model': model, 'same.bin': str(model)}, title='t')
    assert [i['kind'] for i in a._summary()['items']] == ['array', 'data', 'figure', 'table', 'file', 'file']
    assert sorted(p.name for p in (a.path / 'files').iterdir()) == [
        'model.bin', 'plot.png', 'same.bin', 'scores.json', 'series.parquet', 'vectors.npy']
    assert (a['vectors'] == np.eye(3)).all() and a['scores'] == {'auc': 0.5, '이름': [1, None]}
    assert list(a['series']['s']) == [1, 2] and a['model'].read_bytes() == b'\x00\x01'
    with pytest.raises(KeyError, match="has no 'x'. It has"):
        a['x']


def test_polars_stays_polars(artifacts):
    pl = pytest.importorskip('polars')
    df = pl.DataFrame({'user': [1, 2], 'v': [[0.1, 0.2], [0.3, 0.4]]})
    assert artifacts.publish({'e': df}, title='t')['e'].equals(df)


def test_versions(artifacts, notebooks):
    first = artifacts.publish(notebooks, title='챕터별 노트북')
    assert list(first) == ['1. 데이터.ipynb', '2. 모델.ipynb']
    notebooks[0].write_text('{"new": 1}')
    second = artifacts.publish(notebooks[0], to=1)
    assert (second.ref, second.title, len(second)) == ('@artifact:1/v2', '챕터별 노트북', 1)
    assert first['1. 데이터.ipynb'].read_text() == '{}'
    assert artifacts.publish(notebooks, to=1, title='노트북').version == 3 and first.title == '노트북'
    assert artifacts.publish(notebooks, title='다른 것').id == 2
    assert artifacts.get(1).version == 3 and artifacts.get(1, 1).version == 1 and artifacts.versions(1) == [1, 2, 3]
    assert [(s['id'], s['version']) for s in artifacts.list()] == [(1, 3), (2, 1)]
    for args in ((3,), (1, 4), ('1',)):
        with pytest.raises(KeyError):
            artifacts.get(*args)


def test_sources_and_content_that_changed_since(project, artifacts, notebooks):
    project.probes.run('p', 'def f(prj):\n    return 1')
    a = artifacts.publish(notebooks, title='t', sources=['@section:data', '@section:models', '@probe:p', '@probe:p/1'])
    assert a.sources == ['@section:data', '@section:models', '@probe:p/1'] and a.outdated == []
    project.content.write('prepare', '다시')
    assert a.outdated == ['@section:data']
    project.content.remove('models')
    assert artifacts.get(1).outdated == ['@section:data', '@section:models']
    assert artifacts.publish(notebooks, to=1, sources='@section:data').outdated == []


@pytest.mark.parametrize('items, kw, error, why', [
    ([], {'title': 't'}, ValueError, 'nothing to publish'),
    ({'a': 1}, {}, ValueError, 'needs a title'),
    ({'a': 1}, {'title': 'a\nb'}, ValueError, 'one line'),
    ({'a': 1}, {'to': 9}, KeyError, 'No artifact 9'),
    ({'a': 1}, {'title': 't', 'sources': ['@section:no']}, KeyError, 'matches @section:no'),
    ({'a': object()}, {'title': 't'}, TypeError, 'Save anything else to a file'),
    ({'a': None}, {'title': 't'}, TypeError, "Cannot publish 'a'"),
    ({'a': np.array([{}])}, {'title': 't'}, TypeError, 'Python objects'),
    ({'a': 'no.bin'}, {'title': 't'}, FileNotFoundError, 'no.bin'),
    ({'../a': 1}, {'title': 't'}, ValueError, 'Invalid name'),
    ({'a b': 1, 'A_b': 2}, {'title': 't'}, ValueError, 'another one'),
    ([1], {'title': 't'}, TypeError, 'list of file paths'),
    ({'ok': 1, 'mixed': pd.DataFrame({'x': [1, 'a', {}]})}, {'title': 't'}, ValueError, "Cannot store 'mixed'"),
])
def test_nothing_is_left_when_refused(artifacts, items, kw, error, why):
    with pytest.raises(error, match=why):
        artifacts.publish(items, **kw)
    assert len(artifacts) == 0 and not (artifacts.path.is_dir() and list(artifacts.path.iterdir()))


def test_files_of_one_name(artifacts, tmp_path):
    for d in ('a', 'b'):
        (tmp_path / d).mkdir()
        (tmp_path / d / 'x.csv').write_text('')
    with pytest.raises(ValueError, match='Two files are named x.csv'):
        artifacts.publish([tmp_path / 'a/x.csv', tmp_path / 'b/x.csv'], title='t')


def test_references(project, artifacts, notebooks):
    artifacts.publish(notebooks, title='t')
    id = project.issues.add('i', '@artifact:1 과 @section:data')
    assert project.issues.get(id).refs == ['@artifact:1/v1', '@section:data']
    artifacts.publish(notebooks, to=1)
    assert project.resolve('@artifact:1').version == 2 and project.resolve('@artifact:1/v1').version == 1
    assert project.resolve('@section:data').title == '데이터'
    assert len(project.issues.list(ref='@artifact:1')) == 1 and project.issues.list(ref='@artifact:1/v2') == []
    for ref in ('@artifact:x', '@artifact:9', '@artifact:1/v9', '@section:no'):
        with pytest.raises(KeyError):
            project.resolve(ref)


def test_published_at_the_same_time(project, notebooks):
    threads = [threading.Thread(target=lambda: Project(project.path).artifacts.publish(notebooks, title='t'))
               for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [a['id'] for a in project.artifacts.list()] == [1, 2, 3, 4, 5, 6]


def test_published_from_a_probe(project):
    project.probes.run('embed', '''
def embed(prj):
    import pandas as pd
    a = prj.artifacts.publish({'users': pd.DataFrame({'v': [1.0]})}, title='임베딩')
    return {'artifact': a.ref}
''')
    assert project.resolve(project.probes.get('embed')['artifact'])['users']['v'].tolist() == [1.0]


def test_repr(artifacts, notebooks):
    a = artifacts.publish(notebooks, title='노트북', sources='@section:data')
    assert '노트북' in repr(a) and '@section:data' in a._repr_markdown_()
    assert json.dumps(artifacts.list())
