import json
import warnings

import pandas as pd
import pytest

from mllabs import Project, Trial

LOGISTIC, EDGES = 'sklearn.linear_model.LogisticRegression', {'X': '{a}', 'y': '{y}'}
AUC = 'def f(prj):\n    return {"auc": 0.9}'


@pytest.fixture
def prj(tmp_path):
    p = Project(tmp_path / 'prj')
    p.datasets.set('d', pd.DataFrame({'a': [1., 2.], 'y': [0, 1]}))
    p.set_trials([Trial('b16', LOGISTIC, EDGES), Trial('b16s', LOGISTIC, EDGES)])
    return p


def by_hand(path, change):
    path.write_bytes(change(path.read_bytes()))


@pytest.mark.parametrize('text, stored', [
    ('@trial:{b16}s', '@trial:{b16}s'), ('@trial:{b16}-based', '@trial:{b16}-based'),
    ('@trial:{b16}', '@trial:b16'), ('@trial:{b16}. It', '@trial:b16. It'),
    ('@trial:b16.', '@trial:b16.'), ('@data:{d}x', '@data:{d/v1}x'), ('@data:d.', '@data:d/v1.'),
])
def test_braces_stay_where_the_name_would_go_on(prj, text, stored):
    id = prj.issues.add('t', text)
    prj.content.add('a', 'A', 's', f'In {text}')
    assert prj.issues.get(id).text == stored
    assert prj.content.read('a').source == f'In {stored}'
    assert prj.issues.check() == prj.content.check() == []


class TestCodeBlocks:
    def test_one_that_is_not_closed_is_refused(self, prj):
        text = 'see\n```python\nx = 1'
        id = prj.issues.add('t', 'text')
        finding = prj.findings.add('c')
        for write in (lambda: prj.issues.add('t', text), lambda: prj.issues.note(id, text),
                      lambda: prj.issues.note(id, 'see\n```'), lambda: prj.issues.edit(id, 'text', text),
                      lambda: prj.findings.add('c', text), lambda: prj.findings.update(finding, text=text)):
            with pytest.raises(ValueError, match='not closed'):
                write()
        prj.issues.note(id, text + '\n```')
        assert prj.issues.check() == prj.findings.check() == []

    def test_one_left_open_by_hand_is_reported(self, prj):
        id, finding = prj.issues.add('t', 'text'), prj.findings.add('c', 'text')
        for path in (prj.issues.path / f'{id}/issue.md', prj.findings.path / f'{finding}.md'):
            by_hand(path, lambda b: b + b'\n~~~\nx = 1\n')
        for records in (prj.issues, prj.findings):
            assert 'not closed' in records.check()[0]['problem']
            records.edit(1, 'text', 'words')
            records.edit(1, 'x = 1', 'x = 1\n~~~')
            assert records.check() == []

    def test_a_line_that_starts_with_inline_code(self, prj):
        id = prj.issues.add('t', '```x``` is code')
        prj.issues.note(id, '@trial:b16 wins')
        assert prj.issues.list(ref='@trial:b16')


@pytest.mark.parametrize('separator', ['\u2028', '\x85', '\x0b'])
def test_a_title_keeps_what_follows_a_separator(prj, separator):
    title = f'a{separator}b'
    assert prj.issues.get(prj.issues.add(title)).title == title
    assert prj.findings.get(prj.findings.add(title)).conclusion == title
    for add in (prj.issues.add, prj.findings.add):
        with pytest.raises(ValueError, match='one.line'):
            add('a\nb')


def test_a_folder_left_by_a_killed_add(prj):
    prj.issues.add('a')
    (prj.issues.path / '2').mkdir()
    assert prj.issues.add('b') == 3


class TestTextThatIsAlreadyThere:
    def test_by_hand(self, prj):
        id, finding = prj.issues.add('t', 'hello'), prj.findings.add('c', 'hello')
        prj.content.add('a', 'A', 's', 'hello')
        for path in (prj.issues.path / f'{id}/issue.md', prj.findings.path / f'{finding}.md',
                     prj.content.path / 'a.md'):
            by_hand(path, lambda b: b + b'\n@foo:bar and @trial:gone\n')
        for records, key in ((prj.issues, id), (prj.findings, finding), (prj.content, 'a')):
            records.edit(key, 'hello', 'bye')
            with pytest.raises(ValueError, match='@new:'):
                records.edit(key, 'bye', '@new:thing')
            with pytest.raises(KeyError):
                records.edit(key, 'bye', '@trial:other')
        assert '@foo:bar and @trial:gone' in prj.issues.get(id).text

    def test_from_a_table(self, prj):
        prj.probes.run('p', 'def f(prj):\n    import pandas as pd\n'
                            '    return {"t": pd.DataFrame({"user": ["@bob:x"]})}')
        id = prj.issues.add('t', 'hello\n\n{{probe:p/t}}')
        prj.issues.edit(id, 'hello', 'bye')
        assert '@bob:x' in prj.issues.get(id).text


def test_a_value_comes_from_the_last_run_that_succeeded(prj):
    prj.probes.run('p', AUC)
    with pytest.raises(ZeroDivisionError):
        prj.probes.run('p', 'def f(prj):\n    return 1 / 0')
    assert prj.issues.get(prj.issues.add('t', 'AUC {{probe:p/auc}}')).text == 'AUC 0.9 (@probe:p/1)'
    with pytest.raises(KeyError, match="'auc'"):
        prj.issues.add('t', '{{probe:p/2/auc}}')
    with pytest.raises(ZeroDivisionError):
        prj.probes.run('bad', 'def f(prj):\n    return 1 / 0')
    with pytest.raises(KeyError, match='succeeded'):
        prj.issues.add('t', '{{probe:bad/auc}}')
    with pytest.raises(KeyError, match='No probe named'):
        prj.issues.add('t', '{{probe:typo/auc}}')


class TestProbeValues:
    def test_each_has_its_own_file(self, prj):
        with pytest.warns(UserWarning, match="two values are named '1'"):
            r = prj.probes.run('p', 'def f(prj):\n    import pandas as pd\n'
                                    '    d = lambda n: pd.DataFrame({"a": [n]})\n'
                                    '    return {"value2": d(1), "a b": d(2), "A B": d(3), 1: 4, "1": 5}')
        assert [int(r[k].a[0]) for k in ('value2', 'a b', 'A B')] == [1, 2, 3]
        assert r.keys() == ['value2', 'a b', 'A B', '1', '1-2'] and (r['1'], r['1-2']) == (4, 5)

    def test_one_that_cannot_be_stored_leaves_no_file(self, prj):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = prj.probes.run('p', 'def f(prj):\n    return {"z": [1, lambda: 1]}')
        assert list((r.path / 'files').iterdir()) == []

    def test_an_array_in_a_cell(self, prj):
        prj.probes.run('p', 'def f(prj):\n    import numpy as np, pandas as pd\n'
                            '    return {"t": pd.DataFrame({"u": [np.arange(3)]})}')
        assert '| [0 1 2] |' in prj.issues.get(prj.issues.add('t', '{{probe:p/t}}')).text


def test_names_that_end_with_a_line_break(prj, tmp_path):
    (tmp_path / 'x').write_text('1')
    with pytest.raises(ValueError, match='Invalid probe name'):
        prj.probes.run('p\n', AUC)
    with pytest.raises(ValueError, match='Invalid file name'):
        prj.issues.add('t', files={'x\n': tmp_path / 'x'})


@pytest.mark.parametrize('ref', ['@issue:01', '@issue:{²}', '@finding:01', '@file:01/x.txt', '@pipeline:v00'])
def test_numbers_are_written_one_way(prj, tmp_path, ref):
    (tmp_path / 'x').write_text('1')
    prj.issues.add('t', files={'x.txt': tmp_path / 'x'})
    prj.findings.add('c')
    with pytest.raises(KeyError):
        prj.issues.add('t', ref)


def test_windows_text(prj):
    id, finding = prj.issues.add('title', 'a\r\nb\n\nc'), prj.findings.add('c', 'a', tags=['x'])
    prj.issues.edit(id, 'a\r\nb', 'd\r\ne')
    assert prj.issues.get(id).text == 'd\ne\n\nc'
    prj.content.add('s', 'S', 's', 'a')
    for path in (prj.issues.path / f'{id}/issue.md', prj.findings.path / f'{finding}.md',
                 prj.content.path / 's.md', prj.content.path / 'content.json'):
        by_hand(path, lambda b: b'\xef\xbb\xbf' + b)
    assert prj.issues.get(id).title == 'title' and prj.findings.get(finding).conclusion == 'c'
    assert prj.content.read('s').source == 'a'


def test_tags_written_by_hand(prj):
    id = prj.findings.add('c', tags=['x'])
    by_hand(prj.findings.path / f'{id}.md', lambda b: b.replace(b'["x"]', b'eda, age'))
    assert prj.findings.get(id).tags == ['eda', 'age'] and prj.findings.list(tag='age')


def test_an_artifact_is_valid_json(prj):
    a = prj.artifacts.publish({'m': {'x': float('nan'), 'y': [1.5, float('inf')]}}, title='t')
    json.loads(a.file('m').read_text(), parse_constant=pytest.fail)
    assert a['m'] == {'x': None, 'y': [1.5, None]}
