import json

import pytest

from mllabs import Project, Trial
from mllabs._content import parse_blocks

EDA = '''나이를 본다.

```python
age = df['age']

print(age.mean())
```

69세와 70세가 다르다. @trial:b16'''


@pytest.fixture
def project(tmp_path):
    project = Project(tmp_path / 'prj')
    project.set_trial(Trial('b16', 'sklearn.tree.DecisionTreeClassifier', {'X': '{f1}', 'y': '{t}'}))
    return project


@pytest.fixture
def content(project):
    c = project.content
    c.set_title('S6E11')
    c.add('intro', '소개', '무엇을 맞히나', '사기를 맞힌다.')
    c.add('eda', '살펴보기', '나이의 효과', EDA)
    c.add('models', '모델', '얕은 트리')
    c.add('age', '나이', '한 살 차이', under='eda')
    return c


def names(c, *args, **kw):
    return [(r['number'], r['name']) for r in c.toc(*args, **kw)]


def kinds(c, name):
    return [b.kind for b in c.read(name).blocks]


class TestBlocks:
    def test_only_python_fences_are_code(self):
        text = ('a\n\n```text\n```python\n```\n\n~~~\n```python\nx\n```\n~~~\n'
                '- item\n\n  ```python\n  y\n  ```\n````python\ns = """\n```\n"""\n````\nb')
        blocks = parse_blocks(text)
        assert [b.kind for b in blocks] == ['text', 'code', 'text']
        assert blocks[1].text == 's = """\n```\n"""' and blocks[2].text == 'b'
        assert parse_blocks('\n\n'.join(b.source for b in blocks)) == blocks

    def test_indentation_and_blank_lines_are_kept(self):
        code = 'def f():\n\n\n    return 1'
        assert parse_blocks(f'```python\n{code}\n```\n'.replace('\n', '\r\n'))[0].text == code
        assert parse_blocks('    literal\n\n\nb')[0].text == '    literal\n\n\nb'

    def test_a_reference_alone_on_a_line_is_a_block(self):
        text = ('글 @trial:a\n@trial:b  \n@probe:{한 글/2}\n- @trial:c\n\n  @trial:d\n\n@nokind:x\n\n@trial:e.\n\n'
                '```text\n@trial:f\n```\n\n```python\n@trial:g\n```')
        blocks = parse_blocks(text)
        assert [(b.kind, b.text) for b in blocks[:3]] == [
            ('text', '글 @trial:a'), ('ref', '@trial:b'), ('ref', '@probe:{한 글/2}')]
        assert [b.kind for b in blocks[3:]] == ['text', 'code']
        assert parse_blocks('\n\n'.join(b.source for b in blocks)) == blocks

    @pytest.mark.parametrize('text', ['```python\nx','a\n```\nb', '```python\nx\n``'])
    def test_an_open_fence_is_refused(self, text):
        with pytest.raises(ValueError, match='not closed'):
            parse_blocks(text)


class TestToc:
    def test_empty(self, project):
        assert project.content.toc() == [] and project.content.title == ''
        assert project.content.check() == [] and project.content.search('x') == []
        assert not project.content.path.exists()

    def test_numbers_depth_and_sizes(self, project, content):
        assert content.path == project.path.parent / 'prj_content'
        assert names(content) == [('1', 'intro'), ('2', 'eda'), ('2.1', 'age'), ('3', 'models')]
        assert names(content, depth=1) == [('1', 'intro'), ('2', 'eda'), ('3', 'models')]
        assert names(content, 'eda') == [('2', 'eda'), ('2.1', 'age')]
        assert names(content, 'eda', depth=1) == [('2', 'eda')]
        row = content.toc('eda')[0]
        assert (row['text'], row['code'], row['lines'], row['summary']) == (2, 1, 9, '나이의 효과')
        assert '  2.1 age: 나이' in repr(content.toc())
        assert Project(project.path).content.title == 'S6E11'

    def test_place_and_move(self, content):
        content.add('first', 'f', 's', before='intro')
        content.add('second', 's', 's', after='first')
        assert [n for _, n in names(content)] == ['first', 'second', 'intro', 'eda', 'age', 'models']
        content.move('eda', under='models')
        assert names(content, 'models') == [('4', 'models'), ('4.1', 'eda'), ('4.1.1', 'age')]
        content.move('age', before='first')
        assert names(content)[0] == ('1', 'age')
        for kw, why in (({'under': 'eda'}, 'inside itself'), ({'after': 'models'}, 'inside itself'), ({}, 'Say where'),
                        ({'under': 'intro', 'after': 'first'}, 'only one')):
            before = names(content)
            with pytest.raises(ValueError, match=why):
                content.move('models', **kw)
            assert names(content) == before
        with pytest.raises(KeyError, match="No section 'no'"):
            content.move('models', under='no')

    def test_update_and_remove(self, content):
        content.update('eda', summary='새 요약')
        assert (content.read('eda').title, content.read('eda').summary) == ('살펴보기', '새 요약')
        with pytest.raises(ValueError, match='age'):
            content.remove('eda')
        content.remove('age')
        content.remove('eda')
        assert 'eda' not in content and len(content) == 2 and content.check() == []
        with pytest.raises(KeyError):
            content.read('eda')

    @pytest.mark.parametrize('args, why', [
        (('Eda', 't', 's'), 'Invalid section name'), (('../x', 't', 's'), 'Invalid section name'),
        (('eda', 't', 's'), 'already a section'), (('new', 'a\nb', 's'), 'title'), (('new', 't', ' '), 'summary'),
        (('new', 't', 's', '```python\nx ='), 'not closed'), (('new', 't', 's', '```python\nx =\n```'), 'not valid Python'),
        (('new', 't', 's', '@nokind:x'), 'Unknown reference')])
    def test_add_refuses(self, content, args, why):
        before = sorted(p.name for p in content.path.iterdir())
        with pytest.raises(ValueError, match=why):
            content.add(*args)
        assert sorted(p.name for p in content.path.iterdir()) == before


class TestBlocksOfASection:
    def test_read(self, content):
        section = content.read('eda')
        assert section.number == '2' and [b.kind for b in section.blocks] == ['text', 'code', 'text']
        assert content.read('eda', 2).text == "age = df['age']\n\nprint(age.mean())"
        assert str(content.read('eda', 2)).startswith('```python\n')
        assert '[2] code' in str(section)
        for block in (0, 4, True, '1'):
            with pytest.raises(KeyError, match='it has 3'):
                content.read('eda', block)

    def test_writes_say_which_blocks_changed(self, content):
        assert content.edit('eda', 'mean()', 'median()') == [2]
        assert content.replace('eda', 2, '```python\na = 1\n```\n\nand\n\n```python\nb = 2\n```') == [2, 3, 4]
        assert kinds(content, 'eda') == ['text', 'code', 'text', 'code', 'text']
        assert content.insert('eda', 'start', after=0) == [1]
        assert content.read('eda', 1).text == 'start\n\n나이를 본다.'
        assert content.insert('eda', '```python\nc = 3\n```') == [6]
        assert content.drop('eda', 2) == [1]
        assert kinds(content, 'eda') == ['text', 'code', 'text', 'code']
        assert content.write('eda', '```python\nx\n```') == [1]
        assert content.write('eda', '```python\nx\n```') == []

    def test_refused_writes_change_nothing(self, content):
        before = content.read('eda').source
        for write, error, why in (
                (lambda: content.edit('eda', '나이', 'x'), None, None),
                (lambda: content.edit('eda', 'a', 'x'), ValueError, 'times'),
                (lambda: content.edit('eda', 'print(', 'print'), ValueError, 'not valid Python'),
                (lambda: content.edit('eda', '```python', '```'), None, None),
                (lambda: content.replace('eda', 2, 'x = 1'), ValueError, 'needs a ```python block'),
                (lambda: content.write('eda', '  '), ValueError, 'nothing to write'),
                (lambda: content.insert('eda', '@trial:no'), KeyError, 'matches @trial:no'),
                (lambda: content.write('no', 'x'), KeyError, 'No section')):
            if error is None:
                write()
                content.write('eda', before)
                continue
            with pytest.raises(error, match=why):
                write()
            assert content.read('eda').source == before

    def test_references_keep_the_number_they_had_when_written(self, project, content):
        def gap(prj, n=1):
            return {'n': n}

        project.probes.run('gap', gap)
        content.write('models', '@probe:gap\n\n`@probe:gap`\n\n```python\n"@probe:gap"\n```')
        project.probes.run('gap', gap, n=2)
        assert content.insert('models', '다시 @probe:gap') == [4]
        assert [(b.kind, b.text) for b in content.read('models').blocks] == [
            ('ref', '@probe:gap/1'), ('text', '`@probe:gap`'), ('code', '"@probe:gap"'), ('text', '다시 @probe:gap/2')]
        content.edit('models', '다시', '또')
        assert '또 @probe:gap/2' in content.read('models').source
        row = content.toc('models')[0]
        assert (row['text'], row['ref'], row['code']) == (2, 1, 1)
        assert content.replace('models', 1, '@probe:gap') == [1]
        assert content.read('models', 1).text == '@probe:gap/2'
        project.probes.run('gap', gap, n=3)
        assert content.replace('models', 1, '@probe:gap/1\n\n@trial:b16') == [1, 2]
        project.remove_trial('b16')
        assert ('models', 2) in [(p['name'], p['block']) for p in content.check()]
        assert content.drop('models', 2) == []

    def test_a_reference_already_there_may_be_gone(self, project, content):
        project.remove_trial('b16')
        content.edit('eda', '다르다', '크게 다르다')
        assert [(p['name'], p['block']) for p in content.check()] == [('eda', 3)]


class TestLoad:
    def test_sections_with_their_depth(self, content):
        text = ('\n# [data] 데이터\n> 무엇이 있나\n\n## 소제목\n\n@trial:b16\n\n```python\n# [not] a section\nx = 1\n```\n\n'
                '## [org] 원본 [2026]\n\n> 비교\n> 인용\n### [deep] 깊게\n>s\n\n# [last] 끝\r\n> s\r\n끝')
        assert content.load(text) == ['data', 'org', 'deep', 'last']
        assert names(content)[-4:] == [('4', 'data'), ('4.1', 'org'), ('4.1.1', 'deep'), ('5', 'last')]
        assert kinds(content, 'data') == ['text', 'ref', 'code']
        assert content.read('data', 1).text == '## 소제목' and '# [not]' in content.read('data', 3).text
        org = content.read('org')
        assert (org.title, org.summary, org.source) == ('원본 [2026]', '비교', '> 인용')
        assert content.read('deep').blocks == [] and content.read('last').source == '끝'
        assert content.check() == []

    @pytest.mark.parametrize('text, why', [
        ('', 'No sections'), ('# 제목\n> s', 'No sections'), ('x\n# [a] t\n> s', 'before the first'),
        ('## [a] t\n> s', "'a' has 2 '#'"), ('# [a] t\n> s\n### [b] t\n> s', "'b' has 3 '#'"),
        ('# [a] t\n\nx', "'a' has no summary"), ('# [a] t\n>', "'a' has no summary"), ('# [A b] t\n> s', "name 'A b'"),
        ('# [a] t\n> s\n# [a] t\n> s', "already a section 'a'"), ('# [a] t\n> s\n# [eda] t\n> s', "already a section 'eda'"),
        ('# [a] t\n> s\n# [b] t\n> s\n```python\nx =\n```', "'b' is not valid Python"),
        ('# [a] t\n> s\n```python\n# [b] t\n> s', "'a': A block opened"),
        ('# [a] t\n> s\n# [b] t\n> s\n@trial:no', "'b': Nothing .* matches @trial:no")])
    def test_all_or_none(self, content, text, why):
        before = {p.name: p.read_bytes() for p in content.path.iterdir()}
        with pytest.raises((ValueError, KeyError), match=why):
            content.load(text)
        assert {p.name: p.read_bytes() for p in content.path.iterdir()} == before


def test_search(content):
    assert content.search('AGE mean') == [{'name': 'eda', 'title': '살펴보기', 'block': 2, 'lines': [
        {'line': 1, 'text': "age = df['age']"}, {'line': 3, 'text': 'print(age.mean())'}]}]
    assert [(r['name'], r['block']) for r in content.search('나이')] == [('eda', None), ('eda', 1), ('age', None)]


def test_files_changed_by_hand(content):
    (content.path / 'intro.md').write_text('a\n\n```python\nx =\n```\n', encoding='utf-8')
    (content.path / 'eda.md').write_text('```python\n', encoding='utf-8')
    (content.path / 'models.md').unlink()
    (content.path / 'stray.md').write_text('x', encoding='utf-8')
    found = {(p['name'], p['block']): p['problem'] for p in content.check()}
    assert set(found) == {('intro', 2), ('eda', None), ('models', None), (None, None)}
    assert 'not closed' in content.toc('eda')[0]['problem'] and 'is gone' in content.toc('models')[0]['problem']
    with pytest.raises(ValueError, match='not in the table of contents'):
        content.add('stray', 't', 's')
    assert content.insert('intro', 'more') == [3]
    path = content.path / 'content.json'
    for broken in ('{', '[]', '{"sections": [{}]}', json.dumps({'sections': [{'name': 'a'}, {'name': 'a'}]}),
                   json.dumps({'sections': [{'name': '../a'}]})):
        path.write_text(broken, encoding='utf-8')
        assert len(content.check()) == 1
        with pytest.raises(ValueError, match='content.json'):
            content.toc()


def test_describe(project):
    assert (project.title, project.description) == ('', '')
    project.describe('S6E11', '사기를 맞힌다.\n\n지표는 AUC.')
    project.describe(description='고친 설명')
    reopened = Project(project.path)
    assert (reopened.title, reopened.description) == ('S6E11', '고친 설명')
    assert reopened.status()['title'] == 'S6E11'
    for kw in ({}, {'title': ' '}, {'title': 'a\nb'}, {'description': 1}):
        with pytest.raises(ValueError):
            project.describe(**kw)
