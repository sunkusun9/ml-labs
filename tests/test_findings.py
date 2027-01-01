import pandas as pd
import pytest

from mllabs import Finding, Project, Trial


def scores(prj):
    import pandas as pd
    return {'auc': 0.5, 'table': pd.DataFrame({'n': [1, 2]})}


@pytest.fixture
def project(tmp_path):
    project = Project(tmp_path / 'prj')
    project.datasets.set('train', pd.DataFrame({'f1': [1, 2]}))
    project.set_trial(Trial('b16', 'sklearn.tree.DecisionTreeClassifier', {'X': '{f1}', 'y': '{t}'}))
    project.probes.run('gap', scores)
    return project


def test_add_and_read(project):
    assert not project.findings.path.exists() and project.findings.list() == []
    id = project.findings.add('행 샘플링은 도움이 안 된다', '근거: @probe:gap\n\n{{probe:gap/table}}\n\n{{probe:gap/auc}}',
                              tags=['모델', '샘플링', '모델'], status='confirmed')
    finding = Project(project.path).findings.get(id)
    assert isinstance(finding, Finding)
    assert (finding.conclusion, finding.status, finding.tags) == (
        '행 샘플링은 도움이 안 된다', 'confirmed', ['모델', '샘플링'])
    assert finding.refs == ['@probe:gap/1']
    assert '| 1 |\n| 2 |' in finding.text and '0.5 (@probe:gap/1)' in finding.text
    assert project.resolve('@finding:1').conclusion == finding.conclusion
    assert '행 샘플링' in finding._repr_markdown_()


def test_update_rewrites_only_what_is_given(project):
    id = project.findings.add('a', 'see @trial:b16', tags=['x'])
    created = project.findings.get(id).meta['created']
    project.findings.update(id, status='confirmed')
    project.findings.update(id, conclusion='b', tags=[])
    finding = project.findings.get(id)
    assert (finding.conclusion, finding.text, finding.tags, finding.status) == (
        'b', 'see @trial:b16', [], 'confirmed')
    assert finding.meta['created'] == created
    project.findings.update(id, text='@probe:gap shows the opposite', status='overturned')
    assert project.findings.get(id).text == '@probe:gap/1 shows the opposite'


def test_edit(project):
    id = project.findings.add('a', 'one @trial:b16 two')
    project.findings.edit(id, 'two', '@data:train')
    assert project.findings.get(id).text == 'one @trial:b16 @data:train/v1'
    with pytest.raises(ValueError, match='found 0 times in finding 1'):
        project.findings.edit(id, 'nine', '')


@pytest.mark.parametrize('kw, why', [
    ({'conclusion': ' '}, 'one line'),
    ({'conclusion': 'a\nb'}, 'one line'),
    ({'conclusion': None}, 'one line'),
    ({'conclusion': 'a', 'tags': 'x'}, 'list of words'),
    ({'conclusion': 'a', 'status': 'sure'}, 'Unknown status'),
    ({'conclusion': 'a', 'status': 'confirmed'}, 'has to name its evidence'),
    ({'conclusion': 'a', 'text': 3}, 'has to be a string'),
])
def test_refused(project, kw, why):
    with pytest.raises(ValueError, match=why):
        project.findings.add(**kw)
    assert len(project.findings) == 0


def test_refused_updates_change_nothing(project):
    id = project.findings.add('a', '@trial:b16', status='confirmed')
    before = (project.findings.path / '1.md').read_bytes()
    for kw, why in (({}, 'Nothing to update'), ({'status': 'overturned'}, 'showed it wrong'),
                    ({'text': 'no evidence'}, 'name its evidence')):
        with pytest.raises(ValueError, match=why):
            project.findings.update(id, **kw)
    with pytest.raises(ValueError, match='name its evidence'):
        project.findings.edit(id, '@trial:b16', 'gone')
    with pytest.raises(KeyError, match='no'):
        project.findings.update(id, text='@trial:no')
    with pytest.raises(KeyError, match='No finding 2'):
        project.findings.update(2, conclusion='b')
    assert (project.findings.path / '1.md').read_bytes() == before


def test_list_and_search(project):
    project.findings.add('Shallow trees win', 'Depth 2.\nSee @trial:b16', tags=['model'])
    project.findings.add('얕은 트리', 'see @finding:1 and @probe:gap', status='confirmed', tags=['data'])

    def ids(rows):
        return [r['id'] for r in rows]

    assert ids(project.findings.list()) == [1, 2]
    assert ids(project.findings.list(status='confirmed')) == [2]
    assert ids(project.findings.list(tag='model')) == [1]
    assert ids(project.findings.list(ref='@probe:gap')) == [2]
    assert 'text' not in project.findings.list()[0]
    found = project.findings.search('DEPTH trees')
    assert ids(found) == [1] and found[0]['lines'] == ['Depth 2.']
    assert ids(project.findings.search('data')) == [2]
    assert project.findings.search('트리 depth') == []
    with pytest.raises(ValueError):
        project.findings.search(' ')
    with pytest.raises(ValueError, match='Unknown status'):
        project.findings.list(status='no')


def test_what_broke_later_is_reported_and_can_still_be_edited(project):
    id = project.findings.add('a', 'x @trial:b16')
    issue = project.issues.add('t', '@finding:1')
    assert project.findings.check() == [] and project.issues.check() == []
    project.remove_trial('b16')
    assert [(p['id'], p['target']) for p in project.findings.check()] == [(id, '@trial:b16')]
    project.findings.edit(id, 'x', 'y')
    assert project.findings.get(id).text == 'y @trial:b16'
    (project.findings.path / '1.md').unlink()
    assert [p['target'] for p in project.issues.check()] == ['@finding:1']
    assert project.issues.get(issue).refs == ['@finding:1']
