import re
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from mllabs import DataStore, Project

TOLERANCE = 0.0005
OWN = re.compile(r'\bproject\.([a-z][a-z0-9_]*)\.v([1-9][0-9]*)\b')


def read(path):
    project = Project(path)

    def by_code(value):
        if isinstance(value, str):
            return OWN.sub(lambda m: f'project.{m[1]}<{by_code(project.code.get(m[1], int(m[2])).strip())}>', value)
        if isinstance(value, dict):
            return {k: by_code(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [by_code(v) for v in value]
        return value

    def spec(of):
        return by_code([of.processor, of.method, of.adapter, of.params, of.edges])

    pipeline = project.load_pipeline()
    found = {'datasource': pipeline.datasource.get_attrs(),
             'nodes': {n: spec(pipeline.get_node_spec(n)) for n in pipeline.topo_order()},
             'vars': project.list_vars(), 'trials': {t.name: spec(t.get_spec()) for t in project.trials.list_trials()},
             'experimenters': {}, 'trainers': {n: t.predictor_statuses() for n, t in project.trainers.items()}}
    for name, e in project.experimenters.items():
        collectors = {c: type(e.collectors.get_collector(c)).__name__ for c in e.collectors.names()}
        folds = {c: project.analysis.metric(name, c).folds().xs('test', axis=1, level='split')
                 for c, kind in collectors.items() if kind == 'MetricCollector'}
        found['experimenters'][name] = {'splits': [e.get_split(i) for i in range(e.get_n_splits())],
                                        'collectors': collectors, 'folds': folds}
    return found


def compare(original, made, tolerance=TOLERANCE):
    problems, checked = [], {}

    def same(kind, name, one, two):
        checked[kind] = checked.get(kind, 0) + 1
        if one != two:
            problems.append(f'{kind} {name}: ' + ('not the same' if two is False else f'{one!r} in the original, {two!r} here'))

    def names(kind, one, two):
        for name in sorted(set(one) ^ set(two)):
            problems.append(f'{kind} {name}: only in the {"original" if name in one else "new project"}')
        return sorted(set(one) & set(two))

    own_process = get_context('spawn')
    with ProcessPoolExecutor(1, own_process) as first, ProcessPoolExecutor(1, own_process) as second:
        a, b = [f.result() for f in (first.submit(read, original), second.submit(read, made))]
    data = [DataStore(Path(p) / 'data') for p in (original, made)]

    for name in names('dataset', *(d.names() for d in data)):
        kept, found = (d.get(name) for d in data)
        same('dataset', name, True, kept.equals(found) and kept.dtypes.equals(found.dtypes))

    same('pipeline', 'datasource', a['datasource'], b['datasource'])
    for name in names('node', a['nodes'], b['nodes']):
        same('node', name, True, a['nodes'][name] == b['nodes'][name])
    for name in names('column list', a['vars'], b['vars']):
        same('column list', name, a['vars'][name], b['vars'][name])
    for name in names('trial', a['trials'], b['trials']):
        same('trial', name, True, a['trials'][name] == b['trials'][name])

    scores = []
    for exp in names('experimenter', a['experimenters'], b['experimenters']):
        e, f = a['experimenters'][exp], b['experimenters'][exp]
        for i in names(f'fold of {exp}', range(len(e['splits'])), range(len(f['splits']))):
            same('fold', f'{exp}/{i}', True,
                 all(np.array_equal(e['splits'][i][k], f['splits'][i][k]) for k in ('train', 'test')))
        for name in names(f'collector of {exp}', e['collectors'], f['collectors']):
            same('collector', f'{exp}/{name}', e['collectors'][name], f['collectors'][name])
            if name not in e['folds'] or name not in f['folds']:
                continue
            ran = e['folds'][name], f['folds'][name]
            for trial in names(f'score of {exp}/{name} for', *(r.index for r in ran)):
                one, two = (r.loc[trial] for r in ran)
                scores.append({'experimenter': exp, 'metric': name, 'trial': trial, 'original': one.mean(),
                               'here': two.mean(), 'largest fold gap': (two - one).abs().max()})

    for name in names('trainer', a['trainers'], b['trainers']):
        same('predictors', name, a['trainers'][name], b['trainers'][name])

    scores = pd.DataFrame(scores, columns=['experimenter', 'metric', 'trial', 'original', 'here', 'largest fold gap'])
    for _, r in scores[scores['largest fold gap'] > tolerance].iterrows():
        problems.append(f'score {r.experimenter}/{r.metric} {r.trial}: {r.original:.5f} in the original, {r.here:.5f} here')
    return checked, scores, problems


if __name__ == '__main__':
    for path in sys.argv[1:3]:
        if not (Path(path) / 'project.db').exists():
            sys.exit(f'No mllabs project at {path}')
    checked, scores, problems = compare(*sys.argv[1:3])
    print('compared:', ', '.join(f'{n} {k}' for k, n in checked.items()), f'and {len(scores)} scores')
    print(scores.round(6).to_string(index=False))
    print('\n'.join(['', f'{len(problems)} differences', *problems]))
    sys.exit(bool(problems))
