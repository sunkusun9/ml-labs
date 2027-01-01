import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mllabs import Project

TOLERANCE = 0.0005


def compare(original, made, tolerance=TOLERANCE):
    a, b = (Project(p) for p in (original, made))
    problems, checked = [], {}

    def same(kind, name, one, two):
        checked[kind] = checked.get(kind, 0) + 1
        if one != two:
            problems.append(f'{kind} {name}: ' + ('not the same' if two is False else f'{one!r} in the original, {two!r} here'))

    def names(kind, one, two):
        for name in sorted(set(one) ^ set(two)):
            problems.append(f'{kind} {name}: only in the {"original" if name in one else "new project"}')
        return sorted(set(one) & set(two))

    for name in names('dataset', a.datasets.names(), b.datasets.names()):
        found = b.datasets.get(name)
        kept = a.datasets.get(name)
        same('dataset', name, True, kept.equals(found) and kept.dtypes.equals(found.dtypes))

    one, two = a.load_pipeline(), b.load_pipeline()
    same('pipeline', 'datasource', one.datasource.get_attrs(), two.datasource.get_attrs())
    for name in names('node', one.topo_order(), two.topo_order()):
        same('node', name, True, one.get_node_spec(name) == two.get_node_spec(name))
    for name in names('column list', a.list_vars(), b.list_vars()):
        same('column list', name, a.list_vars()[name], b.list_vars()[name])

    trials = [{t.name: t for t in p.trials.list_trials()} for p in (a, b)]
    for name in names('trial', *trials):
        same('trial', name, True, trials[0][name].get_spec() == trials[1][name].get_spec())

    scores = []
    for exp in names('experimenter', a.experimenters, b.experimenters):
        e, f = a.experimenters[exp], b.experimenters[exp]
        for i in names(f'fold of {exp}', range(e.get_n_splits()), range(f.get_n_splits())):
            same('fold', f'{exp}/{i}', True, all(np.array_equal(e.get_split(i)[k], f.get_split(i)[k]) for k in ('train', 'test')))
        for name in names(f'collector of {exp}', e.collectors.names(), f.collectors.names()):
            x, y = e.collectors.get_collector(name), f.collectors.get_collector(name)
            same('collector', f'{exp}/{name}', type(x).__name__, type(y).__name__)
            if type(x).__name__ != 'MetricCollector':
                continue
            ran = [p.analysis.metric(exp, name).folds().xs('test', axis=1, level='split') for p in (a, b)]
            for trial in names(f'score of {exp}/{name} for', *(r.index for r in ran)):
                one, two = (r.loc[trial] for r in ran)
                scores.append({'experimenter': exp, 'metric': name, 'trial': trial, 'original': one.mean(),
                               'here': two.mean(), 'largest fold gap': (two - one).abs().max()})

    for name in names('trainer', a.trainers, b.trainers):
        x, y = a.trainers[name], b.trainers[name]
        same('predictors', name, x.predictor_statuses(), y.predictor_statuses())

    scores = pd.DataFrame(scores)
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
