import json
import math
import sqlite3
from pathlib import Path

from mllabs._code import project_imports
from mllabs._common import error_payload
from mllabs._edge_dsl import referenced_nodes
from mllabs._experimenter_store import ExperimenterStore
from mllabs._predictor_store import PredictorStore
from mllabs._refs import format_ref, split_version
from mllabs._serialize import serialize_value
from mllabs._store import NodeStore
from mllabs._trainer_store import TrainerStore
from mllabs.analysis._folds import agg_folds
from mllabs.collector import CollectHist, CollectorStore, MetricCollector


def as_text(value):
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=repr)
    except (TypeError, ValueError):
        return repr(value)


def _ref_text(value):
    value = serialize_value(value)
    if isinstance(value, dict) and set(value) == {'__callable__'}:
        return value['__callable__']
    return as_text(value)


def _matched(connector):
    if isinstance(connector, dict):
        params = connector.get('__params__') or {}
        return {k: as_text(v) for k, v in params.items() if v is not None}
    return {}


def _number(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _spec(of):
    return {
        'processor': of.processor, 'method': of.method,
        'adapter': None if of.adapter is None else as_text(of.adapter),
        'params': {str(k): as_text(v) for k, v in (of.params or {}).items()},
        'edges': dict(of.edges or {}), 'desc': of.desc,
    }


def _collectors(project, experimenter):
    path = project.exp_path(experimenter) / 'collectors'
    return CollectorStore(path).list_entities() if (path / 'collectors.db').exists() else []


def _metrics(project, experimenter):
    root = project.exp_path(experimenter) / 'collectors'
    found = {}
    for entity in _collectors(project, experimenter):
        collector = MetricCollector(entity.name, None, None, None)
        collector.path = root / entity.name if entity.path is None else root / entity.path
        if (collector.path / 'metrics.db').exists():
            found[entity.name] = collector
    return found


def _experimenter(project, name):
    meta = ExperimenterStore(project.exp_path(name)).fetch()
    return {**{k: meta[k] for k in ('name', 'title', 'data_name', 'data_version', 'pipeline_version')},
            'collectors': [{'name': c.name, 'kind': c.collector.rpartition('.')[2]}
                           for c in _collectors(project, name)],
            'metrics': list(_metrics(project, name))}


def _by_fold(rows, name):
    found = {}
    for row in rows:
        found.setdefault(row[name], {})[row['outer_idx'], row['inner_idx']] = row
    return found


def _state(rows, total):
    if not rows:
        return 'not run'
    if any(r['status'] == 'error' for r in rows.values()):
        return 'error'
    return 'done' if len(rows) == total else 'partial'


def _nodes(e):
    folds = e._folds
    history = _by_fold(e.node_store.get_hist(), 'node_name')
    result = []
    for name in e.pipeline.topo_order():
        built = {fold for fold in folds if e.node_store.status(name, *fold) == 'built'}
        errors = [{'outer_idx': o, 'inner_idx': i, **error_payload(row['info'])}
                  for (o, i), row in history.get(name, {}).items()
                  if row['status'] == 'error' and (o, i) not in built]
        state = ('error' if errors else 'not built' if not built
                 else 'built' if len(built) == len(folds) else 'partial')
        result.append({'name': name, 'processor': e.pipeline.get_node(name).processor,
                       'state': state, 'folds': len(built), 'errors': errors})
    return result


def _collected(project, experimenter):
    path = project.exp_path(experimenter) / 'collectors'
    entities = _collectors(project, experimenter)
    history = {}
    if (path / 'collect_hist.db').exists():
        for row in CollectHist(path).get_hist():
            history.setdefault(row['collector_name'], []).append(row)
    result = []
    for c in entities:
        found, problems = {}, {}
        for row in history.get(c.name, []):
            found.setdefault(row['node_name'], set()).add(row['status'])
            if row['status'] != 'collected':
                info = row['info'] or {}
                problem = problems.setdefault((row['node_name'], row['status']), {
                    'trial': row['node_name'], 'status': row['status'], 'folds': 0,
                    'phase': info.get('phase'), 'type': info.get('type'),
                    'message': info.get('message'), 'traceback': info.get('traceback')})
                problem['folds'] += 1
        params = CollectorStore(path).get_params(c.name) or {}
        result.append({
            'name': c.name, 'collector': c.collector, 'matches': _matched(c.connector),
            'params': {k: _ref_text(v) for k, v in params.items()},
            'data_version': c.data_version,
            'trials': sum(statuses == {'collected'} for statuses in found.values()),
            'problems': list(problems.values()),
        })
    return result


def _summary(project, name):
    e = project._experimenter_records(name)
    folds = e._folds
    trial_rows = _by_fold(project.trials.get_hist(experimenter=name), 'trial_name')
    states = {t.name: _state(trial_rows.get(t.name), len(folds)) for t in project.trials.list_trials()}
    meta = _experimenter(project, name)
    return {
        **meta,
        'data_latest': project.datasets.latest(meta['data_name']),
        'pipeline_latest': project.list_pipeline_versions()[-1]['version'],
        'folds': len(folds), 'outer_folds': len({o for o, _ in folds}),
        'splitters': {k: None if e.splitters[k] is None else ' '.join(repr(e.splitters[k]).split())
                      for k in ('sp', 'sp_v')},
        'splitter_params': {k: as_text(v) for k, v in e.splitters['splitter_params'].items()},
        'trials': {state: sorted(n for n, s in states.items() if s == state)
                   for state in ('done', 'partial', 'error', 'not run')},
        'nodes': _nodes(e),
    }


def _chosen(kind, names, given):
    if given is not None:
        if given not in names:
            raise KeyError(f"No {kind} {given!r}. There is: {', '.join(names) or 'none'}")
        return given
    if len(names) != 1:
        raise ValueError(f"Name one {kind}: {', '.join(names) or 'there is none'}")
    return names[0]


def leaderboard(project, experimenter=None, collector=None, **options):
    experimenter = _chosen('Experimenter', project.list_experimenters(), experimenter)
    collector = _chosen('MetricCollector with scores', list(_metrics(project, experimenter)), collector)
    board = project.analysis.metric(experimenter, collector).leaderboard(**options)
    return {'experimenter': experimenter, 'collector': collector,
            'trials': json.loads(board.reset_index().to_json(
                orient='records', double_precision=15, default_handler=str))}


def _failure(kind, owner, name, row, info):
    return {'kind': kind, 'in': owner, 'name': name,
            'outer_idx': row['outer_idx'], 'inner_idx': row['inner_idx'],
            **{k: info.get(k) for k in ('type', 'message', 'traceback')}}


def _node_failures(kind, owner, store, names):
    return [_failure(kind, owner, r['node_name'], r, error_payload(r['info']))
            for r in store.get_hist() if r['status'] == 'error' and r['node_name'] in names]


def errors(project, experimenter=None):
    names = project.list_experimenters()
    if experimenter is not None:
        names = [_chosen('Experimenter', names, experimenter)]
    found = []
    for name in names:
        owner = format_ref('exp', name)
        e = project._experimenter_records(name)
        found += _node_failures('node', owner, e.node_store, e.pipeline.topo_order())
        found += [_failure('trial', owner, r['trial_name'], r, r) for r in project.error_trials(name)]
        path = e.path / 'collectors'
        if (path / 'collect_hist.db').exists():
            found += [{**_failure('collector', owner, r['node_name'], r, r['info'] or {}),
                       'collector': r['collector_name']} for r in CollectHist(path).get_errors()]
    if experimenter is None:
        for name in project.list_trainers():
            owner = format_ref('trainer', name)
            t = project._trainer_records(name)
            found += _node_failures('node', owner, t.node_store, t.pipeline.topo_order())
            found += _node_failures('predictor', owner, NodeStore(t.path / '__predictors'),
                                    t.predictor_names())
    return found


def show(project, kind, target):
    name, version = split_version(target)
    owner, _, item = target.partition('/')
    if kind == 'trial':
        return trial(project, target)
    if kind == 'exp':
        return experimenter(project, target)
    if kind == 'data':
        return dataset(project, name, version)
    if kind == 'code':
        return code(project, name, version)
    if kind == 'pipeline' and target[:1] == 'v' and target[1:].isdigit():
        return pipeline(project, int(target[1:]))
    if kind == 'node':
        published = pipeline(project, version)
        rows = [{'pipeline_version': published['version'], **n}
                for n in published['nodes'] if n['name'] == name]
    elif kind == 'trainer':
        rows = [t for t in trainers(project) if t['name'] == target]
    elif kind == 'predictor':
        rows = [p for t in trainers(project) if t['name'] == owner
                for p in t['predictors'] if p['name'] == item]
    elif kind == 'collector' and owner in project.list_experimenters():
        rows = [c for c in _collected(project, owner) if c['name'] == item]
    else:
        rows = []
    if not rows:
        raise KeyError(f"Nothing to show for {format_ref(kind, target)}")
    return rows[0]


def experimenters(project):
    return [_summary(project, name) for name in project.list_experimenters()]


def experimenter(project, name):
    if name not in project.list_experimenters():
        raise KeyError(f"No Experimenter {name!r}")
    return {**_summary(project, name), 'collected': _collected(project, name)}


def trials(project, experimenter=None):
    names = project.list_experimenters()
    if experimenter is None and names:
        experimenter = names[0]
    if experimenter is not None and experimenter not in names:
        raise KeyError(f"No Experimenter {experimenter!r}")

    rows, scores, reproducible, total = {}, {}, {}, 0
    if experimenter is not None:
        rows = _by_fold(project.trials.get_hist(experimenter=experimenter), 'trial_name')
        total = len(project._experimenter_records(experimenter)._folds)
        reproducible = project.trials.reproducible(experimenter)
        for metric, collector in _metrics(project, experimenter).items():
            folds = collector.get_metrics()
            if folds is None:
                continue
            mean = agg_folds(folds)
            scored = (folds.T.groupby(level=['outer', 'inner']).count() > 0).sum()
            for trial, row in mean.iterrows():
                scores.setdefault(trial, {})[metric] = {
                    'test': _number(row.get('test')), 'folds': int(scored[trial])}

    return {
        'experimenters': names,
        'experimenter': None if experimenter is None else _experimenter(project, experimenter),
        'folds': total,
        'trials': [{
            'name': t.name, 'processor': t.processor, 'grp': t.grp, 'desc': t.desc,
            'pipeline_version': t.pipeline_version,
            'state': _state(rows.get(t.name), total),
            'folds': sum(r['status'] == 'built' for r in rows.get(t.name, {}).values()),
            'reproducible': reproducible.get(t.name),
            'scores': scores.get(t.name, {}),
        } for t in project.trials.list_trials()],
    }


def _runs(project, name):
    runs = {}
    for row in project.trials.get_hist(trial_name=name):
        info = row['info'] or {}
        runs.setdefault(row['experimenter'], []).append({
            **{k: row[k] for k in ('outer_idx', 'inner_idx', 'status', 'pipeline_version',
                                   'data_version', 'recorded_at')},
            'fit_time': info.get('fit_time'),
            'error': error_payload(info) if row['status'] == 'error' else None,
            'scores': {},
        })
    managed = project.list_experimenters()
    result = []
    for experimenter, folds in runs.items():
        metrics = _metrics(project, experimenter) if experimenter in managed else {}
        shown = []
        for metric, collector in metrics.items():
            values = collector.get_metric(name)
            if values is None:
                continue
            shown.append(metric)
            for fold in folds:
                key = (fold['outer_idx'], fold['inner_idx'], 'test')
                fold['scores'][metric] = _number(values.get(key))
        result.append({
            'experimenter': experimenter, 'metrics': shown, 'folds': folds,
            'reproducible': project.trials.reproducible(experimenter).get(name),
        })
    return result


def trial(project, name):
    found = project.trials.get_by_name(name)
    if found is None:
        raise KeyError(f"No Trial {name!r}")
    return {
        'name': found.name, **_spec(found), 'tag': found.tag, 'grp': found.grp,
        'pipeline_version': found.pipeline_version, 'src_trial': found.src_trial,
        'runs': _runs(project, name),
        'promoted': [{'trainer': t['name'], 'predictor': p['name'], 'status': p['status']}
                     for t in trainers(project) for p in t['predictors'] if p['src_trial'] == name],
    }


def pipeline_versions(project):
    return [v['version'] for v in project.list_pipeline_versions()][::-1]


def _parents(project, version, groups):
    path = next(v['builder_path'] for v in project.list_pipeline_versions() if v['version'] == version)
    try:
        conn = sqlite3.connect(f'{Path(path).resolve().as_uri()}?mode=ro', uri=True)
        try:
            stored = dict(conn.execute('SELECT name, parent FROM grps'))
        finally:
            conn.close()
    except sqlite3.Error:
        stored = {}
    parents = {}
    for name in groups:
        while name is not None and name not in parents:
            parents[name] = stored.get(name)
            name = parents[name]
    return parents


def pipeline(project, version):
    found = project.load_pipeline(version)
    depth = {None: 0}
    nodes = []
    for name in found.topo_order():
        node = found.get_node(name)
        reads = {n for dsl in node.edges.values() for n in referenced_nodes(dsl)}
        depth[name] = 1 + max((depth[n] for n in reads), default=0)
        nodes.append({'name': name, 'grp': node.label, **_spec(node), 'depth': depth[name],
                      'reads': sorted(reads, key=lambda n: n or '')})
    return {'version': found.version, 'nodes': nodes,
            'groups': _parents(project, found.version, [n['grp'] for n in nodes]), 'schema': found.datasource.schema,
            'targets': list(found.datasource.targets)}


def _used_by(project):
    used = {}
    for (kind, name), (data, version) in project.data_bindings().items():
        used.setdefault(data, []).append({
            'kind': kind, 'name': '/'.join(name) if isinstance(name, tuple) else name,
            'version': version})
    return used


def datasets(project):
    used = _used_by(project)
    result = []
    for name in project.datasets.names():
        latest = project.datasets.versions(name)[-1]
        result.append({'name': name, **latest, 'columns': len(project.datasets.columns(name)),
                       'used_by': used.get(name, [])})
    return result


def dataset(project, name, version=None):
    versions = project.datasets.versions(name)
    if not versions:
        raise KeyError(f"No dataset named {name!r}")
    version = versions[-1]['version'] if version is None else version
    return {'name': name, 'version': version, 'versions': versions[::-1],
            'columns': project.datasets.columns(name, version),
            'used_by': _used_by(project).get(name, [])}


def code_list(project):
    used = {}
    for use in project.code_uses():
        used.setdefault(use['code'], []).append(use['latest'])
    return [{**c, 'uses': len(used.get(c['name'], [])), 'outdated': used.get(c['name'], []).count(False)}
            for c in project.code.list()]


def code(project, name, version=None):
    version = project.code.latest(name) if version is None else version
    text = project.code.get(name, version)
    uses = project.code_uses(name)
    return {
        'name': name, 'version': version, 'code': text,
        'versions': [{'version': v, 'uses': sum(u['version'] == v for u in uses)}
                     for v in project.code.versions(name)[::-1]],
        'imports': [{'name': n, 'version': v} for n, v in sorted(project_imports(text))],
        'used_by': [{'kind': u['kind'],
                     'name': '/'.join(map(str, u['name'])) if isinstance(u['name'], tuple) else str(u['name'])}
                    for u in uses if u['version'] == version],
    }


def trainers(project):
    result = []
    for name in project.list_trainers():
        path = project.trainer_path(name)
        meta = TrainerStore(path).fetch()
        store = PredictorStore(path / '__predictors')
        statuses = store.list_status()
        result.append({
            **{k: meta[k] for k in ('name', 'data_name', 'data_version', 'pipeline_version')},
            'predictors': [{
                'name': p.name, **_spec(p), 'tag': p.tag, 'status': statuses[p.name],
                'src_trial': p.src_trial, 'src_experimenter': p.src_experimenter,
                'pipeline_version': p.pipeline_version,
            } for p in store.list_predictors()],
        })
    return result
