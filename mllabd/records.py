import json
import math

from mllabs._common import error_payload
from mllabs._edge_dsl import referenced_nodes
from mllabs._experimenter_store import ExperimenterStore
from mllabs._pipeline import Pipeline
from mllabs._predictor_store import PredictorStore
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


def _folds(splitters, *histories):
    splits = (splitters or {}).get('split_indices')
    if splits is not None:
        return [(o, i) for o, (_, inner) in enumerate(splits) for i in range(len(inner))]
    try:
        inner = splitters['sp_v']
        n_inner = 1 if inner is None else inner.get_n_splits()
        return [(o, i) for o in range(splitters['sp'].get_n_splits()) for i in range(n_inner)]
    except Exception:
        return sorted({fold for found in histories for folds in found.values() for fold in folds})


def _state(rows, total):
    if not rows:
        return 'not run'
    if any(r['status'] == 'error' for r in rows.values()):
        return 'error'
    return 'done' if len(rows) == total else 'partial'


def _nodes(project, experimenter, pipeline, history, folds):
    store = NodeStore(project.exp_path(experimenter) / '__folds')
    result = []
    for name in pipeline.topo_order():
        built = {fold for fold in folds if store.status(name, *fold) == 'built'}
        errors = [{'outer_idx': o, 'inner_idx': i, **error_payload(row['info'])}
                  for (o, i), row in history.get(name, {}).items()
                  if row['status'] == 'error' and (o, i) not in built]
        state = ('error' if errors else 'not built' if not built
                 else 'built' if len(built) == len(folds) else 'partial')
        result.append({'name': name, 'processor': pipeline.get_node(name).processor,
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
    store = ExperimenterStore(project.exp_path(name))
    splitters = store.load_splitters()
    pipeline = store.load_pipeline() or Pipeline.empty()
    trial_rows = _by_fold(project.trials.get_hist(experimenter=name), 'trial_name')
    node_rows = _by_fold(NodeStore(project.exp_path(name) / '__folds').get_hist(), 'node_name')
    folds = _folds(splitters, trial_rows, node_rows)
    states = {t.name: _state(trial_rows.get(t.name), len(folds)) for t in project.trials.list_trials()}
    meta = _experimenter(project, name)
    return {
        **meta,
        'data_latest': project.datasets.latest(meta['data_name']),
        'pipeline_latest': project.list_pipeline_versions()[-1]['version'],
        'folds': len(folds), 'outer_folds': len({o for o, _ in folds}),
        'splitters': {k: None if (splitters or {}).get(k) is None else ' '.join(repr(splitters[k]).split())
                      for k in ('sp', 'sp_v')},
        'splitter_params': {k: as_text(v) for k, v in
                            ((splitters or {}).get('splitter_params') or {}).items()},
        'trials': {state: sorted(n for n, s in states.items() if s == state)
                   for state in ('done', 'partial', 'error', 'not run')},
        'nodes': _nodes(project, name, pipeline, node_rows, folds),
    }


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
        splitters = ExperimenterStore(project.exp_path(experimenter)).load_splitters()
        total = len(_folds(splitters, rows))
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
    return {'version': found.version, 'nodes': nodes, 'schema': found.datasource.schema,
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
