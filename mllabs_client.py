import argparse
import csv
import hashlib
import io
import json
import os
import secrets
import signal
import sys
import time
import unicodedata
from contextlib import contextmanager, suppress
from importlib.util import find_spec
from pathlib import Path
from urllib import error, parse, request

SERVER_FILE = '__server.json'
INSTALLED_FILE = 'mllabs-agent.json'
TIMEOUT = 60
LISTS = {
    'trials': '/api/trials', 'issues': '/api/issues', 'findings': '/api/findings', 'probes': '/api/probes',
    'experimenters': '/api/experimenters', 'datasets': '/api/datasets',
    'pipelines': '/api/pipeline', 'trainers': '/api/trainers', 'jobs': '/api/jobs', 'artifacts': '/api/artifacts',
    'code': '/api/code',
}
STATUSES = {
    'trials': ('done', 'error', 'partial', 'not_started', 'mismatched'),
    'issues': ('open', 'supported', 'rejected', 'inconclusive'),
    'findings': ('tentative', 'confirmed', 'overturned'),
    'probes': ('running', 'done', 'error'),
    'jobs': ('queued', 'running', 'done', 'failed', 'stopped', 'interrupted'),
}
CHUNK = 1024 ** 2
POLL = 0.5
LOG_LINES = 100
TABLE_LINES = 20
WAITING = ('queued', 'running')


class ClientError(Exception):
    pass


def _multipart(fields, files):
    boundary = secrets.token_hex(16)
    parts = [(f'name="{name}"', str(v).encode(), None) for name, value in fields.items()
             for v in (value if isinstance(value, list) else [value])]
    for path in map(Path, files):
        name = path.name.replace('"', '%22').replace('\r', '%0D').replace('\n', '%0A')
        try:
            with open(path, 'rb') as f:
                size = os.fstat(f.fileno()).st_size
        except OSError as e:
            raise ClientError(f'Cannot attach {path}: {e.strerror}') from None
        parts.append((f'name="files"; filename="{name}"', path, size))
    heads = [f'--{boundary}\r\nContent-Disposition: form-data; {head}\r\n\r\n'.encode() for head, _, _ in parts]
    end = f'--{boundary}--\r\n'.encode()

    def body():
        for head, (_, content, size) in zip(heads, parts):
            yield head
            if size is None:
                yield content
            else:
                yield from _chunks(content, size)
            yield b'\r\n'
        yield end

    length = len(end) + sum(len(head) + (len(content) if size is None else size) + 2
                            for head, (_, content, size) in zip(heads, parts))
    return body(), {'Content-Type': f'multipart/form-data; boundary={boundary}', 'Content-Length': str(length)}


def _chunks(path, size):
    try:
        with open(path, 'rb') as f:
            while size:
                chunk = f.read(min(CHUNK, size))
                if not chunk:
                    raise ClientError(f'{path} became shorter while it was sent')
                size -= len(chunk)
                yield chunk
    except OSError as e:
        raise ClientError(f'Cannot attach {path}: {e.strerror}') from None


class Server:

    def __init__(self, project):
        self.project = Path(project)
        if not (self.project / 'project.db').is_file():
            raise ClientError(f"No mllabs project at {self.project.absolute()}. "
                              f"Name its folder with --project, or make one with: "
                              f"mllabd {self.project} --create")
        try:
            found = json.loads((self.project / SERVER_FILE).read_text(encoding='utf-8'))
            self.url, self.token = found['url'], found['token']
        except (OSError, ValueError, KeyError):
            raise self._not_running() from None
        self._opener = request.build_opener(request.ProxyHandler({}))

    def _not_running(self):
        return ClientError(f"No server is running for {self.project.absolute()}. "
                           f"Start one with: mllabd {self.project}")

    def get(self, path, **params):
        query = parse.urlencode({k: v for k, v in params.items() if v is not None}, doseq=True)
        return self._ask(request.Request(f'{self.url}{path}' + (f'?{query}' if query else '')))

    def post(self, path, fields, files):
        body, headers = _multipart(fields, files)
        return self._ask(request.Request(f'{self.url}{path}', data=body, method='POST', headers=headers))

    def save(self, path, to):
        part = to.with_name(to.name + '.part')
        try:
            with open(part, 'wb') as f, self._open(request.Request(f'{self.url}{path}')) as answer:
                while chunk := answer.read(CHUNK):
                    try:
                        f.write(chunk)
                    except OSError as e:
                        raise ClientError(f'Cannot write to {to}: {e.strerror}') from None
            part.replace(to)
        finally:
            with suppress(OSError):
                part.unlink()

    def order(self, path, body=None):
        return self._ask(request.Request(
            f'{self.url}{path}', data=json.dumps(body or {}).encode(), method='POST',
            headers={'Content-Type': 'application/json'}))

    def _ask(self, asked):
        with self._open(asked) as answer:
            return json.load(answer)

    @contextmanager
    def _open(self, asked):
        asked.add_header('Authorization', f'Bearer {self.token}')
        try:
            with self._opener.open(asked, timeout=TIMEOUT) as answer:
                yield answer
        except error.HTTPError as e:
            if e.code == 401:
                raise self._not_running() from None
            try:
                detail = json.load(e)['detail']
            except (ValueError, KeyError, TypeError):
                detail = f'the server failed ({e.code}); its terminal says why'
            raise ClientError(detail if isinstance(detail, str) else json.dumps(detail)) from None
        except (OSError, ValueError) as e:
            if isinstance(getattr(e, 'reason', e), TimeoutError):
                raise ClientError(f'The server did not answer within {TIMEOUT} seconds') from None
            raise self._not_running() from None


def _cell(value):
    if value is None:
        return '-'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        return f'{value:.6g}'
    if isinstance(value, dict):
        if value.get('message') is not None:
            return _cell(f"{value.get('type')}: {value['message']}")
        return ', '.join(f'{k}={_cell(v)}' for k, v in value.items())
    if isinstance(value, list):
        return ', '.join(_cell(v) for v in value)
    return ' '.join(str(value).split())


def _short(value, limit=60):
    text = _cell(value)
    return text if len(text) <= limit else text[:limit - 3] + '...'


def _width(text):
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in text)


def _table(rows, columns=None, indent=''):
    columns = columns or list(dict.fromkeys(k for row in rows for k in row))
    lines = [list(columns)] + [[_cell(row.get(c)) for c in columns] for row in rows]
    widths = [max(_width(line[i]) for line in lines) for i in range(len(columns))]
    for line in lines:
        print((indent + '  '.join(c + ' ' * (w - _width(c)) for c, w in zip(line, widths))).rstrip())


def _is_rows(value):
    return isinstance(value, list) and bool(value) and all(isinstance(v, dict) for v in value)


def _record(record, indent=''):
    for key, value in record.items():
        if value is None or value == '' or value == [] or value == {}:
            continue
        inner = indent + '  '
        if isinstance(value, str) and '\n' in value.strip():
            print(f'{indent}{key}:')
            print('\n'.join(inner + line for line in value.strip('\n').split('\n')))
        elif isinstance(value, dict):
            print(f'{indent}{key}:')
            _record(value, inner)
        elif _is_rows(value):
            print(f'{indent}{key}:')
            if any(_is_rows(v) or isinstance(v, str) and '\n' in v
                   for row in value for v in row.values()):
                for i, row in enumerate(value):
                    if i:
                        print()
                    _record(row, inner)
            else:
                _table(value, indent=inner)
        else:
            print(f'{indent}{key}: {_cell(value)}')


def _binding(run):
    parts = []
    for kind in ('data', 'pipeline'):
        name = f"{run['data']} " if kind == 'data' else 'pipeline '
        version, latest = run[f'{kind}_version'], run[f'{kind}_latest']
        parts.append(f'{name}v{version}' + (f' (latest v{latest})' if latest != version else ''))
    return ', '.join(parts)


def _counts(run, prefix):
    return ', '.join(f"{n} {k[len(prefix):].replace('_', ' ')}"
                     for k, n in run.items() if k.startswith(prefix) and n) or 'none'


def _print_status(found):
    if found['title']:
        print(found['title'])
    pipeline = found['pipeline']
    print(f"pipeline v{pipeline['latest']}" + (', with unpublished edits' * pipeline['unpublished']))
    print('datasets ' + (', '.join(f'{n} v{v}' for n, v in found['datasets'].items()) or 'none'))
    for name, run in found['experimenters'].items():
        print(f'\nexperimenter {name}: {_binding(run)}')
        print(f"  nodes: {_counts(run, 'nodes_')}")
        print(f"  trials: {_counts(run, 'trials_')}")
    for name, run in found['trainers'].items():
        print(f'\ntrainer {name}: {_binding(run)}')
        print(f"  nodes: {_counts(run, 'nodes_')}")
        print(f"  predictors: {_counts(run, 'predictors_')}")
    if found['missing']:
        print(f"\nleft out, the folder is gone: {', '.join(found['missing'])}")


def _print_env(found):
    cpu, memory = found['cpu'], found['memory']
    print(f"{found['system']}, Python {found['python']}")
    print(f"cpu: {cpu['threads']} threads"
          + (f" of {cpu['machine_threads']}" if cpu['machine_threads'] != cpu['threads'] else ''))
    if memory:
        print(f"memory: {memory['available_gb']} GB available of {memory['total_gb']} GB")
    for gpu in found['gpus']:
        print(f"gpu {gpu['id']}: {gpu['name']}, {_cell(gpu['used_mb'])} of {_cell(gpu['memory_mb'])} MB used, "
              f"{_cell(gpu['busy_percent'])}% busy")
    if not found['gpus']:
        print('gpu: none found')
    print('packages:')
    _record(found['packages'], '  ')


def _print_list(kind, found):
    if kind == 'trials':
        experimenter = found['experimenter']
        metrics = experimenter['metrics'] if experimenter else []
        if experimenter:
            print(f"experimenter {experimenter['name']}"
                  + (f" (of {', '.join(found['experimenters'])})" if len(found['experimenters']) > 1 else ''))
        rows = [{**t, 'folds': f"{t['folds']}/{found['folds']}",
                 'processor': t['processor'].rpartition('.')[2],
                 **{m: (t['scores'].get(m) or {}).get('test') for m in metrics}}
                for t in found['trials']]
        columns = ['name', 'state', 'folds', *metrics, 'processor', 'grp', 'pipeline_version', 'desc']
    elif kind == 'experimenters':
        rows = [{**e, 'data': f"{e['data_name']}/v{e['data_version']}",
                 'trials': _cell({k: len(v) for k, v in e['trials'].items() if v})} for e in found]
        columns = ['name', 'data', 'pipeline_version', 'folds', 'trials', 'metrics', 'title']
    elif kind == 'trainers':
        rows = [{**t, 'data': f"{t['data_name']}/v{t['data_version']}",
                 'predictors': _cell({p['name']: p['status'] for p in t['predictors']})} for t in found]
        columns = ['name', 'data', 'pipeline_version', 'predictors']
    elif kind == 'pipelines':
        rows, columns = [{'version': f'v{v}'} for v in found], ['version']
    else:
        rows = found
        if kind == 'probes':
            rows = [{**p, 'params': _short(p['params']), 'values': _short(p['values'])} for p in found]
        elif kind == 'artifacts':
            rows = [{**a, 'version': f"v{a['version']}", 'files': _short([i['name'] for i in a['items']])}
                    for a in found]
        elif kind == 'code':
            rows = [{**c, 'version': f"v{c['version']}"} for c in found]
        columns = {'code': ['name', 'version', 'uses', 'outdated'],
                   'issues': ['id', 'status', 'title', 'created'],
                   'findings': ['id', 'status', 'conclusion', 'tags'],
                   'probes': ['name', 'number', 'status', 'started_at', 'params', 'values'],
                   'artifacts': ['id', 'version', 'title', 'created', 'files', 'outdated'],
                   'jobs': ['number', 'status', 'title', 'started_at', 'finished_at'],
                   'datasets': ['name', 'version', 'n_rows', 'columns', 'created_at', 'note',
                                'description']}[kind]
    _table(rows, columns) if rows else print(f'No {kind}')


def _print_shown(found):
    if found['ref'].startswith('@issue:'):
        print(f"#{found['id']} {found['title']}\n{found['status']}, created {found['created']}\n")
        print(found['text'].strip())
        found = {k: found[k] for k in ('files', 'folder', 'mentioned_by', 'findings')}
        if any(found.values()):
            print()
    elif found['ref'].startswith('@finding:'):
        print(f"{found['id']}. {found['conclusion']}\n{found['status']}, updated {found['updated']}"
              + (f", tags: {_cell(found['tags'])}" if found['tags'] else ''))
        if found['text']:
            print('\n' + found['text'])
        found = {k: found[k] for k in ('mentioned_by', 'findings')}
        if any(found.values()):
            print()
    _record(found)


def _print_board(found):
    print(f"experimenter {found['experimenter']}, {found['collector']}")
    rows = found['trials']
    columns = [c for c in dict.fromkeys(k for row in rows for k in row)
               if any(row.get(c) not in (None, []) for row in rows)]
    _table(rows, columns) if rows else print('No scores')


def _print_errors(found, traceback):
    if not found:
        print('No errors')
    grouped = {}
    for row in found:
        key = (row['kind'], row['in'], row['name'], row.get('collector'), row['type'], row['message'])
        grouped.setdefault(key, []).append(row)
    for (kind, owner, name, collector, type_, message), rows in grouped.items():
        folds = ', '.join(f"{r['outer_idx']}/{r['inner_idx']}" for r in rows)
        label = f'{kind} {collector} on {name}' if collector else f'{kind} {name}'
        print(f'{label} in {owner}, fold {folds}')
        print(f'  {type_}: {_cell(message)}')
        if traceback and rows[0]['traceback']:
            print('\n'.join('  ' + line for line in rows[0]['traceback'].rstrip().split('\n')))


def _ls(server, args):
    params = {}
    if args.exp is not None:
        if args.kind != 'trials':
            raise ClientError('--exp is for trials')
        params['experimenter'] = args.exp
    if args.ref is not None:
        if args.kind not in ('issues', 'findings'):
            raise ClientError('--ref is for issues and findings')
        params['ref'] = args.ref if args.ref.startswith('@') else '@' + args.ref
    if args.tag is not None:
        if args.kind != 'findings':
            raise ClientError('--tag is for findings')
        params['tag'] = args.tag
    if args.status is not None:
        if args.kind not in STATUSES:
            raise ClientError('--status is for trials, issues, findings, probes and jobs')
        if args.status not in STATUSES[args.kind]:
            raise ClientError(f"No status {args.status!r} of {args.kind}. "
                              f"There is: {', '.join(STATUSES[args.kind])}")
    found = server.get(LISTS[args.kind], **params)
    if args.status is not None:
        if args.kind == 'trials':
            found['trials'] = [t for t in found['trials'] if t['state'] == args.status]
        else:
            found = [r for r in found if r['status'] == args.status]
    return found


def _text(args):
    if args.message not in (None, '-'):
        return args.message
    if sys.stdin is None or sys.stdin.isatty():
        return ''
    try:
        return sys.stdin.buffer.read().decode('utf-8')
    except UnicodeDecodeError:
        raise ClientError('The text on standard input is not UTF-8') from None


def _column_file(path):
    try:
        text = Path(path).read_text(encoding='utf-8-sig')
    except (OSError, UnicodeDecodeError) as e:
        raise ClientError(f'Cannot read {path}: {e}') from None
    if Path(path).suffix.lower() == '.json':
        try:
            found = json.loads(text)
        except ValueError as e:
            raise ClientError(f'{path} is not JSON: {e}') from None
        if not isinstance(found, dict):
            raise ClientError(f'{path} has to hold {{"column": "description"}}')
        return found
    rows = csv.DictReader(io.StringIO(text))
    if not {'column', 'description'} <= set(rows.fieldnames or ()):
        raise ClientError(f"{path} needs the headers 'column' and 'description'")
    return {row['column']: row['description'] or '' for row in rows}


def _describe_data(server, args):
    kind, _, name = args.ref.lstrip('@').partition(':')
    if kind != 'data' or not name or '/' in name:
        raise ClientError(f'Expected a dataset without a version, such as data:train, not {args.ref!r}')
    if args.title is not None:
        raise ClientError('--title is for the project')
    columns = _column_file(args.columns) if args.columns else {}
    for given in args.column:
        column, equals, text = given.partition('=')
        if not equals:
            raise ClientError(f'Expected --column NAME=TEXT, not {given!r}')
        columns[column] = text
    body = {'text': None if args.message is None else _text(args), 'columns': columns or None}
    return server.order(f'/api/datasets/{parse.quote(name, safe="")}/describe', body)


def _write_issue(server, args):
    if args.action == 'edit':
        return server.post(f'/api/issues/{args.id}/edit', {'old': args.old, 'new': args.new}, [])
    fields = {'text': _text(args)}
    if args.action == 'add':
        return server.post('/api/issues', {**fields, 'title': args.title}, args.file)
    if args.action == 'close':
        fields['status'] = args.status
    return server.post(f'/api/issues/{args.id}/{args.action}', fields, args.file)


def _write_finding(server, args):
    if args.action == 'edit':
        return server.order(f'/api/findings/{args.id}/edit', {'old': args.old, 'new': args.new})
    body = {'conclusion': args.conclusion, 'tags': args.tag, 'status': args.status}
    if args.action == 'add':
        return server.order('/api/findings', {**body, 'text': _text(args)})
    text = None if args.message is None else _text(args)
    return server.order(f'/api/findings/{args.id}', {**body, 'text': text})


def _publish(server, args):
    fields = {'title': args.title, 'to': args.to, 'note': args.message and _text(args),
              'source': [s if s.startswith('@') else '@' + s for s in args.source]}
    return server.post('/api/artifacts', {k: v for k, v in fields.items() if v is not None}, args.files)


def _get(server, args):
    ref = args.ref.lstrip('@')
    artifact = server.get('/api/show', ref=ref if ':' in ref else f'artifact:{ref}')
    if not artifact['ref'].startswith('@artifact:'):
        raise ClientError('Only the files of an artifact can be taken out, e.g. artifact:3')
    items = artifact['items']
    unknown = set(args.name) - {i['name'] for i in items}
    if unknown:
        raise ClientError(f"{artifact['ref']} has no {', '.join(sorted(unknown))}")
    folder = Path(args.to)
    found = [(i, folder / Path(i['file']).name) for i in items if not args.name or i['name'] in args.name]
    there = [str(path) for _, path in found if path.exists()]
    if there and not args.force:
        raise ClientError(f"{', '.join(there)} exists. Use --force to replace it.")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for item, path in found:
            server.save(f"/api/artifacts/{artifact['id']}/{artifact['version']}/files/{parse.quote(item['name'])}", path)
    except OSError as e:
        raise ClientError(f'Cannot write to {folder}: {e}') from None
    return {'ref': artifact['ref'], 'files': [str(path) for _, path in found]}


def _print_search(found):
    for row in found:
        print(f"{row['id']}  {row['status']}  {row['conclusion']}")
        print('\n'.join('  ' + _short(line, 120) for line in row['lines']), end='\n' * bool(row['lines']))
    if not found:
        print('Nothing found')


def _print_problems(kind, found):
    for row in found:
        print(f"@{kind}:{row['id']}  {row['target']}: {row['problem']}")
    if not found:
        print('No problems')


def _read_content(server, args):
    if args.action == 'toc':
        return server.get('/api/content/toc', name=args.name, depth=args.depth), _print_toc
    if args.action == 'read':
        found = server.get('/api/content/read', name=args.name, block=args.block)
        if args.block is not None:
            return found, lambda found: print(found['blocks'][0]['text'])
        return found, _print_section
    if args.action == 'search':
        return server.get('/api/content/search', words=' '.join(args.words)), _print_places
    return server.get('/api/content/check'), _print_content_problems


def _write_content(server, args):
    if args.action == 'load':
        try:
            text = Path(args.file).read_text(encoding='utf-8') if args.file else _text(args)
        except (OSError, UnicodeDecodeError) as e:
            raise ClientError(f'Cannot read {args.file}: {e}') from None
        return server.order('/api/content/load', {'text': text})
    body = {k: getattr(args, k) for k in ('name', 'title', 'summary', 'under', 'after', 'before',
                                          'block', 'old', 'new') if hasattr(args, k)}
    if hasattr(args, 'message'):
        body['text'] = _text(args)
    return server.order(f'/api/content/{args.action}', body)


def _print_toc(found):
    if found['title']:
        print(found['title'] + '\n')
    top = min((s['depth'] for s in found['sections']), default=1)
    rows = [('  ' * (s['depth'] - top) + f"{s['number']} {s['name']}", s['title'], s['summary'],
             s['problem'] or ', '.join([f'{s[k]} {k}' for k in ('text', 'ref', 'code') if s[k]]
                                       + [f"{s['lines']} lines"])) for s in found['sections']]
    widths = [max(map(_width, column)) for column in zip(*rows)]
    for row in rows:
        print('  '.join(c + ' ' * (w - _width(c)) for c, w in zip(row, widths)).rstrip())
    if not rows:
        print('No sections')


def _print_section(found):
    print(f"{found['number']} {found['name']}: {found['title']}\n{found['summary']}")
    for block in found['blocks']:
        print(f"\n[{block['block']}] {block['kind']}\n{block['text']}")


def _print_places(found):
    for row in found:
        print(f"{row['name']}" + (f" [{row['block']}]" if row['block'] else '') + f"  {row['title']}")
        if row['block']:
            print('\n'.join(f"  {line['line']}: {_short(line['text'], 120)}" for line in row['lines']))
    if not found:
        print('Nothing found')


def _print_content_problems(found):
    for row in found:
        place = (row['name'] or 'content') + (f" [{row['block']}]" if row['block'] else '')
        print(f"{place}  {row['problem']}")
    if not found:
        print('No problems')


def _print_written(found):
    if 'sections' in found:
        print(f"{len(found['sections'])} sections added: {', '.join(found['sections'])}")
        return
    changed = found['changed']
    print((found['name'] or 'content')
          + (f"  blocks changed: {', '.join(map(str, changed))}" if changed else '  written'))


def _progress(job):
    found = job.get('progress')
    if job['status'] == 'queued':
        return 'queued'
    if not found or not found['total']:
        return 'running'
    return ' | '.join([f"{found['done']}/{found['total']}", *found['workers']])


def _follow(server, number, quiet):
    bar = not quiet and sys.stderr.isatty()
    after = 0
    try:
        while True:
            job = server.get(f'/api/jobs/{number}', after=after)
            if bar:
                print('\r\033[2K', end='', file=sys.stderr, flush=True)
            if job['log'] and not quiet:
                print(job['log'], end='', flush=True)
            more, after = job['log_end'] > after, job['log_end']
            if job['status'] not in WAITING:
                if not more:
                    return job
                continue
            if bar:
                width = os.get_terminal_size(sys.stderr.fileno()).columns - 1
                print(_progress(job)[:width], end='', file=sys.stderr, flush=True)
            time.sleep(POLL)
    except KeyboardInterrupt:
        raise ClientError(f'Job {number} goes on. Stop it with: mllabs stop {number}, '
                          f'or wait again with: mllabs wait {number}') from None


def _print_values(ref, values):
    print(f'probe: {ref}')
    for value in values:
        if 'table' in value:
            lines = value['table'].split('\n')
            cut = value['columns'] > value['shown_columns']
            print(f"{value['key']} ({value['rows']} rows"
                  + (f", the first {value['shown_columns']} of {value['columns']} columns" if cut else '') + '):')
            print('\n'.join('  ' + line for line in lines[:TABLE_LINES + 1]))
            if len(lines) > TABLE_LINES + 1:
                print(f'  ... more with: mllabs show {ref}')
        elif 'text' in value:
            _record({value['key']: value['text']})
        else:
            print(f"{value['key']}: <{value['kind']}>" + (f" {value['error']}" if 'error' in value else ''))
        if 'view' in value:
            print('  view: ' + ', '.join(f'{k}={v}' if k != 'kind' else v for k, v in value['view'].items()))


def _print_end(server, job):
    if job['result']:
        ref = job['result']['probe']
        _print_values(ref, server.get('/api/show', ref=ref)['values'])
    print(f"job:{job['number']} {job['status']}" + (f", {_cell(job['error'])}" if job['error'] else ''))


def _job_log(server, number):
    job = server.get(f'/api/jobs/{number}')
    text, end = job['log'], job['log_end']
    while job['log']:
        job = server.get(f'/api/jobs/{number}', after=end)
        text, end = text + job['log'], job['log_end']
    return {**job, 'log': text}


def _print_job(job):
    lines = job['log'].splitlines()
    shown = {k: v for k, v in job.items() if k not in ('log', 'log_end', 'progress')}
    if job['progress']:
        shown['progress'] = _progress(job)
    _record(shown)
    if len(lines) > LOG_LINES:
        print(f'\n(the last {LOG_LINES} of {len(lines)} lines; --json has them all)')
    if lines:
        print()
        print('\n'.join(lines[-LOG_LINES:]))


def _param(text):
    name, sep, value = text.partition('=')
    if not sep or not name:
        raise argparse.ArgumentTypeError(f'expected NAME=VALUE, got {text!r}')
    try:
        return name, json.loads(value)
    except ValueError:
        return name, value


def _gpus(text):
    try:
        return [int(i) for i in text.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError(f'expected numbers such as 0,1, got {text!r}') from None


def _code(path):
    if path is None:
        return None
    try:
        data = sys.stdin.buffer.read() if path == '-' else Path(path).read_bytes()
        return data.decode('utf-8-sig')
    except (OSError, UnicodeDecodeError) as e:
        raise ClientError(f'Cannot read {path}: {e}') from None


def _write_code(server, args):
    if args.action == 'set':
        return server.order('/api/code/set', {'name': args.name, 'code': _code(args.file)})
    if args.action == 'update':
        return server.order('/api/code/update', {'names': args.names or None, 'dry_run': args.dry_run})
    return server.order('/api/code/remove', {'name': args.name, 'version': args.version})


def _print_code_written(args, found):
    if args.action == 'set':
        print(found['ref'] + ('' if found['new'] else '  has this code already'))
    elif args.action == 'remove':
        print(f"{found['ref']}  removed")
    elif not any(found.values()):
        print('Nothing uses an older version')
    else:
        print('Would move to the latest version:' if args.dry_run else 'Moved to the latest version:')
        for key, label in (('grps', 'groups'), ('nodes', 'nodes'), ('trial_grps', 'Trial groups')):
            if found[key]:
                print(f"  {label}: {', '.join(found[key])}")


def _agent_files():
    spec = find_spec('mllabd')
    for place in (spec.submodule_search_locations or ()) if spec else ():
        root = Path(place) / 'agent'
        found = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob('*'))
                 if p.is_file() and '__pycache__' not in p.parts}
        if found:
            return found
    raise ClientError('The agent files are not in this installation of ml-labs')


def _install_agent(to, force):
    to = Path(to)
    record = to / INSTALLED_FILE
    try:
        before = json.loads(record.read_text()) if record.exists() else {}
    except (OSError, ValueError) as e:
        raise ClientError(f'Cannot read {record}: {e}') from None
    files = _agent_files()
    done = {'folder': str(to), 'written': [], 'removed': [], 'same': [], 'kept': []}
    installed = {}

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    try:
        for name in sorted(files.keys() | before.keys()):
            path, new = to / name, files.get(name)
            old = path.read_bytes() if path.exists() else None
            ours = old is None or sha(old) == before.get(name)
            if new is None and old is None:
                continue
            if old == new:
                done['same'].append(name)
            elif not ours and not force:
                done['kept'].append(name)
                if name in before:
                    installed[name] = before[name]
                continue
            elif new is None:
                path.unlink()
                done['removed'].append(name)
                continue
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(new)
                done['written'].append(name)
            installed[name] = sha(new)
        to.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(installed, indent=1) + '\n')
    except OSError as e:
        raise ClientError(f'Cannot write {e.filename}: {e.strerror}') from None
    return done


def _print_installed(found):
    for what in ('written', 'removed'):
        for name in found[what]:
            print(f"{what}  {found['folder']}/{name}")
    if found['same']:
        print(f"{len(found['same'])} files are up to date")
    for name in found['kept']:
        print(f"kept     {found['folder']}/{name}, because it was changed here")
    if found['kept']:
        print('--force puts the version of ml-labs in their place')


def _submit(server, args):
    if args.command == 'probe':
        body = {'name': args.name, 'code': _code(args.code), 'params': dict(args.param)}
    else:
        body = {'experimenter': args.experimenter, 'n_jobs': args.jobs, 'gpu': args.gpu}
        if args.command == 'build':
            body.update(nodes=args.node, rebuild=args.rebuild)
        else:
            if bool(args.trials) == args.pending:
                raise ClientError('Name the Trials to run, or use --pending')
            body['trials'] = args.trials or None
    return server.order(f'/api/jobs/{args.command}', body)


def _parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--project', default=os.environ.get('MLLABS_PROJECT') or './prj', metavar='DIR',
                        help='project folder (default: $MLLABS_PROJECT or ./prj)')
    common.add_argument('--json', action='store_true', help='print the full answer as JSON')

    parser = argparse.ArgumentParser(
        prog='mllabs', description='Read a project and write its issues through the mllabd server.')
    commands = parser.add_subparsers(dest='command', required=True, metavar='command')

    def add(name, help, to=commands, parents=()):
        return to.add_parser(name, help=help, description=help, parents=[common, *parents])

    add('status', 'what is built, run and outdated')
    add('env', "the server's CPU, memory, GPUs and library versions")
    ls = add('ls', 'list one kind of thing')
    ls.add_argument('kind', choices=LISTS)
    ls.add_argument('--exp', metavar='NAME', help='trials: in this Experimenter (default: the first)')
    ls.add_argument('--status', help='trials, issues, findings, probes, jobs: only those with this status')
    ls.add_argument('--ref', help='issues, findings: only those that mention this, e.g. trial:b16')
    ls.add_argument('--tag', help='findings: only those with this tag')
    show = add('show', 'show one thing in full')
    show.add_argument('ref', help='trial:b16, issue:3, finding:3, probe:name, exp:cv, node:std, data:train, '
                                  'pipeline:v2, trainer:final, collector:cv/auc, predictor:final/b16, '
                                  'section:eda, artifact:3, code:residual/v1, job:3')
    board = add('leaderboard', "rank an Experimenter's Trials by a metric")
    board.add_argument('experimenter', nargs='?', help='may be left out if there is only one')
    board.add_argument('collector', nargs='?', help='a MetricCollector, may be left out if there is only one')
    board.add_argument('--trial', action='append', metavar='NAME', help='only this Trial, repeatable')
    board.add_argument('--sort', default='test', metavar='SPLIT', help='split to sort by (default: test)')
    board.add_argument('--ascending', action='store_true', help='a lower score is better')
    board.add_argument('--params', action='store_true', help='show the params that differ')
    errors = add('errors', 'what failed, and why')
    errors.add_argument('experimenter', nargs='?', help='only in this Experimenter')
    errors.add_argument('--traceback', action='store_true')

    detach = argparse.ArgumentParser(add_help=False)
    detach.add_argument('--detach', action='store_true', help='print the job and do not wait for it')
    running = argparse.ArgumentParser(add_help=False, parents=[detach])
    running.add_argument('--jobs', type=int, default=1, metavar='N', help='worker processes (default: 1)')
    running.add_argument('--gpu', type=_gpus, metavar='IDS', help='GPUs to use, e.g. 0 or 0,1')
    build = add('build', "build an Experimenter's nodes", parents=[running])
    build.add_argument('experimenter')
    build.add_argument('--node', action='append', metavar='NAME', help='only this node, repeatable')
    build.add_argument('--rebuild', action='store_true', help='build again what is already built')
    exp = add('exp', 'run Trials on an Experimenter', parents=[running])
    exp.add_argument('experimenter')
    exp.add_argument('trials', nargs='*', metavar='trial')
    exp.add_argument('--pending', action='store_true', help='run every Trial that is not finished')
    help = 'run a function on the open project and keep its code and results'
    probe = commands.add_parser('probe', help=help, description=help).add_subparsers(
        dest='action', required=True, metavar='action')
    run = add('run', 'run def f(prj, ...), which returns {name: value}', probe, [detach])
    run.add_argument('name')
    run.add_argument('--code', metavar='PATH',
                     help='file with the function, - for standard input (default: the code of the last run)')
    run.add_argument('-p', '--param', action='append', type=_param, default=[], metavar='NAME=VALUE',
                     help='an argument, read as JSON if it can be, repeatable')
    add('wait', 'wait for a job and show its log').add_argument('number', type=int)
    add('stop', 'stop a job').add_argument('number', type=int)
    add('restart', 'start the job process afresh, to load changed code')

    help = "keep the project's own code; read it with: ls code, show code:residual"
    code = commands.add_parser('code', help=help, description=help).add_subparsers(
        dest='action', required=True, metavar='action')
    put = add('set', 'store a module, as a new version if its code changed', code)
    put.add_argument('name', help='definitions then name it as project.<name>.<class or function>')
    put.add_argument('file', help='the .py file, - for standard input')
    moving = add('update', 'move nodes, groups and Trial groups to the latest versions', code)
    moving.add_argument('names', nargs='*', metavar='name', help='only these modules')
    moving.add_argument('--dry-run', action='store_true', help='only say what would move')
    gone = add('remove', 'remove an old version that nothing uses', code)
    gone.add_argument('name')
    gone.add_argument('version', type=int, help='its number, e.g. 1')

    written = argparse.ArgumentParser(add_help=False)
    written.add_argument('-m', '--message', metavar='TEXT',
                         help='the text; without it, the text is read from standard input')
    written.add_argument('--file', action='append', default=[], metavar='PATH',
                         help='attach this file, repeatable')
    numbered = argparse.ArgumentParser(add_help=False)
    numbered.add_argument('id', type=int, help='issue number')
    help = 'write an issue; read one with: show issue:3'
    issue = commands.add_parser('issue', help=help, description=help).add_subparsers(
        dest='action', required=True, metavar='action')
    add('add', 'open an issue', issue, [written]).add_argument('title')
    add('note', 'add a note at the end', issue, [numbered, written])
    add('close', 'close with a conclusion', issue, [numbered, written]).add_argument(
        'status', choices=('supported', 'rejected', 'inconclusive'))
    add('reopen', 'open again, saying why', issue, [numbered, written])
    replacing = argparse.ArgumentParser(add_help=False)
    replacing.add_argument('--old', required=True, metavar='TEXT', help='the text to replace')
    replacing.add_argument('--new', required=True, metavar='TEXT', help="the text to put there, '' to delete")
    add('edit', 'replace a piece of the text, which has to occur once', issue, [numbered, replacing])
    add('check', 'find references and files that are gone', issue)

    described = argparse.ArgumentParser(add_help=False)
    described.add_argument('-m', '--message', metavar='TEXT',
                           help='evidence and open questions, - for standard input '
                                '(add reads standard input without it, update keeps the text)')
    described.add_argument('--tag', action='append', metavar='WORD', help='a topic, repeatable')
    described.add_argument('--status', choices=('tentative', 'confirmed', 'overturned'),
                           help='how sure it is (default for a new one: tentative)')
    which = argparse.ArgumentParser(add_help=False)
    which.add_argument('id', type=int, help='finding number')
    help = 'write what was learned; read it with: ls findings, show finding:3'
    finding = commands.add_parser('finding', help=help, description=help).add_subparsers(
        dest='action', required=True, metavar='action')
    add('add', 'add a finding', finding, [described]).add_argument('conclusion', help='in one line')
    update = add('update', 'rewrite what is given and keep the rest', finding, [which, described])
    update.add_argument('--conclusion', metavar='TEXT')
    add('edit', 'replace a piece of the text, which has to occur once', finding, [which, replacing])
    add('search', 'find findings that have all these words', finding).add_argument('words', nargs='+')
    add('check', 'find references that are gone', finding)

    describe = add('describe', 'show or write what the project, or a dataset and its columns, is about')
    describe.add_argument('ref', nargs='?', metavar='data:NAME', help='a dataset (default: the project)')
    describe.add_argument('--column', action='append', default=[], metavar='NAME=TEXT',
                          help='what a column of the dataset means, repeatable; an empty text removes it')
    describe.add_argument('--columns', metavar='FILE',
                          help='many columns at once: a .json file {"column": "text"}, '
                               "or a .csv file with the headers 'column' and 'description'")
    describe.add_argument('--title', metavar='TEXT', help='of the project')
    describe.add_argument('-m', '--message', metavar='TEXT',
                          help='the description, - for standard input; without it, it is kept')

    publish = add('publish', 'put finished files in the project as an artifact')
    publish.add_argument('files', nargs='+', metavar='file')
    publish.add_argument('--title', metavar='TEXT', help='what it is; needed for a new artifact')
    publish.add_argument('--to', type=int, metavar='ID', help='make the next version of this artifact')
    publish.add_argument('-m', '--message', metavar='TEXT', help='a note, - for standard input')
    publish.add_argument('--source', action='append', default=[], metavar='REF',
                         help='what it was made from, e.g. section:eda or trainer:final, repeatable')
    take = add('get', 'copy the files of an artifact to a folder')
    take.add_argument('ref', help='artifact:3, or artifact:3/v1 for an earlier version')
    take.add_argument('name', nargs='*', help='only these files')
    take.add_argument('--to', default='.', metavar='DIR', help='folder to put them in (default: this one)')
    take.add_argument('--force', action='store_true', help='replace files that are there')

    help = 'the prompt of ML Agent and its skills'
    agent = commands.add_parser('agent', help=help, description=help).add_subparsers(
        dest='action', required=True, metavar='action')
    help = 'copy them to this folder, or bring them up to date; needs no project'
    install = agent.add_parser('install', help=help, description=help)
    install.add_argument('--to', default='.claude', metavar='DIR', help='folder to put them in (default: .claude)')
    install.add_argument('--force', action='store_true', help='replace files that were changed here too')
    install.add_argument('--json', action='store_true', help='print the full answer as JSON')

    named = argparse.ArgumentParser(add_help=False)
    named.add_argument('name', help='name of the section')
    blocked = argparse.ArgumentParser(add_help=False)
    blocked.add_argument('block', type=int, help='number of the block, as shown by read')
    said = argparse.ArgumentParser(add_help=False)
    said.add_argument('-m', '--message', metavar='TEXT',
                      help='Markdown, with code in ```python blocks; without it, it is read from standard input')
    placed = argparse.ArgumentParser(add_help=False)
    for place in ('under', 'after', 'before'):
        placed.add_argument(f'--{place}', metavar='NAME', help=f'put it {place} this section')
    help = "read and write the project's content: ordered sections of text and code"
    content = commands.add_parser('content', help=help, description=help).add_subparsers(
        dest='action', required=True, metavar='action')
    toc = add('toc', 'the table of contents', content)
    toc.add_argument('name', nargs='?', help='only this section and what is under it')
    toc.add_argument('--depth', type=int, metavar='N', help='only this many levels')
    add('read', 'print a section, or one block of it', content, [named]).add_argument(
        'block', type=int, nargs='?', help='number of the block')
    add('search', 'find the blocks that have all these words', content).add_argument('words', nargs='+')
    add('check', 'find broken references, code that is not valid and files out of place', content)
    add('title', 'set the title of the content', content).add_argument('title')
    new = add('add', 'add a section, at the end unless told where', content, [named, said, placed])
    new.add_argument('title')
    new.add_argument('--summary', required=True, metavar='TEXT', help='what it says, in one line')
    load = add('load', "add many sections at once, all or none, from a file with '# [name] Title' lines", content)
    load.add_argument('file', nargs='?', help='Markdown file; without it, it is read from standard input')
    load.set_defaults(message=None)
    update = add('update', 'change the title or summary of a section', content, [named])
    update.add_argument('--title', metavar='TEXT')
    update.add_argument('--summary', metavar='TEXT')
    add('move', 'move a section with what is under it', content, [named, placed])
    add('remove', 'remove a section', content, [named])
    add('write', 'write all of a section anew', content, [named, said])
    add('edit', 'replace a piece of a section, which has to occur once', content, [named, replacing])
    add('replace', 'put a new text in place of a block', content, [named, blocked, said])
    add('insert', 'put in new blocks, at the end unless told where', content, [named, said]).add_argument(
        '--after', type=int, metavar='BLOCK', help='after this block, 0 for the start')
    add('drop', 'take out a block', content, [named, blocked])
    return parser


def _run(args):
    if args.command == 'agent':
        found = _install_agent(args.to, args.force)
        print(json.dumps(found, ensure_ascii=False, indent=2)) if args.json else _print_installed(found)
        return
    server = Server(args.project)
    if args.command == 'status':
        found, show = server.get('/api/status'), _print_status
    elif args.command == 'env':
        found, show = server.get('/api/env'), _print_env
    elif args.command == 'ls':
        found, show = _ls(server, args), lambda found: _print_list(args.kind, found)
    elif args.command == 'show' and args.ref.lstrip('@').startswith('job:'):
        number = args.ref.partition(':')[2]
        if not number.isdigit():
            raise ClientError(f'No job {number!r}, expected a number')
        found, show = _job_log(server, number), _print_job
    elif args.command == 'show':
        found, show = server.get('/api/show', ref=args.ref), _print_shown
    elif args.command in ('build', 'exp', 'probe', 'wait'):
        found = {'number': args.number} if args.command == 'wait' else _submit(server, args)
        show = lambda found: print(f"job:{found['number']}")
        if args.command == 'wait' or not args.detach:
            if not args.json:
                show(found)
            found = _follow(server, found['number'], args.json)
            if args.json:
                found = _job_log(server, found['number'])
            show = lambda found: _print_end(server, found)
            args.failed = found['status'] != 'done'
    elif args.command == 'stop':
        found = server.order(f'/api/jobs/{args.number}/stop')
        show = lambda found: print(f"job:{found['number']} is told to stop")
    elif args.command == 'restart':
        found, show = server.order('/api/restart'), lambda found: print('The next job starts a new process')
    elif args.command == 'leaderboard':
        found, show = server.get(
            '/api/leaderboard', experimenter=args.experimenter, collector=args.collector,
            trial=args.trial, sort=args.sort, ascending=args.ascending, params=args.params), _print_board
    elif args.command == 'errors':
        found = server.get('/api/errors', experimenter=args.experimenter)
        show = lambda found: _print_errors(found, args.traceback)
    elif args.command == 'publish':
        found, show = _publish(server, args), lambda found: print(found['ref'])
    elif args.command == 'get':
        found, show = _get(server, args), lambda found: print('\n'.join(found['files']))
    elif args.command == 'describe' and args.ref is None and (args.column or args.columns):
        raise ClientError('Name the dataset the columns belong to, such as data:train')
    elif args.command == 'describe' and args.ref is not None:
        written = args.title is not None or args.message is not None or args.column or args.columns
        found = _describe_data(server, args) if written else server.get('/api/show', ref=args.ref)
        show = (lambda found: print(found['ref'])) if written else _print_shown
    elif args.command == 'describe' and args.title is None and args.message is None:
        found = server.get('/api/project')
        show = lambda found: print(f"{found['name']}\n\n{found['description'] or 'No description'}")
    elif args.command == 'describe':
        text = None if args.message is None else _text(args)
        found = server.order('/api/project', {'title': args.title, 'description': text})
        show = lambda found: print(found['title'] or 'written')
    elif args.command == 'code':
        found, show = _write_code(server, args), lambda found: _print_code_written(args, found)
    elif args.command == 'content' and args.action in ('toc', 'read', 'search', 'check'):
        found, show = _read_content(server, args)
    elif args.command == 'content':
        found, show = _write_content(server, args), _print_written
    elif args.action == 'check':
        found = server.get(f'/api/{args.command}s/check')
        show = lambda found: _print_problems(args.command, found)
    elif args.action == 'search':
        found, show = server.get('/api/findings/search', words=' '.join(args.words)), _print_search
    elif args.command == 'finding':
        found, show = _write_finding(server, args), lambda found: print(f"@finding:{found['id']}")
    else:
        found, show = _write_issue(server, args), lambda found: print(f"@issue:{found['id']}")
    if args.json:
        print(json.dumps(found, ensure_ascii=False, indent=1))
    else:
        show(found)
    if getattr(args, 'failed', False):
        sys.exit(1)


def main(argv=None):
    if argv is None and hasattr(signal, 'SIGPIPE'):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except ClientError as e:
        sys.exit(f'mllabs: {e}')


if __name__ == '__main__':
    main()
