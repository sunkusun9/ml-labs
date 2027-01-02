import json
import mimetypes
import secrets
import sqlite3
import tempfile
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, urlsplit

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from markdown_it import MarkdownIt
from pandas import DataFrame
from starlette.middleware.trustedhost import TrustedHostMiddleware

from mllabs import Project
from mllabs._refs import (ProjectRefs, find_refs, format_ref, parse_ref, replace_links, split_probe,
                          split_results, split_version)
from mllabs._view import _to_pandas, table_data

from . import records
from .environment import environment
from .jobs import Jobs
from .records import as_text
from .viewer import SHOWN_IMAGES, TABLE_COLUMNS, TABLE_ROWS, view_file

STATIC = Path(__file__).parent / 'static'
HOSTS = ['127.0.0.1', 'localhost']
TEXT_BYTES = 100_000
TEXT_ROWS = 100
CHUNK = 1024 ** 2
Rows = Annotated[int, Query(ge=1, le=1000)]
Columns = Annotated[int, Query(ge=1, le=300)]
DRAWN = ('DataFrame', 'Series', 'ndarray')
CONTENT_WRITES = {
    'add': (('title', 'summary', 'text', 'under', 'after', 'before'), ('title', 'summary')),
    'update': (('title', 'summary'), ()),
    'move': (('under', 'after', 'before'), ()),
    'remove': ((), ()),
    'write': (('text',), ('text',)),
    'edit': (('old', 'new'), ('old', 'new')),
    'replace': (('block', 'text'), ('block', 'text')),
    'insert': (('text', 'after'), ('text',)),
    'drop': (('block',), ('block',)),
}

_markdown = MarkdownIt('commonmark', {'html': False}).enable('table')


def open_project(path, create=False):
    path = Path(path)
    if not create and not (path / 'project.db').is_file():
        raise FileNotFoundError(f"No mllabs project at {path.resolve()}. Add --create to make one there.")
    return Project(path)


def _send(path):
    if not path.is_file():
        raise _gone(path)
    media = mimetypes.guess_type(path.name)[0]
    if media in SHOWN_IMAGES:
        return FileResponse(path, media_type=media)
    return FileResponse(path, filename=path.name, media_type='application/octet-stream')


def _gone(path):
    return KeyError(f'The file {Path(path).name} is gone')


def _parts(text):
    return [{'ref': ref} if ref else {'html': _markdown.render(piece)} for piece, ref in split_results(text)]


def _issue(issue):
    files = issue.files

    def link(name, raw):
        return f'/api/issues/{issue.id}/files/{quote(name)}' if name in files else raw

    return {**issue._summary(), 'text': issue.text,
            'parts': _parts(replace_links(issue.text, link)),
            'refs': issue.refs, 'files': files}


def _probe_summary(summary):
    return {**summary,
            'params': {k: as_text(v) for k, v in summary['params'].items()},
            'values': {k: as_text(v) for k, v in summary['values'].items()}}


def _opens(probe):
    opens = {}
    for key, stored in probe._meta['values'].items():
        if stored['kind'] == 'file':
            opens[key] = {'kind': 'file', 'file': stored['file']}
        elif stored['kind'] in (*DRAWN, 'figure') and 'file' in stored:
            opens[key] = {'kind': stored['kind'], 'chart': stored.get('view', {}).get('kind')}
    return opens


def _probe_path(project, name, number, file):
    p = project.probes.get(name, number)
    if file not in {v.get('file') for v in p._meta['values'].values()}:
        raise KeyError(f"No file {file!r} in {name}/{number}")
    return p.path / 'files' / file


def _probe_value(probe, key, stored, rows=TABLE_ROWS, columns=TABLE_COLUMNS, text=False):
    shown = {'key': key, 'kind': stored['kind']}
    if stored['kind'] == 'plain':
        return {**shown, 'text': as_text(stored['value'])}
    if 'file' not in stored:
        return {**shown, 'error': stored['error']}
    shown['file'] = stored['file']
    if 'view' in stored:
        shown['view'] = stored['view']
    if stored['kind'] in DRAWN:
        try:
            value = probe[key]
            if stored['kind'] == 'ndarray':
                if value.ndim not in (1, 2):
                    return {**shown, 'text': f"array of shape {value.shape}"}
                value = DataFrame(value)
            table = value.to_frame() if stored['kind'] == 'Series' else value
            head = _to_pandas(table.head(rows)).iloc[:, :columns]
            shown['rows'], shown['columns'] = table.shape
            shown['shown_rows'], shown['shown_columns'] = head.shape
            if text:
                shown['table'] = head.to_string()
            else:
                shown['html'] = head.to_html(border=0)
        except FileNotFoundError as e:
            shown['error'] = _gone(e.filename).args[0]
        except Exception as e:
            shown['error'] = f'{type(e).__name__}: {e}'
    return shown


def _probe(project, name, number=None, only=None, **options):
    p = project.probes.get(name, number)
    return {**_probe_summary(p._summary()), 'code': p.code, 'error': p.error,
            'values': [_probe_value(p, k, v, **options) for k, v in p._meta['values'].items()
                       if only is None or k == only],
            **_mentions(project, 'probe', f'{name}/{p.number}')}


def _mentions(project, kind, target):
    ref = format_ref(kind, target)
    return {'mentioned_by': [i for i in project.issues.list(ref=ref)
                             if kind != 'issue' or i['id'] != int(target)],
            'findings': [f for f in project.findings.list(ref=ref)
                         if kind != 'finding' or f['id'] != int(target)]}


def _finding(project, id):
    finding = project.findings.get(id)
    return {**finding._summary(), 'created': finding.meta.get('created'), 'text': finding.text,
            'parts': _parts(finding.text), 'refs': finding.refs,
            **_mentions(project, 'finding', str(id))}


def _table_head(path, rows=TABLE_ROWS, columns=TABLE_COLUMNS):
    from pandas import RangeIndex
    from pyarrow import Table
    from pyarrow.parquet import ParquetFile
    with ParquetFile(path) as stored:
        schema = stored.schema_arrow
        index = (schema.pandas_metadata or {}).get('index_columns', [])
        names = [c for c in schema.names if c not in index][:columns]
        batch = next(stored.iter_batches(rows, columns=names + [i for i in index if isinstance(i, str)]), None)
    if batch is None:
        return Table.from_batches([], schema).to_pandas()[:0]
    head = batch.to_pandas()
    if len(index) == 1 and isinstance(index[0], dict):
        kept = index[0]
        head.index = RangeIndex(kept['start'], kept['stop'], kept['step'], name=kept['name'])[:len(head)]
    return head


def _artifact_item(artifact, item):
    path = artifact.file(item['name'])
    if not path.is_file():
        return {**item, 'error': _gone(path).args[0]}
    shown = {**item, 'path': str(path.resolve())}
    if item['kind'] == 'data' and item['size'] <= TEXT_BYTES:
        shown['text'] = path.read_text(encoding='utf-8')
    elif item['kind'] == 'table':
        try:
            shown['html'] = _table_head(path).to_html(border=0)
        except Exception as e:
            shown['error'] = f'{type(e).__name__}: {e}'
    return shown


def _artifact(project, id, version=None):
    artifact = project.artifacts.get(id, version)
    return {**artifact._summary(), 'versions': project.artifacts.versions(id),
            'html': _markdown.render(artifact.note),
            'items': [_artifact_item(artifact, i) for i in artifact._meta['items']],
            **_mentions(project, 'artifact', f'{id}/v{artifact.version}')}


def _show_issue(project, target):
    if not target.isdigit():
        return None
    issue = project.issues.get(int(target))
    return {**_issue(issue), 'folder': str((issue.path / 'files').resolve()) if issue.files else None}


def _show_probe(project, target):
    return _probe(project, *split_probe(target), rows=TEXT_ROWS, text=True)


def _show_artifact(project, target):
    id, version = split_version(target)
    return _artifact(project, int(id), version)


def _show_section(project, target):
    section = project.content.read(target)
    return {'number': section.number, 'title': section.title, 'summary': section.summary,
            'text': section.source}


SHOWN = {
    'trial': records.trial,
    'exp': records.experimenter,
    'trainer': records.trainer,
    'data': lambda project, target: records.dataset(project, *split_version(target)),
    'code': lambda project, target: records.code(project, *split_version(target)),
    'node': lambda project, target: records.node(project, *split_version(target)),
    'pipeline': lambda project, target: (
        records.pipeline(project, int(target[1:])) if target[:1] == 'v' and target[1:].isdigit() else None),
    'collector': lambda project, target: records.collector(project, *_owned(target)),
    'predictor': lambda project, target: records.predictor(project, *_owned(target)),
    'issue': _show_issue,
    'finding': lambda project, target: _finding(project, int(target)) if target.isdigit() else None,
    'probe': _show_probe,
    'artifact': _show_artifact,
    'section': _show_section,
    'file': lambda project, target: None,
}


def _owned(target):
    owner, _, name = target.partition('/')
    return owner, name


def _show(project, ref):
    kind, target = parse_ref(ref if ref.startswith('@') else '@' + ref)
    if kind == 'artifact' or kind == 'probe' and split_probe(target)[2] is not None:
        kind, target = ProjectRefs(project).pin(kind, target)
    found = SHOWN[kind](project, target)
    if found is None:
        raise KeyError(f"Nothing to show for {format_ref(kind, target)}")
    found.pop('html', None)
    found.pop('parts', None)
    for item in found.get('items', []):
        item.pop('html', None)
    return {'ref': format_ref(kind, target), **found, **_mentions(project, kind, target)}


def _job(project, kind, body):
    def names(key):
        found = body.get(key)
        if found is not None and not (isinstance(found, list) and found
                                      and all(isinstance(n, str) for n in found)):
            raise ValueError(f'{key!r} has to be a list of names')
        return found

    if kind == 'probe':
        name, code, params = body.get('name'), body.get('code'), body.get('params') or {}
        if not isinstance(name, str) or not isinstance(code, (str, type(None))) \
                or not isinstance(params, dict):
            raise ValueError("A probe needs a 'name', and may have 'code' and 'params'")
        if code is None and name not in project.probes:
            raise KeyError(f"No probe named {name!r}, so its code has to be given")
        for key, value in params.items():
            try:
                json.dumps(value, allow_nan=False)
            except ValueError:
                raise ValueError(f"Argument {key!r} cannot be {as_text(value)}: "
                                 f"NaN and infinity cannot be given to a job") from None
        shown = ', '.join(f'{k}={as_text(v)}' for k, v in params.items())
        return f'probe {name}({shown})', {'name': name, 'code': code, 'params': params}
    if kind not in ('build', 'exp'):
        raise KeyError(f'No job of kind {kind!r}')

    experimenter = body.get('experimenter')
    if experimenter not in project.list_experimenters():
        raise KeyError(f'No Experimenter {experimenter!r}')
    n_jobs, gpu = body.get('n_jobs', 1), body.get('gpu')
    if type(n_jobs) is not int or n_jobs < 1:
        raise ValueError("'n_jobs' has to be 1 or more")
    if gpu is not None and not (isinstance(gpu, list) and all(type(i) is int for i in gpu)):
        raise ValueError("'gpu' has to be a list of GPU numbers")
    args = {'experimenter': experimenter, 'n_jobs': n_jobs, 'gpu': gpu}
    if kind == 'build':
        nodes = names('nodes')
        known = project._experimenter_records(experimenter).pipeline.nodes
        unknown = [n for n in nodes or [] if n not in known]
        if unknown:
            raise KeyError(f"No node {', '.join(unknown)} in the pipeline of {experimenter!r}")
        args.update(nodes=nodes, rebuild=bool(body.get('rebuild')))
        return f"build {experimenter}" + (f": {', '.join(nodes)}" if nodes else ''), args
    trials = names('trials')
    unknown = [n for n in trials or [] if project.trials.get_by_name(n) is None]
    if unknown:
        raise KeyError(f"No Trial {', '.join(unknown)}")
    args['trials'] = trials
    return f"exp {experimenter}: {', '.join(trials) if trials else 'pending'}", args


def _fields(body, known, *required):
    found = {k: v for k, v in body.items() if v is not None}
    unknown, missing = set(found) - set(known), set(required) - set(found)
    if unknown or missing:
        raise ValueError(f"Expected {', '.join(known)}: "
                         + (f"unknown {', '.join(sorted(unknown))}" if unknown
                            else f"no {', '.join(sorted(missing))}"))
    if not isinstance(found.get('tags', []), list):
        raise ValueError("'tags' has to be a list of words")
    return found


async def _received(files, write):
    with tempfile.TemporaryDirectory() as folder:
        paths = {}
        for i, file in enumerate(files):
            if file.filename in paths:
                raise ValueError(f"Two files are named {file.filename!r}")
            paths[file.filename] = Path(folder) / str(i)
            with open(paths[file.filename], 'wb') as f:
                while chunk := await file.read(CHUNK):
                    f.write(chunk)
        return write(paths)


def create_app(project, token=None):
    app = FastAPI(title='mllabd', docs_url=None, redoc_url=None, openapi_url=None)
    jobs = app.state.jobs = Jobs(project.path)

    @app.middleware('http')
    async def guard(request: Request, call_next):
        given = request.headers.get('authorization')
        if given is not None and (token is None or not secrets.compare_digest(
                given.encode(), f'Bearer {token}'.encode())):
            return JSONResponse({'detail': 'Refused: the token is not for this server'}, 401)
        if given is None and request.method not in ('GET', 'HEAD'):
            origin = request.headers.get('origin')
            if origin is None or urlsplit(origin).netloc != request.headers.get('host'):
                return JSONResponse({'detail': 'Refused: the request came from another site'}, 403)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Cache-Control'] = 'no-store'
        response.headers['Content-Security-Policy'] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:")
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)

    @app.exception_handler(KeyError)
    async def not_found(request, e):
        return JSONResponse({'detail': str(e.args[0])}, 404)

    @app.exception_handler(FileNotFoundError)
    async def gone(request, e):
        return JSONResponse({'detail': _gone(e.filename).args[0] if e.filename else str(e)}, 404)

    @app.exception_handler(ValueError)
    async def invalid(request, e):
        return JSONResponse({'detail': str(e)}, 400)

    @app.exception_handler(RuntimeError)
    async def busy(request, e):
        return JSONResponse({'detail': str(e)}, 409)

    @app.exception_handler(IndexError)
    @app.exception_handler(sqlite3.OperationalError)
    async def unreadable(request, e):
        return JSONResponse({'detail': f"Cannot read the project's records: {e}. It may have been "
                                       f"written by another version of mllabs."}, 500)

    @app.exception_handler(ImportError)
    async def not_importable(request, e):
        return JSONResponse({'detail': f"A Collector of this project needs a module that cannot be "
                                       f"imported: {e}. Start mllabd in the folder that has it."}, 500)

    @app.get('/api/status')
    async def status():
        return project.status()

    @app.get('/api/leaderboard')
    async def leaderboard(experimenter: str = None, collector: str = None, sort: str = 'test',
                          ascending: bool = False, params: bool = False,
                          trial: list[str] = Query(None)):
        return records.leaderboard(project, experimenter, collector, trials=trial, sort=sort,
                                   ascending=ascending, params=params)

    @app.get('/api/errors')
    async def errors(experimenter: str = None):
        return records.errors(project, experimenter)

    @app.get('/api/show')
    async def show(ref: str):
        return _show(project, ref)

    @app.get('/api/project')
    async def about():
        path = project.path.resolve()
        name = path.name if path.name != 'prj' else path.parent.name
        text = project.description
        return {'name': project.title or name, 'path': str(path),
                'description': text, 'html': _markdown.render(text)}

    @app.post('/api/project')
    async def describe(body: dict = Body(...)):
        project.describe(**_fields(body, ('title', 'description')))
        return {'title': project.title}

    @app.get('/api/content/toc')
    async def content_toc(name: str = None, depth: int = None):
        return {'title': project.content.title, 'folder': str(project.content.path),
                'sections': project.content.toc(name, depth)}

    @app.get('/api/content/read')
    async def content_read(name: str, block: int = None, html: bool = False):
        section = project.content.read(name)
        blocks = [{'block': i, 'kind': b.kind, 'text': b.source} for i, b in enumerate(section.blocks, 1)]
        if html:
            for shown in blocks:
                if shown['kind'] == 'text':
                    shown['html'] = _markdown.render(shown['text'])
                    shown['refs'] = [format_ref(*r) for r in find_refs(shown['text'], strict=False)]
        if block is not None:
            project.content.read(name, block)
            blocks = [blocks[block - 1]]
        return {'name': name, 'number': section.number, 'title': section.title,
                'summary': section.summary, 'blocks': blocks}

    @app.get('/api/content/search')
    async def content_search(words: str):
        return project.content.search(words)

    @app.get('/api/content/check')
    async def content_check():
        return project.content.check()

    @app.post('/api/content/{action}')
    async def content_write(action: str, body: dict = Body(...)):
        if action == 'title':
            project.content.set_title(**_fields(body, ('title',), 'title'))
            return {'name': None, 'changed': None}
        if action == 'load':
            return {'sections': project.content.load(**_fields(body, ('text',), 'text'))}
        if action not in CONTENT_WRITES:
            raise KeyError(f"No action {action!r}")
        known, required = CONTENT_WRITES[action]
        fields = _fields(body, ('name', *known), 'name', *required)
        return {'name': fields['name'], 'changed': getattr(project.content, action)(**fields)}

    @app.get('/api/artifacts')
    async def artifact_list():
        return project.artifacts.list()[::-1]

    @app.post('/api/artifacts')
    async def artifact_publish(title: str = Form(None), to: int = Form(None), note: str = Form(''),
                               source: list[str] = Form([]), files: list[UploadFile] = File([])):
        artifact = await _received(files, lambda paths: project.artifacts.publish(
            paths, title=title, to=to, note=note, sources=source))
        return {'ref': artifact.ref, **artifact._summary()}

    @app.get('/api/artifacts/{id}')
    async def artifact(id: int, version: int = None):
        return _artifact(project, id, version)

    @app.get('/api/artifacts/{id}/{version}/files/{name}')
    async def artifact_file(id: int, version: int, name: str):
        return _send(project.artifacts.get(id, version).file(name))

    @app.get('/api/artifacts/{id}/{version}/files/{name}/view')
    async def artifact_file_view(id: int, version: int, name: str, rows: Rows = TABLE_ROWS,
                                 columns: Columns = TABLE_COLUMNS):
        return view_file(project.artifacts.get(id, version).file(name), _markdown.render, rows, columns)

    @app.get('/api/artifacts/{id}/{version}/table/{name}')
    async def artifact_table(id: int, version: int, name: str, rows: Rows = TABLE_ROWS,
                             columns: Columns = TABLE_COLUMNS):
        artifact = project.artifacts.get(id, version)
        if artifact._item(name)['kind'] != 'table':
            raise KeyError(f"{name!r} of {artifact.ref} is not a table")
        return {'html': _table_head(artifact.file(name), rows, columns).to_html(border=0)}

    @app.get('/api/env')
    def env():
        return environment()

    def allowed(request):
        if request.headers.get('authorization') is None:
            raise HTTPException(403, 'Refused: running something needs the token of this server')

    @app.get('/api/jobs')
    async def job_list():
        return jobs.list()[::-1]

    @app.get('/api/jobs/{number}')
    async def job(number: int, after: int = Query(0, ge=0)):
        return jobs.get(number, after)

    @app.post('/api/jobs/{kind}')
    async def submit(request: Request, kind: str, body: dict = Body(...)):
        allowed(request)
        return {'number': jobs.submit(kind, *_job(project, kind, body))}

    @app.post('/api/jobs/{number}/stop')
    async def stop(request: Request, number: int):
        allowed(request)
        jobs.stop(number)
        return {'number': number}

    @app.post('/api/restart')
    async def restart(request: Request):
        allowed(request)
        jobs.restart()
        return {}

    @app.get('/api/issues')
    async def issues(status: str = None, ref: str = None):
        return project.issues.list(status=status or None, ref=ref or None)[::-1]

    @app.get('/api/issues/check')
    async def check():
        return project.issues.check()

    @app.get('/api/issues/{id}')
    async def issue(id: int):
        return {**_issue(project.issues.get(id)), **_mentions(project, 'issue', str(id))}

    @app.get('/api/issues/{id}/files/{name}')
    async def issue_file(id: int, name: str):
        return _send(project.issues.file(id, name))

    @app.get('/api/issues/{id}/files/{name}/view')
    async def issue_file_view(id: int, name: str, rows: Rows = TABLE_ROWS, columns: Columns = TABLE_COLUMNS):
        return view_file(project.issues.file(id, name), _markdown.render, rows, columns)

    @app.post('/api/issues')
    async def add(title: str = Form(''), text: str = Form(''),
                  files: list[UploadFile] = File([])):
        return {'id': await _received(files, lambda f: project.issues.add(title, text, f))}

    @app.post('/api/issues/{id}/edit')
    async def edit(id: int, old: str = Form(''), new: str = Form('')):
        project.issues.edit(id, old, new)
        return {'id': id}

    @app.post('/api/issues/{id}/{action}')
    async def write(id: int, action: str, text: str = Form(''), status: str = Form(''),
                    files: list[UploadFile] = File([])):
        writes = {
            'note': lambda f: project.issues.note(id, text, f),
            'close': lambda f: project.issues.close(id, status, text, f),
            'reopen': lambda f: project.issues.reopen(id, text, f),
        }
        if action not in writes:
            raise HTTPException(404, f"No action {action!r}")
        await _received(files, writes[action])
        return {'id': id}

    @app.get('/api/findings')
    async def findings(status: str = None, tag: str = None, ref: str = None):
        return project.findings.list(status=status, tag=tag, ref=ref)

    @app.get('/api/findings/search')
    async def search_findings(words: str):
        return project.findings.search(words)

    @app.get('/api/findings/check')
    async def check_findings():
        return project.findings.check()

    @app.get('/api/findings/{id}')
    async def finding(id: int):
        return _finding(project, id)

    @app.post('/api/findings')
    async def add_finding(body: dict = Body(...)):
        return {'id': project.findings.add(**_fields(body, ('conclusion', 'text', 'tags', 'status'), 'conclusion'))}

    @app.post('/api/findings/{id}')
    async def update_finding(id: int, body: dict = Body(...)):
        project.findings.update(id, **_fields(body, ('conclusion', 'text', 'tags', 'status')))
        return {'id': id}

    @app.post('/api/findings/{id}/edit')
    async def edit_finding(id: int, body: dict = Body(...)):
        project.findings.edit(id, **_fields(body, ('old', 'new'), 'old', 'new'))
        return {'id': id}

    @app.get('/api/probes')
    async def probes():
        found = sorted(project.probes._records(), key=lambda p: p.started_at)
        return [{**_probe_summary(p._summary()), 'opens': _opens(p)} for p in reversed(found)]

    @app.get('/api/probes/{name}/{number}')
    async def probe(name: str, number: int):
        return _probe(project, name, number)

    @app.get('/api/probes/{name}/{number}/value')
    async def probe_value(name: str, number: int, key: str, rows: Rows = TABLE_ROWS,
                          columns: Columns = TABLE_COLUMNS):
        p = project.probes.get(name, number)
        if key not in p:
            raise KeyError(f"No result {key!r} in {name}/{number}")
        return _probe_value(p, key, p._meta['values'][key], rows, columns)

    @app.get('/api/probes/{name}/{number}/data')
    async def probe_data(name: str, number: int, key: str):
        return table_data(project.probes.get(name, number)[key])

    @app.get('/api/probes/{name}/{number}/files/{file}')
    async def probe_file(name: str, number: int, file: str):
        return _send(_probe_path(project, name, number, file))

    @app.get('/api/probes/{name}/{number}/files/{file}/view')
    async def probe_file_view(name: str, number: int, file: str, rows: Rows = TABLE_ROWS,
                              columns: Columns = TABLE_COLUMNS):
        return view_file(_probe_path(project, name, number, file), _markdown.render, rows, columns)

    @app.get('/api/trials')
    async def trials(experimenter: str = None):
        return records.trials(project, experimenter or None)

    @app.get('/api/trials/{name:path}')
    async def trial(name: str):
        return records.trial(project, name)

    @app.get('/api/experimenters')
    async def experimenters():
        return records.experimenters(project)

    @app.get('/api/experimenters/{name}')
    async def experimenter(name: str):
        return records.experimenter(project, name)

    @app.get('/api/pipeline')
    async def pipeline_versions():
        return records.pipeline_versions(project)

    @app.get('/api/pipeline/{version}')
    async def pipeline(version: int):
        return records.pipeline(project, version)

    @app.get('/api/datasets')
    async def datasets():
        return records.datasets(project)

    @app.get('/api/datasets/{name}')
    async def dataset(name: str, version: int = None):
        return records.dataset(project, name, version)

    @app.post('/api/datasets/{name}/describe')
    async def describe_dataset(name: str, body: dict = Body(...)):
        fields = _fields(body, ('text', 'columns'))
        if not isinstance(fields.get('columns', {}), dict):
            raise ValueError("'columns' has to be {column: text}")
        for value in (fields.get('text', ''), *fields.get('columns', {}).values()):
            if not isinstance(value, str):
                raise ValueError(f'A description has to be text, not {value!r}')
        project.datasets.describe(name, **fields)
        return {'ref': f'@data:{name}'}

    @app.get('/api/code')
    async def code_list():
        return records.code_list(project)

    @app.get('/api/code/{name}')
    async def code(name: str, version: int = None):
        return records.code(project, name, version)

    @app.post('/api/code/{action}')
    async def code_write(request: Request, action: str, body: dict = Body(...)):
        allowed(request)

        def given(known, *required):
            fields = _fields(body, known, *required)
            for key, value in fields.items():
                if type(value) is not known[key] or key == 'names' and not all(isinstance(n, str) for n in value):
                    raise ValueError(f"{key!r} has to be a {known[key].__name__}")
            return fields

        if action == 'set':
            fields = given({'name': str, 'code': str}, 'name', 'code')
            name, text = fields['name'], fields['code']
            before = project.code.versions(name)
            version = project.code.set(name, text if '\n' in text else text + '\n')
            return {'ref': format_ref('code', f'{name}/v{version}'), 'new': version not in before}
        if action == 'update':
            return project.update_code(**given({'names': list, 'dry_run': bool}))
        if action == 'remove':
            fields = given({'name': str, 'version': int}, 'name', 'version')
            project.remove_code_version(**fields)
            return {'ref': format_ref('code', f"{fields['name']}/v{fields['version']}")}
        raise KeyError(f"No action {action!r}")

    @app.get('/api/trainers')
    async def trainers():
        return records.trainers(project)

    if STATIC.is_dir():
        app.mount('/', StaticFiles(directory=STATIC, html=True), name='static')
    return app
