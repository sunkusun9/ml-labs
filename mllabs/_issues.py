import base64
import json
import mimetypes
import re
import shutil
import warnings
from functools import partial
from pathlib import Path

from ._common import utc_now
from ._lock import OperationLock
from ._refs import (ProjectRefs, find_refs, format_ref, parse_ref, ref_matches,
                    replace_links, replace_refs, replace_values)

OPEN = 'open'
CLOSED_STATUSES = ('supported', 'rejected', 'inconclusive')
STATUSES = (OPEN,) + CLOSED_STATUSES

LARGE_FILE = 10 * 1024 ** 2
LOCK_WAIT = 10
TABLE_ROWS = 50

_FILE_NAME_RE = re.compile(r'^[^\s./\\()<>\[\]{}][^\s/\\()<>\[\]{}]*$')
_HEAD_RE = re.compile(r'\A---\n(.*?)^---[ \t]*(?:\n|\Z)', re.S | re.M)


def _is_image(name):
    return (mimetypes.guess_type(name)[0] or '').startswith('image/')


def _parse_head(text):
    match = _HEAD_RE.match(text)
    if match is None:
        return {}, text
    meta = {}
    for line in match[1].splitlines():
        key, sep, value = line.partition(':')
        if not sep:
            continue
        value = value.strip()
        try:
            meta[key.strip()] = json.loads(value)
        except ValueError:
            meta[key.strip()] = value
    return meta, text[match.end():].strip('\n')


def _format(meta, body):
    head = '\n'.join(f'{k}: {json.dumps(v, ensure_ascii=False)}' for k, v in meta.items())
    return f'---\n{head}\n---\n\n{body}\n'


def _attachment_writer(name, value):
    if isinstance(value, (str, Path)):
        source = Path(value)
        if not source.is_file():
            raise FileNotFoundError(f"No file to attach at {source}")
        return lambda path: shutil.copyfile(source, path)
    if hasattr(value, 'savefig'):
        if not Path(name).suffix:
            raise ValueError(f"A figure needs an extension in its file name, got {name!r}")
        return lambda path: value.savefig(path, bbox_inches='tight')
    if hasattr(value, 'to_csv') or hasattr(value, 'write_csv'):
        if Path(name).suffix != '.csv':
            raise ValueError(f"A DataFrame is attached as CSV, so name it '*.csv', got {name!r}")
        return value.to_csv if hasattr(value, 'to_csv') else value.write_csv
    raise TypeError(
        f"Cannot attach {type(value).__name__} as {name!r}: give a file path, "
        f"a matplotlib figure or a DataFrame"
    )


def _cell(value):
    if isinstance(value, tuple):
        return ' / '.join(_cell(v) for v in value)
    if value is None:
        return ''
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float) and abs(value) < 1e6:
        value = f'{value:.6g}'
    return ' '.join(str(value).split()).replace('|', '\\|')


def _is_table(value):
    return hasattr(value, 'to_frame') or hasattr(value, 'iter_rows') or hasattr(value, 'itertuples')


def _markdown_table(value):
    if hasattr(value, 'to_frame'):
        value = value.to_frame()
    header = list(value.columns)
    if hasattr(value, 'iter_rows'):
        rows = list(value.iter_rows())
    else:
        index = value.index
        numbered = index.names == [None] and list(index) == list(range(len(index)))
        rows = list(value.itertuples(index=not numbered, name=None))
        if not numbered:
            header.insert(0, tuple(n for n in index.names if n is not None))
    lines = [header, ['---'] * len(header), *rows]
    return '\n'.join('| ' + ' | '.join(map(_cell, line)) + ' |' for line in lines)


def probe_value(refs, raw, name, key, alone):
    probe = refs.resolve(format_ref('probe', name))
    source = format_ref('probe', f'{probe.name}/{probe.number}')
    value = probe[key]
    if _is_table(value):
        if not alone:
            raise ValueError(f"{raw} is a table, so it needs a line of its own")
        if len(value) > TABLE_ROWS:
            raise ValueError(f"{raw} has {len(value)} rows, more than the {TABLE_ROWS} a text "
                             f"takes. Return a shorter table from the probe.")
        return f'\n{_markdown_table(value)}\n\nFrom {source}, `{key}`\n'
    if value is None or not isinstance(value, (str, int, float)):
        kind = probe._meta['values'][key]['kind']
        raise ValueError(f"{raw} is not a table or a single value"
                         + ('' if kind == 'plain' else f", it is a {kind}"))
    return f'{_cell(value)} ({source})'


def replace_once(text, old, new, where):
    if not isinstance(old, str) or not old or not isinstance(new, str):
        raise ValueError("Editing needs the text to replace and the text to put there")
    found = text.count(old)
    if found != 1:
        raise ValueError(f"The text to replace is found {found} times in {where}. "
                         + ("Give more of the text around it." if found else "Nothing was changed."))
    return text.replace(old, new)


def broken_refs(refs, found):
    problems = []
    for kind, target in found:
        ref = format_ref(kind, target)
        try:
            refs.pin(*parse_ref(ref))
        except (KeyError, ValueError) as e:
            problems.append({'target': ref, 'problem': str(e.args[0])})
    return problems


class Issue:

    def __init__(self, id, path):
        self.id = id
        self.path = Path(path)
        self.meta, self.text = _parse_head((self.path / 'issue.md').read_text(encoding='utf-8'))

    @property
    def title(self):
        return str(self.meta.get('title', ''))

    @property
    def status(self):
        return self.meta.get('status')

    @property
    def refs(self):
        return [format_ref(*r) for r in self._refs()]

    @property
    def files(self):
        path = self.path / 'files'
        return sorted(p.name for p in path.iterdir() if p.is_file()) if path.is_dir() else []

    def _refs(self):
        return find_refs(self.title + '\n\n' + self.text, strict=False)

    def _summary(self):
        return {'id': self.id, 'title': self.title, 'status': self.status,
                'created': self.meta.get('created'), 'closed': self.meta.get('closed')}

    def _repr_markdown_(self):
        files = self.files

        def embed(name, raw):
            if name not in files or not _is_image(name):
                return raw
            data = base64.b64encode((self.path / 'files' / name).read_bytes()).decode()
            return f'data:{mimetypes.guess_type(name)[0]};base64,{data}'

        return f'# #{self.id} {self.title}\n\n**{self.status}**\n\n' + replace_links(self.text, embed)

    def __repr__(self):
        return f"<Issue #{self.id} {self.status} {self.title!r}>"


class Issues:

    def __init__(self, project):
        self.path = project.path / 'issues'
        self._refs = ProjectRefs(project)
        self._lock = OperationLock(self.path)

    def _writing(self, id=None):
        if id is not None:
            self.get(id)
        self.path.mkdir(parents=True, exist_ok=True)
        return self._lock.hold('write', 'project.issues', wait=LOCK_WAIT)

    def add(self, title, body='', files=None):
        if not isinstance(title, str) or not title.strip() or '\n' in title:
            raise ValueError("An issue needs a one-line title")
        writers = self._writers(files)
        title = replace_refs(title.strip(), self._refs.pin)
        body = self._text(body, writers, [])
        with self._writing():
            id = max(self._ids(), default=0) + 1
            path = self.path / str(id)
            path.mkdir()
            try:
                self._write_files(path, writers)
                self._save(path, {'title': title, 'status': OPEN, 'created': utc_now()}, body)
            except BaseException:
                shutil.rmtree(path)
                raise
        return id

    def note(self, id, text, files=None):
        with self._writing(id):
            self._append(id, 'Note', text, files, {})

    def edit(self, id, old, new):
        with self._writing(id):
            issue = self.get(id)
            text = self._text(replace_once(issue.text, old, new, f'issue {id}'), {}, issue.files, id,
                              written=issue._refs())
            self._save(issue.path, issue.meta, text)

    def close(self, id, status, conclusion, files=None):
        if status not in CLOSED_STATUSES:
            raise ValueError(f"Close with one of {CLOSED_STATUSES}, got {status!r}")
        if not isinstance(conclusion, str) or not conclusion.strip():
            raise ValueError("Closing an issue requires a conclusion")
        with self._writing(id):
            issue = self.get(id)
            if issue.status != OPEN:
                raise ValueError(
                    f"Issue {id} is already closed as {issue.status!r}. Reopen it first.")
            self._append(id, f'Closed as {status}', conclusion, files,
                         {'status': status, 'closed': utc_now()})

    def reopen(self, id, reason, files=None):
        with self._writing(id):
            if self.get(id).status == OPEN:
                raise ValueError(f"Issue {id} is already open")
            self._append(id, 'Reopened', reason, files, {'status': OPEN, 'closed': None})

    def get(self, id):
        if id not in self:
            raise KeyError(f"No issue {id}")
        return Issue(id, self.path / str(id))

    def list(self, status=None, ref=None):
        if status is not None and status not in STATUSES:
            raise ValueError(f"Unknown status {status!r}, expected one of {STATUSES}")
        query = None if ref is None else parse_ref(ref)
        return [
            i._summary() for i in self
            if (status is None or i.status == status)
            and (query is None or any(ref_matches(r, query) for r in i._refs()))
        ]

    def file(self, id, name):
        if name not in self.get(id).files:
            raise KeyError(f"No file {name!r} in issue {id}")
        return self.path / str(id) / 'files' / name

    def check(self):
        problems = []
        for issue in self:
            if issue.status not in STATUSES:
                problems.append({'id': issue.id, 'target': 'status',
                                 'problem': f'unknown status {issue.status!r}'})
            problems += [{'id': issue.id, **p} for p in broken_refs(self._refs, issue._refs())]
            files = issue.files

            def missing(name, raw):
                if raw.startswith('files/') and name not in files:
                    problems.append({'id': issue.id, 'target': raw, 'problem': 'no such file'})
                return raw

            replace_links(issue.text, missing)
        return problems

    def _append(self, id, heading, text, files, meta):
        issue = self.get(id)
        if not isinstance(text, str) or not (text.strip() or files):
            raise ValueError("There is nothing to write")
        writers = self._writers(files)
        text = self._text(text, writers, issue.files, id)
        section = f'## {heading} ({utc_now()})\n\n{text}'
        body = f'{issue.text}\n\n{section}' if issue.text else section
        written = self._write_files(issue.path, writers)
        try:
            self._save(issue.path, {**issue.meta, **meta}, body)
        except BaseException:
            for path in written:
                path.unlink()
            raise

    @staticmethod
    def _writers(files):
        writers = {}
        for name, value in (files or {}).items():
            if not isinstance(name, str) or not _FILE_NAME_RE.match(name):
                raise ValueError(
                    f"Invalid file name {name!r}: no spaces, brackets or path "
                    f"separators, and no leading dot"
                )
            writers[name] = _attachment_writer(name, value)
        return writers

    def _text(self, text, writers, existing, id=None, written=()):
        taken = sorted(set(writers) & set(existing))
        if taken:
            raise ValueError(f"Issue {id} already has a file named {', '.join(taken)}")

        def pin(kind, target):
            if (kind, target) in written:
                return kind, target
            if kind == 'file' and id is not None and target in {f'{id}/{n}' for n in writers}:
                return kind, target
            return self._refs.pin(kind, target)

        used = set()

        def link(name, raw):
            if name not in writers and name not in existing:
                return raw
            used.add(name)
            return f'files/{name}'

        text = replace_links(replace_refs(text.strip(), pin), link)
        text = replace_values(text, partial(probe_value, self._refs)).strip()
        rest = [f"{'!' if _is_image(n) else ''}[{n}](files/{n})" for n in writers if n not in used]
        return '\n\n'.join(([text] if text else []) + rest)

    @staticmethod
    def _write_files(path, writers):
        written = []
        try:
            for name, write in writers.items():
                target = path / 'files' / name
                target.parent.mkdir(exist_ok=True)
                written.append(target)
                write(target)
                size = target.stat().st_size
                if size > LARGE_FILE:
                    warnings.warn(
                        f"{name} is {size / 1024 ** 2:.0f} MB, large for a file that may be "
                        f"committed. Data belongs in project.datasets, referenced with @data:",
                        stacklevel=4,
                    )
        except BaseException:
            for target in written:
                target.unlink(missing_ok=True)
            raise
        return written

    @staticmethod
    def _save(path, meta, body):
        meta = {k: v for k, v in meta.items() if v is not None}
        tmp = path / 'issue.md.tmp'
        tmp.write_text(_format(meta, body), encoding='utf-8')
        tmp.replace(path / 'issue.md')

    def _ids(self):
        if not self.path.is_dir():
            return []
        return sorted(int(p.name) for p in self.path.iterdir()
                      if re.fullmatch(r'[1-9][0-9]*', p.name) and (p / 'issue.md').is_file())

    def __contains__(self, id):
        return id in self._ids()

    def __len__(self):
        return len(self._ids())

    def __iter__(self):
        return (self.get(i) for i in self._ids())

    def __repr__(self):
        return f"<Issues {self.path}>"
