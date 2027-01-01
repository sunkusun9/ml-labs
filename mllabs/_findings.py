import re
from functools import partial
from pathlib import Path

from ._common import utc_now
from ._issues import _format, _parse_head, broken_refs, probe_value, replace_once
from ._lock import OperationLock
from ._refs import (ProjectRefs, find_refs, format_ref, parse_ref, ref_matches,
                    replace_refs, replace_values)

TENTATIVE = 'tentative'
CONFIRMED = 'confirmed'
OVERTURNED = 'overturned'
STATUSES = (TENTATIVE, CONFIRMED, OVERTURNED)
LOCK_WAIT = 10


class Finding:

    def __init__(self, path):
        path = Path(path)
        self.id = int(path.stem)
        self.meta, self.text = _parse_head(path.read_text(encoding='utf-8'))

    @property
    def conclusion(self):
        return str(self.meta.get('conclusion', ''))

    @property
    def status(self):
        return self.meta.get('status')

    @property
    def tags(self):
        return list(self.meta.get('tags') or [])

    @property
    def refs(self):
        return [format_ref(*r) for r in self._refs()]

    def _refs(self):
        return find_refs(self.conclusion + '\n\n' + self.text, strict=False)

    def _summary(self):
        return {'id': self.id, 'conclusion': self.conclusion, 'status': self.status,
                'tags': self.tags, 'updated': self.meta.get('updated')}

    def _repr_markdown_(self):
        tags = f" ({', '.join(self.tags)})" if self.tags else ''
        return f'# {self.id}. {self.conclusion}\n\n**{self.status}**{tags}\n\n{self.text}'

    def __repr__(self):
        return f"<Finding {self.id} {self.status} {self.conclusion!r}>"


def _tags(tags):
    if isinstance(tags, str) or not all(isinstance(t, str) and t.strip() and '\n' not in t for t in tags):
        raise ValueError("The tags of a finding are a list of words")
    return list(dict.fromkeys(t.strip() for t in tags))


class Findings:

    def __init__(self, project):
        self.path = project.path / 'findings'
        self._refs = ProjectRefs(project)
        self._lock = OperationLock(self.path)

    def _writing(self, id=None):
        if id is not None:
            self.get(id)
        self.path.mkdir(parents=True, exist_ok=True)
        return self._lock.hold('write', 'project.findings', wait=LOCK_WAIT)

    def add(self, conclusion, text='', tags=(), status=TENTATIVE):
        meta = {'conclusion': self._conclusion(conclusion), 'status': status, 'tags': _tags(tags)}
        text = self._text(text)
        self._check(meta, text)
        with self._writing():
            id = max(self._ids(), default=0) + 1
            self._save(id, {**meta, 'created': utc_now()}, text)
        return id

    def update(self, id, conclusion=None, text=None, tags=None, status=None):
        if conclusion is None and text is None and tags is None and status is None:
            raise ValueError("Nothing to update: give a conclusion, text, tags or status")
        with self._writing(id):
            finding = self.get(id)
            meta, written = dict(finding.meta), finding._refs()
            if conclusion is not None:
                meta['conclusion'] = self._conclusion(conclusion, written)
            if tags is not None:
                meta['tags'] = _tags(tags)
            if status is not None:
                if status == OVERTURNED != finding.status and text is None:
                    raise ValueError("Overturning a finding needs a text that says what showed it wrong")
                meta['status'] = status
            text = finding.text if text is None else self._text(text, written)
            self._check(meta, text)
            self._save(id, meta, text)

    def edit(self, id, old, new):
        with self._writing(id):
            finding = self.get(id)
            text = replace_once(finding.text, old, new, f'finding {id}')
            text = self._text(text, finding._refs())
            self._check(finding.meta, text)
            self._save(id, finding.meta, text)

    def get(self, id):
        if id not in self:
            raise KeyError(f"No finding {id}")
        return Finding(self.path / f'{id}.md')

    def list(self, status=None, tag=None, ref=None):
        if status is not None and status not in STATUSES:
            raise ValueError(f"Unknown status {status!r}, expected one of {STATUSES}")
        query = None if ref is None else parse_ref(ref)
        return [
            f._summary() for f in self
            if (status is None or f.status == status)
            and (tag is None or tag in f.tags)
            and (query is None or any(ref_matches(r, query) for r in f._refs()))
        ]

    def search(self, words):
        words = words.lower().split()
        if not words:
            raise ValueError("Searching needs a word")
        found = []
        for finding in self:
            lines = [finding.conclusion, ', '.join(finding.tags), *finding.text.splitlines()]
            whole = '\n'.join(lines).lower()
            if all(w in whole for w in words):
                found.append({**finding._summary(), 'lines': [
                    line.strip() for line in lines[2:] if any(w in line.lower() for w in words)]})
        return found

    def check(self):
        problems = []
        for finding in self:
            if finding.status not in STATUSES:
                problems.append({'id': finding.id, 'target': 'status',
                                 'problem': f'unknown status {finding.status!r}'})
            problems += [{'id': finding.id, **p} for p in broken_refs(self._refs, finding._refs())]
        return problems

    def _pin(self, text, written):
        return replace_refs(text.strip(), lambda kind, target: (
            (kind, target) if (kind, target) in written else self._refs.pin(kind, target)))

    def _conclusion(self, conclusion, written=()):
        if not isinstance(conclusion, str) or not conclusion.strip() or '\n' in conclusion.strip():
            raise ValueError("A finding needs a conclusion in one line")
        return self._pin(conclusion, written)

    def _text(self, text, written=()):
        if not isinstance(text, str):
            raise ValueError("The text of a finding has to be a string")
        return replace_values(self._pin(text, written), partial(probe_value, self._refs)).strip()

    @staticmethod
    def _check(meta, text):
        status = meta.get('status')
        if status not in STATUSES:
            raise ValueError(f"Unknown status {status!r}, expected one of {STATUSES}")
        if status != TENTATIVE and not find_refs(f"{meta['conclusion']}\n\n{text}", strict=False):
            raise ValueError(f"A {status} finding has to name its evidence, e.g. @probe:name or "
                             f"@trial:name. Without any it is {TENTATIVE!r}.")

    def _save(self, id, meta, text):
        tmp = self.path / f'{id}.md.tmp'
        tmp.write_text(_format({**meta, 'updated': utc_now()}, text), encoding='utf-8')
        tmp.replace(self.path / f'{id}.md')

    def _ids(self):
        if not self.path.is_dir():
            return []
        return sorted(int(p.stem) for p in self.path.iterdir()
                      if re.fullmatch(r'[1-9][0-9]*\.md', p.name) and p.is_file())

    def __contains__(self, id):
        return id in self._ids()

    def __len__(self):
        return len(self._ids())

    def __iter__(self):
        return (self.get(i) for i in self._ids())

    def __repr__(self):
        return f"<Findings {self.path}>"
