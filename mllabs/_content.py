import ast
import json
import re
from pathlib import Path

from ._issues import broken_refs, replace_once
from ._lock import OperationLock
from ._refs import ProjectRefs, find_refs, is_ref, replace_refs

TEXT = 'text'
CODE = 'code'
REF = 'ref'
LOCK_WAIT = 10

_NAME_RE = re.compile(r'[a-z][a-z0-9_]*')
_HEADING_RE = re.compile(r'(#+)[ \t]+\[([^\[\]]*)\][ \t]+(.*\S)[ \t]*')
_FENCE_RE =re.compile(r'( {0,3})(`{3,}(?=[^`]*$)|~{3,})(.*)')


class Block:

    def __init__(self, kind, text):
        self.kind = kind
        self.text = text

    @property
    def source(self):
        if self.kind != CODE:
            return self.text
        longest = max(map(len, re.findall('`{3,}', self.text)), default=2)
        fence = '`' * (longest + 1)
        return f'{fence}python\n{self.text}\n{fence}'

    def __eq__(self, other):
        return isinstance(other, Block) and (self.kind, self.text) == (other.kind, other.text)

    __hash__ = None

    def __str__(self):
        return self.source

    def __repr__(self):
        return f"<Block {self.kind}, {len(self.text.splitlines())} lines>"


def _closes(line, fence):
    return re.fullmatch(rf' {{0,3}}{fence[0]}{{{len(fence)},}}[ \t]*', line)


def parse_sections(source):
    sections, before, fence = [], [], None
    for line in source.replace('\r\n', '\n').split('\n'):
        heading = _HEADING_RE.fullmatch(line) if fence is None else None
        if heading:
            sections.append({'depth': len(heading[1]), 'name': heading[2].strip(), 'title': heading[3],
                             'lines': []})
            continue
        if fence is None:
            opened = _FENCE_RE.fullmatch(line)
            fence = opened[2] if opened else None
        elif _closes(line, fence):
            fence = None
        (sections[-1]['lines'] if sections else before).append(line)
    if not sections:
        raise ValueError("No sections to load. A section starts with a line such as '# [name] Title'.")
    if ''.join(before).strip():
        raise ValueError("There is text before the first section")
    depth = 0
    for section in sections:
        if section['depth'] > depth + 1:
            raise ValueError(f"Section {section['name']!r} has {section['depth']} '#', "
                             f"but the one before it allows at most {depth + 1}")
        depth = section['depth']
        summary, _, text = '\n'.join(section.pop('lines')).lstrip('\n').partition('\n')
        if not summary.startswith('>') or not summary[1:].strip():
            raise ValueError(f"Section {section['name']!r} has no summary. Write it right under the title, "
                             f"as '> what it says, in one line'.")
        section.update(summary=summary[1:].strip(), text=text)
    return sections


def parse_blocks(source):
    blocks, lines, fence, kind = [], [], None, TEXT

    def flush():
        text = '\n'.join(lines).strip('\n')
        if text.strip():
            blocks.append(Block(kind, text))
        lines.clear()

    for line in source.replace('\r\n', '\n').split('\n'):
        if fence is None:
            opened = _FENCE_RE.fullmatch(line)
            if opened:
                fence = opened[2]
                if fence[0] == '`' and not opened[1] and opened[3].strip() == 'python':
                    flush()
                    kind = CODE
                    continue
            elif is_ref(line.rstrip()):
                flush()
                blocks.append(Block(REF, line.rstrip()))
                continue
        elif _closes(line, fence):
            fence = None
            if kind == CODE:
                flush()
                kind = TEXT
                continue
        lines.append(line)
    if fence is not None:
        raise ValueError(f"A block opened with {fence}{'python' if kind == CODE else ''} is not closed")
    flush()
    return blocks


def _join(blocks):
    return '\n\n'.join(b.source for b in blocks)


def _syntax_problem(block):
    try:
        ast.parse(block.text)
    except SyntaxError as e:
        line = (block.text.splitlines()[e.lineno - 1:] or [''])[0].strip() if e.lineno else ''
        return f"{e.msg} (line {e.lineno}: {line})"
    except ValueError as e:
        return str(e)
    return None


def _changed(before, after):
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    end = 0
    while end < min(len(before), len(after)) - start and before[-1 - end] == after[-1 - end]:
        end += 1
    return list(range(start + 1, len(after) - end + 1))


def _line(value, what):
    if not isinstance(value, str) or not value.strip() or len(value.strip().splitlines()) > 1:
        raise ValueError(f"{what} has to be one line of text")
    return value.strip()


class Section:

    def __init__(self, name, number, title, summary, blocks):
        self.name = name
        self.number = number
        self.title = title
        self.summary = summary
        self.blocks = blocks

    @property
    def source(self):
        return _join(self.blocks)

    def _repr_markdown_(self):
        return f'# {self.number} {self.title}\n\n{self.source}'

    def __str__(self):
        head = f'{self.number} {self.name}: {self.title}\n{self.summary}'
        return '\n\n'.join([head] + [f'[{i}] {b.kind}\n{b.source}' for i, b in enumerate(self.blocks, 1)])

    def __repr__(self):
        return f"<Section {self.name} {self.title!r}, {len(self.blocks)} blocks>"


class Toc(list):

    def __repr__(self):
        return '\n'.join(
            f"{'  ' * (row['depth'] - 1)}{row['number']} {row['name']}: {row['title']} | {row['summary']} | "
            + (row['problem'] or ', '.join([f'{row[k]} {k}' for k in (TEXT, REF, CODE) if row[k]]
                                           + [f"{row['lines']} lines"]))
            for row in self) or 'No sections'


class Content:

    def __init__(self, project):
        path = project.path.resolve()
        self.path = path.with_name(path.name + '_content')
        self._refs = ProjectRefs(project)
        self._lock = OperationLock(project.path)

    @property
    def title(self):
        return self._load()['title']

    def toc(self, name=None, depth=None):
        if depth is not None and (type(depth) is not int or depth < 1):
            raise ValueError("The depth has to be 1 or more")
        rows = list(self._walk(self._load()['sections']))
        if name is not None:
            number = self._entry(rows, name)[1]
            rows = [r for r in rows if r[1] == number or r[1].startswith(number + '.')]
        top = min((r[2] for r in rows), default=1)
        return Toc(self._row(node, number, level) for node, number, level in rows
                   if depth is None or level < top + depth)

    def read(self, name, block=None):
        node, number, _ = self._entry(self._walk(self._load()['sections']), name)
        blocks = self._blocks(name)
        if block is not None:
            return blocks[self._index(name, blocks, block)]
        return Section(name, number, node['title'], node['summary'], blocks)

    def search(self, words):
        if not isinstance(words, str) or not words.split():
            raise ValueError("Searching needs a word")
        words = words.lower().split()
        found = []

        def look(node, block, text):
            if all(w in text.lower() for w in words):
                found.append({'name': node['name'], 'title': node['title'], 'block': block, 'lines': [
                    {'line': i, 'text': line.strip()} for i, line in enumerate(text.splitlines(), 1)
                    if any(w in line.lower() for w in words)]})

        for node, _, _ in self._walk(self._load()['sections']):
            look(node, None, f"{node['name']}\n{node['title']}\n{node['summary']}")
            for i, block in enumerate(self._blocks(node['name']), 1):
                look(node, i, block.text)
        return found

    def check(self):
        try:
            names = [node['name'] for node, _, _ in self._walk(self._load()['sections'])]
        except ValueError as e:
            return [{'name': None, 'block': None, 'problem': str(e)}]
        problems = []
        for name in names:
            try:
                blocks = self._blocks(name)
            except ValueError as e:
                problems.append({'name': name, 'block': None, 'problem': str(e)})
                continue
            for i, block in enumerate(blocks, 1):
                if block.kind == CODE:
                    wrong = [_syntax_problem(block)]
                else:
                    wrong = [f"{p['target']}: {p['problem']}"
                             for p in broken_refs(self._refs, find_refs(block.text, strict=False))]
                problems += [{'name': name, 'block': i, 'problem': w} for w in wrong if w]
        strays = {p.stem for p in self.path.glob('*.md')} - set(names) if self.path.is_dir() else ()
        return problems + [{'name': None, 'block': None,
                            'problem': f'{s}.md is not in the table of contents'} for s in sorted(strays)]

    def set_title(self, title):
        title = _line(title, "The title")
        with self._writing():
            self._save({**self._load(), 'title': title})

    def add(self, name, title, summary, text='', under=None, after=None, before=None):
        node = self._node(name, title, summary)
        blocks = self._parse(name, text, [])
        with self._writing():
            content = self._load()
            self._require_new(content, name)
            self._place(content, node, under, after, before)
            self._write(self._file(name), _join(blocks))
            self._save(content)
        return _changed([], blocks)

    def load(self, text):
        if not isinstance(text, str):
            raise ValueError("The text to load has to be a string")
        with self._writing():
            content = self._load()
            parents, texts = [], {}
            for section in parse_sections(text):
                name = section['name']
                node = self._node(name, section['title'], section['summary'])
                self._require_new(content, name)
                try:
                    texts[name] = _join(self._parse(name, section['text'], []))
                except (KeyError, ValueError) as e:
                    kind = KeyError if isinstance(e, KeyError) else ValueError
                    raise kind(f"Section {name!r}: {e.args[0]}") from None
                parents = parents[:section['depth'] - 1] + [name]
                self._place(content, node, parents[-2] if len(parents) > 1 else None, None, None)
            for name, source in texts.items():
                self._write(self._file(name), source)
            self._save(content)
        return list(texts)

    def update(self, name, title=None, summary=None):
        if title is None and summary is None:
            raise ValueError("Nothing to update: give a title or a summary")
        with self._writing():
            content = self._load()
            node = self._entry(self._walk(content['sections']), name)[0]
            if title is not None:
                node['title'] = _line(title, "The title of a section")
            if summary is not None:
                node['summary'] = _line(summary, "The summary of a section")
            self._save(content)

    def move(self, name, under=None, after=None, before=None):
        if under is None and after is None and before is None:
            raise ValueError("Say where to move it: under, after or before which section")
        with self._writing():
            content = self._load()
            node = self._entry(self._walk(content['sections']), name)[0]
            target = next(t for t in (under, after, before) if t is not None)
            if any(n['name'] == target for n, _, _ in self._walk([node])):
                raise ValueError(f"Section {name!r} cannot be moved to a place inside itself")
            siblings = self._siblings(content, name)
            siblings.remove(node)
            self._place(content, node, under, after, before)
            self._save(content)

    def remove(self, name):
        with self._writing():
            content = self._load()
            node = self._entry(self._walk(content['sections']), name)[0]
            if node.get('sections'):
                inner = ', '.join(n['name'] for n in node['sections'])
                raise ValueError(f"Section {name!r} has sections under it: {inner}. Move or remove them first.")
            self._siblings(content, name).remove(node)
            self._save(content)
            self._file(name).unlink(missing_ok=True)

    def write(self, name, text):
        return self._rewrite(name, lambda blocks: self._given(text))

    def edit(self, name, old, new):
        return self._rewrite(name, lambda blocks: replace_once(_join(blocks), old, new, f'section {name!r}'))

    def replace(self, name, block, text):
        def put(blocks):
            i = self._index(name, blocks, block)
            given = self._given(text)
            if blocks[i].kind == CODE and all(b.kind != CODE for b in parse_blocks(given)):
                raise ValueError(f"Block {block} of {name!r} is code, so the new text needs a ```python block. "
                                 f"Use drop to take the code out.")
            return self._with(blocks[:i], given, blocks[i + 1:])
        return self._rewrite(name, put)

    def insert(self, name, text, after=None):
        def put(blocks):
            i = len(blocks) if after is None else 0 if after == 0 else self._index(name, blocks, after) + 1
            return self._with(blocks[:i], self._given(text), blocks[i:])
        return self._rewrite(name, put)

    def drop(self, name, block):
        def put(blocks):
            i = self._index(name, blocks, block)
            return _join(blocks[:i] + blocks[i + 1:])
        return self._rewrite(name, put)

    @staticmethod
    def _node(name, title, summary):
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid section name {name!r}: use lowercase letters, digits and '_', "
                             f"starting with a letter")
        return {'name': name, 'title': _line(title, "The title of a section"),
                'summary': _line(summary, "The summary of a section")}

    def _require_new(self, content, name):
        if any(n['name'] == name for n, _, _ in self._walk(content['sections'])):
            raise ValueError(f"There is already a section {name!r}")
        if self._file(name).exists():
            raise ValueError(f"{self._file(name)} exists but is not in the table of contents. "
                             f"Add it to content.json by hand, or remove it.")

    @staticmethod
    def _with(before, text, after):
        return '\n\n'.join(part for part in (_join(before), text, _join(after)) if part)

    @staticmethod
    def _given(text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("There is nothing to write")
        parse_blocks(text)
        return text.strip('\n')

    def _rewrite(self, name, make):
        with self._writing():
            self._entry(self._walk(self._load()['sections']), name)
            before = self._blocks(name)
            after = self._parse(name, make(before), before)
            if after != before:
                self._write(self._file(name), _join(after))
            return _changed(before, after)

    def _parse(self, name, text, before):
        if not isinstance(text, str):
            raise ValueError("The text of a section has to be a string")
        blocks = parse_blocks(text)
        known = [r for b in before if b.kind != CODE for r in find_refs(b.text, strict=False)]
        for i, block in enumerate(blocks, 1):
            if block.kind != CODE:
                block.text = replace_refs(block.text, lambda kind, target: (
                    (kind, target) if (kind, target) in known else self._refs.pin(kind, target)))
            elif block not in before:
                problem = _syntax_problem(block)
                if problem:
                    raise ValueError(f"Block {i} of {name!r} is not valid Python: {problem}")
        return blocks

    @staticmethod
    def _index(name, blocks, block):
        if type(block) is not int or not 1 <= block <= len(blocks):
            raise KeyError(f"No block {block} in section {name!r}, it has {len(blocks)}")
        return block - 1

    def _blocks(self, name):
        path = self._file(name)
        if not path.is_file():
            raise ValueError(f"The file of section {name!r} is gone: {path}")
        try:
            return parse_blocks(path.read_text(encoding='utf-8'))
        except ValueError as e:
            raise ValueError(f"{path.name}: {e}") from None

    def _row(self, node, number, depth):
        row = {'name': node['name'], 'number': number, 'depth': depth, 'title': node['title'],
               'summary': node['summary'], 'text': None, 'ref': None, 'code': None, 'lines': None,
               'problem': None}
        try:
            blocks = self._blocks(node['name'])
        except ValueError as e:
            return {**row, 'problem': str(e)}
        sizes = {kind: sum(b.kind == kind for b in blocks) for kind in (TEXT, REF, CODE)}
        return {**row, **sizes, 'lines': len(_join(blocks).splitlines())}

    def _walk(self, sections, prefix='', depth=1):
        for i, node in enumerate(sections, 1):
            yield node, f'{prefix}{i}', depth
            yield from self._walk(node.get('sections', ()), f'{prefix}{i}.', depth + 1)

    @staticmethod
    def _entry(rows, name):
        for row in rows:
            if row[0]['name'] == name:
                return row
        raise KeyError(f"No section {name!r}")

    def _siblings(self, content, name):
        for siblings in [content['sections']] + [
                n['sections'] for n, _, _ in self._walk(content['sections']) if 'sections' in n]:
            if any(n['name'] == name for n in siblings):
                return siblings
        raise KeyError(f"No section {name!r}")

    def _place(self, content, node, under, after, before):
        if sum(t is not None for t in (under, after, before)) > 1:
            raise ValueError("Give only one of under, after and before")
        if under is not None:
            self._entry(self._walk(content['sections']), under)[0].setdefault('sections', []).append(node)
        elif after is None and before is None:
            content['sections'].append(node)
        else:
            target = before if after is None else after
            siblings = self._siblings(content, target)
            i = [n['name'] for n in siblings].index(target)
            siblings.insert(i + (after is not None), node)

    def _writing(self):
        return self._lock.hold('write', 'project.content', wait=LOCK_WAIT)

    def _file(self, name):
        return self.path / f'{name}.md'

    def _load(self):
        path = self.path / 'content.json'
        if not path.is_file():
            return {'title': '', 'sections': []}
        try:
            content = json.loads(path.read_text(encoding='utf-8'))
            content = {'title': '', 'sections': [], **content}
            nodes = [n for n, _, _ in self._walk(content['sections'])]
            names = [n['name'] for n in nodes]
            for node in nodes:
                node.setdefault('title', node['name'])
                node.setdefault('summary', '')
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            raise ValueError(f"Cannot read {path}: {type(e).__name__}: {e}") from None
        wrong = [n for n in names if not isinstance(n, str) or not _NAME_RE.fullmatch(n)]
        wrong += [n for n in names if names.count(n) > 1]
        if wrong:
            raise ValueError(f"Cannot use {path}: section name {wrong[0]!r} is invalid or there twice")
        return content

    def _save(self, content):
        for node, _, _ in self._walk(content['sections']):
            if not node.get('sections'):
                node.pop('sections', None)
        self._write(self.path / 'content.json', json.dumps(content, ensure_ascii=False, indent=2))

    def _write(self, path, text):
        self.path.mkdir(exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(text + '\n' if text else '', encoding='utf-8')
        tmp.replace(path)

    def __contains__(self, name):
        return any(n['name'] == name for n, _, _ in self._walk(self._load()['sections']))

    def __len__(self):
        return sum(1 for _ in self._walk(self._load()['sections']))

    def __repr__(self):
        return f"<Content {self.path}>"
