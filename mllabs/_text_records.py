import json
import re

from ._refs import format_ref, parse_ref

TABLE_ROWS = 50

_HEAD_RE = re.compile(r'\A---\n(.*?)^---[ \t]*(?:\n|\Z)', re.S | re.M)


def parse_head(text):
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


def with_head(meta, body):
    head = '\n'.join(f'{k}: {json.dumps(v, ensure_ascii=False)}' for k, v in meta.items())
    return f'---\n{head}\n---\n\n{body}\n'


def one_line(value, what):
    if not isinstance(value, str) or not value.strip() or len(value.strip().splitlines()) > 1:
        raise ValueError(f"{what} has to be one line of text")
    return value.strip()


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
