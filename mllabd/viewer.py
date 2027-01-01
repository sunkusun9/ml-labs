import codecs
import csv
import json
import mimetypes
import re
from html import escape
from html.parser import HTMLParser

SHOWN_IMAGES = {'image/png', 'image/jpeg', 'image/gif', 'image/webp'}
TEXT_BYTES = 500_000
NOTEBOOK_BYTES = 30_000_000
OUTPUT_CHARS = 100_000
TABLE_ROWS = 30
TABLE_COLUMNS = 30

_ANSI_RE = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
_AROUND_TABLE = {'div', 'p', 'small', 'table', 'style', 'script'}
_TABLE_TAGS = {'table', 'thead', 'tbody', 'tfoot', 'tr', 'th', 'td'}


class _Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.around = [], []
        self.found, self.foreign = False, False
        self.depth, self.hidden = 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in ('style', 'script'):
            self.hidden += 1
        elif tag in _TABLE_TAGS and (self.depth or tag == 'table'):
            if tag == 'table':
                self._close_around()
                self.found = True
                self.depth += 1
            spans = ''.join(f' {k}="{v}"' for k, v in attrs
                            if k in ('colspan', 'rowspan') and v and v.isascii() and v.isdigit())
            self.parts.append(f'<{tag}{spans}>')
        elif self.depth:
            if tag == 'br':
                self.parts.append(' ')
        elif tag not in _AROUND_TABLE:
            self.foreign = True

    def handle_endtag(self, tag):
        if tag in ('style', 'script'):
            self.hidden = max(0, self.hidden - 1)
        elif self.depth and tag in _TABLE_TAGS:
            self.parts.append(f'</{tag}>')
            self.depth -= tag == 'table'

    def handle_data(self, data):
        if not self.hidden:
            (self.parts if self.depth else self.around).append(escape(data))

    def _close_around(self):
        text = ''.join(self.around).strip()
        self.around = []
        if text:
            self.parts.append(f'<p>{text}</p>')

    def close(self):
        super().close()
        self._close_around()


def _only_tables(html):
    parser = _Tables()
    parser.feed(html)
    parser.close()
    return ''.join(parser.parts) if parser.found and not parser.foreign else None


def _joined(source):
    return ''.join(source) if isinstance(source, list) else source


def _output_text(text, kind='text'):
    text = _ANSI_RE.sub('', text)
    return {'kind': kind, 'text': text[:OUTPUT_CHARS], 'cut': len(text) > OUTPUT_CHARS}


def _output(output):
    if output['output_type'] == 'stream':
        return _output_text(_joined(output['text']))
    if output['output_type'] == 'error':
        return _output_text('\n'.join(output['traceback']) or f"{output['ename']}: {output['evalue']}", 'error')
    data = output['data']
    for media in ('image/png', 'image/jpeg'):
        if media in data:
            return {'kind': 'image', 'src': f"data:{media};base64,{''.join(_joined(data[media]).split())}"}
    table = _only_tables(_joined(data['text/html'])) if 'text/html' in data else None
    if table is not None:
        return {'kind': 'table', 'html': table}
    if 'text/plain' in data:
        return _output_text(_joined(data['text/plain']))
    return _output_text(f"Not shown: {', '.join(data)}")


def _cell(cell, render):
    text = _joined(cell['source'])
    if cell['cell_type'] == 'markdown':
        for name, data in cell.get('attachments', {}).items():
            for media, content in data.items():
                text = text.replace(f'attachment:{name}', f'data:{media};base64,{_joined(content)}')
        return {'kind': 'markdown', 'html': render(text)}
    if cell['cell_type'] == 'code':
        return {'kind': 'code', 'text': text, 'count': cell.get('execution_count'),
                'outputs': [_output(o) for o in cell['outputs']]}
    return {'kind': 'raw', 'text': text}


def _notebook(path, render):
    notebook = json.loads(path.read_bytes())
    language = notebook.get('metadata', {}).get('kernelspec', {}).get('language', 'python')
    return {'kind': 'notebook', 'language': language, 'cells': [_cell(c, render) for c in notebook['cells']]}


def _table(text, suffix, rows, columns):
    shown, count, widest = [], 0, 0
    for row in csv.reader(text.splitlines(keepends=True), delimiter='\t' if suffix == '.tsv' else ','):
        if row:
            count += 1
            widest = max(widest, len(row))
            if count <= rows + 1:
                shown.append(row[:columns])
    return {'kind': 'table', 'rows': shown, 'n_rows': max(0, count - 1), 'n_columns': widest}


def view_file(path, render, rows=TABLE_ROWS, columns=TABLE_COLUMNS):
    size, suffix = path.stat().st_size, path.suffix.lower()
    shown = {'name': path.name, 'size': size, 'cut': False}
    if mimetypes.guess_type(path.name)[0] in SHOWN_IMAGES:
        return {**shown, 'kind': 'image'}
    if suffix == '.ipynb' and size <= NOTEBOOK_BYTES:
        try:
            return {**shown, **_notebook(path, render)}
        except (ValueError, KeyError, TypeError, AttributeError):
            pass

    with open(path, 'rb') as f:
        data = f.read(TEXT_BYTES)
    cut = size > len(data)
    try:
        text = codecs.getincrementaldecoder('utf-8-sig')().decode(data, final=not cut)
    except UnicodeDecodeError:
        return {**shown, 'kind': 'binary'}
    if '\0' in text:
        return {**shown, 'kind': 'binary'}
    if cut and '\n' in text:
        text = text[:text.rindex('\n') + 1]
    shown['cut'] = cut
    if suffix in ('.csv', '.tsv'):
        try:
            return {**shown, **_table(text, suffix, rows, columns)}
        except csv.Error:
            pass
    if suffix == '.md':
        return {**shown, 'kind': 'markdown', 'html': render(text)}
    return {**shown, 'kind': 'text', 'text': text}
