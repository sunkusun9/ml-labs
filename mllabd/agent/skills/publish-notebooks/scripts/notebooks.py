import argparse
import base64
import json
import re
import subprocess
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REF = re.compile(r'(?<![\w@])@(?:trial|issue|data|pipeline|node|exp|trainer|collector|predictor|file|probe|finding|section|artifact|code):')


class Book:
    def __init__(self, project, out):
        self.project, self.out = Path(project).resolve(), Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self._sections = {}

    def section(self, name):
        if name not in self._sections:
            done = subprocess.run(['mllabs', 'content', 'read', name, '--json', '--project', str(self.project)],
                                  capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(done.stderr.strip())
            self._sections[name] = json.loads(done.stdout)
        return self._sections[name]

    def text(self, name, block, tables=True, only=None, sub=()):
        found = next((b for b in self.section(name)['blocks'] if b['block'] == block), None)
        if found is None or found['kind'] != 'text':
            raise ValueError(f'{name}[{block}] is not a text block')
        parts = found['text'].strip().split('\n\n')
        if only is not None:
            parts = [parts[i] for i in only]
        if not tables:
            parts = [p for p in parts if not p.startswith('|')]
        text = '\n\n'.join(parts)
        for old, new in sub:
            if text.count(old) != 1:
                raise ValueError(f'{name}[{block}]: {old!r} is there {text.count(old)} times')
            text = text.replace(old, new)
        return self.md(text)

    def heading(self, name, level=2):
        return self.md(f"{'#' * level} {self.section(name)['title']}")

    def md(self, text):
        if REF.search(text):
            raise ValueError(f'a reader of the notebook cannot open this reference: {text[REF.search(text).start():][:60]!r}')
        return new_markdown_cell(text.strip())

    def code(self, text):
        text = text.strip('\n')
        compile(text, 'cell', 'exec')
        return new_code_cell(text)

    def save(self, name, cells):
        nb = new_notebook(cells=cells, metadata={
            'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
            'language_info': {'name': 'python'}})
        for i, cell in enumerate(nb.cells):
            cell['id'] = f'{name.split("_")[0]}-{i:02d}'
        nbformat.validate(nb)
        nbformat.write(nb, self.out / f'{name}.ipynb')


def notebooks(folder, only=()):
    found = sorted(Path(folder).glob('[0-9]*_*.ipynb'), key=lambda p: int(p.stem.split('_')[0]))
    return [p for p in found if not only or p.stem.split('_')[0] in only]


def shrink(folder, rules):
    for pattern, new in rules:
        count = 0
        for path in notebooks(folder):
            nb = nbformat.read(path, 4)
            for cell in nb.cells:
                if cell.cell_type == 'code':
                    cell.source, n = re.subn(pattern, new, cell.source)
                    count += n
            nbformat.write(nb, path)
        print(f'{count} times: {pattern}')
        if not count:
            raise ValueError(f'nothing matches {pattern}')


def run(folder, only=()):
    from nbclient import NotebookClient

    for path in notebooks(folder, only):
        start, nb = time.time(), nbformat.read(path, 4)
        try:
            NotebookClient(nb, timeout=None, kernel_name='python3',
                           resources={'metadata': {'path': str(folder)}}).execute()
        finally:
            nbformat.write(nb, path)
        print(f'{path.stem}: {time.time() - start:.0f} s', flush=True)


def outputs(folder, only=(), figures=None, most=2000):
    for path in notebooks(folder, only):
        print(f'##### {path.stem}')
        for cell in nbformat.read(path, 4).cells:
            if cell.cell_type != 'code':
                continue
            if cell.execution_count is None:
                print(f'--- {cell.id}: not run')
            for i, out in enumerate(cell.outputs):
                data = out.get('data', {})
                if 'image/png' in data:
                    if figures:
                        Path(figures).mkdir(parents=True, exist_ok=True)
                        (Path(figures) / f'{cell.id}-{i}.png').write_bytes(base64.b64decode(data['image/png']))
                    print(f'--- {cell.id}: figure {cell.id}-{i}.png')
                elif out.output_type == 'error':
                    print(f'--- {cell.id}: ERROR {out.ename}: {out.evalue}')
                else:
                    text = out.get('text') or data.get('text/plain', '')
                    print(f'--- {cell.id} {out.get("name", "")}\n{text[:most]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('what', choices=['run', 'outputs'])
    parser.add_argument('folder')
    parser.add_argument('number', nargs='*', help='only these notebooks')
    parser.add_argument('--figures', help='folder to write the figures to')
    args = parser.parse_args()
    if args.what == 'run':
        run(args.folder, args.number)
    else:
        outputs(args.folder, args.number, args.figures)
