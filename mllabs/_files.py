import json
import re

FILE_NAME_RE = re.compile(r'^[^\s./\\()<>\[\]{}][^\s/\\()<>\[\]{}]*\Z')


def write_text(path, text):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(text.encode('utf-8'))
    tmp.replace(path)


def write_json(path, value, indent=1):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=indent))


def numbered(path, prefix='', suffix='', holding=None):
    if not path.is_dir():
        return []
    name = re.compile(re.escape(prefix) + r'([1-9][0-9]*)' + re.escape(suffix))
    found = ((name.fullmatch(p.name), p) for p in path.iterdir())
    return sorted(int(m[1]) for m, p in found if m and (holding is None or (p / holding).is_file()))
