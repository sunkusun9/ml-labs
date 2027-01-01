import re

from .collector import CollectorStore

FENCE = r'`{3,}(?=[^`\n]*$)|~{3,}'
_CODE = (r'(?P<code>^[ ]{0,3}(?P<fence>' + FENCE + r')[^\n]*\n.*?(?:(?P<closed>^[ ]{0,3}(?P=fence)[`~]*[ \t]*$)|\Z)'
         r'|(?<!`)(?P<tick>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=tick)(?!`))')
_NAME = r'[A-Za-z0-9_](?:[A-Za-z0-9_./\-]*[A-Za-z0-9_])?'
_REF = (r'(?<![A-Za-z0-9_@])@(?P<kind>[a-z]+):'
        r'(?:\{(?P<braced>[^{}\n]+)\}|(?P<plain>' + _NAME + r')|(?=\S))')

_REF_RE = re.compile(_REF)
_TEXT_RE = re.compile(_CODE + '|' + _REF, re.M | re.S)
_LINK_RE = re.compile(_CODE + r'|(?P<open>\]\()(?:files/)?(?P<link>[^\s()/]+)(?=[\s)])', re.M | re.S)
_VALUE_RE = re.compile(_CODE + r'|\{\{probe:(?P<value>[^{}\n]*)\}\}', re.M | re.S)
_VALUE_PATH_RE = re.compile(r'(?P<name>[^\s/]+)(?:/(?P<number>[1-9][0-9]*))?/(?P<key>.+)')
_NAME_REST_RE = re.compile(r'[A-Za-z0-9_./\-]*')
_NUMBER_RE = re.compile(r'[1-9][0-9]*')
_VERSION_RE = re.compile(r'^(?P<name>.+)/v(?P<version>\d+)$', re.S)


def _parts(match):
    kind = match['kind']
    if kind not in KINDS:
        raise ValueError(
            f"Unknown reference kind '@{kind}:'. Use one of "
            f"{', '.join('@' + k + ':' for k in KINDS)}, or put the text in backticks."
        )
    target = match['braced'] or match['plain']
    if not target:
        raise ValueError(
            f"'@{kind}:' has no readable name. Write a name that is not plain "
            f"ASCII letters, digits, '_', '.', '-' in braces: @{kind}:{{name}}"
        )
    return kind, target


def format_ref(kind, target):
    if not re.fullmatch(_NAME, target):
        target = '{' + target + '}'
    return f'@{kind}:{target}'


def parse_ref(ref):
    match = _REF_RE.fullmatch(ref) if isinstance(ref, str) else None
    if match is None:
        raise ValueError(f"Invalid reference {ref!r}: expected '@kind:name', e.g. '@trial:b16'")
    return _parts(match)


def is_ref(text):
    try:
        parse_ref(text)
    except ValueError:
        return False
    return True


def split_version(target):
    match = _VERSION_RE.match(target)
    if match is None:
        return target, None
    return match['name'], int(match['version'])


def has_open_code(text):
    return any(m['fence'] and m['closed'] is None for m in _TEXT_RE.finditer(text + '\n'))


def _as_written(match):
    return match['kind'], match['braced'] or match['plain'] or ''


def find_refs(text, strict=True):
    refs = []
    for match in _TEXT_RE.finditer(text):
        if match['code'] is not None:
            continue
        ref = _parts(match) if strict else _as_written(match)
        if ref not in refs:
            refs.append(ref)
    return refs


def replace_refs(text, fn, known=()):
    def sub(match):
        if match['code'] is not None or _as_written(match) in known:
            return match[0]
        kind, target = fn(*_parts(match))
        ref = format_ref(kind, target)
        if match['braced'] and _REF_RE.match(ref + _NAME_REST_RE.match(text, match.end())[0])[0] != ref:
            return f'@{kind}:{{{target}}}'
        return ref
    return _TEXT_RE.sub(sub, text)


def replace_links(text, fn):
    def sub(match):
        if match['code'] is not None:
            return match[0]
        return match['open'] + fn(match['link'], match[0][len(match['open']):])
    return _LINK_RE.sub(sub, text)


def replace_values(text, fn):
    def sub(match):
        if match['code'] is not None:
            return match[0]
        path = _VALUE_PATH_RE.fullmatch(match['value'].strip())
        if path is None:
            raise ValueError(f"{match[0]} has to name a value of a probe: "
                             f"{{{{probe:name/key}}}} or {{{{probe:name/number/key}}}}")
        before = text[text.rfind('\n', 0, match.start()) + 1:match.start()]
        after = text[match.end():].partition('\n')[0]
        name = path['name'] + (f"/{path['number']}" if path['number'] else '')
        return fn(match[0], name, path['key'], not (before + after).strip())
    return _VALUE_RE.sub(sub, text)


def ref_matches(ref, query):
    if ref == query:
        return True
    kind, target = query
    return ref[0] == kind and KINDS[kind].any_version(ref[1]) == target


class _Named:

    def pin(self, project, target):
        return target if self.has(project, target) else None

    def any_version(self, target):
        return None


class _Versioned:

    def pin(self, project, target):
        name, version = split_version(target)
        return f'{name}/v{self.version(project, name, version)}'

    def get(self, project, target):
        return self.load(project, *split_version(target))

    def any_version(self, target):
        return split_version(target)[0]


class _Trial(_Named):

    def has(self, project, target):
        return project.trials.get_by_name(target) is not None

    def get(self, project, target):
        return project.trials.get_by_name(target)


class _Issue(_Named):

    def has(self, project, target):
        return _NUMBER_RE.fullmatch(target) and int(target) in project.issues

    def get(self, project, target):
        return project.issues.get(int(target))


class _Finding(_Named):

    def has(self, project, target):
        return _NUMBER_RE.fullmatch(target) and int(target) in project.findings

    def get(self, project, target):
        return project.findings.get(int(target))


class _Section(_Named):

    def has(self, project, target):
        return any(r['name'] == target for r in project.content.toc())

    def get(self, project, target):
        return project.content.read(target)


class _File(_Named):

    def has(self, project, target):
        id, _, name = target.partition('/')
        return (_NUMBER_RE.fullmatch(id) and int(id) in project.issues
                and name in project.issues.get(int(id)).files)

    def get(self, project, target):
        id, _, name = target.partition('/')
        return project.issues.file(int(id), name)


class _Pipeline(_Named):

    def has(self, project, target):
        return re.fullmatch(r'v(0|[1-9][0-9]*)', target) and int(target[1:]) in _pipeline_versions(project)

    def get(self, project, target):
        return project.load_pipeline(int(target[1:]))


class _Experimenter(_Named):

    def has(self, project, target):
        return target in project.list_experimenters()

    def get(self, project, target):
        return project.experimenters[target]


class _Trainer(_Named):

    def has(self, project, target):
        return target in project.list_trainers()

    def get(self, project, target):
        return project.trainers[target]


class _Collector(_Named):

    def has(self, project, target):
        owner, _, name = target.partition('/')
        return (owner in project.list_experimenters()
                and name in CollectorStore(project.exp_path(owner) / 'collectors').names())

    def get(self, project, target):
        owner, _, name = target.partition('/')
        return project.get_collector(owner, name)


class _Predictor(_Named):

    def has(self, project, target):
        owner, _, name = target.partition('/')
        return (owner in project.list_trainers()
                and name in project._trainer_records(owner).predictor_names())

    def get(self, project, target):
        owner, _, name = target.partition('/')
        return project.trainers[owner].predictor_defs.get_by_name(name)


class _Data(_Versioned):

    def version(self, project, name, version):
        return project.datasets.resolve_version(name, version)

    def load(self, project, name, version):
        return project.datasets.get(name, version)


class _Code(_Versioned):

    def version(self, project, name, version):
        version = project.code.latest(name) if version is None else version
        project.code.get(name, version)
        return version

    def load(self, project, name, version):
        return project.code.get(name, version)


class _Node(_Versioned):

    def version(self, project, name, version):
        if version is not None and version not in _pipeline_versions(project):
            raise KeyError(f"No pipeline version {version}")
        pipeline = project.load_pipeline(version)
        if name not in pipeline.nodes:
            raise KeyError(
                f"No node {name!r} in pipeline v{pipeline.version}. "
                f"A node can be referenced once it is published."
            )
        return pipeline.version

    def load(self, project, name, version):
        return project.load_pipeline(version).get_node_spec(name)


class _Artifact(_Versioned):

    def version(self, project, name, version):
        if not _NUMBER_RE.fullmatch(name):
            raise KeyError(f"No artifact {name!r}, expected 'id' or 'id/v1'")
        return project.artifacts.get(int(name), version).version

    def load(self, project, name, version):
        return project.artifacts.get(int(name), version)


class _Probe:

    def pin(self, project, target):
        name, sep, number = target.partition('/')
        if sep and not _NUMBER_RE.fullmatch(number):
            raise KeyError(f"No probe record {target!r}, expected 'name/number'")
        return f'{name}/{project.probes.get(name, int(number) if sep else None).number}'

    def get(self, project, target):
        name, _, number = target.partition('/')
        return project.probes.get(name, int(number))

    def any_version(self, target):
        return target.partition('/')[0]


KINDS = {
    'trial': _Trial(), 'issue': _Issue(), 'data': _Data(), 'pipeline': _Pipeline(), 'node': _Node(),
    'exp': _Experimenter(), 'trainer': _Trainer(), 'collector': _Collector(), 'predictor': _Predictor(),
    'file': _File(), 'probe': _Probe(), 'finding': _Finding(), 'section': _Section(),
    'artifact': _Artifact(), 'code': _Code(),
}


def _pipeline_versions(project):
    return [v['version'] for v in project.list_pipeline_versions()]


class ProjectRefs:

    def __init__(self, project):
        self._project = project

    def pin(self, kind, target):
        pinned = KINDS[kind].pin(self._project, target)
        if pinned is None:
            raise KeyError(f"Nothing in this project matches {format_ref(kind, target)}")
        return kind, pinned

    def probe_done(self, name):
        name, _, number = name.partition('/')
        probes = self._project.probes
        return probes.get(name, int(number)) if number else probes._last_done(name)

    def resolve(self, ref):
        kind, target = self.pin(*parse_ref(ref))
        return KINDS[kind].get(self._project, target)
