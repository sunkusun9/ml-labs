import re

from .collector import CollectorStore

KINDS = ('trial', 'issue', 'data', 'pipeline', 'node', 'exp', 'trainer',
         'collector', 'predictor', 'file', 'probe', 'finding', 'section', 'artifact', 'code')

_CODE = (r'(?P<code>^[ ]{0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n.*?(?:^[ ]{0,3}(?P=fence)[`~]*[ \t]*$|\Z)'
         r'|(?<!`)(?P<tick>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=tick)(?!`))')
_NAME = r'[A-Za-z0-9_](?:[A-Za-z0-9_./\-]*[A-Za-z0-9_])?'
_REF = (r'(?<![A-Za-z0-9_@])@(?P<kind>[a-z]+):'
        r'(?:\{(?P<braced>[^{}\n]+)\}|(?P<plain>' + _NAME + r')|(?=\S))')

_REF_RE = re.compile(_REF)
_TEXT_RE = re.compile(_CODE + '|' + _REF, re.M | re.S)
_LINK_RE = re.compile(_CODE + r'|(?P<open>\]\()(?:files/)?(?P<link>[^\s()/]+)(?=[\s)])', re.M | re.S)
_VALUE_RE = re.compile(_CODE + r'|\{\{probe:(?P<value>[^{}\n]*)\}\}', re.M | re.S)
_VALUE_PATH_RE = re.compile(r'(?P<name>[^\s/]+)(?:/(?P<number>[1-9][0-9]*))?/(?P<key>.+)')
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


def find_refs(text, strict=True):
    refs = []
    for match in _TEXT_RE.finditer(text):
        if match['code'] is not None:
            continue
        try:
            ref = _parts(match)
        except ValueError:
            if strict:
                raise
            ref = (match['kind'], match['braced'] or match['plain'] or '')
        if ref not in refs:
            refs.append(ref)
    return refs


def replace_refs(text, fn):
    def sub(match):
        if match['code'] is not None:
            return match[0]
        return format_ref(*fn(*_parts(match)))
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
    if ref[0] == kind == 'probe':
        return ref[1].partition('/')[0] == target
    if ref[0] != kind or kind not in ('data', 'node', 'artifact', 'code'):
        return False
    return split_version(target)[1] is None and split_version(ref[1])[0] == target


class ProjectRefs:

    def __init__(self, project):
        self._project = project

    def pin(self, kind, target):
        if kind == 'data':
            name, version = split_version(target)
            return kind, f'{name}/v{self._project.datasets.resolve_version(name, version)}'
        if kind == 'code':
            name, version = split_version(target)
            version = self._project.code.latest(name) if version is None else version
            self._project.code.get(name, version)
            return kind, f'{name}/v{version}'
        if kind == 'node':
            name, version = split_version(target)
            pipeline = self._pipeline(version)
            if name not in pipeline.nodes:
                raise KeyError(
                    f"No node {name!r} in pipeline v{pipeline.version}. "
                    f"A node can be referenced once it is published."
                )
            return kind, f'{name}/v{pipeline.version}'
        if kind == 'probe':
            name, sep, number = target.partition('/')
            if sep and not re.fullmatch(r'[1-9][0-9]*', number):
                raise KeyError(f"No probe record {target!r}, expected 'name/number'")
            record = self._project.probes.get(name, int(number) if sep else None)
            return kind, f'{name}/{record.number}'
        if kind == 'artifact':
            id, version = split_version(target)
            if not re.fullmatch(r'[1-9][0-9]*', id):
                raise KeyError(f"No artifact {target!r}, expected 'id' or 'id/v1'")
            return kind, f'{id}/v{self._project.artifacts.get(int(id), version).version}'
        self._require(kind, target)
        return kind, target

    def resolve(self, ref):
        project = self._project
        kind, target = self.pin(*parse_ref(ref))
        name, version = split_version(target)
        if kind == 'trial':
            return project.trials.get_by_name(target)
        if kind == 'issue':
            return project.issues.get(int(target))
        if kind == 'finding':
            return project.findings.get(int(target))
        if kind == 'section':
            return project.content.read(target)
        if kind == 'artifact':
            return project.artifacts.get(int(name), version)
        if kind == 'data':
            return project.datasets.get(name, version)
        if kind == 'code':
            return project.code.get(name, version)
        if kind == 'pipeline':
            return project.load_pipeline(int(target[1:]))
        if kind == 'node':
            return project.load_pipeline(version).get_node_spec(name)
        if kind == 'exp':
            return project.experimenters[target]
        if kind == 'trainer':
            return project.trainers[target]
        owner, _, item = target.partition('/')
        if kind == 'collector':
            return project.get_collector(owner, item)
        if kind == 'predictor':
            return project.trainers[owner].predictor_defs.get_by_name(item)
        if kind == 'probe':
            return project.probes.get(owner, int(item))
        return project.issues.file(int(owner), item)

    def _pipeline(self, version=None):
        if version is not None and version not in self._versions():
            raise KeyError(f"No pipeline version {version}")
        return self._project.load_pipeline(version)

    def _versions(self):
        return [v['version'] for v in self._project.list_pipeline_versions()]

    def _require(self, kind, target):
        project = self._project
        owner, _, item = target.partition('/')
        if kind == 'trial':
            found = project.trials.get_by_name(target) is not None
        elif kind == 'issue':
            found = target.isdigit() and int(target) in project.issues
        elif kind == 'finding':
            found = target.isdigit() and int(target) in project.findings
        elif kind == 'section':
            found = any(r['name'] == target for r in project.content.toc())
        elif kind == 'pipeline':
            found = re.fullmatch(r'v\d+', target) and int(target[1:]) in self._versions()
        elif kind == 'exp':
            found = target in project.list_experimenters()
        elif kind == 'trainer':
            found = target in project.list_trainers()
        elif kind == 'collector':
            found = (owner in project.list_experimenters()
                     and item in CollectorStore(project.exp_path(owner) / 'collectors').names())
        elif kind == 'predictor':
            found = (owner in project.list_trainers()
                     and item in project._trainer_records(owner).predictor_names())
        else:
            found = (owner.isdigit() and int(owner) in project.issues
                     and item in project.issues.get(int(owner)).files)
        if not found:
            raise KeyError(f"Nothing in this project matches {format_ref(kind, target)}")
