import importlib
import json

import numpy as np


def as_plain(value):
    if type(value).__module__ == 'numpy' and getattr(value, 'shape', None) == ():
        value = value.item()
    try:
        plain = json.loads(json.dumps(value))
    except (TypeError, ValueError, RecursionError):
        return False, None
    return repr(plain) == repr(value), plain


def same_value(a, b):
    a, b = (v.item() if isinstance(v, np.generic) else v for v in (a, b))
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return len(a) == len(b) and all(k in b and same_value(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same_value, a, b))
    return a == b or (a != a and b != b)


def _obj_to_ref(obj):
    return f"{obj.__module__}.{obj.__qualname__}"


def _ref_to_obj(ref):
    module_path, _, attr = ref.rpartition('.')
    mod = importlib.import_module(module_path)
    return getattr(mod, attr)


def resolve_processor(processor):
    """Resolve a ``"module.ClassName"`` string reference to the actual class."""
    if isinstance(processor, str):
        return _ref_to_obj(processor)
    return processor


def _resolve_ref_dict(spec):
    """Instantiate a ``{'__ref__': 'mod.Cls', '__params__': {...}}`` spec.

    ``__params__`` must be a kwargs dict; its values are recursively resolved
    (so nested ``__ref__`` specs work).
    """
    cls = _ref_to_obj(spec['__ref__'])
    raw = spec.get('__params__', {})
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"__params__ for {spec['__ref__']!r} must be a kwargs dict, "
            f"got {type(raw).__name__}: {raw!r}"
        )
    return cls(**{k: resolve_ref_values(v) for k, v in raw.items()})


def resolve_ref_values(value):
    """Recursively resolve embedded reference specs.

    - ``{'__callable__': 'mod.fn'}`` → the referenced object itself, **not
      called** (use for a metric function, explainer class, etc.).
    - ``{'__ref__': 'mod.Cls', '__params__': {...}}`` → ``cls(**__params__)``.

    Plain dicts and lists are recursed into; scalars (including strings) are
    returned unchanged — so ordinary string params are never mistaken for
    references. Use this for processor/collector ``params`` values.
    """
    if isinstance(value, dict):
        if '__callable__' in value:
            return _ref_to_obj(value['__callable__'])
        if '__ref__' in value:
            return _resolve_ref_dict(value)
        return {k: resolve_ref_values(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(resolve_ref_values(v) for v in value)
    return value


def resolve_instance(spec):
    """Resolve a spec to an instance.

    Accepts:
      - ``"module.ClassName"`` string → instantiate with defaults
      - dict w/ ``__ref__`` → instantiate ``cls(**__params__)`` (``__params__``
        must be a kwargs dict; values recursively resolved)
      - anything else (instance / None) → returned as-is
    """
    if isinstance(spec, str):
        return _ref_to_obj(spec)()
    if isinstance(spec, dict) and '__ref__' in spec:
        return _resolve_ref_dict(spec)
    return spec


def serialize_value(v):
    """Reduce any Python value to a JSON-serializable form.

    Supported:
      - None, bool, int, float, str  → as-is
      - numpy integer/float          → int/float
      - list                         → list (elements recursed)
      - tuple                        → {"__type__": "tuple", "__items__": [...]}
      - dict                         → dict (values recursed), or
                                       {"__type__": "dict", "__items__": [[k, v], ...]}
                                       when a key is not a string
      - type (class)                 → {"__type__": "class",    "__ref__": "mod.Cls"}
      - importable callable          → {"__type__": "callable", "__ref__": "mod.fn"}
      - instance w/ get_params       → {"__type__": "instance", "__ref__": "...", "__params__": {...}}
      - instance w/ __dict__         → same, using __dict__
      - lambda / local function      → ValueError
    """
    if isinstance(v, np.generic):
        v = v.item()
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, tuple):
        return {"__type__": "tuple", "__items__": [serialize_value(x) for x in v]}
    if isinstance(v, list):
        return [serialize_value(x) for x in v]
    if isinstance(v, dict):
        if all(isinstance(k, str) for k in v) and '__type__' not in v:
            return {k: serialize_value(val) for k, val in v.items()}
        return {"__type__": "dict",
                "__items__": [[serialize_value(k), serialize_value(val)] for k, val in v.items()]}
    if isinstance(v, type):
        return {"__type__": "class", "__ref__": _obj_to_ref(v)}
    if callable(v):
        qualname = getattr(v, '__qualname__', '')
        if '<lambda>' in qualname or '<locals>' in qualname:
            raise ValueError(
                f"Cannot serialize lambda or local function: {v!r}. "
                "Use an importable function or class instead."
            )
        return {"__type__": "callable", "__ref__": _obj_to_ref(v)}
    if hasattr(v, '__class__'):
        ref = _obj_to_ref(type(v))
        if hasattr(v, 'get_params'):
            try:
                raw = v.get_params()
            except TypeError:
                raw = v.__dict__ if hasattr(v, '__dict__') else {}
        elif hasattr(v, '__dict__'):
            raw = v.__dict__
        else:
            raise ValueError(f"Cannot serialize {type(v)!r}: {v!r}")
        return {
            "__type__": "instance",
            "__ref__": ref,
            "__params__": {k: serialize_value(val) for k, val in raw.items()},
        }
    raise ValueError(f"Cannot serialize {type(v)!r}: {v!r}")


def deserialize_value(d):
    """Restore a value produced by serialize_value back to a Python object."""
    if d is None or isinstance(d, (bool, int, float, str)):
        return d
    if isinstance(d, list):
        return [deserialize_value(x) for x in d]
    if not isinstance(d, dict):
        return d
    typ = d.get("__type__")
    if typ is None:
        return {k: deserialize_value(v) for k, v in d.items()}
    if typ == "tuple":
        return tuple(deserialize_value(x) for x in d["__items__"])
    if typ == "dict":
        return {deserialize_value(k): deserialize_value(v) for k, v in d["__items__"]}
    if typ == "class":
        return _ref_to_obj(d["__ref__"])
    if typ == "callable":
        return _ref_to_obj(d["__ref__"])
    if typ == "instance":
        cls = _ref_to_obj(d["__ref__"])
        params = {k: deserialize_value(v) for k, v in d.get("__params__", {}).items()}
        return cls(**params)
    raise ValueError(f"Unknown __type__ marker: {typ!r}")


def serialize_to_json(v):
    """serialize_value → compact JSON string."""
    return json.dumps(serialize_value(v), ensure_ascii=False, separators=(',', ':'))


def deserialize_from_json(s):
    """Compact JSON string → deserialize_value."""
    if s is None:
        return None
    return deserialize_value(json.loads(s))
