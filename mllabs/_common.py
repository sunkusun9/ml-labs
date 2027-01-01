"""Shared helpers between Experimenter and Trainer."""
import json
import os
import pickle as pkl
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

PIPELINE_FILE = 'pipeline.pkl'
_NAME_RE = re.compile(r'[a-z][a-z0-9_]{0,99}')


def check_name(name, kind):
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid {kind} name {name!r}: use lowercase letters, digits and "
            f"underscores, starting with a letter, 100 characters at most"
        )


def as_names(names):
    return [names] if isinstance(names, str) else list(names)


@contextmanager
def unchanged_on_error(definitions):
    before = [(d, {slot: getattr(d, slot) for slot in d.__slots__}) for d in definitions]
    try:
        yield
    except BaseException:
        for definition, values in before:
            for slot, value in values.items():
                setattr(definition, slot, value)
        raise


@contextmanager
def open_db(path):
    with closing(sqlite3.connect(str(path))) as conn, conn:
        yield conn


def _where(filters):
    given = {column: value for column, value in filters.items() if value is not None}
    sql = ' WHERE ' + ' AND '.join(f'{column} = ?' for column in given) if given else ''
    return sql, list(given.values())


def select_hist(db_path, table, order, **filters):
    where, params = _where(filters)
    with open_db(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"SELECT * FROM {table}{where} ORDER BY {', '.join(order)}", params).fetchall()
    return [{**dict(r), 'info': json.loads(r['info']) if r['info'] else None} for r in rows]


def delete_hist(db_path, table, **filters):
    where, params = _where(filters)
    with open_db(db_path) as conn:
        conn.execute(f"DELETE FROM {table}{where}", params)


def utc_now():
    """Current UTC time as an ISO-8601 string, seconds resolution.

    The one timestamp format shared by every history table that stamps when a
    row was written (``CollectHist.collect_date``, ``node_hist``/
    ``experiment_hist``'s ``recorded_at``) — so a row from one table reads the
    same as a row from another.
    """
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def save_pipeline(path, pipeline):
    """Write *pipeline* to ``{path}/pipeline.pkl``.

    A run keeps its own copy of the Pipeline it is working against, so that
    reopening it needs nothing but its directory — no Project to resolve a
    ``pipeline_version`` pointer into an object. The pointer
    is still recorded alongside, as provenance for which project version this
    copy came from.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / f'{PIPELINE_FILE}.tmp'
    with open(tmp, 'wb') as f:
        pkl.dump(pipeline, f)
    os.replace(tmp, path / PIPELINE_FILE)


def load_pipeline(path):
    """The Pipeline saved at ``{path}/pipeline.pkl``, or ``None`` if absent."""
    file = Path(path) / PIPELINE_FILE
    if not file.exists():
        return None
    with open(file, 'rb') as f:
        return pkl.load(f)


def require_built_pipeline(pipeline):
    """Raise unless *pipeline* is a built :class:`Pipeline`.

    Experimenter/Trainer deliberately take the snapshot rather than the
    builder, so that editing the builder afterwards cannot reach into a run
    already in progress.
    """
    from ._pipeline import Pipeline, PipelineBuilder

    if isinstance(pipeline, PipelineBuilder):
        raise TypeError(
            "Expected a built Pipeline but got a PipelineBuilder. "
            "Build it first, e.g. set_pipeline(p.build())."
        )
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected a Pipeline, got {type(pipeline).__name__}")


def require_published_pipeline(pipeline):
    """Raise unless *pipeline* is a stored version.

    The adoption gate, shared by Experimenter and Trainer. Any published
    version passes — the newest and the oldest answer "what did this run
    against" equally well, and nothing demotes one.

    What is refused is a draft. It carries no number, so a run that adopted it
    could not say what it ran against, and a Trial or Predictor could not be
    checked against it at all. A draft is for looking at a definition, not for
    running one.
    """
    from ._pipeline_store import PUBLISHED

    if pipeline.status != PUBLISHED:
        raise ValueError(
            "This Pipeline is a draft, so it carries no version and nothing "
            "that ran against it could name what that was. Publish it with "
            "build() on a builder that has a db (project.pipeline), or adopt "
            "a stored version with project.load_pipeline(version)."
        )


def resolve_common_status(statuses):
    """Collapse an iterable of per-fold node statuses into one value.

    Returns the common status if all agree, ``'inconsistent'`` if they
    differ, or ``None`` if the iterable is empty.
    """
    statuses = set(statuses)
    if not statuses:
        return None
    return statuses.pop() if len(statuses) == 1 else 'inconsistent'


def note_unused_gpu(jobs, gpu_id_list, logger):
    if not gpu_id_list or any(j.need_gpu for j in jobs):
        return
    n = len({j.name for j in jobs})
    logger.info(
        f"Note: GPU {', '.join(map(str, gpu_id_list))} was given, but nothing to run asks for one "
        f"({n} checked), so it all runs on the CPU. A model asks for it in its params: "
        f"device='cuda' for XGBoost and LightGBM, task_type='GPU' for CatBoost."
    )


def blend_weights(name, parts):
    if isinstance(parts, str):
        parts = [parts]
    if not isinstance(parts, dict):
        parts = list(parts)
        if len(set(parts)) != len(parts):
            raise ValueError(f"blend '{name}' names a prediction twice: {parts}")
        parts = dict.fromkeys(parts, 1.0)
    if not parts:
        raise ValueError(f"blend '{name}' is empty")
    if sum(parts.values()) <= 0:
        raise ValueError(f"blend '{name}': weights must add up to more than 0, got {parts}")
    return parts


def error_payload(info):
    """A history row's failure, flattened to ``type``/``message``/``traceback``.

    Shared by the node-side and Trial-side readers, which read different stores
    but record a failure the same way — under ``info['error']``. A row with no
    payload still answers, with ``None`` in every field, so the caller never has
    to check whether the key was there.

    Collection history is not one of these: ``CollectHist`` writes ``phase``
    beside the same three fields and writes them at the top level, so it is
    merged rather than dug out.
    """
    err = (info or {}).get('error', {})
    return {'type': err.get('type'),
            'message': err.get('message'),
            'traceback': err.get('traceback')}
