# Project & Pipeline

## Creating a project

A `Project` is a directory. It hands out paths and owns what is shared across Experimenters and Trainers — the datasets, the pipeline, the Trial store, the cache.

```python
from mllabs import Project

project = Project('exp')               # created if missing
project.datasets.set('train', df)      # → 1
project.datasets.set('test', test_df)  # → 1
```

Everything else is reached from it:

```python
project.datasets                       # the DataStore — named, versioned datasets
project.pipeline                       # the PipelineBuilder — one per project
project.trials                         # the project-wide TrialStore
project.list_experimenters()           # names only
project.experimenters                  # the objects, opened on demand
```

Collectors are not among them — a registry belongs to the Experimenter that writes into it, as `e.collectors`. See [Collectors](collectors.md).

## Datasets

`project.datasets` is a `DataStore`: every dataset has a name and numbered versions, and an Experimenter, Trainer or Collector refers to one by name and version instead of holding a dataframe. That is what lets a run reopen from its own directory — it records `(name, version)` and reads the data back from the store.

```python
project.datasets.set('train', df)      # 1 — first version
project.datasets.set('train', df)      # 1 — identical data reuses the latest number
project.datasets.set('train', df2)     # 2 — anything differs: a new version

project.datasets.get('train')          # latest
project.datasets.get('train', 1)       # a specific version
project.datasets.versions('train')     # [{version, created_at, note, n_rows, rows_since}, ...]
project.datasets.diff('train', 1, 2)   # {'rows_changed', 'added', 'removed', 'changed'}
```

- Names match `^[a-z][a-z0-9_]*$`; versions start at 1 and are never reused.
- Comparison is by value. Rows are the same when the index (pandas) or row count matches; columns are compared by dtype, then values.
- Every column records `since` — the version its current values date from — and each version records `rows_since` for row identity. `diff` and `update_data()` (see [A new data version](experimenter-trials.md#a-new-data-version)) read these without loading old data.
- A bound version is never overwritten: `set` only adds versions, and a run keeps reading the one it is bound to.

Write down what a dataset holds and what its columns mean:

```python
project.datasets.describe('visits', 'One row per patient and visit',
                          columns={'score': 'Activity score, 0 is best'})
project.datasets.description('visits')          # 'One row per patient and visit'
project.datasets.column_descriptions('visits')  # {'score': 'Activity score, 0 is best'}
```

Descriptions belong to the name of the dataset, not to a version: they stay when the data changes, and writing one makes no new version. Only what you give changes, and an empty text removes a description. A column that no version of the dataset has is refused. mllabd shows them on the Datasets screen, and the [`mllabs` command](mllabd.md#the-mllabs-command) reads and writes them.

`project.data_bindings()` lists who uses which version — `{(kind, name): (dataset, version)}` for every Experimenter, Trainer and Collector, read from their metadata without opening them. `project.remove_data_version(name, version)` refuses a version that appears there, and the latest one (the next `set` compares against it); any other version can go.

**One pipeline per project.** What you actually want from several is to refer back to an earlier definition, and that is a version's job rather than a name's — so `pipeline/` holds one builder and its numbered versions.

## Adding and removing Experimenters and Trainers

```python
from sklearn.model_selection import StratifiedKFold

project.set_experimenter('cv5', 'train', sp=StratifiedKFold(5),
                         splitter_params={'y': 'target'})
project.set_trainer('final', 'train')

e = project.experimenters['cv5']       # reach an existing one
t = project.trainers['final']

project.remove_experimenter('cv5')     # deletes the directory
```

The second argument names the dataset, and is required. `data_version=` pins a version; omitted, the latest at creation. The dataset is fixed for the run's life — only its version can change later, with `project.update_data()`.

`set_*` defaults to strictly an addition: a taken name raises (`exist='error'`). Constructing an Experimenter splits the data afresh and resets its provenance, so doing that over an existing one is damage rather than a reopen — and an accessor that quietly created when the name was free would turn a typo into a second Experimenter instead of an error. Pass `exist='skip'` to get the existing one back untouched instead of raising, or `exist='replace'` to drop it and build fresh — unconditionally, since there is no cheap way to tell in advance that recomputing splits would have been a no-op.

Two different questions decide whether a name is free. `ProjectStore` says what this project *manages*; `ExperimenterStore.stored_at(path)` says whether the directory is *occupied*, possibly by something built outside the project. `exist='error'` refuses either way, with a message saying which; `exist='skip'` only has something to hand back for the first case (the second still raises — an occupied-but-unmanaged directory isn't "the same one" `skip` can return); `exist='replace'` clears either.

`remove_experimenter` also drops that name's rows from `experiment_hist`. The name is what keys them, so left behind they would attach to whatever is added under it next and `exp()` would skip folds it had never run. Trial *definitions* stay — those belong to the project.

The registries open only names they are not already holding, so what `set_*` returned is what comes back:

```python
e = project.set_experimenter('cv5', 'train')
project.experimenters['cv5'] is e      # True
```

`list_experimenters()` answers the cheaper question — which names exist — without opening anything.

### Using a project from two places

Two notebooks, or a notebook and a script, can have the same project open. Each Experimenter and Trainer is locked while an operation changes it, so a second one fails at once instead of mixing results:

```
LockedError: Experimenter 'cv5' is in use, so 'publish_pipeline' cannot start:
process 4312 is running 'exp' since 2026-12-26T11:06:41+00:00
```

Queries such as `status()` work during a run, and so does adding new Trials. The lock goes away when its process ends, even if it was killed.

An object you already hold follows changes made elsewhere when its next operation starts. Until then, values such as `e.pipeline_version` can be out of date; `project.status()` always reads the current ones.

## Where the project stands

```python
st = project.status()
pd.DataFrame(st['experimenters']).T    # one row per Experimenter
pd.DataFrame(st['trainers']).T
st['pipeline']                         # {'latest': 2, 'unpublished': True}
st['datasets']                         # {'train': 3, 'test': 1}
st['missing']                          # ['@exp:old'], if its folder was deleted by hand
```

A read, returned as plain dicts. Each Experimenter and Trainer reports its dataset and pipeline version next to the latest, and how many nodes are built, failed or pending. `unpublished` means the working copy has edits that no version holds yet; asking does not publish them. What is in `missing` is left out everywhere else; `remove_experimenter()` or `remove_trainer()` takes it out of the project.

An Experimenter counts every registered Trial in exactly one of:

| Key | Meaning |
|-----|---------|
| `trials_done` | every fold built |
| `trials_error` | unfinished, with a failed fold |
| `trials_partial` | some folds built, none failed |
| `trials_not_started` | never run here — Trials are project-wide, so this includes any not meant for this Experimenter |
| `trials_mismatched` | unfinished, and `exp()` would refuse it: defined against another pipeline version, or its finished folds are no longer reproducible |

`error`, `partial` and `not_started` together are what `pending_trials(name)` lists. Two counts are separate: `trials_not_reproducible` is how many of the done Trials are [no longer reproducible](experimenter-trials.md#moving-to-another-version), and `trials_uncollected` is how many `recollect(name)` would fill. A Trainer counts its Predictors by status: `trained`, `init`, `error`.

It reads the records of the project only and loads no dataset. mllabd and `mllabs ls trials` show the same states.

## Declaring the DataSource

The DataSource describes the raw input: a variable type per column, and which columns are targets.

```python
p = project.pipeline

p.set_datasource(
    {'age': 'numerical', 'income': 'numerical',
     'city': 'nominal', 'signup': 'datetime', 'target': 'binary'},
    targets=['target'],
)
```

Valid types are `numerical`, `ordinal`, `nominal`, `text`, `binary`, `datetime`.

The schema is what `check_data_compatibility()` verifies a dataset against, and a change to it is what can stale downstream nodes — but only the nodes that actually read the changed columns.

### Named column lists

Raw columns are listed one by one in `edges`. To avoid typing the same list again, store it under a name:

```python
project.set_vars('num', ['age', 'income'])
project.set_vars('cat', ['city'])

project.vars('num')                    # '{age, income}'
project.vars('num', 'cat')             # '{age, income, city}'
project.list_vars()                    # {'cat': ['city'], 'num': ['age', 'income']}

p.set_grp('num_block', method='transform', edges={'X': project.vars('num')})
```

`vars()` returns a plain string with every column written out, so changing a list later does not touch the nodes and Trials already defined with it. Once the schema is declared, `set_vars` refuses a column that is not in it.

## Nodes

```python
p.set_grp('prep', method='fit_transform')

p.set_node('scale', grp='prep',
           processor='sklearn.preprocessing.StandardScaler',
           edges={'X': '{age, income}'},
           desc='scale the numeric block')
```

Every node belongs to a [group](#groups), which has to exist first. Here it only supplies the `method`.

`processor` is a **string**, never a class object. Nothing is imported until the node runs — see [Pipeline](../concepts/pipeline.md) for why that matters. `edges` is a [DSL string](edges-dsl.md).

Nodes can read other nodes:

```python
p.set_node('ohe', grp='prep',
           processor='sklearn.preprocessing.OneHotEncoder',
           edges={'X': '{city}'},
           params={'sparse_output': False, 'handle_unknown': 'ignore'})

p.set_node('poly', grp='prep',
           processor='sklearn.preprocessing.PolynomialFeatures',
           edges={'X': 'scale:(*)'})
```

A node name is made of the letters A-Z and a-z, digits and `_`, and does not start with a digit, because edges refer to it as `name:(...)`. It cannot contain `__`, which separates the node name from the column in an output. Group names may also contain other characters, except `__` and any of `/ \ < > : " | ? *`.

## Groups

A group holds configuration several nodes share. Node values win over group values, and a group can have a parent.

```python
p.set_grp('pre', method='transform')
p.set_grp('pre_ft', method='fit_transform', edges={'y': '{target}'})

p.set_node('scale', grp='pre', processor='sklearn.preprocessing.StandardScaler',
           edges={'X': '{age, income}'})
p.set_node('tgt_city', grp='pre_ft', processor='sklearn.preprocessing.TargetEncoder',
           edges={'X': '{city}'})
```

Groups do not survive `build()` — the inheritance is resolved and the original group name is kept only as a display `label`.

!!! warning "`set_grp` writes every field you pass"
    With `exist='diff'` (the default), a detected change assigns **all** the given values, and the ones you omitted become `None`/`{}`. Restate what you want to keep:

    ```python
    p.set_grp('pre', method='transform', params={'with_std': False})
    ```

## `exist` — what happens when the name is taken

| Value | |
|---|---|
| `'diff'` | default for `set_grp`/`set_node`: update only if something differs |
| `'skip'` | leave the existing definition alone |
| `'error'` | raise |
| `'replace'` | overwrite unconditionally |

`desc` is updated even on the `'diff'` skip path, and it never triggers a rebuild.

## Parameters

`params` holds plain data — scalars, lists, dicts — or a reference spec. Live objects are rejected at definition time, and the error message shows the form to use instead. The same rule covers a Trial's `params`:

```python
from mllabs import Trial

Trial('cat', 'catboost.CatBoostClassifier',
      edges={'X': '{age, city}', 'y': '{target}'}, method='predict',
      params={
          'n_estimators': 1000,
          'cat_features': {'__ref__': 'mllabs.ColSelector',
                           '__params__': {'dsl_string': '*@categorical'}},
      })
```

Two spec forms are understood, both resolved only when the processor is constructed:

- `{"__ref__": "module.Class", "__params__": {...}}` — instantiate
- `{"__callable__": "module.func"}` — the function object itself, uncalled (metric functions, for instance)

Both work at any depth, inside lists, tuples and dicts too. Only `mllabs.ColSelector` has to be the value of a parameter itself. Everything else in `params` reaches the processor as you wrote it: a tuple stays a tuple, and `{0: 1, 1: 5}` keeps its integer keys. `1` and `1.0` are different values, so changing one to the other changes the definition.

Classes and functions of your own can be kept in the project, in versions: see [Your own code](code.md).

## Building a version

**Building publishes.** There is no separate publish step:

```python
pipeline = project.pipeline.build()
pipeline.version        # 1, then 2, then 3 …
pipeline.status         # 'published'
```

A version appears exactly when the definition changes. Build an unchanged builder and you get back the version it already has, not a duplicate of it — so every history row can name the definition it ran on, and there is no unnumbered snapshot to run against.

A project is created with **version 0**: the empty Pipeline, published. That is what "nothing has been built yet" *is* here, rather than an absence every caller has to handle — `load_pipeline()` always returns something, a Trainer can adopt it, and building an untouched builder gives back v0 because nothing was defined and so nothing changed.

| status | |
|---|---|
| `published` | stored under a number. Every version is one, and nothing is ever demoted |
| `draft` | a snapshot that was never stored — `version = None`. Cannot be adopted |

Being stored *is* what publishing means, so the `versions` table has no status column and a draft can never appear in it. The distinction exists at runtime only.

```python
project.list_pipeline_versions()
project.load_pipeline()          # the latest — a read, never a write
project.load_pipeline(1)         # a specific version
project.remove_pipeline_version(0)   # any but the latest
```

The latest is what an omitted version number resolves to, so it cannot be removed — deleting it would silently change what the next `set_experimenter` adopts. Removing an older one breaks nothing that ran against it: every Experimenter and Trainer keeps its own Pipeline copy. What is lost is what a provenance pointer refers to.

### Publishing and propagating

Building alone leaves everything else where it was, and the ordering that matters is easy to miss: `set_trial` stamps a Trial with the **latest published** version, adopting is what gives an Experimenter a version to compare against, and `exp()` refuses a stamp that is not the adopted one. Build without adopting and the Trials you author next carry a version nothing holds — which surfaces as a refusal at `exp()`, some distance from the omission.

`publish_pipeline()` is the pair, and reports what it cost:

```python
report = project.publish_pipeline()
report['version']            # 3
report['experimenters']      # {'phase2': ['scaler', 'tgt_delta']}   nodes dropped
report['trainers']           # {} — not touched by default
```

Building an unchanged definition returns the version it already has, so calling it out of habit costs nothing and moves nothing.

**Trainers stay out unless asked for.** The two sides do not pay the same price: an Experimenter loses node files the next `build()` makes again, while adopting on a Trainer *removes* every Predictor whose inputs changed, model and all. The report names them under `'removed'`. Work moves the other way round anyway — experiment, read the results, then promote into a Trainer.

```python
project.publish_pipeline(dry_run=True, trainers=True)   # price it first
project.publish_pipeline(trainers=True)                 # then commit
```

Leaving a Trainer behind strands nothing. It keeps its own Pipeline copy and its Predictors carry the version they trained against, so it goes on working where it is, and `train()` refuses a mismatch rather than quietly doing the wrong thing.

### Looking without publishing

`draft()` returns the same snapshot `build()` does, unregistered:

```python
snapshot = project.pipeline.draft()
snapshot.version, snapshot.status    # (None, 'draft')

project.stale_nodes()
# {'experimenters': {'phase2': ['scaler']}, 'trainers': {'final': ['scaler']}}
```

This is how a question stays a question — `stale_nodes()` and `publish_pipeline(dry_run=True)` both lean on it, so asking what an edit would cost is not what commits the edit. A draft cannot be adopted: without a number, nothing that ran against it could say what that was.

The two sides answer under separate keys because `exp/{name}` and `trainers/{name}` are separate namespaces — one name can exist in both. Pass `experimenter=` or `trainer=` to narrow to exactly one, and the other side comes back empty. Both report **nodes**, which understates a Trainer: for the Predictors too, use `publish_pipeline(dry_run=True, trainers=True)`.

`PipelineBuilder()` constructed without a path has nowhere to publish, so `build()` raises there; `draft()` is how you get the snapshot.

## Inspecting

```python
p.get_node_names(None)               # every node
p.get_node_names('tgt_.*')           # by regex
p.get_node_spec('scale')             # the resolved ProcessorSpec

from mllabs import compare_specs
compare_specs({n: p.get_node_spec(n) for n in ['scale', 'ohe']})  # common vs. differing, per processor

from IPython.display import Markdown, display
display(Markdown(p.desc_pipeline()))     # Mermaid diagram of the graph
display(Markdown(p.desc_node('scale')))  # one node and its neighbours
```

`desc_pipeline` and `desc_node` need the group hierarchy, so they are builder-only.

## Editing an existing pipeline

The builder is backed by SQLite and keeps no definitions of its own: every call reads the database, and every edit writes to it. `project.pipeline` in a fresh session returns what you last defined, and a node added from another process is there the next time you look or build. What `p.nodes` and `p.grps` return is the state at that moment, so read them again after an edit.

```python
p.rename_grp('pre', 'preprocess')
p.remove_node('poly')
p.copy_nodes(['scale', 'ohe'])       # into another builder
```

Editing the builder never disturbs an execution in progress: an Experimenter or Trainer holds the built Pipeline, and adopting a new version is an explicit `set_pipeline()` call — see [Experimenter & Trials](experimenter-trials.md).

## Related

- [edges DSL](edges-dsl.md)
- [Pipeline concepts](../concepts/pipeline.md)
- [State Model](../concepts/state-model.md) — what adopting a new version invalidates
