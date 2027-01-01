# Experimenter & Trials

An `Experimenter` runs one cross-validation experiment: it builds the Pipeline's nodes fold by fold, then evaluates **Trials** — the candidate models — against those outputs.

## Creating one

```python
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

e = project.set_experimenter(
    'cv5', 'train',
    sp=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    sp_v=StratifiedShuffleSplit(n_splits=1, train_size=0.9, random_state=42),
    splitter_params={'y': 'target'},
    pipeline_version=p.build().version,
)
```

- `sp` — the outer splitter. Its held-out part is the *test* fold of each outer split.
- `sp_v` — the inner splitter, giving each outer fold a train/validation pair for things like early stopping. `None` means one inner fold with no validation set.
- `splitter_params` — maps a splitter keyword to a column, so `{'y': 'target'}` makes the split stratified on that column.
- `'train'` names the dataset in `project.datasets`; `data_version=` pins a version and defaults to the latest. `pipeline_version=` defaults to the latest published one. Any published version is adoptable; only a draft is refused.

The name is the identity: it is the directory under `exp/` and the key under which every fold outcome is filed in the `TrialStore`.

The folds are computed once, when the Experimenter is created, and stored with it: reopening gives the same ones. A splitter that shuffles without an integer `random_state` gives other folds each time it runs, so creating the Experimenter again would not reproduce them. Creating one with such a splitter warns.

!!! warning "A taken name raises by default"
    Constructing an Experimenter recomputes the splits and writes fresh state, so doing that over an existing one restarts it rather than resuming. `set_experimenter` therefore refuses a taken name unless told otherwise: `exist='skip'` returns the existing one (safe to re-run in a notebook cell), `exist='replace'` deletes it and starts over. An existing one can also be reached directly:

    ```python
    e = project.set_experimenter('cv5', 'train', ..., exist='skip')
    e = project.experimenters['cv5']
    ```

    It also opens from its path and a `DataStore`, without the project managing it. Running Trials there takes the `TrialStore` too:

    ```python
    from mllabs import Experimenter

    e = Experimenter.load_experimenter(project.exp_path('cv5'), project.datasets,
                                       trial_store=project.trials)
    ```

## Adopting a Pipeline

```python
e.set_pipeline(p.build())
e.pipeline_version
```

`set_pipeline` takes an already-built `Pipeline` object, not a version number. Moving from one version to another diffs them and deletes exactly the node files the change invalidated — see [State Model](../concepts/state-model.md). Trials are left alone.

The adopted Pipeline is saved into the run's own directory, so reopening restores it without a `Project`.

## Building nodes

```python
e.build()                       # everything, all folds
e.build(nodes=['scale', 'ohe'])
e.build(n_jobs=4, gpu_id_list=[0], logger=logger)
```

Already-built folds are skipped. `n_jobs` is capped at the actual number of jobs, and `rebuild=True` forces a redo.

## Trials

A Trial is one configuration to evaluate. It looks like a node — same `ProcessorSpec` — but lives outside the Pipeline.

```python
from mllabs import Trial, GridTrials, ListTrials

trial = Trial('lgb_base', 'lightgbm.LGBMClassifier',
              edges={'X': 'scale:(*) + ohe:(*)', 'y': '{target}'},
              method='predict',
              params={'n_estimators': 500, 'learning_rate': 0.05},
              tag=['baseline'])
```

`GridTrials` expands a grid — it only enumerates *content* (processor/method/adapter/params/edges/tag), not names:

```python
gen = GridTrials('lightgbm.LGBMClassifier',
                 edges={'X': 'scale:(*)', 'y': '{target}'},
                 method='predict',
                 params={'random_state': 42},
                 param_grid={'num_leaves': [31, 63], 'learning_rate': [0.05, 0.1]})
```

`ListTrials` is the other shape: an explicit list of combos, for a batch a grid can't express — a bake-off across model families, say, where `processor` itself differs per entry rather than one shared value varying over an axis:

```python
gen = ListTrials(
    [
        {'processor': 'lightgbm.LGBMClassifier', 'params': {'num_leaves': 31},
         'desc': 'lgbm baseline'},
        {'processor': 'catboost.CatBoostClassifier',
         'params': {'depth': 6, 'verbose': False}, 'desc': 'catboost tuned'},
    ],
    edges={'X': 'scale:(*)', 'y': '{target}'},
    params={'random_state': 42},
)
```

Nothing is required per entry — `processor`/`edges`/`method`/`adapter`/`params`/`tag` passed to `ListTrials` itself are the shared defaults every entry starts from. `processor`/`method`/`adapter`/`tag`/`desc` are wholesale (an entry that sets one replaces the shared default outright); `params`/`edges` merge key-by-key instead, so the entry above still gets `edges={'X': 'scale:(*)', 'y': '{target}'}` and `params={'num_leaves': 31, 'random_state': 42}` without repeating them. Neither generator names anything — see below.

## Registering

A Trial belongs to the project, so it is added there — separately from running it:

```python
project.set_trial(trial)               # 'lgb_base', or None if unchanged
project.make_trials('lgb', gen)        # names + registers every combo: 'lgb1', 'lgb2', …
```

Keep hand-written names clear of that `{prefix}{number}` form: a minted name does not look at what is registered, so one that matches replaces a Trial that has not run yet.

`make_trials` mints each name from `project.trials.next_name('lgb')` — assigned, never derived from a combo's position in the batch, so growing or shrinking it later never renames a sibling combo. That holds the same way for `ListTrials` as for `GridTrials`; neither generator has a naming concept of its own. Both `set_trial`/`make_trials` return only what was **added or changed**, so the return value is the work list for the next run. A definition identical to the stored one is not a change and comes back as `None` / omitted.

!!! warning "A Trial's name is its identity"
    `TrialStore` is project-wide and keyed by name, so a name is what history, results and every run's reference to it all hang on. Give a new configuration a new name.

    A name is made of lowercase letters, digits and `_`, starts with a letter and has 100 characters at most. The same holds for a Predictor, Experimenter, Trainer, Collector and dataset.

A name that already ran successfully somewhere is frozen — `set_trial` raises rather than redefine it. The history is keyed by name and the model of a Trial is not kept, so a redefinition would silently leave the old results describing a definition that never produced them. Change one by giving it a new name, or `project.remove_trial(name)` to give up the results with it.

### Deriving one Trial from another

To try a variation of a registered Trial, chain from it instead of restating the whole definition:

```python
project.chain_trial('lgb_base', params={'num_leaves': 63})        # name minted: 'lgb_base3'
project.chain_trial('lgb_base', 'lgb_wide', edges={'X': '+ extra:(*)'})
```

Fields not given are inherited. `params` merges over the source's, and `edges` combines per key with the same `+`/`-` rule as group inheritance, so `'+ extra:(*)'` appends to the source's `X`. Without a name, one is minted from `src_name`'s prefix by `next_name`. The new Trial records where it came from in `src_trial` (reference only), and registration goes through `set_trial`, so freezing and version stamping apply as usual. `pipeline_version=-1` keeps the source's version; the default stamps the latest.

### Trial groups

A group is a template for making Trials. A new Trial with `grp=` takes the group's settings when it is registered, and from then on they are its own:

```python
project.set_trial_grp('nn', processor='mllabs.nn.NNClassifier', method='predict_proba',
                      edges={'X': 'scale:(*)', 'y': '{target}'}, params={'epochs': 50})
project.set_trials([Trial(f'nn_s{s}', grp='nn', params={'random_state': s}) for s in (1, 2, 3, 4)])
```

What the Trial sets itself wins; `params` and `edges` combine per key as in a node group. `parent=` builds a group on another one. `GridTrials` and `ListTrials` take `grp=` too.

A group can be changed at any time, and Trials already made from it stay as they are. `set_trial_grp` replaces all of the group's settings, so repeat the ones to keep. Running an old `Trial('nn_s1', grp='nn')` line again after a change defines it with the new settings, which is refused if `nn_s1` already succeeded.

Afterwards the group is only a label on the Trial, so any Trial can join or leave without its values or results changing:

```python
project.add_to_trial_grp('nn', ['nn_old'])
project.remove_from_trial_grp(['nn_old'])
project.trials.list_trials(grp='nn')
```

In [`score()`](analysis.md#scoring-blends) a group's name stands for the average of its Trials, which is how to compare a model averaged over seeds. Since a group may hold Trials with different settings, keep one group for each average. Child groups are not included.

### Finding registered Trials

```python
project.trials.list_trials(processor='lightgbm.LGBMClassifier')
project.trials.list_trials(processor='project.model.Tree')         # your own code, every version
project.trials.list_trials(tag='baseline', pipeline_version=2)
project.trials.list_trials(src_trial='lgb_base')                   # what was chained from it
project.trials.list_trials(desc='wide')                            # substring match
```

Filters combine with AND and returns `Trial` objects. All are exact matches except `desc` (substring) and `tag` (membership in the Trial's tag list).

### The Pipeline version is part of the definition

`set_trial` stamps the latest published version onto a Trial that carries none, and a Trial runs only where that version is adopted:

```python
project.set_trial(trial)
trial.pipeline_version                 # 2 — filled in, on the object you still hold

project.set_trial(Trial('lgb_old', 'lightgbm.LGBMClassifier',
                        edges={'X': 'scale:(*)', 'y': '{target}'}, method='predict',
                        pipeline_version=1))   # author against an older one
```

An `exp()` whose Experimenter adopted a different version raises rather than run. Collected results are keyed by node name and fold with no version in them, so one name meaning two definitions would overwrite its own metrics with nothing to say which won. Adopt the version the Trial names, or give the new definition a new name.

The check applies only where a job would be created. A Trial whose folds are all already built passes quietly however far the pipeline has moved on — there is nothing left to file, and handing back a finished round has to stay a no-op. One with folds still to run is refused, since that is where new results would land beside old ones.

That also puts teeth on the freeze above: after the pipeline moves on, re-registering a name that already succeeded is a *changed* definition, so it raises instead of quietly re-pointing old results at a version that did not produce them.

## Running

`exp()` takes Trial names. Each one runs on every fold of the run — folds are not something the caller spells out.

```python
e.exp(names, n_jobs=2, logger=logger)
```

`gpu_id_list=[0]` hands out GPUs — see [GPU Settings](adapters.md#gpu-settings).

Folds already recorded `'built'` are dropped, so passing the same names again continues a partial run rather than repeating it.

!!! note "`set_trials()` returns what changed, not what to run"
    Its return value is an authoring diff — a Trial that was already registered and never ran comes back empty. To run a round, pass the names of that round and let `exp()` skip the folds that are done.

The store itself is not an argument: an Experimenter reached through a `Project` already holds it, and a standalone one takes it as `Experimenter(..., trial_store=...)`. An unregistered name raises `KeyError`. Every Collector registered on the run takes part unless `collectors=` narrows it by name — see [Collectors](collectors.md).

!!! note "A built fold is not re-run"
    A fold recorded as `'built'` is skipped silently, whatever the definition says now. To run it again:

    ```python
    e.remove_trial_result('lgb1')   # this run's results and its history
    ```

## Reading results

```python
e.get_status('scale')
e.error_nodes()                                   # this run's Pipeline nodes
project.error_trials(experimenter=e.name)         # its Trials
project.collect_errors(experimenter=e.name)       # its Collectors
project.get_collect_hist(e.name, status='empty')  # one run's collection log, as is

from IPython.display import Markdown, display
display(Markdown(e.get_node_info()))

project.trials.get_hist(experimenter=e.name)
```

The split follows the history: node errors are recorded in the run's own store, Trial errors in the project's `TrialStore`, so each is reported by whoever owns them. All three return a list of dicts, one per failed fold (`[]` when clean) — wrap it in `pd.DataFrame(...)` to read it. `get_collect_hist` is the unfiltered log behind `collect_errors` for one run, `'collected'` and `'empty'` rows included; see [CollectHist](collectors.md#collecthist-what-each-collector-did).

To clear out every Trial that failed:

```python
project.remove_error_trials(experimenter=e.name)  # names removed
```

Only the search is narrowed by `experimenter=`. Each Trial found is removed with `remove_trial` — definition, history and collected data in every run — so a Trial that errored here and succeeded elsewhere loses both.

To ask what is still owed a run:

```python
project.pending_trials(experimenter=e.name)       # errored, never run, or interrupted
project.mismatched_trials(e.name)                 # unfinished, but exp() would refuse them
```

The first list is exactly what `exp()` would run, so it can be passed straight in. The second names unfinished Trials that `exp()` refuses: those defined against a pipeline version this Experimenter has not adopted, and those whose finished folds are [no longer reproducible](#moving-to-another-version). A Trial with every fold built appears in neither, whatever its version.

Without `experimenter=`, `pending_trials()` returns only Trials that errored somewhere or never ran anywhere. A Trial is not meant to run in every Experimenter, so there is no single fold grid to judge an interruption against.

To pull data out at a fold:

```python
e.get_train_data({'X': 'scale:(*)'}, o_idx=0, i_idx=0)
e.get_valid_data({'X': 'scale:(*)'})
e.get_test_data({'y': '{target}'})
e.get_objs('scale', outer_idx=0, inner_idx=0)     # the fitted processor
```

To run something of your own on the same split, take the row numbers of a fold. `valid` is `None` when there is no inner split:

```python
split = e.get_split(o_idx=0, i_idx=0)             # {'train': ..., 'valid': ..., 'test': ...}
```

## Capturing native output

Progress bars and Python logging appear as usual; what escapes is output written by native libraries straight to file descriptors 1 and 2. `os_log()` redirects those to a file for the duration.

```python
with e.os_log():
    e.build(n_jobs=1)
    e.exp(names, n_jobs=4)

e.get_worker_logs()          # {'master': ..., 0: ..., 1: ...}
```

While the capture is open and `n_jobs > 1`, each worker gets its own log file too.

## Moving to another version

A Trial's results are a record. Moving the Experimenter to another pipeline or data version never deletes them and never runs the Trial again. What the move does is decide whether each Trial would still come out the same:

| State | `project.trials.reproducible(e.name)` | Meaning |
|---|---|---|
| not run | name absent | no fold has succeeded here |
| reproducible | `True` | nothing it reads has changed since it ran |
| not reproducible | `False` | a node or column it reads has changed since |

- The change goes one way. Restoring the old definition later does not make a Trial reproducible again.
- Each Experimenter has its own state for a Trial.
- `reproducible` means the same definitions and data. A model without a fixed seed can still score differently.
- Only reproducible Trials can be [recollected](collectors.md#filling-in-what-is-missing).
- `exp()` refuses to continue a partly finished Trial whose finished folds are no longer reproducible, so results from different conditions do not mix. Start it over with `remove_trial_result(name)`, or author it under a new name.

`leaderboard()` shows the state, and `project.status()` counts `trials_not_reproducible`. To see what a pipeline would affect before adopting it, use `e.stale_nodes(pipeline)` and `e.stale_trials(pipeline)`.

### A new data version

An Experimenter is bound to one version of its dataset. Adding a new version to `project.datasets` changes nothing for it until you move it. Data versions only move forward, to the latest:

```python
project.datasets.set('train', df.assign(new_feature=...))   # → 2

e.data_stale()                       # preview: {'splits': False, 'nodes': [...], 'trials': [...]}
project.update_data(dry_run=True)    # the same for every Experimenter
project.update_data()                # checks them all first, then moves them
project.update_data(trainers=True)   # Trainers too
```

What changes is judged from the per-column `since` the `DataStore` keeps — the old data is never loaded:

1. **Split inputs.** If the rows changed (`rows_since`), or a column named in `splitter_params` changed, the splits are recomputed, every node is reset and no Trial stays reproducible. Otherwise the existing split indices are kept as they are.
2. **Nodes.** A node whose DataSource segments resolve to different columns, or read a column whose `since` changed, is reset — along with everything downstream. A dtype selector on the DataSource (`*@numeric`) cannot be resolved from column names alone, so it counts as changed.
3. **Trials** that ran here, by the same rule, become not reproducible. So does a Trial reading a node the current Pipeline no longer has, since it cannot be checked.

History keeps the `data_version` it actually ran on — every row in `experiment_hist`, `node_hist` and `collect_hist` is stamped, and `get_hist(data_version=...)` filters by it.

The new data must satisfy the Pipeline's DataSource schema; if it does not, nothing changes.

## Related

- [Project & Pipeline](project-pipeline.md)
- [Collectors](collectors.md) — capturing what runs produce
- [Trainer & Predictors](trainer-predictors.md) — promoting a Trial to a trained model
- [State Model](../concepts/state-model.md)
