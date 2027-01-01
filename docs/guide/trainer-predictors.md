# Trainer & Predictors

Where an `Experimenter` compares candidates, a `Trainer` trains the ones you chose. What it trains are **Predictors**.

## Creating one

```python
from sklearn.model_selection import KFold

t = project.set_trainer('final', 'train', pipeline_version=pipeline.version)

t = project.set_trainer('cv5', 'train',
                        splitter=KFold(n_splits=5, shuffle=True, random_state=42),
                        splitter_params={'y': 'target'},
                        pipeline_version=pipeline.version)
```

No splitter means one fold over the whole dataset — the usual choice for a final model. With a splitter you get one fold per split, and `Inferencer` will average across them at serve time.

`pipeline_version=` defaults to the latest published version. Any published version is adoptable — an older one answers "what was this trained against" as well as the newest, and adopting one is how you train a Predictor promoted from a candidate evaluated on it. What `set_pipeline` refuses is a draft, and the default never hands it one.

Like an Experimenter, a Trainer owns its directory and reopens from it:

```python
from mllabs import Trainer

t = project.trainers['final']
t = Trainer.load_trainer(project.trainer_path('final'), project.datasets)   # a path and a DataStore
```

Reopening replays the **stored split indices** rather than recomputing them, so the folds are exactly the ones that were trained — which also lets a Trainer with no splitter reopen at all.

The dataset (`'train'`) is bound by name and version exactly as for an Experimenter. Moving to a new version follows the same rules — see [A new data version](experimenter-trials.md#a-new-data-version) — with two differences:

```python
t.data_stale()                       # {'splits': ..., 'nodes': [...], 'predictors': [...]}
project.update_data(trainers=True)
```

- A Predictor reached by the change goes back to `init`, not `retired`. Its definition is unchanged, so retraining it gives the same kind of model on the new data — unlike a Pipeline version switch, where the inputs themselves changed.
- If the split inputs changed, the stored split indices are recomputed and saved.

`project.update_data()` leaves Trainers alone unless asked (`trainers=True`), for the same reason `publish_pipeline` does.

## Predictors

Inside a project, promote evaluated Trials by name and train them:

```python
project.promote('final', ['lgb1', 'xgb1'], experimenter='cv5')   # registers, returns the names
project.train('final', n_jobs=2)                                 # trains whatever is unfinished
```

`promote` trains nothing. It checks every name first and registers none of them if one is refused:

- the Trial has folds not built on that Experimenter, so naming it as the source would be untrue
- the Trainer has adopted another pipeline version
- the Trainer already holds a retired Predictor of that name, or one trained from a different definition — clear it with `t.remove_predictor(name)`

Promoting the same definition again keeps what was trained. `project.train` captures native library output to `trainers/{name}/__worker_logs/`; pass `os_log=False` to leave it on the console. With `n_jobs > 1`, node workers write `worker_{i}.log` and Predictor workers `predictor_{i}.log`; `t.get_worker_logs()` returns them under `0, 1, ...` and `'predictor_0', 'predictor_1', ...`.

Without a project, build the Predictor yourself. It has the same execution definition as a Trial; what it adds is provenance:

```python
from mllabs import Predictor

pred = Predictor.from_trial(trial, experimenter=e.name)
pred.src_trial          # 'lgb1'
pred.src_experimenter   # 'cv5'
```

`from_trial` copies the definition verbatim and keeps the Trial's name unless you override it — and even then `src_trial` records the original. Keeping the name matters more than it looks: output columns are named after the node, so a Predictor named like its Trial produces columns that line up with what the experiment collected.

Verbatim includes `pipeline_version`, so a promoted Predictor requires the version its candidate was actually evaluated on, and `train()` refuses any other — training a newer pipeline against it would ship something that was never measured. Adopt that version in the Trainer, or re-run the experiment against the newer one. A Predictor declared directly carries no version and takes the Trainer's own, since the definition in front of it is what it is being written against.

Passing a bare `Trial` to `train()` raises `TypeError`. The promotion is deliberate, so the provenance is recorded rather than guessed.

You can also declare one directly:

```python
pred = Predictor('lgb_final', 'lightgbm.LGBMClassifier',
                 edges={'X': 'scale:(*)', 'y': '{target}'},
                 method='predict_proba',
                 params={'n_estimators': 500})
```

## Training

```python
t.train([pred], n_jobs=2, logger=logger)
```

`gpu_id_list=[0]` hands out GPUs — see [GPU Settings](adapters.md#gpu-settings).

`train()` runs the Pipeline nodes those Predictors read — in topological order — and then the Predictors themselves. Only what is not already built on disk runs, so calling it again after adding a Predictor trains just that one.

Registration is an **upsert**, so a second call is additive: previously trained Predictors keep their definitions and their files.

```python
other = Predictor.from_trial(project.trials.get_by_name('xgb1'), experimenter=e.name)

t.train([other])           # pred stays trained and registered
t.train()                  # resume whatever is registered
```

!!! note "A trained name keeps its definition"
    Passing a different definition under a name that is already trained raises `ValueError`, even if only some splits are trained. Give the new definition another name, or drop the trained model first with `t.reset_nodes(['lgb_final'])`. The same definition can be passed again: it is skipped, and the model stays.

The selection is derived, never stored:

```python
t.predictors            # read from PredictorStore on each access
t.predictor_names()
t.selected_nodes        # the Pipeline nodes those Predictors read
```

## Where a Predictor stands

Each one carries a status, and `train()` writes back what it left on disk:

| | |
|---|---|
| `init` | registered, with at least one split still to train |
| `trained` | every split built — this is what `to_inferencer()` can ship |
| `retired` | ended by a version switch its inputs did not survive. Terminal |
| `error` | at least one split failed. One bad fold is a bad Predictor |

```python
t.predictor_status('lgb_final')     # 'trained'
t.predictor_statuses()              # {name: status}
```

Three of the four could be read off disk, but `retired` could not: retiring drops the files and leaves the history rows standing, which is exactly what a reset leaves behind. Without the status recorded, a retired Predictor looks like one waiting to be trained, and `train()` would build it back into existence.

## Two stores, on purpose

| | |
|---|---|
| `trainers/{name}/` | Pipeline node files and their history |
| `trainers/{name}/__predictors/` | Predictor files, their history, and the definitions |

Separating them tells a node from a Predictor structurally rather than by which history table happened to record it. It is also forced: both are `NodeStore`s, and two in one directory would collide on the `__node_hist.db` filename.

## Checking on it

```python
t.get_status('scale')          # 'built' / 'error' / None / 'inconsistent'
t.get_node_error('lgb_final')  # {type, message, traceback, fold} or None
```

Both look in whichever of the two stores owns the name.

## Applying to new data

`process()` is a generator yielding one result per split:

```python
for split_output in t.process(test_df):
    ...

for split_output in t.process(test_df, v='1:'):   # drop the first output column
    ...
```

`v` is a [DSL string](edges-dsl.md) filtering the Predictor output columns. With several Predictors, their outputs are concatenated column-wise.

Only `X` is read, so the data needs no target columns.

## Exporting an Inferencer

```python
inf = t.to_inferencer(v='1:')
inf.save('inferencers/v1')
```

`to_inferencer()` copies the fitted processors out, so the result depends on nothing — no Trainer, no Experimenter, no Project, not even a Pipeline. Every selected node must be `built`, or it raises.

See [Inferencer](../serving/inferencer.md) for serving.

## Resetting, and retiring

Two things drop a Predictor's file, and they are not the same thing.

**Resetting** is asking for a rebuild:

```python
t.reset_nodes(['scale'])
```

Downstream nodes go with it, and so does any Predictor reading one of them. The Pipeline definition is untouched, so those Predictors would train to the same model as before — they go back to `init`, and the next `train()` makes them again.

**Retiring** is what a version switch does:

```python
t.set_pipeline(project.load_pipeline())     # the latest
```

Here the definitions really did change. A Predictor whose inputs are gone cannot be trained back to the model it held, so it is retired rather than reset: terminal, skipped by `train()`, and refused if you name it explicitly. Wanting the same specification again means registering it under another name, against the version that can serve it.

Ask before you commit to it:

```python
candidate = project.pipeline.draft()

t.stale_nodes(candidate)            # nodes that would be reset
t.retiring_predictors(candidate)    # Predictors that would end
```

Both run the traversal `set_pipeline` acts on, so a preview cannot disagree with the effect. Afterwards there is nothing left to ask — the files are gone, and the staleness went into deciding to delete them.

A Predictor that comes through the switch is **restamped** onto the adopted version: its file survived, which means the nodes it reads are defined identically in both versions, so it would train to the same model there. A retired one keeps naming the version it actually trained against, that being the only true thing left to say about it.

Retiring leaves the definition and the history standing, as the record of what was there. Clear them when you want to:

```python
t.remove_predictor('lgb_final')     # definition, files, history
t.purge_retired()                   # every retired one; returns the names
```

## Samplers

A sampler resamples the training data before each `fit()` — for class imbalance, typically. Set it as the `mllab_sampler` param, which `_node_processor` strips before the remaining params reach the estimator.

Because params reject live objects, give it as a reference spec — on a Predictor, a Trial or a node alike:

```python
Predictor('lgb_smote', 'lightgbm.LGBMClassifier',
          edges={'X': 'scale:(*)', 'y': '{target}'},
          method='predict_proba',
          params={
              'n_estimators': 300,
              'mllab_sampler': {
                  '__ref__': 'mllabs.sampler.ImbLearnSampler',
                  '__params__': {
                      'sampler': {'__ref__': 'imblearn.over_sampling.SMOTE',
                                  '__params__': {'random_state': 42}},
                  },
              },
          })
```

Nested `__ref__` specs resolve recursively, and none of it is instantiated until the processor is constructed.

With a `sample_weight` edge, use a sampler that only selects existing rows (e.g. `RandomUnderSampler`, `RandomOverSampler`), so each row keeps its weight. One that creates rows, like SMOTE, raises `ValueError`.

A custom sampler implements one method:

```python
from mllabs.sampler import Sampler

class MySampler(Sampler):
    def sample(self, fit_params):
        X, y = fit_params['X'], fit_params['y']
        # ... resample ...
        return {**fit_params, 'X': X_resampled, 'y': y_resampled}
```

It must be importable by its dotted path, since that is how the ref spec names it. The simplest way is to [keep it in the project](code.md).

## Related

- [Experimenter & Trials](experimenter-trials.md) — where Predictors come from
- [Collectors](collectors.md)
- [Inferencer](../serving/inferencer.md)
