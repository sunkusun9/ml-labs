# Collectors

A Collector captures what happens while Trials run — metrics, model attributes, SHAP values, out-of-fold predictions, predictions on external data. Each one uses a `Connector` to decide which Trials it observes.

## The registry

Collectors are registered in a `Collectors` registry, which belongs to an Experimenter — `e.collectors`, stored under `{exp path}/collectors`. Registration builds the instance from its parts and **persists it immediately** — there is no `save()`.

```python
collectors = e.collectors

collectors.set_collector(
    'acc',
    'mllabs.collector.MetricCollector',
    {'__ref__': 'mllabs.Connector', '__params__': {'edges': {'y': '{target}'}}},
    params={'output_var': '-1:',
            'metric_func': {'__callable__': 'sklearn.metrics.accuracy_score'}},
)
```

The three positional arguments are the name, the Collector class (a `"module.ClassName"` string), and the Connector (a string or a ref spec). Everything else goes in `params`.

Constructing the registry *is* restoring it, and the Experimenter constructs one — reopening a run hands back everything registered on it before.

```python
collectors.names()
collectors.get_collector('acc')
'acc' in collectors
```

A registry belongs to one run on purpose. Everything a Collector writes is keyed by node name and nothing more — `MetricCollector`'s primary key is `(node, idx, inner_idx, split)`, and the file-based ones use `{path}/{node}...` — so the path is the only thing keeping two runs apart. Sharing one registry would have them overwrite each other on every Trial name they had in common, silently, and precisely when the results were worth comparing. Comparing across runs is a read over each run's own store.

!!! note "Registration writes through"
    `e.collectors` is bound to the run's directory, so `set_collector(...)` persists as it is called. A registry created without a path (`Collectors()`) is memory-only and keeps nothing.

### How they persist

A definition is stored as parts to reassemble, never as a pickled instance: a plain-text row (`name`, `collector`, `connector`, `path`, `data_version`) plus the constructor `params`, itself plain JSON in a `TEXT` column — the same validation and the same `{'__ref__': ..., '__params__': {...}}` spec forms a Pipeline node's `params` accepts. Loading calls the same builder `set_collector` does, so registering and restoring take one path.

A live object in `params` — a raw DataFrame for `ProcessCollector`'s `ext_data` — is rejected the same way a Pipeline node rejects a live processor. A Collector that reads a dataset names it instead: its class declares which param holds a dataset name (`data_param`), the version is pinned at registration in the `data_version` column (latest when omitted), and the registry reads it from the run's `DataStore` when assembling the instance (see [ProcessCollector](#processcollector) below). `data_version=` on a Collector that reads no dataset is an error. To move it to another version, re-register with `exist='replace'`.

`remove_collector(name)` — and so `exist='replace'` — drops the definition, its `CollectHist` rows and its storage directory, so a changed definition never sits on top of results it did not produce.

!!! warning "Collector classes must be importable at module level"
    A class defined inside a function cannot be resolved from its reference, and multi-worker runs pickle collectors out to workers. Your own class can be [kept in the project](code.md).

## Connector — what a Collector attaches to

All three criteria are optional; only the ones you set are checked, and they combine with AND.

```python
from mllabs import Connector

Connector()                                        # everything
Connector(node_query='lgb')                        # regex on the name
Connector(node_query=['lgb1', 'lgb2'])             # exact list
Connector(processor='lightgbm.LGBMClassifier')     # processor, as a string
Connector(edges={'y': '{target}'})                 # exact per-key edge match
```

`processor` is compared as a **plain string**, with no normalisation — pass the same form you gave `set_node`/`Trial`. [Code of the project](code.md) named without a version, such as `'project.model.Tree'`, matches every version of it. `edges` matches each named key exactly, not by containment.

## Running with Collectors

```python
e.exp(names)                                 # every Collector on this run
e.exp(names, collectors=['acc'])             # a subset, by name
e.exp(names, collectors=[])                  # collect nothing
```

`collectors=` takes **names** out of the run's own registry, the same way `processor` and `adapter` are string refs. An instance is rejected: a Collector this registry does not know has no place in this run to write to, and would quietly deposit its results outside it. An unregistered name raises `KeyError` — silently skipping would be indistinguishable from "collected nothing".

Outcomes always go to that run's `collectors.hist`, whichever selection a call makes. The history belongs to the run, not to one call's choice.

!!! note "Collectors only see Trials that actually run"
    Collection is a side effect of running a Trial. A fold already recorded `'built'` is skipped, so attaching a Collector *after* an experiment and re-running `exp()` collects nothing. Fill it in with `recollect`, below.

### Filling in what is missing

```python
project.uncollected_trials('cv5')                        # what is missing
project.recollect('cv5')                                 # fill all of it
project.recollect('cv5', collectors=['acc'], trials=['lgb1'], n_jobs=2)
```

`recollect` re-runs only the outer folds with a missing or failed collection, and attaches only the Collectors that lack them. Results other Collectors already hold are not touched, and neither is the Trial's execution history: if a re-run fails, the Trial stays built and the failure is recorded against the Collector, so it shows in `collect_errors()` and the next `recollect` tries again.

- An `'empty'` result is not retried, since the same configuration would most likely come back empty again. Re-register the Collector with `exist='replace'`, which clears its history.
- Folds that have not finished are left to `exp()`, which collects as it runs them.
- Only [reproducible](experimenter-trials.md#moving-to-another-version) Trials are filled in, whatever pipeline version they were defined against. If a node or column a Trial reads has changed since it ran, the new results would not belong with the old ones, so it is skipped, or refused if you name it.

!!! warning "The re-run is a new model"
    The model of a Trial is not kept, so it is fitted again. If that fit is not reproducible — no fixed seed, some GPU training — what is filled in comes from a different model than the results collected earlier.

## CollectHist — what each Collector did

`collectors.hist` holds one row per `(collector, node, outer_idx, inner_idx)`. There is no experimenter key — the hist sits in one run's registry, so which run a row came from is answered by where the db is, the same way `node_hist` needs no `run_name`.

```python
hist = collectors.hist

pd.DataFrame(hist.get_hist()).groupby(['collector_name', 'status']).size()

for row in hist.get_hist(status='error'):
    print(row['collector_name'], row['node_name'],
          row['info']['phase'], row['info']['type'], row['info']['message'])
```

| `status` | |
|---|---|
| `'collected'` | returned a result |
| `'empty'` | returned `None` without raising |
| `'error'` | raised; `info` carries `{phase, type, message, traceback}` |

From the project, `project.get_collect_hist(name, ...)` reads the same log for one Experimenter by name, with the same filters.

The `'empty'` case is the point of the split: a mis-set `output_var` and a crash both produced `None` before, and were indistinguishable. `phase` is one of `'output'`, `'ext'`, `'collect'`, `'push'`, or `'run'` when the model itself failed during a `recollect`.

The fold belongs in the key even though a Collector's own unit is the node: a failure happens in one fold, and which one is where the analysis starts.

For `exp()` this is a log, not a gate — nothing is skipped because of it. Only `recollect` reads it to decide what to run. A collector failing never interrupts the run. `exp()` and `recollect()` end with a warning that names the Collectors and Trials with `'error'` or `'empty'` outcomes.

---

## MetricCollector

Computes a metric against the ground truth for each fold.

```python
collectors.set_collector(
    'logloss', 'mllabs.collector.MetricCollector',
    {'__ref__': 'mllabs.Connector', '__params__': {'edges': {'y': '{target}'}}},
    params={'output_var': '-1:',
            'metric_func': {'__callable__': 'sklearn.metrics.log_loss'},
            'include_train': True},
)
```

`output_var` is a DSL string selecting the prediction columns from the output — `'-1:'` for the last column, `None` for all of them. Results go straight into a `metrics.db` as each inner fold finishes.

To pick a class by name, end the pattern with `$`: `'.*_1$'`, or `'.*_setosa$'` for one of several classes. Probability columns are named `{trial}__{target}_{class}` and a pattern only has to match the start of a name, so `'.*_1'` also matches every column of a Trial called `nn_128`.

```python
mc = collectors.get_collector('logloss')

mc.get_metric('lgb1')                     # per-fold Series
mc.get_metrics(['lgb1', 'lgb2'])          # DataFrame, columns (outer, inner, split)
```

The Collector only returns per-fold scores. Averages, spreads and rankings come from the analyzer — `project.analysis.metric('cv', 'logloss').leaderboard()`; see [Analysis](analysis.md).

### A target of the metric's own

The metric is scored against the Trial's `y` edge. When it needs something else, name it in `target`, an edges string like the ones in a Trial:

```python
collectors.set_collector(
    'c_index', 'mllabs.collector.MetricCollector', 'mllabs.Connector',
    params={'output_var': None,
            'metric_func': {'__callable__': 'project.survival.c_index'},
            'target': '{time, event}'},
)
```

The metric then gets a table with the columns `time` and `event`, and the model never sees them. One Collector can score Trials whose `y` differs, as long as its Connector has no `y` edge. A `target` that names an unknown column fails the Trial before it is fitted.

!!! note "New data that only changes the target"
    `project.update_data()` looks at what a Trial reads, not at a Collector's `target`. If a new data version changes only a column of the `target`, the stored scores stay, and new ones are added next to them. Register the Collector again with `exist='replace'` and call `recollect()`.

### ProbToLabel

Wraps a label-based metric so it can score `predict_proba` output. Probability columns follow sorted class order, the sklearn convention.

```python
params={'output_var': None,
        'metric_func': {'__ref__': 'mllabs.collector.ProbToLabel',
                        '__params__': {
                            'metric_func': {'__callable__': 'sklearn.metrics.f1_score'},
                            'var': '{target}',
                            'thresholds': [0.4, 0.5, 0.3]}}}
```

`var` is a DSL string naming the target. `thresholds` is `None` for argmax, a float for a binary threshold, or a per-class list — where the highest-probability class that clears its threshold wins, falling back to argmax when none do. The label classes are read from the Experimenter when the Collector attaches.

---

## StackingCollector

Collects out-of-fold predictions to stack on.

```python
collectors.set_collector(
    'stack', 'mllabs.collector.StackingCollector',
    {'__ref__': 'mllabs.Connector',
     '__params__': {'node_query': ['lgb1', 'xgb1'], 'edges': {'y': '{target}'}}},
    params={'output_var': '1:', 'method': 'mean'},
)
```

`get_dataset(include_target=True)` appends the target columns: those of the `target` param if you give one (`'target': '{time, event}'`), otherwise the Connector's `'y'` edge. Without either, the target is the Pipeline DataSource's declared `targets`; with neither, `get_dataset` raises unless you pass `include_target=False`.

```python
ds = collectors.get_collector('stack').get_dataset(e)
```

`get_dataset` takes the Experimenter, because index, target and fold count come from it at read time. What is stored on disk is the raw per-fold results, so aggregation stays a read-time decision rather than something baked in: how inner folds are combined can change the stacked features, and `method=` lets you compare without re-running.

```python
sc = collectors.get_collector('stack')
ds_mean = sc.get_dataset(e, method='mean')
ds_mode = sc.get_dataset(e, method='mode')   # same collection, other aggregation
```

`include_fold=True` adds a `fold` column with the outer fold of each row, for scoring fold by fold. `include_row=True` adds a `row` column with its position in the Experimenter's data, for matching it with other columns or with predictions made elsewhere.

```python
ds = sc.get_dataset(e, include_fold=True, include_row=True)
age = project.datasets.get('train', e.data_version)['age'].to_numpy()[ds['row'].to_numpy()]
```

Each outer fold is written to disk as soon as all of its inner folds have arrived, so `get_dataset` works once every outer fold is there, whether they ran in one `exp()` call or several. If a Trial fails on one inner fold, the next `exp()` re-runs that whole outer fold, so the inner folds that did finish are collected again.

!!! warning "A Collector attached after the run collects nothing"
    Folds already `'built'` are skipped, so a `StackingCollector` registered after `exp()` never sees them. Clear the fold history with `e.remove_trial_result(name)` and run them again.

For full out-of-fold coverage the outer splitter has to partition the data — a `KFold`, not a `ShuffleSplit`.

---

## ModelAttrCollector

Collects a model attribute per fold — feature importances, evaluation curves, whatever the adapter exposes in `result_objs`.

```python
collectors.set_collector(
    'importance', 'mllabs.collector.ModelAttrCollector',
    {'__ref__': 'mllabs.Connector',
     '__params__': {'processor': 'lightgbm.LGBMClassifier', 'edges': {'y': '{target}'}}},
    params={'result_key': 'feature_importances'},
)
```

The adapter is inferred from the Connector's processor. Common keys are `feature_importances`, `evals_result`, `coef`, and CatBoost's `feature_importances_pvc` / `feature_importances_interaction`.

```python
mac = collectors.get_collector('importance')

mac.get_attr('lgb1')                    # [[inner, ...], ...] per outer fold
mac.get_attr('lgb1', idx=0)
mac.get_attrs_agg('lgb1', agg_inner=True, agg_outer=True)   # Series
```

`agg_outer=True` needs `agg_inner=True`; `agg_inner=False` returns the un-aggregated frame. Aggregation only applies to mergeable results.

---

## SHAPCollector

```python
collectors.set_collector(
    'shap', 'mllabs.collector.SHAPCollector',
    {'__ref__': 'mllabs.Connector', '__params__': {'processor': 'lightgbm.LGBMClassifier'}},
    params={'data_filter': {'__ref__': 'mllabs.RandomFilter',
                            '__params__': {'n': 500, 'random_state': 0}}},
)
```

`explainer_cls` defaults to `shap.TreeExplainer`. SHAP values are computed on each fold's training rows; `data_filter` subsamples them first.

```python
sc = collectors.get_collector('shap')

sc.get_feature_importance('lgb1', idx=0)                    # per inner fold
sc.get_feature_importance_agg('lgb1', agg_inner='mean', agg_outer='mean')
```

Setting either aggregation to `None` keeps that axis — `agg_outer=None` gives a DataFrame, `agg_inner=None` a MultiIndex. Multiclass arrays `(n_samples, n_features, n_classes)` are averaged over the class axis first.

---

## OutputCollector

Saves raw outputs per fold.

```python
collectors.set_collector(
    'outputs', 'mllabs.collector.OutputCollector',
    {'__ref__': 'mllabs.Connector', '__params__': {}},
    params={'output_var': None},
)
```

```python
oc = collectors.get_collector('outputs')
oc.get_output('lgb1', 0, 0)
oc.get_outputs('lgb1')            # {(outer_idx, inner_idx): entry}
```

---

## ProcessCollector

Predicts on external data — a test set — using the same fitted upstream nodes the fold used.

```python
project.datasets.set('test', test_df)

collectors.set_collector(
    'test_preds', 'mllabs.collector.ProcessCollector',
    {'__ref__': 'mllabs.Connector', '__params__': {'node_query': 'lgb.*'}},
    params={'ext_data': 'test', 'output_var': None, 'method': 'mean'},
    data_version=None,          # latest at registration; pass a number to pin another
)
```

Inner-fold predictions are aggregated per outer fold when collected, outer folds when queried.

```python
pc = collectors.get_collector('test_preds')
pc.get_output(nodes=None, agg='mean')
pc.get_output(nodes=['lgb1'], agg='mean')
```

`ext_data` is a dataset name. The registry pins its version at registration and reads that version from the Experimenter's `DataStore` whenever it assembles the Collector, so a reopened run predicts on exactly the same test set. A version a Collector is pinned to shows up in `project.data_bindings()` and cannot be removed.

Only the Trial's `X` is read from this dataset, so it needs no target columns.

## Related

- [Experimenter & Trials](experimenter-trials.md)
- [edges DSL](edges-dsl.md) — `output_var` and Connector `edges` both use it
