# Serving Guide (Inferencer)

`Inferencer` packages the fitted processors from a cross-validation `Trainer` into a single, self-contained object for deployment. It has no dependency on `Experimenter` or `Trainer` at serve time.

## Exporting from Trainer

After `train()` completes, call `to_inferencer()` to extract the fitted processors:

```python
t.train([Predictor.from_trial(project.trials.get_by_name(name), experimenter=e.name)
         for name in ('lgb1', 'xgb1')])

inferencer = t.to_inferencer(
    v=None,   # optional DSL filter on the output columns, as in Trainer.process
)
```

`to_inferencer()` copies the processors out of the Trainer. The result depends on
nothing else — not the Trainer, not the Experimenter, not even a Pipeline, since
only each node's `edges` is needed to wire them up at serve time.

It still says where it came from: `inferencer.trainer_spec` holds the Trainer's
name, the Pipeline version, the dataset name and version it was trained on, and the
splitter — strings and plain values only, so the pickle carries no project with it.

## Saving and Loading

The entire `Inferencer` — node specs, every split's processors, and the output filter — is serialized into a single file.

**Save:**

```python
inferencer.save('./model/inferencer')
# Writes: ./model/inferencer/__inferencer.pkl
```

**Load:**

```python
from mllabs import Inferencer

inferencer = Inferencer.load('./model/inferencer')
```

No training dependencies (Experimenter, Trainer, Collectors) are required to load or run an Inferencer.

## Running Inference

```python
predictions = inferencer.process(test_df, agg='mean')
```

`process()` applies each split's processors to the input data in sequence (node transforms → Predictor prediction), then aggregates across splits.

Input can be any pandas/polars/numpy object that the pipeline was trained on.

### Selecting Predictors

By default `process()` runs every Predictor the Trainer trained and concatenates their outputs column-wise. Pass `nodes` to restrict it to a subset:

```python
# one Predictor
predictions = inferencer.process(test_df, nodes='lgb1')

# several
predictions = inferencer.process(test_df, nodes=['lgb1', 'xgb1'])
```

`nodes` must be a name or list of names from `inferencer.selected_predictors`. An unknown name raises `ValueError`.

### Blending Predictors

Pass `blends` to get weighted means of the Predictors instead of their own outputs. Use it for one model over several seeds, or for a blend chosen with [`score()`](../guide/analysis.md#scoring-blends):

```python
predictions = inferencer.process(test_df, blends={
    'nn': ['nn_s1', 'nn_s2', 'nn_s3', 'nn_s4'],     # equal weights
    'final': {'lgb1': 2, 'nn_s1': 1},               # your own weights, scaled to add up to 1
})
```

Each blend gets its own columns, such as `final__target_1`. The blend is made within each split, before `agg` combines the splits.

- The names are Predictor names. An Inferencer knows nothing about the project, so list the Trials of a Trial group one by one.
- The Predictors of a blend need the same output columns. The `v` filter is applied first.
- Classifiers with `method='predict'` are refused, because class labels have no average.
- `nodes` and `blends` cannot be used together.

## Aggregation Strategies

| `agg` | Behaviour | Use when |
|-------|-----------|----------|
| `'mean'` (default) | Element-wise mean across splits | Regression, probability outputs |
| `'mode'` | Element-wise mode across splits | Classification with hard labels |
| `callable` | `agg(results)` where `results` is a list of wrapped per-split outputs (`to_array()` gives numpy) | Custom ensembling logic |
| `None` | Returns a list of per-split results | Debugging, manual aggregation |

When `n_splits == 1`, aggregation is skipped and the single split result is returned directly regardless of `agg`.

**Custom aggregation example:**

```python
import numpy as np

def weighted_mean(results):
    # weight later splits more heavily
    weights = np.linspace(1, 2, len(results))
    stacked = np.stack([r.to_array() for r in results], axis=0)
    return (stacked * weights[:, None, None]).sum(axis=0) / weights.sum()

predictions = inferencer.process(test_df, agg=weighted_mean)
```

## Dependency Requirements

At serve time, only the following are needed:

- `ml-labs` (core package)
- The framework libraries used by the trained processors (e.g., `lightgbm`, `xgboost`)
- Nothing for [code kept in the project](../guide/code.md): the file carries what its processors use, and the modules that code imports have to be installed
- **Not** needed: `scikit-learn` splitters, Collectors, Trainer, or any training-only dependencies

This means a serving environment can install a minimal subset:

```bash
pip install ml-labs lightgbm
```
