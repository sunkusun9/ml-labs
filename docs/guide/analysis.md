# Analysis

A Collector keeps what each fold produced. An analyzer reads that afterwards and summarises it. Analyzers are read-only: nothing is registered or stored, and `project.analysis` builds a new one on every call.

```python
ma = project.analysis.metric('cv', 'acc')      # Experimenter name, MetricCollector name
```

Without a `Project`, build it from an Experimenter: `MetricAnalyzer(e, 'acc')` from `mllabs.analysis`.

---

## Leaderboard

```python
ma.leaderboard()                                # every Trial with a score
ma.leaderboard(trials=names).head(10)           # only these
ma.leaderboard(ascending=True)                  # a metric where lower is better
ma.leaderboard(sort='valid', include_std=True)
```

One row per Trial: the score of each split, `missing_folds`, then the Trial's `processor`, `grp`, `desc`, `tag` and `pipeline_version`, the `data_version` its scores were collected on, and whether it is still [`reproducible`](experimenter-trials.md#moving-to-another-version) (empty if it has not run).

- Trials with missing folds always rank below complete ones, whichever way the scores are sorted. A mean over fewer folds is not comparable with the rest.
- A Trial named in `trials` is listed even when it has no score yet. An unknown name raises `KeyError`.
- `include_std=True` adds `{split}_std`, the standard deviation between outer folds. It is empty with a single outer fold.
- `params=True` adds a `param:{name}` column for each parameter that differs between listed Trials of the same processor. A Trial of another processor shows its own value there, or nothing if it does not set that parameter.
- The metric's direction is not known to the library, so set `ascending` yourself.

One leaderboard covers one Experimenter, because scores from different splits are not comparable. To see every difference between the top Trials, edges included, pass their specs to `compare_specs`:

```python
from mllabs import compare_specs

top = ma.leaderboard().index[:5]
compare_specs({n: project.trials.get_by_name(n).get_spec() for n in top})
```

---

## Comparing with a baseline

When the gains are smaller than the spread between folds, compare fold by fold:

```python
ma.compare('lgb1')                              # every scored Trial against lgb1
ma.compare('lgb1', trials=['lgb2', 'xgb1'])
ma.compare('lgb1', split='valid', ascending=True)
```

Each row has the mean score, then the difference from the baseline over outer folds: `diff_mean`, `diff_std` and `folds_higher`, the number of folds that scored higher. For a metric where lower is better, a low `folds_higher` is the good one. Inner folds are averaged first.

A Trial with missing folds is listed at the bottom without a difference. A baseline with missing folds raises `ValueError`.

---

## Aggregating folds

```python
ma.folds()                      # raw scores, columns (outer, inner, split)
ma.summary()                    # mean over inner folds, then mean over outer folds
ma.summary(outer='std')         # spread between outer folds
ma.summary(outer=None)          # one score per outer fold
```

`inner` and `outer` take any pandas aggregation name or function. Inner folds are always aggregated first. In these methods `trials` is one name or a list of names, never a regex.

---

## Scoring blends

`stacking()` reads a `StackingCollector` and scores weighted means of its out-of-fold predictions, one outer fold at a time.

```python
from sklearn.metrics import roc_auc_score

sa = project.analysis.stacking('cv', 'oof')     # Experimenter name, StackingCollector name
sa.score(roc_auc_score, {
    'lr+cb': ['lr', 'cb'],                      # equal weights
    'lr+nn': {'lr': 0.75, 'nn': 0.25},          # your own weights, scaled to add up to 1
}, base='lr', extra={'nn': p_nn})
```

One row per blend: the score of each outer fold and their `mean`. `base` is a blend or a single prediction, and adds the fold-by-fold difference from it: `diff_mean`, `diff_std` and `folds_higher`, the number of folds that scored higher. For a metric where lower is better, a low `folds_higher` is the good one.

- The name of a [Trial group](experimenter-trials.md#trial-groups) stands for the average of its Trials: `{'lr+nn': ['lr', 'nn']}` gives half the weight to `lr` and shares the other half among the Trials of `nn`. Every one of them has to be collected.
- `metric(y, p)` gets `y` as a one-dimensional NumPy array. When the target has several columns, `y` is a table of them, the same as a `MetricCollector` passes. `p` is a NumPy array, one-dimensional when the Collector keeps one column per Trial, otherwise it has all of them.
- `extra` takes predictions made outside the project: one per row of the Experimenter's data, in the data's order. Make them out-of-fold with `e.get_split(k)`, because the library cannot check that. Rows never used for testing may be NaN.
- `extra` needs a splitter that tests each row at most once, such as `KFold`.
- `method` chooses how inner folds are combined, as in `get_dataset`.

To predict with the blend you chose, promote its Trials and pass the same weights to [`Inferencer.process(blends=)`](../serving/inferencer.md#blending-predictors). For a Trial group, get the names from the project:

```python
names = [t.name for t in project.trials.list_trials(grp='nn')]
project.promote('final', names, experimenter='cv')
```

When you test an idea outside the project, refit its baseline there too and pass both in `extra`. If the baseline does not match its Trial, the setup differs and so does any gain you measure:

```python
sa.score(roc_auc_score, {'refit': 'refit', 'idea': 'idea'}, base='lr', extra={'refit': p_refit, 'idea': p_idea})
```

---

## Next Steps

- [Collectors](collectors.md)
- [Trainer & Predictors](trainer-predictors.md)
