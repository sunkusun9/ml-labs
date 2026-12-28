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

One row per Trial: the score of each split, `missing_folds`, then the Trial's `processor`, `desc`, `tag` and `pipeline_version`, the `data_version` its scores were collected on, and whether it is still [`reproducible`](experimenter-trials.md#moving-to-another-version) (empty if it has not run).

- Trials with missing folds always rank below complete ones, whichever way the scores are sorted. A mean over fewer folds is not comparable with the rest.
- A Trial named in `trials` is listed even when it has no score yet. An unknown name raises `KeyError`.
- `include_std=True` adds `{split}_std`, the standard deviation between outer folds. It is empty with a single outer fold.
- The metric's direction is not known to the library, so set `ascending` yourself.

One leaderboard covers one Experimenter, because scores from different splits are not comparable. To see how the top Trials differ, pass their specs to `compare_specs`:

```python
from mllabs import compare_specs

top = ma.leaderboard().index[:5]
compare_specs({n: project.trials.get_by_name(n).get_spec() for n in top})
```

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

## Next Steps

- [Collectors](collectors.md)
- [Trainer & Predictors](trainer-predictors.md)
