# Probes

A probe is a quick experiment kept in the project: a function, the arguments it ran with and what it returned. Use it for work that is not a Trial, such as checking residuals or trying a recipe before adding nodes for it.

```python
def te_check(prj, smooth=10):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    e = prj.experimenters['cv5']
    ...
    return {'oof': pred, 'by_fold': df, 'plot': fig, 'auc': 0.8365}

r = project.probes.run('te_check', te_check, smooth=20)
project.probes.run('te_check', smooth=50)        # the stored code again
```

The function gets the project first, then the arguments. Every run is a new record, numbered from 1, with its own copy of the code. Nothing is overwritten.

A run that fails is recorded with its error, and the error is raised as usual.

## Several runs at once

```python
project.probes.run_many('te_check', te_check, [{'smooth': s} for s in (5, 10, 20)])
```

The runs go one after another and return their records in order. All arguments are checked before the first run. A run that fails does not stop the rest: look at the `status` of each record.

## Writing the function

The stored code has to be enough to run it again, so the function sees only the project, its arguments and what it defines or imports itself. Before it runs, names from outside are listed in an error:

```
Probe 'te_check' uses names from outside the function: X_num, np.
Import or define them inside it, or pass them as arguments.
```

- Helper functions go inside it too. Importing your own `.py` file is refused, because its code would not be stored. Installed packages are fine, and so is [code of the project](code.md): `from project.util import scaled`.
- It runs in the same process, so a module that is already loaded, such as TensorFlow, is not loaded again. Its settings are shared too: set a seed or mixed precision inside the function.
- Arguments are plain data: numbers, text, lists, dicts. Get data through the project, and lists of columns with [`prj.vars()`](project-pipeline.md#named-column-lists).

## What is stored

Return a dict of named values. Each is stored by its type:

| Value | Stored as | `r['name']` gives |
|---|---|---|
| numbers, text, lists and dicts of them | JSON | the value |
| Matplotlib figure or axes | PNG | the path of the image |
| `pathlib.Path` of a file | a copy of the file | the path of the copy |
| anything else, such as a DataFrame or an array | pickle | the object |

A value that cannot be stored is skipped with a warning, and the others are kept.

## How a result is shown

Wrap a DataFrame, a Series or an array in `view` to say which chart it is meant for. [mllabd](mllabd.md) then opens it as that chart instead of a table:

```python
def sampling_effect(prj):
    from mllabs import view
    ...
    return {
        'curves': view(curves, 'line', x='trees', y='test', hue='model'),
        'scores': view(scores, 'bar', x='diff', y='blend', error='diff_sd'),
        'folds': view(folds, 'points', x=[0, 1, 2, 3, 4], y='index'),
    }
```

| Chart | Settings | Notes |
|---|---|---|
| `bar` | `x`, `y`, `hue`, `error` | lies on its side when `y` has the names and `x` the numbers |
| `line` | `x`, `y`, `hue` | `x` can be numbers or names |
| `points` | `x`, `y`, `hue`, `error` | two columns of numbers, or names and their numbers |
| `heatmap` | `x`, `y`, `value`, `center` | `x` is the list of columns to show and `y` the names of the rows. With `value`, `x` and `y` are one column each and `value` has the numbers. `center=1` gives values below 1 one color and values above it another, as for ratios; values of both signs are centered at 0 without it |
| `histogram` | `x`, `hue`, `bins` | several groups are drawn as the share of each |

- Settings are names of columns. A list of columns, such as one for each fold or model, becomes one group for each.
- The index is the column `index`, or its own name if it has one. For an array of one dimension the column is `value`, and for two they are numbered. Columns with several levels are joined: `('mean', 'a')` is `mean / a`.
- `error` is a column with the size of the error, or a list of two with the lower and the upper end.
- Bars and lines average the rows that fall on the same place, and the page says so.
- The view is stored beside the result: `r['curves']` is still the DataFrame, and `r.views` has the settings. `mllabs show probe:sampling_effect` prints them too.
- A view that does not fit, such as a column that is not there, is left out with a warning. The result is stored in any case.

## Reading records

```python
project.probes.list()                  # one dict per record; wrap in pd.DataFrame
r = project.probes.get('te_check', 1)  # the latest without a number
r['by_fold']
r.code, r.params, r.status, r.error
```

In a notebook, `r` on its own line shows the values, the figures and the code.

Records are files under `probes/te_check/1/` in the project, and there is no method to delete them. Delete the folder of a record to remove it. If it was the latest one, its number is used again.

## Using the results

Out-of-fold predictions can be compared with Trials on the same folds (see [Scoring blends](analysis.md#scoring-blends)):

```python
sa = project.analysis.stacking('cv5', 'oof')
sa.score(roc_auc_score, {'te': 'te'}, extra={'te': r['oof']}, base='lgb')
```

In an [issue](issues.md#references), `@probe:te_check` refers to the latest record and is written with its number, `@probe:te_check/1`, so later runs do not change what the text is about. `{{probe:te_check/auc}}` is [replaced by the result](issues.md#results-in-the-text).
