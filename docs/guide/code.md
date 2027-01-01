# Your own code

Processors, adapters, Collectors, metric functions and samplers are written as `"module.Name"` and imported when they run. For your own classes and functions, keep the module in the project:

```python
project.code.set('residual', 'residual.py')     # v1
project.pipeline.set_node('res', 'pre', processor='project.residual.Residual')
project.pipeline.nodes['res'].processor         # 'project.residual.v1.Residual'
```

`set` takes the path of a `.py` file, or the code itself as a string. The same content gives the same version, and changed content gives the next one.

A name without a version becomes the latest version when it is written into a definition. So new code is a new definition, and the usual rules apply. An edited `.py` that is merely importable has none of this: its name stays the same, and results of the old code look current.

## Where it can be used

Write `project.<name>.<class or function>` anywhere a class or function is named:

```python
project.set_trial(Trial('m1', 'project.model.Tree', edges))
project.set_collector('cv5', 'hits', 'project.metric.MyMetric', connector,
                      params={'metric_func': {'__callable__': 'project.metric.hits'}})
```

| Used by | When the code changes |
|---|---|
| Node or group | nothing moves until you set it again or call `update_code()`. Publishing then rebuilds the node and those below it |
| Trial | a Trial with results keeps its version. Use a new name for the new code |
| Trial group | its Trials keep what they have. New Trials take what the group says then |
| Collector | keeps its version. `exist='replace'` moves it and drops its results |
| Trainer | adopting a Pipeline with the new code removes the Predictors that read the node |
| Probe | the record keeps the version, and running the stored code again uses that one |

A [Connector](collectors.md#connector-what-a-collector-attaches-to) is the exception. `Connector(processor='project.model.Tree')` matches every version, so a Collector also gets the Trials of newer code. Name a version to match only that one.

To get a class in a notebook, for example for a splitter, load the module:

```python
MySplit = project.code.load('split').MySplit
project.set_experimenter('cv', 'train', sp=MySplit(5))
```

Inside a probe, write `from project import split` instead. `load()` without a version is refused there, because the record would not say which version ran.

## What a module may import

- Installed packages
- Other code of the project: `from project.util import scaled`. The version is written in when you set the module, so a newer `util` does not change it. Set the module again to take the newer one
- Not other local files. Their code would not be stored, so add them to the project too

## Seeing and moving versions

```python
project.code.list()                   # names, latest version, all versions
project.code.get('residual', 1)       # the code of a version
project.code_uses('residual')         # what uses it, and whether that is the latest version
project.update_code(dry_run=True)     # {'grps': ['pre'], 'nodes': ['res'], 'trial_grps': []}
project.update_code()                 # nodes, groups and Trial groups to the latest versions
project.publish_pipeline()
project.remove_code_version('residual', 1)
```

The Code screen of [mllabd](mllabd.md) shows the same in the browser, and the `mllabs` command does it from a terminal:

```
mllabs code set residual residual.py      # prints @code:residual/v2; - reads standard input
mllabs ls code
mllabs show code:residual/v1              # the code, and what uses it
mllabs code update --dry-run              # all modules, or name some
mllabs code remove residual 1
```

In an issue, a finding or the content, `@code:residual` refers to the latest version and is written with its number, `@code:residual/v2`. `project.resolve('@code:residual/v1')` gives the code as text.

A version that something uses cannot be removed, and neither can the latest one. A published Pipeline version counts as a use.

## Outside a project

An Experimenter or Trainer opened by its path needs the code too:

```python
from mllabs import CodeStore, DataStore, Experimenter

e = Experimenter.load_experimenter('prj/exp/cv5', DataStore('prj/data'),
                                   code=CodeStore('prj/code'))
```

An [Inferencer](../serving/inferencer.md) carries the code it uses in its file.

## Limits

- Two projects open in one process may have the same name and version with different code. Using it raises an `ImportError`, so open them in separate processes.
- scikit-learn starts processes of its own for `n_jobs`, as in `GridSearchCV(n_jobs=4)`, and those cannot import code of a project. Use `n_jobs` of `exp()` or `build()` instead, or run scikit-learn in threads inside your class: `with joblib.parallel_config(backend='threading')`.
- `project` as the first part of a module name belongs to this. A module or package of your own with that name cannot be used in definitions, and cannot be imported while a project that has code is open. Import it before that and project code fails instead, so give yours another name.
