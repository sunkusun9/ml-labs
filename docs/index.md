# ml-labs

ML pipeline and experiment management library.

## Overview

ml-labs separates *what* a model workflow is from *when* and *on what data* it runs. You declare preprocessing as a graph of nodes, declare the models you want to compare, and let the library execute them fold by fold, cache what it can, persist what it produces, and record what happened.

A project has five pieces:

| | |
|---|---|
| **Project** | Owns the directory layout and everything that is genuinely project-wide: the dataset, the pipeline, the Trial store, the shared cache. |
| **PipelineBuilder → Pipeline** | A mutable builder that produces an immutable node graph. Preprocessing only. |
| **Experimenter** | Evaluates **Trials** — candidate models — with cross-validation. |
| **Trainer** | Trains **Predictors** — the candidates you chose — on full data. |
| **Inferencer** | Applies the trained processors to new data, standalone. |

```python
from mllabs import Project, Trial

project = Project('exp')
project.datasets.set('train', df)

p = project.pipeline
p.set_datasource({'age': 'numerical', 'city': 'nominal', 'target': 'binary'})
p.set_grp('num', method='fit_transform')
p.set_node('scale', grp='num', processor='sklearn.preprocessing.StandardScaler',
           edges={'X': '{age}'})

e = project.set_experimenter('cv', 'train', pipeline_version=p.build().version)
e.build()

project.set_trial(Trial('lgb', 'lightgbm.LGBMClassifier',
                        {'X': 'scale:(*)', 'y': '{target}'}, method='predict'))
e.exp(['lgb'])
```

Three ideas run through all of it:

**Definitions are declarations, not objects.** A node names its processor as `"module.ClassName"`, its inputs as a DSL string, its parameters as plain data. Nothing is imported or instantiated until the moment it runs — so a pipeline is serializable, and importing `mllabs` never drags in TensorFlow.

**A run owns its state.** An Experimenter or Trainer keeps its splitter, its adopted Pipeline and its fitted nodes in its own directory, and reopens from that path — `Experimenter.load_experimenter(path, datastore)` needs no `Project`. The data is the exception: a run records only which dataset and version it is bound to, and reads it from a versioned `DataStore`.

**Identity is by value.** There are no content hashes or generation counters. Whether a fitted node is stale is decided by comparing two Pipeline versions field by field.

## Where to go next

- [Concepts](concepts/index.md) — the model behind the API: architecture, the pipeline graph, node states, how data moves
- [User Guide](guide/project-pipeline.md) — building a pipeline, running experiments, training, collecting results
- [edges DSL](guide/edges-dsl.md) — the syntax that wires nodes together
- [mllabd](guide/mllabd.md) — reading a project in the browser or the terminal, and running its work
- [Your own code](guide/code.md) — keeping your classes and functions in the project, in versions
- [Issues](guide/issues.md), [Probes](guide/probes.md), [Findings](guide/findings.md), [Content](guide/content.md) and [Artifacts](guide/artifacts.md) — planning, quick experiments, keeping what was learned, telling it, and handing out the result
- [ML Agent](guide/agent.md) — an AI agent that works in a project with you
- [API Reference](reference/index.md)

## Installation

```bash
pip install ml-labs
```

Optional dependencies:

```bash
pip install ml-labs[xgboost]
pip install ml-labs[lightgbm]
pip install ml-labs[server]      # mllabd
pip install ml-labs[all]
```
