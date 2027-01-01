# ml-labs

A structured machine learning experimentation framework for building, managing, and evaluating ML pipelines with cross-validation, caching, and multi-framework support.

## Installation

```bash
pip install ml-labs
```

With optional dependencies:

```bash
pip install ml-labs[xgboost]    # XGBoost support
pip install ml-labs[lightgbm]   # LightGBM support
pip install ml-labs[catboost]   # CatBoost support
pip install ml-labs[shap]       # SHAP value analysis
pip install ml-labs[polars]      # Polars DataFrame support
pip install ml-labs[tensorflow]  # Neural network estimators (NNClassifier, NNRegressor)
pip install ml-labs[pynvml]      # GPU detection via NVML
pip install ml-labs[parquet]     # Publishing pandas tables as artifacts
pip install ml-labs[server]      # mllabd, to read a project in the browser and run its work
pip install ml-labs[all]         # All optional dependencies
```

## Key Features

- **Project**: Owns the directory layout and what is project-wide — datasets, the pipeline, the Trial store, the shared cache — and reports where everything stands with `status()`
- **Versioned datasets**: Named datasets with numbered versions; moving to a new version re-runs only what the changed columns affect
- **PipelineBuilder → Pipeline**: A mutable builder producing an immutable, versioned node graph; definitions are declarations, resolved only at execution time
- **Experimenter**: Evaluates **Trials** — candidate models — with nested cross-validation, caching and error resilience
- **Trainer**: Trains **Predictors** — the candidates you chose — and exports a standalone `Inferencer`
- **Collectors**: Extensible collection — metrics, stacking outputs, model attributes, SHAP values, raw outputs — with a per-fold history of what each one did
- **Analysis**: Leaderboards and fold aggregation over what the Collectors kept
- **Your own code**: classes and functions kept in the project in numbered versions, so results stay with the code that made them
- **Records of the work**: issues for the plan, probes for quick experiments, findings for what was learned, one ordered content that tells it all, and artifacts to hand out
- **mllabd and the `mllabs` command**: read a project in the browser or the terminal, and run builds, Trials and probes as jobs
- **ML Agent**: `mllabs agent install` adds a prompt and skills with which Claude Code works in a project with you
- **Adapters**: Unified interface for scikit-learn, XGBoost, LightGBM, CatBoost and Keras
- **Data Flexibility**: pandas, polars and NumPy arrays; cuDF only in part — it works with XGBoost, but not with scikit-learn, LightGBM, CatBoost, scikit-learn metrics or the built-in processors

## Architecture Overview

```
Project ─────────── directory layout + TrialStore, cache
  │
  ├─ datasets ─────── named, versioned datasets                        data/
  │
  ├─ PipelineBuilder ──build()──► Pipeline    preprocessing nodes only
  │
  ├─ Experimenter ─── evaluates Trials, fold by fold          exp/{name}/
  │     └─ Collectors ── keep metrics, outputs, model attributes
  │
  ├─ analysis ─────── summarises what the Collectors kept
  │
  └─ Trainer ──────── trains Predictors                  trainers/{name}/
        │
        └─ to_inferencer() ──► Inferencer     standalone at serve time
```

Each run keeps its splitter, its adopted Pipeline and its fitted nodes in its own
directory, and reopens from that path without a `Project`. Only the data lives
elsewhere: a run records which dataset and version it uses, and reads it from
the project's `DataStore`.

**Node State Model:**
```
init ──→ built
  ▲
  └──→ error ──→ (reset_nodes) ──→ init
```

## Quick Start

```python
from sklearn.model_selection import KFold
from mllabs import Project, Trial

project = Project('my_project')
project.datasets.set('train', df)      # df: a DataFrame with age, income, target

# Preprocessing: a group holds shared settings, its nodes do the work
p = project.pipeline
p.set_datasource({'age': 'numerical', 'income': 'numerical', 'target': 'binary'},
                 targets=['target'])
p.set_grp('num', method='fit_transform')
p.set_node('scale', grp='num', processor='sklearn.preprocessing.StandardScaler',
           edges={'X': '{age, income}'})
p.build()                              # publishes a version

# Evaluate candidates with cross-validation
project.set_experimenter('cv', 'train', sp=KFold(5, shuffle=True, random_state=0))
project.build('cv')

project.set_collector(
    'cv', 'acc', 'mllabs.collector.MetricCollector',
    {'__ref__': 'mllabs.Connector', '__params__': {'edges': {'y': '{target}'}}},
    params={'output_var': '-1:',
            'metric_func': {'__callable__': 'sklearn.metrics.accuracy_score'}})

trials = [Trial(f'lr_{c}', 'sklearn.linear_model.LogisticRegression',
                {'X': 'scale:(*)', 'y': '{target}'}, method='predict',
                params={'C': c})
          for c in (0.1, 1.0)]

project.set_trials(trials)
project.exp('cv', [t.name for t in trials])

board = project.analysis.metric('cv', 'acc').leaderboard()
print(board)

# Train the best one and take it out of the project
project.set_trainer('final', 'train')
project.promote('final', board.index[0], 'cv')
project.train('final')

inferencer = project.trainers['final'].to_inferencer()
inferencer.save('model')
predictions = inferencer.process(new_df)
```

## Documentation

Full documentation is available at **https://sunkusun9.github.io/ml-labs/**

- [Concepts](https://sunkusun9.github.io/ml-labs/concepts/architecture/) — Architecture, Pipeline, State model, Data flow
- [User Guide](https://sunkusun9.github.io/ml-labs/guide/project-pipeline/) — Project & Pipeline, edges DSL, Experimenter & Trials, Collectors, Analysis, Your own code, Probes, Issues, Findings, Content, Artifacts, mllabd, ML Agent, Trainer & Predictors, Adapters, Processors, Neural Networks
- [Serving Guide](https://sunkusun9.github.io/ml-labs/serving/inferencer/) — Inferencer export and inference
- [API Reference](https://sunkusun9.github.io/ml-labs/reference/) — Full API reference

## Requirements

- Python >= 3.10
- pandas >= 1.5
- numpy >= 1.23
- scikit-learn >= 1.2
- cachetools >= 5.0

## License

[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) — free for non-commercial use.
