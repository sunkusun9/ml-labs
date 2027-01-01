# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.14.0] - 2027-01-01

**`mlboard` is now `mllabd`**, and the `board` extra is `server`. It also runs
work now, and the new `mllabs` command reads, writes and runs things in a project
from a terminal. A project keeps what was learned, a document that tells it, what
it hands out, and your own code.

Projects written by 0.13.0 open with this version, except for Trials and
Predictors whose names do not follow the new rule; see **Breaking** under
**Changed**.

### Added

- `project.code` keeps your own classes and functions in the project, in numbered
  versions. Name them as `project.<name>.<class>` in nodes, Trials, Collectors,
  Predictors and params, and import them in probes. The version is written into
  the definition, so new code is a new definition and old results stay with the
  code that made them. `code_uses()`, `update_code()` and `remove_code_version()`
  show, move and remove versions. An Inferencer carries the code it uses (#199)
- mllabd has a Code screen: the project's own code in each version, and the nodes,
  Trials, Collectors, Predictors, probes and other code that use it (#199)
- `mllabs code set`, `update` and `remove` keep the project's own code from a
  terminal, `mllabs ls code` and `mllabs show code:residual` read it, and
  `@code:residual/v1` refers to it in issues, findings and the content (#199)
- ML Agent keeps the classes and functions it writes in `project.code`, and the
  notebooks it makes store them too (#199)
- The pipeline graph of mllabd draws each group as a frame around its nodes, with
  a group inside a group as a frame inside a frame (#197)
- mllabd opens the files of issues, probes and artifacts in a window instead of
  only downloading them: code in color, CSV as a table, Markdown, other text, and
  notebooks with their tables and pictures. Nothing in a file is run. Code on the
  other screens is in color too (#189)
- `view` says which chart a result of a probe is meant for, with its columns:
  `view(df, 'line', x='trees', y='auc', hue='model')`. mllabd opens the result as
  that chart. Any table or array of a probe can be switched between table and
  chart: bars, lines, points, a heatmap or a histogram. The list of probes opens
  them in a window (#190)
- `mllabs agent install` copies the prompt of ML Agent and its skills to the
  folder you work in: `write-findings`, `write-content` and `publish-notebooks`.
  Running it again brings them up to date and keeps files that you changed (#193)
- `project.artifacts` keeps what a project hands out, such as notebooks, tables
  and model files, in numbered versions. Tables are stored as Parquet and nothing
  is pickled. Each names what it was made from, and tells when the content it
  came from has changed. Also `mllabs publish` and `mllabs get`, `@artifact:3` and
  `@section:eda` in text, and a screen in mllabd (#191)
- `project.content` is one ordered document per project, of text, references to
  what the project has, and code. Its
  table of contents, sections and blocks are read, searched and changed one at
  a time, also with `mllabs content`. `load` adds many sections from one text,
  all or none. mllabd shows it with the probes and Trials
  it refers to in place. It is kept next to the project folder, for git (#191)
- `project.describe()` and `mllabs describe` write the title and description of
  a project, which mllabd shows too (#191)
- mllabd shows findings, and the findings that mention what a screen shows (#191)
- `project.findings` keeps what was learned: a conclusion in one line, its
  evidence, how sure it is and topic tags. Findings can be listed, searched and
  rewritten, also with `mllabs finding`, and are referred to as `@finding:3`
  (#191)
- The `mllabs` command asks a running mllabd about its project: `status`, `ls`,
  `show`, `leaderboard` and `errors`, with `--json`. `mllabs issue` writes
  issues: `add`, `note`, `close`, `reopen` and `check` (#167)
- mllabd runs jobs in one process that keeps the project open: `mllabs build`,
  `exp` and `probe run`, with `wait`, `stop`, `restart` and a log of each job.
  The Jobs screen shows the progress and log as a job runs.
  Only one mllabd can serve a project at a time (#167)
- `project.probes.run()` also takes the function as source code (#167)
- `mllabs env` and the Environment screen show the CPU threads, memory, GPUs
  and library versions of the computer mllabd runs on (#192)
- `mllabd ./prj --create` makes the project if the folder has none (#192)
- An issue takes results from a probe: `{{probe:name/key}}` in its text becomes
  the table or number, with a reference to the record it came from (#192)
- `project.issues.edit()` and `mllabs issue edit` replace a piece of an issue's
  text (#192)
- `build`, `exp`, `recollect` and `train` say so when GPUs are given and nothing
  to run asks for one (#192)
- `mllabs probe run` shows the tables a probe returned (#192)
- Creating an Experimenter warns when its splitter gives different folds each
  time it runs, such as one that shuffles without a `random_state` (#167)

### Changed

- **Breaking:** `mlboard` is now `mllabd`, and the `board` extra is `server`: install with
  `pip install ml-labs[server]` and run `mllabd ./prj`. The old names are gone
  (#167)
- `project.status()`, `pending_trials`, `mismatched_trials`, `collect_errors`,
  `uncollected_trials`, `stale_nodes` and `analysis.metric()` read the
  project's records only. They no longer load a dataset (#167)
- `project.collect_errors()` works where the module of a metric function cannot be
  imported, unless you name Collectors (#204)
- mllabd and `mllabs ls trials` give a Trial the same state as `project.status()`.
  A Trial that `exp()` would refuse is `mismatched`, and `not run` is now
  `not_started` (#204)
- **Breaking:** a node name is made of the letters A-Z and a-z, digits and `_`,
  and does not start with a digit. Edges could not refer to any other name, as in
  `my-node:(*)` (#204)
- **Breaking:** the name of a Trial, Predictor, Experimenter, Trainer or Collector
  is made of lowercase letters, digits and `_`, starts with a letter and has 100
  characters at most, like that of a dataset. It is used as a folder name, so
  removing the results of `a` also removed those of `a/b`. Trials and Predictors
  with other names cannot be read from an older project (#204)
- A column that several segments of an edge take from the same source is used once,
  as in `{a, b} + {b}`. It went to the model twice (#204)
- `set_grp()` refuses a change that leaves a node below without a processor, method
  or edges. Such a node failed only when it was built (#204)
- `set_grp()` and `set_node()` refuse an unknown `exist`. A misspelled one replaced
  the definition (#204)
- `Experimenter.build(nodes=[...])` raises `KeyError` for a node that the Pipeline
  does not have, instead of building nothing (#204)
- **Breaking:** adopting a Pipeline in a Trainer removes the Predictors that read a
  changed node or column: definition, model and history. They were kept as
  `retired`, and one of them made `to_inferencer()` fail. The name can be used
  again at once. `stale_predictors()` replaces `retiring_predictors()`, and
  `publish_pipeline()` reports them under `'removed'` (#204)
- **Breaking:** `reset_nodes()`, `remove_predictor()`, `remove_trial_result()` and
  `remove_collector()` raise `KeyError` for a name that does not exist. A misspelled
  one did nothing (#204)
- **Breaking:** `Trainer.process()` raises when a Predictor is not trained in every
  split. It was left out, so splits could give different columns (#204)
- A Trainer adopts a Pipeline without looking at its data, as an Experimenter does,
  and `train()` checks it. After a column was renamed, neither the Pipeline nor the
  data could be moved first (#204)
- `Experimenter.get_status()` gives `'inconsistent'` for a node built in some folds,
  as a Trainer does. It said `'built'` (#204)
- `{{probe:name/key}}` takes the last run of the probe that succeeded. It failed when
  the last run had an error (#204)
- Issues and findings refuse a text with a code block that is not closed, as the
  content does. In an issue it took in the notes after it, and their references were
  not found. `check()` reports one written by hand (#204)
- An artifact stores NaN and infinity in plain data as `null`. What was written was
  not valid JSON (#204)
- mllabd shows the first 30 rows and 30 columns of a table, and more when you choose
  it above the table. A table with 3,000 columns took seconds and held up the server
  (#204)
- An Experimenter or Trainer whose folder was deleted by hand is left out and named
  in `project.status()['missing']`. `status()` and most screens of mllabd failed
  (#204)
- `mllabs ls --status` refuses a status that does not exist and names those that do.
  It listed nothing (#204)
- A job refuses NaN and infinity as an argument. The list of jobs could not be shown
  after one (#204)

### Fixed

- An error in one screen of mllabd no longer empties the whole page (#204)
- mllabd shows a Trial that stopped after 2 of 4 folds as `2/4 folds` and without a
  mean. It was `2/2 folds` with the mean of the two (#204)
- `mllabs publish` and attached files are sent and stored in pieces. Whole files were
  held in memory (#204)
- `mllabs get` says so when it cannot write a file, instead of that no server is
  running (#204)
- `--json` of `mllabs wait`, `build`, `exp` and `probe run` has the log of the job
  (#204)
- mllabd explains a port that is in use, shows the rest of an artifact when one of
  its files was deleted, and stops asking for a job that does not exist (#204)
- `@trial:{b16}s` keeps its braces. It became `@trial:b16s`, which names another
  Trial or none (#204)
- Values of a probe never share a file. With the names `value2` and `a b` one
  replaced the other, and of `1` and `'1'` only one was kept (#204)
- `edit` and `update` check only the references that are new. Text such as
  `@bob:x`, by hand or from a table of a probe, made every change fail (#204)
- `issues.add()` works after one was killed half way (#204)
- A title or conclusion is no longer cut off at a line separator such as U+2028, a
  line that starts with inline code in three backticks does not start a code block,
  and `edit` finds text with Windows line ends (#204)
- Issues, findings and content that were saved with a byte order mark are read, and
  so is `tags: eda, age` written by hand (#204)
- Names of probes and files that end with a line break are refused, and so is
  `@issue:01`, which could not be found as `@issue:1` (#204)
- A probe value that cannot be stored leaves no half-written file (#204)
- A Collector stores the results of every outer fold when the outer folds have
  different numbers of inner folds. Some were lost, or stored before they were
  complete (#204)
- `update_data()` changes nothing when the splitter cannot split the new data. The
  nodes were already deleted (#204)
- The errors of a node go away when its definition changes, it is removed or it is
  reset (#204)
- The status of a Predictor is right after `train()` was interrupted (#204)
- `exp()`, `recollect()`, `reset_nodes()`, `error_nodes()` and `collect_errors()` take
  one name as a string. Some read it letter by letter (#204)
- Trials and Predictors that `set_trials()` or `train()` refuses stay as you gave
  them. They kept the version of the refused call (#204)
- `train()` registers nothing when a Predictor reads a node that does not exist.
  `project.status()` failed after that (#204)
- Interrupting a run with several workers stops them at once. It used to wait
  up to 10 seconds for each (#167)
- An Experimenter keeps the folds it was created with. They were recomputed
  each time it was opened, so a splitter without a seed gave other folds and
  results from different folds could be mixed. An Experimenter written by an
  earlier version still recomputes them until its data is moved (#167)
- `project.set_experimenter()` and `set_trainer()` change nothing when they fail,
  for example on an unknown version or a splitter that raises. With
  `exist='replace'` the old one was already deleted, and without it the name
  could stay taken (#204)
- A Trainer drops the artifacts of every node that a new Pipeline version, new
  data or `reset_nodes()` reaches. Nodes that no registered Predictor reads were
  left out, so a Predictor added later could be trained on the output of an old
  definition. `stale_nodes()` and `data_stale()` report these nodes too (#204)
- `project.data_bindings()` and `remove_data_version()` do not make the folder of
  an Experimenter or Trainer again after it was deleted by hand (#204)
- Params are kept and compared as you give them, in nodes, groups, Trials, Trial
  groups, Predictors and Collectors (#204)
  - A finished Trial or a trained Predictor with a tuple or NaN in its params can
    be registered again. It was refused as a different definition
  - A node with NaN in its params no longer gets a new version, and loses its
    artifacts, at every build
  - Changing `1` to `1.0` or `True` is a change. It was ignored
  - Integer keys stay integers, as in `class_weight={0: 1, 1: 5}`. They became
    strings and the model failed
  - A `__ref__` inside a tuple is resolved, as in the `transformers` of a
    `ColumnTransformer`
  - A live object inside the `__params__` of a `__ref__`, or in the params of a
    Trial or Predictor, is refused when it is defined
- `set_datasource()` refuses a column name that is not a string. It became one, and
  no data matched it (#204)
- An edge in a node, Trial or Trial group that is a slice from the end, such as
  `-1:`, replaces the value of the group. It was taken as `-` and something to
  remove (#204)
- Registering the same node or group again without a `desc` keeps the stored one
  (#204)
- `rename_grp()` and `remove_grp()` refuse the internal group `__datasource__`.
  Renaming it broke the pipeline (#204)
- Building a Pipeline takes time in proportion to its size. A deep one where nodes
  read several others could take very long (#204)
- A Collector that fails under several workers logs its error and traceback, as
  it does in a single process. Only its history had them (#204)

### Removed

- `mllabs.col.get_origin_var`, which nothing used or documented (#204)
- `Pipeline.subset()` and `PipelineBuilder.get_parents()`, which nothing used
  (#204)
- The `retired` state of a Predictor and `Trainer.purge_retired()` (#204)

## [0.13.0] - 2026-12-31

The reasoning behind an experiment is kept in the project too: issues for
hypotheses and conclusions, probes for quick experiments, and mlboard to read
it all in a browser. Finished Trials stay as records when a version moves.

Projects written by earlier versions cannot be used with this one. Create the
project again; see **Changed** for what is affected.

### Added

- `project.issues` keeps hypotheses and conclusions with the project, one
  markdown file per issue: `add`, `note`, `close`, `reopen`, `get`, `list`,
  `file` and `check`. Files, matplotlib figures and DataFrames can be attached
  (#163)
- `@kind:name` references in issue text, such as `@trial:b16` or
  `@data:train/v2`. `project.resolve(ref)` returns the object and
  `project.issues.list(ref=...)` the issues that mention it (#163)
- An Experimenter or Trainer is locked while an operation changes it: running,
  adopting a pipeline, rebinding data, resetting, removing, registering
  Collectors and promoting. A second operation, from another process or another
  object, fails at once with `mllabs.LockedError`, which names the process, its
  operation and when it started. The lock goes away when its process dies.
  Queries take no lock (#170)
- An open Experimenter or Trainer that another process changed reopens itself
  when its next operation starts, and logs it (#165, #170)
- Each Trial is tracked as reproducible or not in each Experimenter. It is
  reproducible once it succeeds, and stops being so, for good, when the
  Experimenter moves to a pipeline or data version in which a node or column it
  reads has changed. See `project.trials.reproducible(experimenter)`, the
  `reproducible` column of `leaderboard()` and `trials_not_reproducible` in
  `project.status()`. `Experimenter.stale_trials(pipeline)` previews it (#172)
- A node that reads `y` with `method='transform'` warns when its processor has a
  `fit_transform` of its own, such as `TargetEncoder`. Skipping it can leak the
  target into the node's training output (#175)
- `Experimenter.get_split(o_idx, i_idx)` returns the train, valid and test row
  numbers of a fold. `StackingCollector.get_dataset()` takes `include_fold=True`
  and `include_row=True` to add the outer fold of each row and its position in
  the data (#180)
- `project.analysis.stacking(experimenter, collector).score(metric, blends)`
  scores blends of out-of-fold predictions fold by fold, against a `base` if
  given. `extra` adds predictions made outside the project (#180)
- Trial groups: `project.set_trial_grp()` defines settings that a new Trial with
  `grp=` takes as its own. Changing a group leaves its Trials as they are, and
  existing Trials can join or leave with `add_to_trial_grp()` and
  `remove_from_trial_grp()`. In `score()` a group's name stands for the average
  of its Trials, such as one model over several seeds (#180)
- `project.set_vars(name, columns)` stores a list of columns, and
  `project.vars(*names)` returns it as an edges expression (#180)
- Probes keep quick experiments in the project. `project.probes.run(name, func,
  **params)` runs a function that takes the project and stores its code,
  arguments and results as a numbered record, and `run_many()` does so for a
  list of arguments. Issues refer to a record with `@probe:name` (#183)
- `Inferencer.process(data, blends={name: parts})` returns weighted means of
  Predictors, such as one model over several seeds. `parts` is written as in
  `score()` (#180)
- `exp()` and `recollect()` end with a warning when a Collector failed or
  collected nothing, naming the Collectors and Trials (#179)
- `MetricAnalyzer.compare(base, trials=None)` compares Trials with a baseline
  fold by fold (#179)
- `leaderboard(params=True)` adds the parameters that differ between Trials of
  the same processor (#179)
- mlboard shows a project in the browser and lets you write its issues. The
  probes, Trials, Experimenters, Trainers, Pipeline versions and datasets are
  read-only. Install it with `pip install ml-labs[board]` and run
  `mlboard ./prj` (#187)
- Writing an issue takes a lock, so two processes cannot overwrite each other's
  notes (#187)

### Changed

- Moving to another data version keeps the results and history of the Trials it
  affects. They used to be deleted and run again (#172)
- `recollect()` fills in only reproducible Trials, and does so whatever pipeline
  version they were defined against (#172)
- `exp()` refuses to continue a partly finished Trial whose finished folds are
  no longer reproducible (#172)
- `trials` in `trials.db` has a new `grp` column. Projects written by earlier
  versions cannot read or add Trials (#180)
- `experiment_hist` in `trials.db` has a new `reproducible` column. Projects
  written by earlier versions cannot run Trials or read their status (#172)
- `PipelineBuilder` keeps no definitions in memory. Each method queries and
  writes only the rows it needs, in one transaction, so `build()` can no longer
  publish an outdated definition and a failed edit leaves nothing behind.
  `p.nodes` and `p.grps` are read-only views: changing a returned object
  changes nothing (#165, #168)
- `pipeline.db` has a new `refs` table, and a published version stores its
  definitions as `v{n}_builder.db` instead of a pickle. A `pipeline.db` written
  by an earlier version cannot be edited or built (#168)
- `project.experimenters` and `project.trainers` drop names that another
  process removed (#165)
- The Experimenter and Trainer databases have a new `change_id` column. Ones
  written by earlier versions cannot be opened (#170)
- `publish_pipeline`, `update_data` and `remove_trial` lock every run they
  affect before changing anything. Redefining a Trial needs every Experimenter
  to be idle; adding a new one does not (#170)

### Fixed

- A node whose edges changed was still given the columns of its old definition
  after a rebuild in the same session, which failed or silently returned wrong
  values. Reopening the project avoided it (#174)
- Nodes built while another process adopted a new pipeline were kept as results
  of the new version (#170)
- Opening an Experimenter or Trainer saved its settings again, which could undo
  a change another process had just made. Opening now writes nothing (#170)
- Database files stayed open after use, so on Windows removing or replacing an
  Experimenter or Trainer could fail with `PermissionError` (#170)
- A group could be put under its own child, a group could be renamed to the
  name of a node, and a node could join a group whose edges name a removed
  node. All three now raise `ValueError` (#168)

### Removed

- `Experimenter.rebind_data()` and `Trainer.rebind_data()`. Data versions only
  move forward, through `project.update_data()` (#172)
- `PipelineBuilder.sync()`, which has nothing left to synchronize (#165)

## [0.12.0] - 2026-12-25

`Project` covers the stretch between running Trials and training the chosen
one: reading results, finding and filling gaps, promotion and status (#156).

Alongside it, two rounds of fixes across the library (#158, #160). Several
corrected results that were wrong without an error, so check **Changed** before
upgrading.

### Added

- `project.analysis.metric(experimenter, collector)` — a read-only
  `MetricAnalyzer` over a `MetricCollector`'s stored results: `folds()`,
  `summary()` and `leaderboard()`. The leaderboard joins scores with each
  Trial's definition and data version, and ranks Trials with missing folds
  last whatever the sort order. `MetricAnalyzer` also works on an
  Experimenter opened without a Project
- `Project.promote(trainer, trials, experimenter)` registers evaluated Trials
  as Predictors, by name and with their source recorded. Every name is checked
  before any is written; it trains nothing
- `Project.train(trainer, ...)`, matching the `build`/`exp` proxies, including
  `os_log=True`
- `Experimenter.recollect()`/`Project.recollect(experimenter, ...)` re-fit
  finished Trials to fill in missing or failed collection only, leaving
  `experiment_hist` and what other Collectors gathered alone
- `Project.status()` — versions held against the latest, and node, Trial and
  Predictor counts per Experimenter and Trainer, as plain dicts
- `Project.mismatched_trials(experimenter)` lists unfinished Trials defined
  against another pipeline version
- `Trainer` gains `open_os_log`/`close_os_log`/`os_log`/`get_worker_logs`,
  shared with `Experimenter`
- `ExprProcessor` takes Polars SQL strings, which makes it usable as a Pipeline
  node (#160)
- `get_type_df`, `get_type_pl`, `get_type_pd` and `merge_type_df` can be
  imported from `mllabs.processor` (#160)

### Changed

- `Project.pending_trials(experimenter)` returns exactly what `exp()` would
  run: Trials interrupted partway are included, and ones defined against
  another pipeline version are not
- `MetricCollector.get_metrics` columns are `(outer, inner, split)`, numbered
  by the stored folds, so a missing fold stays visibly missing
- A model that did not ask for a GPU no longer gets GPU params just because
  `gpu_id_list` was given. LightGBM, XGBoost and CatBoost models that relied on
  it now run on the CPU; set `'gpu': 'yes'` to keep them on the GPU (#158)
- With `n_jobs > 1`, LightGBM, XGBoost and CatBoost models each get the
  available cores divided by the number of workers. XGBoost and CatBoost used
  to claim every core in every worker, and LightGBM was fixed at one thread
  even when `n_jobs` was given; a thread count set in `params` is now kept.
  A custom adapter's `get_params` takes `n_threads` in place of
  `single_worker`, and `get_fit_params` no longer receives either (#158)
- Projects created by earlier releases are not migrated: publishing a new
  Pipeline version in one fails, and its Collectors keep the paths they were
  stored with. Create the project again (#158)
- `CatConverter`, `CatOOVFilter` and `CatPairCombiner` write a whole float as
  `'1'` instead of `'1.0'`, and treat a Polars float NaN as missing. On pandas,
  one missing value turned an integer column into float, and `CatOOVFilter`
  then dropped every value as unseen (#160)
- An unsupported Trial or Predictor `method`, or `fit_predict` on a class
  without `predict`, is refused before training instead of after (#160)
- `CrossFitTransformer` refuses a `cv` that does not predict every row exactly
  once, such as `TimeSeriesSplit`; rows without a prediction were filled
  with 0 (#160)

### Removed

- Unused helpers in `mllabs.processor._dproc` (`get_type_vars`,
  `join_and_assign`, `combine_cat`, `replace_cat`, `rearrange_cat`,
  `split_preprocessor_var`) and the `_imputer` module, which could not run (#160)
- `MetricCollector.get_metrics_agg` — use
  `project.analysis.metric(experimenter, collector).summary()` or
  `.leaderboard()`
- `PipelineStore.load_builder`, which nothing used and whose result wrote to
  the original database when edited. `v{n}_builder.pkl` is still written (#158)

### Fixed

- `exp()` clears an outer fold before re-running it, so a re-run interrupted
  partway no longer reads as complete or mixes old inner results with new ones
- `Trainer.process` and `ProcessCollector` no longer need the target columns
  in the data they predict on; `ProcessCollector` used to fail the Trial itself
- `Inferencer` resolves the input of a node that takes only `y` (e.g.
  `LabelEncoder`) instead of raising `KeyError`
- A Collector's default storage location follows its registry instead of being
  stored as a path. A project opened from another working directory found no
  collected results, and `remove_collector`/`exist='replace'` on a copied
  project deleted the original's. An explicit `path=` is stored as an absolute
  path (#158)
- Pipeline version files are located from the project's own `pipeline/`
  directory. A moved or renamed project could not load or build a Pipeline, and
  `remove_pipeline_version` on a copied project deleted the original's files
  (#158)
- `Trainer.train` refuses a different definition under a name that is already
  trained. It used to store the new definition and keep the old model, and
  `to_inferencer()` shipped that pair. A refused call no longer registers any
  of the Predictors it was given (#158)
- GPU detection recognises LightGBM's `device='cuda'` and `device_type`, and
  XGBoost's `device='gpu'`; LightGBM's `'cuda'` is no longer replaced by
  `'gpu'`. NN models follow `'gpu': None` and a CPU `device` (#158)
- Training Predictors with `n_jobs > 1` no longer overwrites the native output
  of the node workers; it goes to `predictor_{i}.log`, which
  `get_worker_logs()` returns as `'predictor_{i}'` (#158)
- `exp()` runs a Trial once when its name is given twice, and takes a single
  name as a string (#160)
- `Trainer.train` and `Project.set_trials` refuse two different definitions
  under one name in the same call. `train` stored the last definition next to
  whichever model finished last; `set_trials` silently kept only the last one.
  `set_trials` also accepts a generator, which used to register nothing
  (#160)
- `CatConverter` and `CatOOVFilter` with `columns=` set to some of the columns,
  and `ExprProcessor` overwriting an existing column, work as Pipeline nodes
  instead of failing on a column count mismatch (#160)
- `CatConverter` converts numeric numpy columns to strings; they came back as
  numbers (#160)
- `PolarsLoader` reads a column that is integer in one file and float in
  another as float instead of failing to parse it (#160)
- `ImbLearnSampler` resamples `sample_weight` along with the rows when the
  sampler only selects existing ones, and otherwise says why it cannot. The
  weights used to keep their old length (#160)
- `get_gpus()`/`get_idle_gpu()` no longer raise when `pynvml` is installed
  without an NVIDIA driver or `CUDA_VISIBLE_DEVICES` holds UUIDs, and follow the
  order of `CUDA_VISIBLE_DEVICES` when reading from `nvidia-smi`
  (#160)
- `NNClassifier`/`NNRegressor` accept missing values in string categories, as
  documented (#160)
- `random_state` of `NNClassifier`/`NNRegressor` also seeds weight
  initialisation and dropout, so the same seed gives the same model. It sets
  TensorFlow's global seed; the numpy and Python ones are restored after `fit`
  (#160)
- `best_epoch_` of the NN estimators is the best epoch found by early stopping,
  not the last one run (#160)
- A Trial whose metric is NaN on every fold no longer turns the scores of the
  other Trials into object columns (#160)
- `CrossFitTransformer` gives a class missing from a fold's training rows
  probability 0; a fold trained on one class used to get 1.0 for both. It also
  works for regressors with the default settings and for string labels (#160)
- `PolarsLoader` keeps the value of large integers in a column with nulls
  (`123456789` was read as `123456792.0`), reads CSV files without numeric
  columns, and supports other `read_method`s such as `read_parquet` (#160)
- `get_type_pd(f32=False)` returns `float64` instead of `float32` (#160)
- Nodes without an `X` edge, such as `LabelEncoder`, process Polars data and
  single rows (#160)
- `fit_predict` Trials score new data with `predict`, and models with several
  targets get one output column per target (#160)
- `CatOOVFilter` accepts a non-string `missing_value` on pandas, `CatConverter`
  Polars booleans, and `FrequencyEncoder` numpy arrays holding `None`; a Polars
  column named `count` no longer breaks the latter and `CatOOVFilter` (#160)
- `CatPairCombiner` can be cloned by scikit-learn (#160)
- A transformer that returns its input no longer renames the caller's
  columns (#160)
- README and docs examples run as written, and descriptions of the adapter
  interface, GPU settings and Collector registration match the code
- The README says that cuDF is supported only in part: it works with XGBoost,
  but not with scikit-learn, LightGBM, CatBoost, scikit-learn metrics or the
  built-in processors (#160)

### Performance

- `CatOOVFilter` and `CatPairCombiner` work on category codes instead of
  turning every pandas row into a string: on two categorical columns of a
  million rows, 0.36 s per `transform` became 0.01 s and 0.03 s (#160)

## [0.11.0] - 2026-12-24

Data gets the version control a Pipeline already had (#151). Datasets live in
a named, versioned `DataStore`; a run binds `(name, version)` instead of
holding a dataframe, and moving to a new version drops exactly what the
changed columns invalidate. Data versioning is a separate axis from Pipeline
versioning.

Alongside it, the API fixes found while building the Kaggle S6E7 example on
the library (#150).

### Added

- `DataStore` (`project.datasets`): named datasets with versions from 1.
  `set(name, df)` compares by value and reuses the latest number when nothing
  differs. Each column records `since` (the version its values date from) and
  each version `rows_since`, so `diff(name, old, new)` and rebinding never load
  old data. Loaded versions are shared while held (`WeakValueDictionary`)
- `DataWrapper.diff_from(old)` — value comparison of two datasets
  (`rows_changed`/`added`/`removed`/`changed`) across pandas, polars, cudf
  and numpy
- `Experimenter`/`Trainer` `data_stale(version)` previews and
  `rebind_data(version)` moves a run to another version of its dataset —
  newer or older. A split-input change (rows, or a `splitter_params` column)
  recomputes splits and drops everything; otherwise nodes, Trials and
  Predictors are dropped only if they read a changed column or a dropped node.
  Trainer Predictors go back to `init`, not `retired`
- `Project.update_data(experimenters=True, trainers=False, dry_run=False)`
  rebinds managed runs to their dataset's latest version, checking them all
  first, and reports the cost per run
- `Project.data_bindings()` and `Project.remove_data_version(name, version)`,
  which refuses the latest version and any version a run or Collector is
  bound to
- `experiment_hist`, `node_hist` and `collect_hist` record the `data_version`
  each row ran on; every `get_hist` filters by it, the error reports carry it,
  and `Inferencer.trainer_spec` gains `data_name`/`data_version`
- Collectors that read a dataset name it in `params` (the class declares
  which param via `data_param`); the version is pinned at registration in a
  new `data_version` column
- `ListTrials(combos, ...)` — the explicit-list counterpart to `GridTrials`
  for `Project.make_trials`, for batches that are not one shared sweep (e.g.
  a bake-off where `processor` differs per entry). Shared defaults, per-entry
  overrides; `params` merge by key, `edges` combine with `+`/`-` like
  `Trial.chain` (#150)
- `TrialStore.list_trials(name=, processor=, method=, pipeline_version=,
  src_trial=, tag=, desc=)` filters in SQL; `desc` is a substring match and
  `tag` checks list membership (#150)
- Project proxies over a named Experimenter: `get_collector`,
  `get_collect_hist`, `build` and `exp` — the latter two wrap the call in
  `os_log()` by default (`os_log=False` to opt out) (#150)
- `Project.remove_error_trials(experimenter=None)` removes every Trial with
  an errored fold (#150)
- Run timestamps: `info['started_at']` when a job starts, and a
  `recorded_at` column on `node_hist`/`experiment_hist` when its row is
  written (#150)
- `CatConverter(safe_cast=True)` and `PolarsLoader(safe_cast=True)` route
  numeric category names through strings, so xgboost does not reject float
  category names and polars can cast numeric columns to `Categorical`

### Changed

- `Project.add_experimenter`/`add_trainer` are now
  `set_experimenter`/`set_trainer` with `exist='error'` (default) /
  `'skip'` / `'replace'`, the same modes as `set_collector` (#150)
- `set_experimenter(name, data, ...)`/`set_trainer(name, data, ...)` take a
  dataset name, required, and `data_version=` (latest when omitted).
  `Experimenter`/`Trainer` take a `DataStore` and a name;
  `load_experimenter(path, datastore)`/`load_trainer(path, datastore)` read
  the binding from the run's own meta
- `ProcessCollector`'s `ext_data` param is a dataset name, not
  `'@ext:name'`
- `Collectors.remove_collector` (and `set_collector(exist='replace')`) also
  delete the collector's storage directory and its `CollectHist` rows
- `Collector.abort_node(node, outer_idx)` takes the failed fold's outer
  index and drops only that outer's buffer; a custom Collector overriding it
  must take the new argument (#154)
- `StackingCollector.get_dataset(..., method=)` picks the inner-fold
  aggregation at read time (`None` keeps the constructor's). Inner results
  were always stored raw for this; there was no way to use it (#154)

### Removed

- `Project(path, data=)`, `Project.data`, `Project.set_data`,
  `stale_nodes(data=)`, `Pipeline.stale_nodes_for_data`
- `aug_data` everywhere, `data_key`, the project-level `data.pkl`
- `ExtDataProvider` (`project.ext_data`), `Resolver` and the `'@ext:name'`
  syntax — spec resolution calls the pure `_serialize` functions directly
- `Project.add_experimenter`/`add_trainer` (renamed, see Changed)
- `OutputCollector`'s `include_target` param, accepted and never read (#154)

### Fixed

- A `sample_weight` edge now weights the validation side of `eval_set` too,
  not only the training fit — early stopping and eval metrics were silently
  unweighted. LightGBM (`eval_sample_weight`) and XGBoost
  (`sample_weight_eval_set`) get a weight list matching `eval_set`; CatBoost
  gets weighted `Pool`s; `NNClassifier`/`NNRegressor` gain
  `fit(eval_sample_weight=)` and also weight their `validation_fraction`
  auto-split (#150)
- `ListTrials` merged an entry's `edges` as a plain dict override, ignoring
  `+`/`-` continuation (#150)
- Leakage through a plain-`fit` node below a cross-fitting one: its train
  output was computed from its ancestors *re-processing* train (e.g. a
  `CrossFitTransformer`'s full model) instead of their fit-time outputs
  (`result.pkl`, the out-of-fold values it was fitted on). It now reads the
  fit-time outputs, so downstream Trials see the numbers this node was
  fitted on. Pipelines with that shape produce different train inputs (#154)
- `Experimenter.reset_nodes` and `build(rebuild=True)` left downstream nodes
  built — fitted on the old ancestor's outputs, which a rebuilt ancestor
  need not reproduce. They now cascade to every descendant, as
  `Trainer.reset_nodes` already did; `rebuild` rebuilds them too and
  `reset_nodes` returns what it reset (#154)
- `CrossFitTransformer` silently ignored `sample_weight`: `fit_transform`
  swallowed it in `**fit_params`, so a node with a `sample_weight` edge
  trained both its out-of-fold and full models unweighted. `fit` and
  `fit_transform` now take `sample_weight`, slicing it per CV fold (#154)
- `ProbToLabel` read its class list from the first outer fold's test split
  only, so a class absent from that split shifted every label after it —
  metrics were computed against the wrong labels without an error. Classes
  now come from every row of the fold (#154)
- `NNClassifier`/`NNRegressor` fed pandas integer categoricals to their
  embedding lookup as category *codes* while the vocabulary held category
  *values*. Non-contiguous categories (e.g. `[5, 7, 9]`) were almost entirely
  out-of-vocabulary, even on training data; `0..K-1` categories happened to
  line up on the fit frame but shifted on any frame with a different category
  set. Values are now fed; missing stays out-of-vocabulary. String
  categoricals and polars were unaffected (#154)
- `NNClassifier`/`NNRegressor` fed integer categories that were exactly
  `0..K-1` at fit straight into `Embedding(K)`, with no out-of-vocabulary
  slot: an unseen value or a missing one was silently clipped onto an
  existing category (a `7` read as the `3`). Such columns now go through
  `IntegerLookup` like any other integer vocabulary (#154)
- A fitted node or Predictor that failed to save (an unpicklable attribute,
  a full disk, a process killed mid-write) left a partial `obj.pkl`, which
  reads as `'built'`: the next build skipped it and its readers failed later
  on load. The failure also escaped the executor — aborting the rest of a
  single-process build, or killing a worker so the job showed up only as
  `WorkerLost`. Artifacts are now written to temp files and moved into
  place once both pickled, `obj.pkl` last, and a failed save is that job's
  error (#154)
- Under `n_jobs > 1`, a job whose inputs failed to pickle for the worker
  (a `MemoryError` on large data, an unpicklable value) raised out of the
  dispatch loop and ended the whole run, losing in-flight results. It is
  now that job's error, and the run goes on (#154)
- A job that fit without an `X` or `y` edge raised `KeyError` after the fit,
  reading its train shape outside the error handling; `train_shape` is now
  `None` (#154)
- A node build job that could never run — its input node failed, or was
  never built and wasn't part of the build (`build(nodes=['child'])` with
  the parent unbuilt) — vanished: no error, no history row, and counted as a
  success in `Build complete: n/M`. It is now recorded as a `'Blocked'`
  error naming the missing input, transitively down the graph (#154)
- `DataCache` sized every entry as a few bytes: what it holds is a
  `DataWrapper`, which it measured with `sys.getsizeof`. The byte budget
  never filled and nothing was evicted. Entries are now sized by their
  native data (#154)
- A `PredictProcessor` with a polars `y` named its `fit_process` output
  `{node}__t_a_r_g_e_t` (the column name joined character by character);
  `fit` already named it `{node}__target` (#154)
- `CatOOVFilter` left polars nulls null instead of mapping them to
  `missing_value`, unlike pandas and numpy (#154)
- `FrequencyEncoder(normalize=False)` raised `SchemaError` on polars input
  (#154)
- `FrequencyEncoder` treated polars nulls differently from pandas: it
  counted them at fit (shrinking every normalized frequency) and returned
  null for them at transform. Nulls are now excluded at fit and encoded as
  `0`, as with pandas (#154)
- `FrequencyEncoder` counted float NaN as a value on polars and numpy input;
  pandas leaves it out. NaN is now excluded at fit like null and encodes as
  `0` (#154)
- `mllabs.nn` cast integer categories to `int32` for the model input, so a
  value beyond the int32 range (a hashed ID, say) wrapped onto another value
  or the OOV slot without a word. They are fed as `int64`, which
  `IntegerLookup` uses anyway (#154)
- `PredictProcessor` raised `TypeError` building the output name when `y`'s
  column names are integers — an unnamed pandas Series or a numpy array
  (#154)
- A Trial failing on one inner fold left Collectors that aggregate over inner
  folds (`StackingCollector`, `ModelAttrCollector`, `ProcessCollector`)
  unable to ever complete that outer fold: the failure discarded the node's
  whole in-memory buffer, other outer folds included, and the inner folds
  that had finished were `'built'` and never ran again. The same happened
  to a run interrupted mid-outer and resumed in a new session. `exp()` now
  re-runs the whole outer fold when any of its inner folds is not `'built'`,
  and a failure drops only that outer's buffer (#154)
- `StackingCollector` and `ModelAttrCollector` kept finished outer folds in
  memory until every outer fold was in, so a restart lost them; a
  `ModelAttrCollector` answered partial results in-session and nothing after
  reopening. Both now write each outer fold to disk as it completes (#154)
- `OutputCollector` wrote a `None` result to disk, so a fold recorded
  `'empty'` still showed up in `has_node` and `get_outputs` (#154)
- `ModelAttrCollector.get_attrs_agg` raised `AttributeError` on a fold whose
  collect returned nothing; such folds are skipped (#154)
- `MetricCollector.get_metrics_agg` and `StackingCollector.get_dataset`
  return `None` when nothing was collected, like the other getters, instead
  of `AttributeError`/`ValueError`. Directory-based Collectors no longer
  raise `FileNotFoundError` when listing nodes before anything was
  collected (#154)
- `ProcessCollector.get_output` dropped the external data's index (#154)
- `StackingCollector.get_dataset` silently left the target out when the
  Connector had no `'y'` edge. It now falls back to the DataSource's
  declared `targets`, and raises when there is neither (#154)
- `TqdmProgressSession` left a reference to its closed widget in the cell
  output, so a reopened notebook showed "Error displaying widget: model not
  found". The output is now blanked when the session ends (#154)

### Performance

- valid/test outputs reuse cached ancestor outputs instead of recomputing
  the whole chain, and test outputs are cached too — every Trial × fold used
  to re-run the preprocessing chain for its test inputs. A node read more
  than once in one call is resolved once even without a cache, and
  `Trainer.process`/`Inferencer.process` share ancestors across Predictors
  within a split (#154)
- DataSource segments copy only the columns they select, not every column
  of the fold's rows (#154)
- The test split is prepared only when a matched Collector needs test
  output — never for node or Predictor jobs — instead of for every job and,
  with `n_jobs > 1`, pickled to a worker for nothing. A custom Collector that
  reads `context['input'][2]` must declare `need_output_test` (#154)
- `ProcessCollector` external data goes through the fold cache like the
  fold's own splits, so the preprocessing chain runs once per fold rather
  than once per Trial × fold (#154)
- Node build readiness is answered from memory: each job's input nodes are
  worked out once and checked against what is built, instead of re-parsing
  every job's edges and stat-ing every input's `obj.pkl` on each dispatch
  cycle — O(jobs² · inputs) filesystem calls under `n_jobs > 1` (#154)
- `CatOOVFilter` and `FrequencyEncoder` transform with vectorized pandas
  and native polars expressions instead of a per-value Python loop /
  `map_elements` (#154)
- `ProcessCollector` no longer pickles its attached Experimenter — data,
  fold flows and all — into every worker under `n_jobs > 1`; its
  `__getstate__` had dropped the base class's exclusion (#154)
- A `ProcessCollector`'s external dataset is read when first needed — a
  matched Trial's inputs, or `get_output` — instead of whenever its
  Experimenter is opened, which `Project.experimenters` does for every
  Experimenter on any access (#154)
- `SHAPCollector` no longer computes and stores SHAP values for the valid
  split, which no analysis method read — one explainer call per fold (#154)
- `CollectHist` writes a fold's outcomes in one connection instead of one
  per Collector; `MetricCollector` creates its table once instead of on
  every push, and `get_metrics` reads all nodes in one query (#154)

### Breaking, no migration

Experimenter/Trainer meta, `collectors`, and all three history tables gain
columns. A project directory created before this release will not open
against it.

A pickled `NNClassifier`/`NNRegressor` with a `0..K-1` integer categorical
column was built without a lookup layer; its weights no longer fit the
rebuilt architecture, so it will not load.

`StackingCollector` and `ModelAttrCollector` results are stored per outer
fold (`{node}/{outer}.pkl`); results collected before this release are not
read.

## [0.10.0] - 2026-08-17

Closes out the "agent-workable surface" milestone. 0.9.0 made a project's root
self-contained; this release makes that root worth talking to: state that used
to require hand-joining several stores now has one owner, every remaining
definition — including a Collector's `params` — is plain data, and adopting a
new Pipeline version no longer destroys a trained Predictor under a name
(`reset`) that means the opposite everywhere else.

### Added

- `Project` now owns the dataset, exactly one pipeline with a version
  lifecycle, and the live run objects it hands out — `experimenters`/
  `trainers` return the same object on repeat access. `add_experimenter`/
  `add_trainer` are add-only; an existing run is reached through
  `project.experimenters[name]`, never re-created by accident (#128)
- Pipeline versioning: `build()` publishes and mints a version only when the
  definition actually changed; `draft()` returns the same snapshot
  unregistered, for previewing without committing. A project is seeded with
  v0 — the empty Pipeline, published — so "nothing built yet" is a real row,
  not an absence
- `Trial` and `Predictor` carry `pipeline_version` as part of their own
  definition rather than a note on the history row. `Project.set_trial(s)`
  stamps the latest published version, `Trainer.train` stamps its own adopted
  version, `Predictor.from_trial` copies it. `exp()`/`train()` refuse a stamp
  that does not match the adopted version — but only where a job would
  actually be created, so re-handing an already-finished round stays a no-op
  rather than an error
- Trial authoring moved to the project: `Project.set_trial(s)` registers
  (returning only what was added or changed) and freezes a name once it has a
  `'built'` fold behind it, so a redefinition cannot leave old results
  describing a definition that never produced them. `Experimenter.exp(names)`
  runs by name, expanding the fold grid itself and resuming from what is
  already `'built'` (#126)
- `Trial.chain(name, **overrides)` derives one Trial from another —
  `src_trial` reference, partial `params` merge, `+`/`-` edge combination,
  overrides read by presence so `adapter=None` can clear a field.
  `Project.chain_trial(src_name, name=None, **overrides)` composes lookup,
  naming and registration. `TrialStore.next_name`/`next_seq` mint a
  persisted, project-wide, assign-never-derive name counter (#132)
- `GridTrials` replaces the free `make_trials` function: combo generation
  carries no name concept at all, fixing a defect where growing or shrinking
  a sweep silently renamed sibling combos. `Project.make_trials(name,
  generator)` mints names and registers in one call (#132)
- `compare_specs({name: spec})` diffs any `ProcessorSpec` mapping — Trial
  specs or Pipeline node specs alike — into per-processor `common`/`diff`,
  replacing the Pipeline-only `compare_nodes` (#132)
- `Collectors` moved to a per-Experimenter registry
  (`{exp path}/collectors`), fixing silent overwrite when two runs shared a
  Trial name. `exp(names, collectors=)` selects by name from the run's own
  registry (#135)
- Predictor lifecycle gains a `status` column (`init`/`trained`/`retired`/
  `error`); a Pipeline version switch **retires** a Predictor whose inputs
  changed — terminal, never retrained again — instead of silently dropping
  its artifacts under `reset`, which means the opposite for a node.
  `Trainer.retiring_predictors(pipeline)` previews the cascade before
  adopting (#133)
- `Project.publish_pipeline(experimenters=True, trainers=False,
  dry_run=False)` builds, adopts across every Experimenter and reports the
  cost in one call. Trainers stay out by default — adopting there can retire
  trained Predictors, which a mere experiment-side publish should not do
  (#133)
- `Project.uncollected_trials` / `Experimenter.uncollected_trials`: Trials
  that ran but that a Collector kept nothing for. Replaces a hand-rolled join
  that looked for a *missing* history row and so silently dropped Trials
  whose collection had recorded `'error'`
- `Project.stale_nodes()` / `Experimenter.stale_nodes(pipeline)` /
  `Trainer.stale_nodes(pipeline)`: preview which artifacts a Pipeline
  adoption would drop, before adopting it. `set_pipeline` now calls the same
  implementation the preview does, so the two cannot drift (#130)
- `error_nodes`/`error_trials`/`collect_errors` return lists of dicts —
  identity columns plus the flattened failure — instead of formatted
  strings, so calling code can act on a failure instead of parsing a report
  (#130)
- `ExtDataProvider` (`project.ext_data`): a named registry for data beyond
  the main dataset — a held-out test set, `aug_data`, a Collector's external
  data — read fresh from disk on every access rather than cached, since this
  data is not recomputable if evicted. `Resolver` (`project.resolver`) adds
  `'@ext:name'` resolution on top of the existing ref-resolution machinery
  and is threaded through Experimenter, Trainer and Collector construction
  (#131)
- Collector `params` is now a plain, JSON-validated `TEXT` column instead of
  an unvalidated pickle file — `set_collector` rejects a live collector,
  connector or params value the same way a Pipeline node rejects a live
  processor (#131)

### Changed

- `Inferencer` no longer has a Project-managed path, factory or loader —
  `to_inferencer()` re-reads already-durable Trainer objects rather than
  fitting anything, so a project-managed copy would only drift from the
  original. Provenance instead rides inside the artifact as `trainer_spec`
  (name, pipeline_version, n_splits, splitter ref/params — strings and
  primitives only), read with `.get()` so pickles saved before this release
  still open (#129)
- `DataFlow`/`TrainDataFlow` read artifacts on demand instead of loading a
  fold's entire node set at construction, so reopening a built run no longer
  materialises every processor and intermediate dataset in the grid up
  front. Train output now goes through `DataCache` under the same byte
  budget as valid/test, instead of an uncapped per-flow dict (#138)
- `Project.__init__` no longer takes `aug_data` — it is just a named entry
  in `ext_data` now, referenced as `'@ext:name'` wherever `aug_data=` is
  accepted (#131)

### Removed

- `Project.aug_data` / `set_aug_data` — see `ExtDataProvider` above
- `Project.collectors()` / `collectors_path()` and the project-root
  `collectors/` directory — Collectors are per-Experimenter now (#135)
- `PipelineBuilder.compare_nodes` — use `compare_specs({name: spec})` (#132)
- Free-function `make_trials` and its `{name}_{idx}` naming scheme — use
  `GridTrials` with `Project.make_trials` (#132)
- Pipeline `archived` status — a version is `draft` or `published` with no
  demotion, since a demoted pickle would go on claiming to be current.
  `remove_pipeline_version` refuses the *latest* version instead of
  requiring `archived` (#143)
- `Project.inferencer_path` (#129)

### Fixed

- `reset_nodes()` on a Trial deleted the artifact but left the fold recorded
  as `'built'` in `experiment_hist`, silently skipping it on the next
  `exp()`. A Trial now persists nothing at all — the executor distinguishes
  job kinds with an explicit `store`/`chained` pair instead of inferring
  them, so the two skip gates can no longer disagree (#127)
- There was no way to fully remove a Trial — definition, every Experimenter's
  history, and collected data together. `Project.remove_trial(name)` now
  does all four stores it touches (#127)

### Breaking, no migration

Several schema changes ship with no upgrade path — a Pipeline `versions`
table with no `status` column, `trials`/`predictors` gaining
`pipeline_version`/`status` columns, Collector `params` moving from a pickle
file to a `TEXT` column. A project directory created before this release will
not open against it.

## [0.9.0] - 2026-08-05

A rework of how a project, a pipeline and a run relate to each other. **Almost
every entry point changed shape**; code written against 0.8.x will not run
unmodified. Three ideas drive the rest:

- **`Project` is the root.** It owns the directory layout and what is genuinely
  project-wide; a run owns its own state and reopens from its own directory.
- **Definitions are declarations.** A processor is named by string, inputs by a
  DSL string, params by plain data — nothing is imported or instantiated until
  it runs.
- **Identity is by value.** No content hashes, no generation counters. Staleness
  is a field-by-field diff between two Pipeline versions.

### Added

- `Project` (`mllabs/_project.py`): owns the directory layout, the pipelines,
  the `Collectors` registry, the `TrialStore`, the shared cache, and an index of
  run names. Factories: `pipeline_builder`, `collectors`, `experimenter`,
  `trainer`, `load_experimenter`, `load_trainer`, `build_pipeline`,
  `load_pipeline`, `list_pipeline_versions`
- `PipelineBuilder` → `Pipeline`: a mutable, SQLite-backed builder and the
  immutable node graph `build()` produces. `Experimenter`/`Trainer`/`Inferencer`
  accept only the built form, so editing a builder cannot leak into a run in
  progress. `Project.build_pipeline()` persists each build as the next version
- `Trial` and `make_trials` (`mllabs/_trial.py`), `TrialStore`: models moved out
  of the Pipeline. A Trial is a candidate being compared, so definitions and
  per-fold outcomes live in a project-wide store
- `Predictor` and `PredictorStore`: the Trainer-side counterpart. A Predictor is
  a decision already made, so it carries provenance (`src_trial`,
  `src_experimenter`) via `Predictor.from_trial()` and its registry is
  per-Trainer
- `ProcessorSpec`: the single execution-unit representation nodes, Trials and
  Predictors all resolve to — `name`, `processor`, `edges`, `method`, `adapter`,
  `params`
- edges DSL (`mllabs/_edge_dsl.py`): `{a, b}` set literals, regex patterns,
  `node:(...)` namespaces, `+`/`-`/`&`, Python slices, and `@selector` suffixes
- Built-in dtype column selectors: `@numeric`, `@categorical`, `@binary`,
  `@float`, `@int`, `@string`
- `Collectors` registry with `CollectorStore`: definitions persist as parts to
  reassemble — a plain-text row plus pickled constructor params — never as a
  pickled instance. `set_collector` writes through
- `CollectHist`: one row per (collector, experimenter, node, outer, inner), with
  `status` split into `'collected'` / `'empty'` / `'error'`. `'empty'` is the
  point — a mis-set `output_var` and a crash both produced `None` before
- `Experimenter.open_os_log()` / `close_os_log()` / `os_log()`: capture
  OS-level (fd 1/2) output from native libraries, per worker when `n_jobs > 1`
- `stack_evals_result` (`mllabs/adapter/_base.py`), shared by all four adapters
- `Trainer` is exported from the package root
- Full documentation rewrite, including a page for the edges DSL

### Changed

- **`edges` is a DSL string**, not a list of `(node_name, var_spec)` tuples, and
  stays one through inheritance, storage and comparison. Columns are resolved
  only at execution time, against real data. `set_grp`/`set_node` validate
  structure alone
- **`processor` must be a `"module.ClassName"` string.** Class objects are
  rejected at definition time. `adapter` takes a string or a `{"__ref__": ...}`
  spec, and `params` takes plain data or ref specs — all resolved only when a
  processor is constructed. This is also a correctness fix: `Connector` compares
  `processor` as a plain string, so a class-defined node could never match a
  string-configured Connector, silently collecting nothing
- LightGBM `early_stopping` must be given as a dict of kwargs; a callback
  instance is no longer accepted. `mllab_sampler` must be a ref spec
- `Experimenter` and `Trainer` take no `Project` — only a `cache`. Each builds
  its own store from its path, keeps its own `pipeline.pkl`, and reopens with
  `Experimenter.load_experimenter(path, data)` / `Trainer.load_trainer(path, data)`.
  `(pipeline_name, pipeline_version)` survives as provenance only
- `set_pipeline(pipeline)` takes an already-built Pipeline object
- `Experimenter.exp(trials, trial_store, ...)` takes explicit
  `(trial, outer_idx, inner_idx)` triples and a required `trial_store`
- `Trainer.train(predictors)` takes what to train directly
- Pipeline definition is stored in SQLite, editable without a live kernel
- `MetricCollector` writes to `metrics.db` as each inner fold completes,
  replacing per-node pickle files (#120)
- `NodeStore` is per run rather than per fold, and owns both artifacts and
  history; `DataCache` is keyed by a per-flow scope id
- `Trainer` accepts a native DataFrame as well as a `DataWrapper`; `wrap()` is
  idempotent

### Removed

- Node `role` and the "stage" vocabulary. A Pipeline holds nodes only
- Head nodes in the Pipeline — they are Trials and Predictors now
- The `finalized` node state, and the Experimenter's open/closed session:
  `finalize`, `reinitialize`, `close_exp`, `reopen_exp`, `open`, `close`,
  `status`
- Node `serial` and `Trial.content_key` — superseded by value comparison
- `Experimenter.create` / `load` / `set_grp` / `set_node` / `add_collector` /
  `get_collector` / `collect` / `get_collect_status` / `add_trainer` /
  `process_ext`
- `Trainer.select_head`, `Trainer.set_predictors`, `Trainer.load`
- `Collector.save` / `load` and `Collector.warnings`, which was excluded from
  neither `__getstate__` nor the worker round trip and so only ever worked in a
  single process
- `Inferencer.selected_heads` → `selected_predictors`

### Fixed

- A worker killed by the OOM killer or a native segfault no longer strands the
  rest of the pool: `wait()` reports a closed pipe as readable, the resulting
  `EOFError` escaped before the stop sentinel was sent, and the surviving
  workers blocked forever holding memory and CUDA contexts. Worker death is an
  outcome now and shutdown moved into a `finally`
- Ragged `evals_result` curves (CatBoost records `eval_metric` on its own
  cadence) no longer break collection; all four adapters shared the same latent
  `pd.DataFrame({metric: list})` construction
- `stack_evals_result` pins whether padded positions survive, which pandas 2.x
  and `future_stack` disagree on — the same code gave different output per
  environment
- Multi-worker executor read completed artifacts from the flow's store instead
  of the one it was passed, failing once a Trainer fed Predictors from the node
  flow while storing them elsewhere
- `Trainer.process()` lost Predictor edges after a reload and silently yielded
  nothing
- Executor errors are keyed by full job identity, so a trial failing on several
  inner folds no longer loses all but one, and the success count is right
- `ProbToLabel` had never been migrated to the DSL and was silently broken
- `Collector` failures are recorded and no longer interrupt a run; an exception
  in the parent's `push` used to orphan the worker pool

## [0.8.0] - 2026-05-16

### Added

- `CrossFitTransformer` (`mllabs/processor/_crossfit.py`): sklearn-compatible OOF meta-feature generator for stacking
  - `fit_transform`: generates OOF predictions via CV splits; fits full estimator on all data
  - `transform`: applies full estimator fitted during `fit_transform`
  - Supports `predict_proba`, `predict`, and any estimator method; output column names derived from estimator class and classes
- `ProbToLabel` (`mllabs/collector/_metric.py`): wraps a label-based metric function with `predict_proba` → label conversion
  - `var` accepts edges-compatible variable spec (`str`, tuple, list) to fetch label classes from experimenter via `on_attach`
  - `thresholds`: `None` = argmax, `float` = binary threshold, `list` = per-class multiclass thresholds with argmax fallback
- `Inferencer.process(nodes=...)`: optional parameter to select a subset of head nodes; preserves ordering, raises `ValueError` on unknown names
- `Experimenter.get_collect_status(collector, nodes=None)`: returns `{node: status}` for collector-matched head nodes; statuses: `'collected'`/`'not_collected'`/`'finalized'`/`'error'`
- `sample_weight` edge key support: passed automatically to `fit()` via adapter pipeline; polars→pandas conversion applied in `LightGBMAdapter` and `CatBoostAdapter`; `NNClassifier`/`NNRegressor` propagate through `_make_tf_dataset`, `fit`, `_split_val`

### Changed

- `Collector` base class: `on_attach(experimenter)` / `_on_attach(experimenter)` lifecycle hooks added
  - `Experimenter.add_collector` and `collect` both call `on_attach`; experimenter identity check skips redundant re-init on repeated calls
  - `_experimenter` excluded from pickle (`save()` and `__getstate__`); reset to `None` on load
- `StackingCollector`: `experimenter` removed from constructor; index/target/data_cls init moved to `_on_attach`

### Fixed

- `MetricCollector`, `ModelAttrCollector`, `SHAPCollector`, `OutputCollector`, `ProcessCollector`: return `None` instead of raising errors when node data is absent (e.g., finalized before collect ran)
- `LMAdapter` multiclass coef concatenation: `intercept_` `expand_dims` axis corrected from 0 to 1 for multiclass `LogisticRegression`

## [0.7.0] - 2026-04-10

### Added

- `DefaultLogger`: new ANSI cursor-movement multi-session progress display — each session occupies one terminal line, redrawn in-place; falls back to plain `print` in non-TTY environments (Jupyter, pipes)
- `ProgressSessionLogger`: renamed from the old `DefaultLogger`; session_cls injection pattern preserved (`TqdmProgressSession` etc.)
- `MetricCollector`, `ModelAttrCollector`, `SHAPCollector`: ad-hoc collection without path — when `path=None`, results accumulate in `_cache` only; all query methods (`get_metric`, `get_attr`, `get_feature_importance`, etc.) work against the cache
- `Experimenter.collect`: calls `_setup(n_outer, n_inner)` before ad-hoc loop so `_flush_outer` triggers correctly for path=None collectors
- `Experimenter.add_collector`: `exist='replace'` mode added
- `NNClassifier`/`NNRegressor`: `device` parameter for explicit GPU assignment (issue #103)
- GPU device profiling and injection interface added to adapters (issue #99)

### Changed

- Collector/Executor architecture fully redesigned for parallel execution (issue #107)
  - Node storage split into `_store.py`, `_flow.py`, `_tracker.py`
  - `DataFlow`/`TrainDataFlow`: encapsulate per-fold data assembly
  - `ArtifactStore`: per-fold artifact read/write abstraction
  - `ExecuteTracker`: progress and state tracking for build/exp runs
  - Collector interface switched to push-based model
- Head node management refactored from `HeadObj` to function-based API (issue #105)
- `Trainer`/`Inferencer` modernized with `TrainDataFlow`/`InferenceDataFlow`

### Fixed

- `SHAPCollector.collect`: second data filter was overwriting `train_data` with filtered `valid_data`; return block was using `train_data['X']` for both train and valid SHAP values
- `Experimenter.remove_collector`: now deletes the collector directory from disk

## [0.6.4] - 2026-03-18

### Added

- `ProcessCollector` (`mllabs/collector/_process.py`): collects predictions on external (test) data during `exp()`
  - Passes ext data through upstream Stage processors via `Experimenter.process_ext()` per outer fold
  - Inner-fold predictions aggregated by `method` (`mean`/`mode`/`simple`); outer-fold aggregated on query
  - `get_output(nodes=None, agg='mean')`: multi-node support with nodes filter (None/list/regex) and column-wise concat
  - Disk-based storage; `save`/`load` roundtrip (ext_data and experimenter not persisted)
- `Experimenter.process_ext(data, node, idx)`: passes external data through upstream Stage fitted processors for a given outer fold, yielding assembled input per inner split
- `Connector(role=...)`: new `role` parameter (`'head'`/`'stage'`) for role-based node filtering; `None` (default) skips the check
- `Pipeline.get_node_attrs`: expose `role` in returned attrs dict

### Fixed

- `Experimenter.load`: prevent `__exp.pkl` corruption when load fails — `__init__` now accepts `_save=False` to skip the initial save; `load()` passes `_save=False`
- `Experimenter.load`: add `OutputCollector` and `ProcessCollector` to `COLLECTOR_TYPES` lookup

## [0.6.3] - 2026-03-14

### Fixed

- `ModelAdapter`: add `get_process_data(data)` — adapters can override to control input type conversion in `process()`; `TransformProcessor` / `PredictProcessor` now use this instead of bare `unwrap()`
- `LightGBMAdapter`: override `get_process_data()` with polars→pandas conversion (mirrors `get_fit_params` behavior)
- `CatBoostAdapter`: version-based polars support (`>=1.3.0`); apply polars→pandas in both `get_fit_params` and `get_process_data` for older versions
- `PolarsWrapper.get_columns()`: handle `pl.Series` correctly (return `.name` instead of `.columns`)
- `TransformProcessor`: handle non-iterable `y_columns` and `str` `result.columns` in `fit_process` / `process`
- `PredictProcessor`: handle non-iterable `y_columns` in `fit`
- `StackingCollector`: wrap `str` `target_columns` in list; use `_data_cls` for `simple` / `mean` / `mode` aggregation

## [0.6.2] - 2026-03-08

### Fixed

- Pipeline: `set_grp()` now recursively invalidates child group attrs cache (`_cascade_clear_attrs`) and node attrs cache — prevents stale adapter/params being resolved when a parent group is updated
- Inferencer: `_get_process_data()` skips `resolve_columns` for DataSource edges (`src_node=None`); uses `var` directly as column spec

## [0.6.1] - 2026-03-07

### Added

- Processor: `TypeConverter(to)` — converts all columns to a target dtype (`'str'`, `'int'`, `'float'`); supports pandas, polars, and numpy
- Pipeline: `desc` attribute on `PipelineGroup` and `PipelineNode` for free-text annotations
  - Not inherited via `get_attrs`, not compared in `diff()` — desc-only changes do not trigger rebuilds
  - Updated silently on `exist='diff'` skip path

### Fixed

- LightGBM adapter: accept `early_stopping` as a plain dict of kwargs; adapter constructs `lgb_early_stopping` internally, eliminating false param-change detection
- Experimenter: collector lifecycle errors (`_start`, `_collect`, `_end_idx`, `_end`) are now caught and stored as warnings instead of propagating exceptions

## [0.6.0] - 2026-03-05

### Added

- `mllabs.nn`: sklearn-compatible neural network estimators (`NNClassifier`, `NNRegressor`) with automatic categorical embedding support
  - Auto-detects categorical columns from pandas `Categorical` / polars `Categorical` dtype
  - Auto-computes embedding dimensions `max(1, min(50, (cardinality+1)//2))`; per-column override via `embedding_dims` dict
  - Modular components: `SimpleConcatHead`, `DenseHidden`, `LogitOutput`, `BinaryLogitOutput`, `RegressionOutput`
  - `hidden` parameter accepts a dict of `DenseHidden` constructor kwargs
  - `fit(X, y, eval_set=None, callbacks=None)` with constructor callbacks and fit callbacks merged; early stopping auto-appended
  - Pickle support via `__getstate__` / `__setstate__` — weights saved only, architecture rebuilt from `col_info_` on load
- `NNAdapter` (`mllabs.adapter`): ml-labs adapter for `NNClassifier` / `NNRegressor`
  - Passes inner-validation fold as `eval_set`
  - Epoch-based progress logging via `_ProgressCallback`
  - `evals_result` exposed as `result_obj` for `ModelAttrCollector`
- `pyproject.toml`: `tensorflow` optional dependency (`pip install ml-labs[tensorflow]`)
- Experimenter: `collect()` accepts `nodes` parameter to limit collection scope
- Docs: nn module user guide (`guide/nn.md`) and API reference (`reference/nn.md`)
- Docs: Concepts index page

### Fixed

- `mllabs.nn._estimator`: guard `import tensorflow` with try/except so tf-free environments can import the package

## [0.5.0] - 2026-02-27

### Added

- Documentation: full MkDocs-based site (Material theme) published to GitHub Pages
  - Concepts: architecture, pipeline, state model, data flow
  - User guides: Pipeline & Experimenter, Trainer & Collectors, Adapters, Processors
  - Serving guide: Inferencer export, save/load, inference
  - API reference: all public classes auto-generated from docstrings via mkdocstrings

### Fixed

- `pyproject.toml`: add `README.md`, fix package description typos

## [0.4.0] - 2026-02-26

### Added
- Processor: `FrequencyEncoder`, `ColSelector`, improved `CatPairCombiner` / `CatConverter` / `CatOOVFilter`
- Processor: X-less `TransformProcessor` support for 1D transformers (e.g. `LabelEncoder`)
- SHAPCollector: `get_feature_importance`, `get_feature_importance_agg` analysis methods
- Pipeline: `exist='diff'` mode for `set_grp` / `set_node` (now default)
- Experimenter: `get_collector`, `remove_collector`, `get_trainer`, `remove_trainer`
- Logger: `rename_progress(title)` method to `BaseLogger` / `DefaultLogger`
- Logger: trailing character cleanup on progress line overwrite
- Examples: Kaggle Playground S6E2 end-to-end notebooks (EDA, feature engineering, modeling)

### Fixed
- Experimenter: `build` `rebuild` parameter not working
- Experimenter: `reopen_exp` losing collector data after `close_exp`
- Experimenter: `close_exp` not persisting status on save
- Experimenter: `exp` error handling not propagating correctly
- Pipeline: `set_grp` not collecting affected nodes when only edges change
- Adapter: safe recursive params comparison and `__eq__` for diff mode
- Processor: `CategoricalPairCombiner` output dtype to Categorical
- ExpObj: error state not persisted to disk (`error.txt`)
- Experimenter: parameter order normalized to `(node, idx)` in `get_node_output` family
- Inferencer: `process` now returns native pandas/numpy (unwrapped)

### Refactoring
- Experimenter: replace error stack trace logging with `show_error_nodes`
- Experimenter: encapsulate internal `collectors` / `trainers` dicts behind accessor methods

## [0.3.0] - 2026-02-20

### Added
- Inferencer: apply trained pipelines to new data with automatic split aggregation
  - `Trainer.to_inferencer(v)` extracts trained Processors into a standalone Inferencer
  - `process(data, agg)` supports mean/mode/callable/None aggregation
  - Single-file save/load, fully independent of Trainer

### Fixed
- StackingCollector: fix `get_dataset` shape mismatch error
- StackingCollector: preserve target data type in `get_dataset`
- MetricCollector: fix FutureWarning by adding `future_stack=True`

### Changed
- StackingCollector: add `experimenter` to constructor, remove `include_target`
- StackingCollector: remove `experimenter` from `get_dataset`, add `include_target`
- StackingCollector: pre-build index and target at construction time, remove `_build_sort_order`

## [0.1.0] - 2026-02-12

### Added
- Pipeline: DAG-based node graph management with groups and edges
- Experimenter: experiment execution engine with LRU caching and state management
- Trainer: cross-validation training pipeline with split management
- ExpObj/TrainObj: per-node build and experiment object lifecycle
- Collectors: MetricCollector, StackingCollector, ModelAttrCollector, SHAPCollector, OutputCollector
- Adapters: scikit-learn, XGBoost, LightGBM, CatBoost, Keras
- Processors: categorical encoding, imputation, pandas/polars utilities
- Data support: pandas, polars, cuDF, NumPy via DataWrapper
- Connector: flexible node matching with regex, edges, and processor filters
- Filters: DataFilter, RandomFilter, IndexFilter for data sampling
