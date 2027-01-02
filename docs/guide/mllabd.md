# mllabd

mllabd serves a project: you read it and write its issues in the browser, and read, write and run things with the [`mllabs` command](#the-mllabs-command).

```
pip install ml-labs[server]
mllabd ./prj
```

Then open `http://127.0.0.1:8765`. The folder defaults to `./prj`, and `--port` picks another port. `--create` makes the project if the folder has none. Stop it with Ctrl+C.

| Screen | Shows | Writes |
|---|---|---|
| Issues | the [issues](issues.md), each with its files, and the issues that mention it | new issues, notes, conclusions, reopening, attached files |
| Findings | the [findings](findings.md) by status, tag or word, each with its evidence | nothing |
| Content | the [content](content.md) by section, with a word search; the probes and Trials it refers to are shown in place | nothing |
| Artifacts | the [artifacts](artifacts.md) and their versions, with tables, figures and files to download, and which of their sections changed since | nothing |
| Jobs | what the `mllabs` command was told to run, with the progress and log of each job as it runs | nothing |
| Probes | every record with its code, arguments, results and error; tables and arrays as a chart too | nothing |
| Trials | the Trials of one Experimenter with their scores and status; each Trial with its definition, folds, errors and the Trainers it was promoted to | nothing |
| Experimenters | the splits, data and pipeline version of each, how far its nodes and Trials are, and its Collectors with what they failed to collect | nothing |
| Pipeline | each published version as a graph with its groups as frames, and the definition of a node | nothing |
| Code | the project's [own code](code.md) in each version, in color, with what uses it; the name of a class or function in a definition is a link to it | nothing |
| Datasets | versions, columns with their descriptions, and the Experimenters and Trainers that use them | nothing |
| Trainers | the Predictors of each Trainer, their status and the Trial they came from | nothing |
| Environment | CPU threads, memory, GPUs and library versions of the computer mllabd runs on | nothing |

- [References](issues.md#references) such as `@issue:3`, `@trial:b16` and `@node:std/v3` are links to the screen that shows them. Those screens list the findings and issues that mention them.
- The Trial list shows the mean test score of each `MetricCollector`. A Trial with fewer scored folds than the Experimenter has is sorted below the others. Click a column to sort by it; mllabd cannot know whether a lower score is better.
- The screens read the project's records only. No dataset or model is loaded.
- A reference you write is checked as in `project.issues`: a name the project does not have is refused, and the text stays in the box.
- Paste an image into the text box to attach it.
- A click on a file of an issue, a probe or an artifact opens it in a window with a **Download** button. Code is colored, `.csv` is a table with its values as written, `.md` is formatted, and a notebook shows its text, code, tables and pictures. HTML and SVG files are shown as text, and nothing in a file is run: an interactive chart of a notebook shows its text instead. Text above 500 KB is cut, and a file that is not UTF-8 text can only be downloaded.
- In the list of probes, a table, array or figure among the results opens in a window over the list.
- A table or array of a probe has a **Table / Chart** switch. It opens as the chart that the probe [asked for](probes.md#how-a-result-is-shown), otherwise as a table. The chart and its columns can be changed on the page, which changes nothing in the record. Above 5,000 rows a chart is drawn from a random sample, and the page says so.
- In issues, findings and the content, results are shown without these settings, as the probe asked for them. **Chart settings** at the top shows them for every result. The browser remembers the choice.
- [Formulas](issues.md#formulas) between dollar signs are drawn.
- Tables show their first 30 rows and 30 columns. Choose more above the table, up to 1,000 rows and 300 columns. Opening a record reads its stored results with pickle, so open only projects you trust.

It can run while a notebook works on the same project. Reload the page to see what changed; only the Jobs screen follows by itself. If both write issues at the same moment, one waits for the other.

Only your own computer can connect to it. For a project on another machine, run mllabd there and forward the port: `ssh -L 8765:localhost:8765 server`.

## The mllabs command

While mllabd runs, the `mllabs` command asks it about the project from a terminal:

```
mllabs status                          # what is built, run and outdated
mllabs ls trials --exp cv              # Trials, with their scores and status
mllabs ls issues --ref trial:b16       # issues that mention something; findings too
mllabs show trial:b16                  # any reference: issue:3, node:std/v2, collector:cv/auc, ...
mllabs leaderboard cv auc --params     # Trials ranked by a metric, with the params that differ
mllabs errors --traceback              # failed nodes, Trials, Predictors and collections
mllabs env                             # CPU threads, memory, GPUs and library versions
```

- `ls` lists `trials`, `issues`, `findings`, `probes`, `experimenters`, `datasets`, `pipelines`, `trainers`, `jobs`, `artifacts` and `code`.
- `show` takes any [reference](issues.md#references), with or without the `@`, and `job:3`.
- `leaderboard` sorts the highest score first. `--ascending` is for a metric where lower is better, `--sort valid` takes another split, and `--trial b16`, repeatable, shows only the Trials you name.
- Every command explains its options with `--help`.

`ls --status` shows only those with one status:

| | Statuses |
|---|---|
| `trials` | `done`, `error`, `partial`, `not_started`, `mismatched` ([what they mean](project-pipeline.md#where-the-project-stands)) |
| `issues` | `open`, `supported`, `rejected`, `inconclusive` |
| `findings` | `tentative`, `confirmed`, `overturned` |
| `probes` | `running`, `done`, `error` |
| `jobs` | `queued`, `running`, `done`, `failed`, `stopped`, `interrupted` |

It also writes [issues](issues.md):

```
mllabs issue add "Shallow trees are enough" --file plot.png <<'EOF'
Compare with @trial:b16. ![scores](plot.png)
EOF
mllabs issue note 3 -m "Public score 0.8385"
mllabs issue close 3 supported -m "Better on all five folds"    # or rejected, inconclusive
mllabs issue reopen 3 -m "The data changed"
mllabs issue edit 3 --old "0.8385" --new "0.8383"
mllabs issue check                     # references and files that are gone
```

The text comes from `-m` or from standard input. `add` prints the new issue as `@issue:3`, and `show issue:3` says which folder holds its files. `edit` replaces a piece of the text, which has to occur exactly once.

Results need no copying by hand. `{{probe:gap/scores}}` on a line of its own is replaced by the table `scores` that the probe `gap` returned, and inside a sentence by a single number or text. It takes the last run that succeeded, or the one you name as in `{{probe:gap/2/scores}}`. The value is written into the issue together with a reference to the record, `@probe:gap/2`, so a later run does not change it. `{{probe:gap/1/scores}}` takes an earlier record. A table can have up to 50 rows. This works in `project.issues` and in the browser too.

For a chart or a figure, write `@probe:gap/curve` on a line of its own. The browser shows that result in its place, and `mllabs show probe:gap/2/curve` prints only that one.

[Findings](findings.md) are written the same way:

```
mllabs finding add "Shallow trees are enough" --tag model -m "@probe:depth, on all five folds"
mllabs finding update 3 --status confirmed     # only what is given changes
mllabs finding edit 3 --old "five" --new "four"
mllabs ls findings --tag model
mllabs finding search shallow trees            # findings with all these words
mllabs finding check                           # references that are gone
```

`update` keeps the text unless `-m` gives a new one, and `-m -` reads it from standard input. `mllabs show` lists the findings that mention what it shows.

`mllabs describe` shows what the project is about, and writes it with `--title` or `-m`. In the browser, click the name of the project. In Python it is `project.describe(title, description)`:

```
mllabs describe --title "Kaggle S6E11" -m "Predict fraud. The metric is ROC AUC."
```

Keep it to what does not change, such as the task, the metric and where the data came from. Without `-m` the description is kept, and `-m -` reads it from standard input.

With a dataset it writes what the dataset holds and [what its columns mean](project-pipeline.md#datasets):

```
mllabs describe data:visits -m "One row per patient and visit" --column score="Activity score, 0 is best"
mllabs describe data:train --columns columns.csv    # headers: column, description. Or a .json file {"column": "text"}
mllabs show data:train                              # the columns with their descriptions
```

[Content](content.md) is read and written by section and block:

```
mllabs content toc --depth 1                   # also: toc eda
mllabs content read eda_age 2                  # one block; without the number, the section
mllabs content search fraud age
mllabs content add eda_age "Age" --summary "One year makes a large difference" --under eda < age.md
mllabs content load draft.md                   # many sections at once
mllabs content edit eda_age --old "mean()" --new "median()"
mllabs content replace eda_age 2 < block.md    # one block
mllabs content insert eda_age --after 2 -m "One more paragraph."
mllabs content move eda_age --after models     # or --under, --before
mllabs content check
```

`write` replaces a whole section, `drop` takes out a block, `update` changes the title or summary of a section, `remove` takes out a section, and `title` sets the title of the content.

[Artifacts](artifacts.md) are published from files and copied out again:

```
mllabs publish 1_data.ipynb 2_models.ipynb --title "Notebooks by chapter" --source section:data
mllabs publish 1_data.ipynb --to 2             # the next version of artifact 2
mllabs get artifact:2 --to shared/             # --force replaces files that are there
```

The project's [own code](code.md) is stored from a file, and definitions are moved to its latest version:

```
mllabs code set residual residual.py           # then name it as project.residual.Residual
mllabs code update --dry-run                   # nodes, groups and Trial groups that would move
mllabs show code:residual/v1
```

And it runs things:

```
mllabs build cv --jobs 4               # --node std, --rebuild, --gpu 0
mllabs exp cv shallow deep             # these Trials, or --pending for all that are not finished
mllabs probe run gap --code - -p n=5 <<'EOF'
def gap(prj, n):
    board = prj.analysis.metric('cv', 'auc').leaderboard()
    return {'gap': (board['train'] - board['test']).head(n).mean()}
EOF
mllabs ls jobs
mllabs show job:3                      # what was asked, how it ended, and its log
mllabs stop 3
mllabs restart
```

Each of these is a job. mllabd runs one at a time, in order, in one process that keeps the project open. Use a probe for anything without a command of its own: its function is given that open project, and its code and results are kept (see [Probes](probes.md)).

- A command waits for its job and shows the log. The exit code is not zero if the job failed. Ctrl+C stops the waiting, not the job; `mllabs wait 3` waits again. `--detach` does not wait at all.
- `--gpu` says which GPUs may be used. A model uses one only if its params ask for it: `device='cuda'` for XGBoost and LightGBM, `task_type='GPU'` for CatBoost. The log says so when nothing does.
- `probe run` shows the first 20 rows of a table, and `show probe:gap/2` up to 100. Both show at most 30 columns.
- `stop` ends a job within about ten seconds. Finished folds are kept, and running the same Trials again continues from there.
- The process keeps the code it has loaded. After changing mllabs or a module of your own, use `mllabs restart`.
- Jobs are recorded in `jobs/` in the project folder. When mllabd stops, a running job stops with it and is marked `interrupted`. It is not started again by itself.

- `--json` prints the full answer as JSON. A problem is written to stderr, and the exit code is not zero.
- The project is `./prj`. Use `--project` or the `MLLABS_PROJECT` variable for another folder.
- The command never opens the project itself. Without a server it says how to start one.
- mllabd writes its address and a token to `__server.json` in the project folder, readable only by you, and removes it when it stops.
- `status` and `leaderboard` import the metric functions of the project's Collectors. If those are in your own module, start mllabd in the folder that has it.

## Working on mllabd

The pages are a React app in `mllabd/frontend`. A checkout of the repository has to build them once, which needs Node.js:

```
cd mllabd/frontend
npm ci
npm run build
```

`npm run dev` serves the pages with live reload, and passes requests on to an mllabd running on port 8765. `npm test` checks the parts that need no browser: references, charts, the layout of the pipeline graph and how numbers are written.
