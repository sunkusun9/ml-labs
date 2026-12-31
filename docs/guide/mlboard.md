# mlboard

mlboard shows a project in the browser and lets you write its issues.

```
pip install ml-labs[board]
mlboard ./prj
```

Then open `http://127.0.0.1:8765`. The folder defaults to `./prj`, and `--port` picks another port. Stop it with Ctrl+C.

| Screen | Shows | Writes |
|---|---|---|
| Issues | the list, each issue with its files, and the issues that mention it | new issues, notes, conclusions, reopening, attached files |
| Probes | every record with its code, arguments, results and error | nothing |
| Trials | the Trials of one Experimenter with their scores and status; each Trial with its definition, folds, errors and the Trainers it was promoted to | nothing |
| Experimenters | the splits, data and pipeline version of each, how far its nodes and Trials are, and its Collectors with what they failed to collect | nothing |
| Pipeline | each published version as a graph, and the definition of a node | nothing |
| Datasets | versions, columns, and the Experimenters and Trainers that use them | nothing |
| Trainers | the Predictors of each Trainer, their status and the Trial they came from | nothing |

- References such as `@issue:3`, `@trial:b16` and `@node:std/v3` are links to the screen that shows them. Those screens list the issues that mention them.
- The Trial list shows the mean test score of each `MetricCollector`. A Trial with fewer scored folds than the Experimenter has is sorted below the others. Click a column to sort by it; mlboard cannot know whether a lower score is better.
- The screens read the project's records only. No dataset or model is loaded.
- A reference you write is checked as in `project.issues`: a name the project does not have is refused, and the text stays in the box.
- Paste an image into the text box to attach it.
- Tables show their first 100 rows. Opening a record reads its stored results with pickle, so open only projects you trust.

It can run while a notebook works on the same project. Reload the page to see what changed. If both write issues at the same moment, one waits for the other.

Only your own computer can connect to it. For a project on another machine, run mlboard there and forward the port: `ssh -L 8765:localhost:8765 server`.

## Working on mlboard

The pages are a React app in `mlboard/frontend`. A checkout of the repository has to build them once, which needs Node.js:

```
cd mlboard/frontend
npm ci
npm run build
```

`npm run dev` serves the pages with live reload, and passes requests on to an mlboard running on port 8765.
