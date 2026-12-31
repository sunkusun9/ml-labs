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

- References such as `@issue:3` and `@probe:te_check/1` are links. A reference to something without a screen of its own, such as `@trial:b16`, lists the issues that mention it.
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
