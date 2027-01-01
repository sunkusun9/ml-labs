---
name: publish-notebooks
description: Make Jupyter notebooks from the content of an mllabs project, one for each chapter or a single one, run them from scratch, compare the project they make with the original, and publish them as one artifact. Use when the user asks for a notebook, chapter notebooks or an .ipynb of a project, e.g. "콘텐츠를 챕터별 노트북으로 만들어 올려줘", "publish the content as a notebook", "노트북 다시 만들어줘".
---

# Notebooks from the content of a project

The notebooks stand alone. Someone with the raw data and mllabs runs them in order in an empty folder and gets the same project and the same results, without mllabd and without the original project.

The content says what to tell. The records it refers to say what was run. You write the code that suits a notebook.

`scripts/notebooks.py` reads the content, writes, runs and shows notebooks. `scripts/compare_projects.py` compares two projects. Needs `nbclient`, `nbformat`, `ipykernel`, and mllabd running for the project.

Work in a temporary folder. Never run the notebooks where the original `prj` is.

## 1. Read

```
mllabs content toc
mllabs content read NAME             # every section
mllabs show probe:NAME/3 --json      # code, arguments and results behind each reference
mllabs show trial:NAME
mllabs ls code                       # the project's own classes; mllabs show code:NAME/v2 has the code and its users
mllabs ls jobs                       # what was run in which order, how long, with how many workers
mllabs ls artifacts                  # notebooks published before: get them and change those
```

Read the code of every probe the content refers to, and of those that prepared the data and set up the Experimenters, even when the content does not mention them.

If the content has no section for something the project cannot be built without, say so. Do not invent the story.

## 2. Choose the chapters

One notebook for each top-level section that has code. Sections without code join a neighbour: the summary of the results goes at the start of the first, the look back at the end of the last. Name them `1_data`, `2_explore_data`.

Add up the times of the jobs to see how long a full run takes. If it is more than about an hour, ask whether to leave parts out. What is left out must also leave the text.

## 3. Write a build script

Keep the cells in a Python script, not in `.ipynb` files, so that one cell can be changed and everything built again.

```python
import sys
sys.path.insert(0, '<this skill>/scripts')
from notebooks import Book

book = Book('path/to/prj', 'full')
book.save('1_data', [
    book.md('# Title'),
    book.text('result', 1),                               # a text block as it is
    book.heading('prepare', 3),
    book.code('...'),
    book.text('original', 3, tables=False, only=[0, 2]),  # some paragraphs, without tables
])
```

**Text** comes from the content, as it is. Change it only where the notebook needs it:

- Drop a table that a cell computes
- Split a block so that each paragraph stands before the code it is about
- Remove references. `Book` refuses text that still has one
- Write in the language of the content

**Code** is written for a reader:

- The first cell of every notebook opens the project: `prj = Project('prj')`. Only the first notebook makes the datasets
- Definitions (datasets, pipeline, Experimenters, Collectors, Trials) have to be the same as in the project: same names, params and seeds
- A definition that names `project.NAME.…` needs that code. Store it in a cell before the definition, `prj.code.set('NAME', '''…''')`, and say in the text what the class does. If definitions use several versions, set the code of each one just before the definitions that use it. The numbers may differ from the original, because the comparison looks at the code
- Turn a probe into ordinary cells. Keep what the text speaks about and leave out the rest. Keep seeds and the order of random draws, or the numbers will not match the text. Do not use `prj.probes`. Where a probe imports project code, write `NAME = prj.code.load('NAME')`
- A result with a `view` in `mllabs show probe:NAME` was meant to be seen as that chart. Draw it with ordinary plotting code from the same columns (`x`, `y`, `hue`, `error`) when the text speaks about its shape, and leave `view(...)` itself out of the notebook
- End a cell with the table that the next paragraph is about, rounded
- Use the same `n_jobs` as the job did
- After `prj.exp(...)` put `assert not prj.error_trials()`, because a failed Trial does not raise
- It has to be safe to run twice: `exist='skip'` for Experimenters and Trainers, and download only files that are missing
- Do not assume a GPU, nor a number of CPUs
- Nothing that reaches outside is run, such as a submission. Show the command in text
- Use only what the released version of mllabs has, and say which version and packages are needed

## 4. Try it small

Build into a second folder, give it a small part of the raw data that keeps every class and category, and cut the sizes:

```python
from notebooks import shrink
shrink('dry', [(r"'n_estimators': 1000", "'n_estimators': 20"), ...])
```

```
python scripts/notebooks.py run dry
python scripts/notebooks.py outputs dry --figures dry/figures
```

This should take about a minute. Then read every output and look at every figure: warnings, cut-off names, labels that overlap, long dicts that should be a table. Correct the build script and try again.

Code that downloads is skipped when the files are there, so try it by itself on the smallest file.

## 5. Run it all

Build into a new folder, link the raw data into it, and run in the background:

```
python scripts/notebooks.py run full
```

Do not change the notebooks while they run. Meanwhile other heavy work would slow it down.

If only text changes afterwards, do not run again: put the new text into the cells that were run.

## 6. Check before publishing

```
python scripts/compare_projects.py path/to/prj full/prj
```

It compares datasets, pipeline, column lists, Trials, folds, Collectors, Trainers and scores, and exits with 1 if anything differs. Scores may differ by 0.0005 in a fold. Explain every difference or correct it. Trials that the notebooks leave out on purpose are reported too.

Then read the outputs of the full run next to the text. **Every number in the text has to agree with the output beside it.** The comparison does not look at this. If the content itself is wrong, tell the user and correct the content first.

## 7. Publish

```
mllabs publish full/1_data.ipynb full/2_explore_data.ipynb ... --title "..." --source section:data --source section:eda -m "..."
```

Name every top-level section that was used, so that the artifact tells when the content has changed. Say in the note how it was checked. For an artifact that is already there, add `--to ID`.

Do not publish when a notebook failed or a difference has no explanation. Report it instead.

Tell the user the artifact, what was left out or changed from the content, the result of the comparison, and how long a full run takes.
