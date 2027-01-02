# Issues

An issue follows one question from the plan to the conclusion, such as "Are shallow trees enough?". Notes are added as the work goes on, and it is closed with what came out.

What holds beyond the one question goes into the [findings](findings.md), which are rewritten when something new is learned. An issue keeps its history.

```python
id = project.issues.add(
    'Are shallow trees enough?',
    'Compare @trial:b16 with deeper ones on @data:train.')

project.issues.note(id, 'Depth 2 is ahead on four of five folds. ![](scores.png)',
                    files={'scores.png': fig})
project.issues.close(id, 'supported', 'Ahead on all folds, by {{probe:depth/gain}} on average')
```

## Status

| Status | Meaning |
|---|---|
| `open` | being worked on. Every issue starts here |
| `supported` | closed: the idea held |
| `rejected` | closed: it did not |
| `inconclusive` | closed: it could not be decided |

Closing needs a conclusion. `reopen(id, reason)` opens it again. There is no method to delete an issue.

## Reading and changing

```python
project.issues.list()                            # one dict per issue; also status=, ref='@trial:b16'
issue = project.issues.get(3)                    # title, status, text, refs, files
project.issues.edit(3, old='five', new='four')   # a piece that occurs exactly once
project.issues.check()                           # references and files that are gone
```

In a notebook, `issue` on its own line shows the text with its images. Notes and conclusions are added at the end with their time. Only `edit` changes what is already there.

Each issue is a Markdown file, `issues/3/issue.md` in the project, and can be edited by hand. Issues can also be written in the browser and with the `mllabs issue` command, see [mllabd](mllabd.md#the-mllabs-command).

## Attached files

`files` is a dict of names and values. A value is the path of a file, a Matplotlib figure or a DataFrame, which is stored as CSV. Write the name in the text as a link, `![](scores.png)` or `[scores](scores.csv)`. A file that the text does not name is linked at the end.

`project.issues.file(3, 'scores.png')` gives the path of a stored file, and `@file:3/scores.png` refers to it from elsewhere.

## References

A reference names something in the project. Issues, [findings](findings.md) and [content](content.md) use the same ones, and mllabd shows them as links:

| Reference | Names |
|---|---|
| `@trial:b16` | a Trial |
| `@exp:cv5`, `@trainer:final` | an Experimenter, a Trainer |
| `@collector:cv5/auc`, `@predictor:final/b16` | a Collector of an Experimenter, a Predictor of a Trainer |
| `@data:train/v1` | a version of a dataset |
| `@pipeline:v3`, `@node:scale/v3` | a pipeline version, a node in it |
| `@code:residual/v2` | a version of [your own code](code.md) |
| `@probe:depth/1` | a record of a [probe](probes.md) |
| `@probe:depth/1/curve` | one result of that record |
| `@issue:3`, `@finding:3`, `@section:eda` | an issue, a finding, a section of the content |
| `@artifact:2/v1` | a version of an [artifact](artifacts.md) |
| `@file:3/scores.png` | a file attached to an issue |

- A reference is checked when it is written. A name that the project does not have is refused.
- Without a version or number, as in `@data:train` or `@probe:depth`, the latest one is written in. So the text stays about what was there at the time. A pipeline is always named by its version.
- Names with other characters go in braces: `@trial:{b16}s` is the Trial `b16` followed by an s.
- Text in backticks and in code blocks is left alone.
- `project.resolve('@trial:b16')` gives the thing itself.

## Results in the text

`{{probe:depth/scores}}` is replaced by the result `scores` of the probe `depth`, together with a reference to its record. On a line of its own it can be a table of up to 50 rows. Inside a sentence it has to be a single number or text. It takes the last run that succeeded, and `{{probe:depth/2/scores}}` takes run 2.

The value is written into the text, so a later run does not change it. This works in the text of issues and findings, but not in a title or in the one-line conclusion of a finding.

A chart or a figure cannot be written into the text. Put a reference to it, `@probe:depth/curve`, on a line of its own, starting at the left margin:

```markdown
Deeper trees gain little after 300 rounds.

@probe:depth/curve
```

It is written with the last run that succeeded, as `@probe:depth/2/curve`, and [mllabd](mllabd.md) shows the chart, figure, table or value in that place. This works in issues, findings and the [content](content.md). Inside a sentence or a list it is a link.

## Formulas

[mllabd](mllabd.md) draws LaTeX between dollar signs as a formula, in issues, findings, the content and every other Markdown text it shows:

```markdown
The hazard ratio is $e^{b_1}$:

$$
h(t \mid x) = h_0(t) \exp(b_1 x_1 + b_2 x_2)
$$
```

- `$...$` is for a formula in a sentence, without a space just inside the dollar signs. `$$...$$` is for a large one, and a blank line cannot be inside it.
- Amounts such as `$5 to $10` stay text, and so does everything in backticks and code blocks. Write `\$` for a dollar sign that is taken for a formula.
- In a table, write `\mid` or `\vert` instead of `|`, which ends the cell.
- A formula that cannot be read is shown as it was written. Commands are those of [KaTeX](https://katex.org/docs/supported.html).
- A title and the one-line conclusion of a finding are shown as written.
