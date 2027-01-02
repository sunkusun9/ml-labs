# Findings

A finding is one thing the project has shown, such as "Row sampling does not help shallow trees". Look at the findings to choose what to do next, or when writing about the project.

An [issue](issues.md) grows in order of time: a plan, notes, a conclusion. A finding says what is held true now, so it is rewritten when something new is learned.

```python
id = project.findings.add(
    'Row sampling does not help shallow trees',
    'Lower on all five folds: @probe:sampling_effect\n\nOpen: 0.8 was not measured.',
    tags=['model', 'sampling'], status='confirmed')
```

- The conclusion is one line. The text holds the evidence and the open questions.
- [References](issues.md#references) such as `@probe:name` and `@trial:name` are checked and written with their number or version. `{{probe:name/key}}` in the text is [replaced by the result](issues.md#results-in-the-text) of the last run of the probe that succeeded. `@probe:name/key` on a line of its own shows a result in its place in mllabd, such as a chart, and `$...$` a [formula](issues.md#formulas).
- Elsewhere, `@finding:3` refers to a finding.

## Status

| Status | Meaning |
|---|---|
| `tentative` | seen, but not sure. The default |
| `confirmed` | checked. The text has to refer to the evidence |
| `overturned` | shown to be wrong. The text has to say by what |

Keep a finding that turned out wrong as `overturned`, so that nobody tries it again. There is no method to delete one.

## Finding them

```python
project.findings.list()                          # conclusions only; also status=, tag=, ref='@trial:b16'
project.findings.search('sampling trees')        # has all these words; gives the lines they are in
project.findings.get(3)                          # conclusion, text, status, tags, refs
project.findings.check()                         # references to things that are gone
```

## Changing them

```python
project.findings.update(3, conclusion='...', text='...', tags=[...], status='overturned')
project.findings.edit(3, old='five folds', new='four folds')
```

`update` rewrites what it is given and keeps the rest. `edit` replaces one piece of the text, which has to occur exactly once. The earlier text is not kept.

Each finding is a Markdown file, `findings/3.md` in the project, and can be edited by hand.
