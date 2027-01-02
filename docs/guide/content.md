# Content

The content of a project is one ordered document. It tells what was done and points to it: the definitions, code and results stay in the project, and the content refers to them. A notebook, slides or a report is made from it, with the code and figures that suit each, and published as an [artifact](artifacts.md).

It is made to be changed without reading all of it: look at the table of contents, read the section you need, and change only the piece that has to change.

````python
c = project.content
c.set_title('Fraud detection, S6E11')
c.add('eda', 'A look at the data', summary='The share of fraud changes with each year of age')
c.add('eda_age', 'Age', summary='One year makes a large difference', under='eda', text='''
The share of fraud jumps from one year of age to the next.

@probe:value_jumps

```python
train.groupby('age')['is_fraud'].mean().plot()
```
''')
````

- A reference on a line of its own, starting at the left margin, says that the thing itself goes here: the code and results of a probe, only one of its results with `@probe:value_jumps/curve`, the definition of a Trial. Inside a sentence or a list it is only mentioned.
- mllabd draws LaTeX between dollar signs as a [formula](issues.md#formulas).
- [References](issues.md#references) are checked and written with their number or version, so `@probe:value_jumps` becomes `@probe:value_jumps/1`. Running the probe again does not change what the content points to.
- Code can be written directly as well, for what the project has no record of.
- A section has a name, a title, a one-line summary and a list of blocks. Sections can be nested to any depth.
- The name stays the same when sections are added or moved. The number shown in the table of contents does not.
- There are three kinds of block. A ` ```python ` block that starts at the left margin is `code`, a reference on a line of its own is `ref`, and everything between them is one `text` block. Code under another label, such as ` ```text `, is part of the text.
- The code is checked to be valid Python when it is written. It is not run.
- The summary is for finding things in the table of contents. It is not part of the text.

## Adding many sections at once

`c.load(text)`, or `mllabs content load draft.md`, adds the sections of one text at the end of the content:

```markdown
# [eda] A look at the data
> The share of fraud changes with each year of age

Text of the section.

## [eda_age] Age
> One year makes a large difference

@probe:value_jumps
```

- `#` starts a section, and the number of them is its depth. The name is in `[ ]`, and the line with `>` right under it is the summary.
- A heading without `[name]` is part of the text.
- Everything is checked first. If one section is wrong, or its name is already taken, nothing is added.

## Finding the place

```python
c.toc()                       # every section: number, name, title, summary, size
c.toc(depth=1)                # only the top level
c.toc('eda')                  # eda and what is under it
c.read('eda_age')             # one section, with its blocks numbered
c.read('eda_age', 3)          # one block
c.search('fraud age')         # the blocks that have all these words, and the lines
```

## Changing it

```python
c.edit('eda_age', old='mean()', new='median()')   # a piece that occurs exactly once in the section
c.replace('eda_age', 1, '...')                    # one block
c.insert('eda_age', '...', after=1)               # new blocks; after=0 for the start, without it at the end
c.drop('eda_age', 3)
c.write('eda_age', '...')                         # the whole section
c.update('eda_age', title='...', summary='...')
c.move('eda_age', after='models')                 # or under=, before=; what is under it moves too
c.remove('eda_age')                               # refused while sections are under it
```

- Text is given and returned in the same form, with the code in ` ```python ` blocks.
- Changes to the text return the numbers of the blocks that changed. Inserting or dropping a block moves the numbers after it, so prefer `edit` for a small change.

## Files

The content is in a folder next to the project, `prj_content` for `prj`, so that it can be kept in git while the project is not:

```
prj_content/
  content.json      # title and table of contents
  eda.md            # one Markdown file per section
  eda_age.md
```

The files can be edited by hand. `c.check()` lists broken references, code that is not valid Python, and files that do not match the table of contents.
