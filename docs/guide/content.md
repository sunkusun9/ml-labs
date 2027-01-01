# Content

The content of a project is one ordered document of text and code. Its code, run from the start, makes the project step by step, so the order of the sections matters.

It is made to be changed without reading all of it: look at the table of contents, read the section you need, and change only the piece that has to change.

```python
c = project.content
c.set_title('Fraud detection, S6E11')
c.add('eda', 'A look at the data', summary='The share of fraud changes with each year of age')
c.add('eda_age', 'Age', summary='One year makes a large difference', under='eda', text='''
The share of fraud by age:

```python
project.datasets.get('train').groupby('age')['is_fraud'].mean()
```
''')
```

- A section has a name, a title, a one-line summary and a list of blocks. Sections can be nested to any depth.
- The name stays the same when sections are added or moved. The number shown in the table of contents does not.
- A ` ```python ` block that starts at the left margin is code. Everything between two code blocks is one text block. Code under another label, such as ` ```text `, is part of the text.
- The code is checked to be valid Python when it is written. It is not run.
- The summary is for finding things in the table of contents. It is not part of the text.

## Finding the place

```python
c.toc()                       # every section: number, name, title, summary, size
c.toc(depth=1)                # only the top level
c.toc('eda')                  # eda and what is under it
c.read('eda_age')             # one section, with its blocks numbered
c.read('eda_age', 2)          # one block
c.search('fraud age')         # the blocks that have all these words, and the lines
```

## Changing it

```python
c.edit('eda_age', old='mean()', new='median()')   # a piece that occurs exactly once in the section
c.replace('eda_age', 2, '...')                    # one block
c.insert('eda_age', '...', after=1)               # new blocks; after=0 for the start, without it at the end
c.drop('eda_age', 2)
c.write('eda_age', '...')                         # the whole section
c.update('eda_age', title='...', summary='...')
c.move('eda_age', after='models')                 # or under=, before=; what is under it moves too
c.remove('eda_age')                               # refused while sections are under it
```

- Text is given and returned in the same form, with the code in ` ```python ` blocks.
- Changes to the text return the numbers of the blocks that changed. Inserting or dropping a block moves the numbers after it, so prefer `edit` for a small change.
- References such as `@trial:b16` have to exist when they are written. They are kept as they are written.

## Files

The content is in a folder next to the project, `prj_content` for `prj`, so that it can be kept in git while the project is not:

```
prj_content/
  content.json      # title and table of contents
  eda.md            # one Markdown file per section
  eda_age.md
```

The files can be edited by hand. `c.check()` lists broken references, code that is not valid Python, and files that do not match the table of contents.
