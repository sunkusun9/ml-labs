# Artifacts

An artifact is a finished product that the project hands out: notebooks made from the [content](content.md), slides, a table of embeddings, a model file. Putting it in the project is publishing it.

| | What it is |
|---|---|
| Probe result | the record of an experiment |
| Dataset | what goes into Experimenters and Trainers |
| Artifact | what was chosen to be handed out |

## Publishing

```python
a = project.artifacts.publish(
    {'user_embedding': df, 'map': fig},
    title='User embeddings',
    note='64 dimensions, one row for each user.',
    sources=['@trainer:final'],
)
a.ref                                   # '@artifact:1/v1'

project.artifacts.publish({'user_embedding': newer}, to=1)     # version 2
project.artifacts.publish(['1_data.ipynb', '2_models.ipynb'], title='Notebooks by chapter',
                          sources=['@section:data', '@section:models'])
```

- Give a dict of names and values, or a list of files.
- A new artifact needs a title and gets the next number. `to=` makes the next version of one, and the versions before stay as they are. A title given with `to=` renames the artifact.
- If one value cannot be stored, nothing is published.

| Value | Stored as | Read back as |
|---|---|---|
| DataFrame or Series (pandas), DataFrame (Polars) | Parquet | a DataFrame |
| NumPy array | `.npy` | the array |
| Matplotlib figure or axes | PNG | the path of the image |
| a path, as `Path` or text | a copy of the file | the path of the copy |
| numbers, lists and dicts of plain data | JSON, with NaN and infinity as `null` | the value |

These can be opened without mllabs. Nothing is pickled, so save any other object to a file first and publish the file. pandas needs pyarrow for Parquet: `pip install ml-labs[parquet]`.

## Sources

`sources` says what the artifact was made from, as references: `@section:`, `@probe:`, `@trainer:`, `@data:` and so on. They are checked, and written with their number or version.

The text of a section, and of the sections under it, is kept with the artifact. `outdated` lists the sections that changed since:

```python
project.artifacts.get(2).outdated       # ['@section:data']
```

## Reading

```python
project.artifacts.list()                # one dict per artifact, its latest version
a = project.artifacts.get(1)            # or get(1, 1) for an earlier version
a['user_embedding']                     # a DataFrame
a.file('user_embedding')                # the path of the file
a.title, a.note, a.sources, a.created
```

In an issue, a finding or the content, `@artifact:1` refers to the latest version and is written with its number, `@artifact:1/v2`.

Artifacts are files under `artifacts/1/v1/` in the project. There is no method to delete them. Delete the folder of a version to remove it.

## From the terminal

```
mllabs publish 1_data.ipynb 2_models.ipynb --title "Notebooks by chapter" --source section:data
mllabs publish 1_data.ipynb 2_models.ipynb --to 2
mllabs ls artifacts
mllabs show artifact:2
mllabs get artifact:2 --to shared/          # copy the files out; name some to take only those
```

What is computed from the project is published by a probe, which is given the open project:

```
mllabs probe run user_embedding --code - <<'EOF'
def user_embedding(prj):
    import pandas as pd
    model = prj.trainers['final'].to_inferencer().node_objs['mf'][0].obj
    df = pd.DataFrame(model.user_factors_, index=model.users_)
    return {'artifact': prj.artifacts.publish({'user_embedding': df}, title='User embeddings',
                                              sources=['@trainer:final']).ref}
EOF
```
