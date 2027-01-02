---
name: write-content
description: Write or change the content of an mllabs project, the one ordered document that tells what was done and that notebooks, slides and reports are made from. Use when the user asks to write up a project, to add, fix or reorder a part of its content, e.g. "콘텐츠 만들어줘", "이 프로젝트 내용을 글로 정리해줘", "콘텐츠에서 나이 부분 고쳐줘".
---

# Content of a project

One project has one content: a title, and ordered sections nested to any depth. It tells the story in the order in which the project is built, so that someone following it from the start arrives at the same project.

It holds **text and references**. Definitions, code and results stay in the project. What is made from the content later, a notebook or slides, gets its code and figures then, so do not write for one of these forms.

mllabd has to be running for the project. Nothing here needs the whole text at once: look at the table of contents, then read and change only the place.

## Change a part

```
mllabs content toc
mllabs content search "age fraud"          # blocks that have all these words
mllabs content read age                    # one section, its blocks numbered
mllabs content edit age --old "..." --new "..."
mllabs content replace age 3 -m -          # one block
```

- Prefer `edit`. Do not rewrite a section to change a sentence
- Inserting and dropping blocks moves the numbers after them, so read again before the next change by number
- If the point of a section changed, change its summary too: `mllabs content update age --summary "..."`
- When a number changes, search for it. Results are usually repeated in the summary of the project and at the end

Then `mllabs content check`, and tell the user which sections changed.

## Write it from the start

### 1. Know what is asked

The request decides what is covered and for whom. It is **not** written into the content: no "this document was made to…". If the reader is not given, write for someone who knows machine learning but neither this project nor mllabs.

### 2. Read the records

```
mllabs describe
mllabs ls findings
mllabs ls issues ; mllabs show issue:3
mllabs ls probes ; mllabs show probe:NAME
mllabs ls jobs                             # the order in which things were run
mllabs ls code ; mllabs show code:NAME     # the project's own classes and functions
mllabs leaderboard cv5 auc
```

Findings are a good place to look up what was learned, but the content is not a list of them. Some will not be mentioned, and much of the story is in none of them.

### 3. Agree on the table of contents

Show the user the sections with a one-line summary each, before writing any text. Also say what was left out and which question the whole thing follows.

- Order by how the project is built: goal and result, data, a look at it, setup, baseline, what was found, improvement, final model, a look back
- A section answers one question. Nest only when a topic has parts that stand on their own
- The name is short and stays for good (`age`, `shallow`). Notebooks and artifacts refer to it
- The **summary states the result**, not the topic: "The share of fraud differs with each year of age", not "About age". The next agent chooses what to read by it

### 4. Write

Put all sections into one draft file and load it. All are added or none.

```markdown
# [explore] A look at the variables
> What goes with fraud, and in which shape

Text.

## [age] Age
> The share of fraud differs with each year of age

Older customers have more fraud, but it does not rise smoothly.

@probe:value_jumps/1

The difference is too large to be chance.
```

```
mllabs content load draft.md
mllabs content title "..."
```

**References**

- On a line of its own, at the left margin: the thing itself goes here, such as the code and result of a probe, or a class of the project with `@code:residual`. `@probe:value_jumps/1/curve` shows only the result `curve`. Put text before it that says what to look for, and after it what it showed
- In a sentence: only mentioned. Use few, because most readers cannot open them
- Refer to everything needed to build the project, such as the probes that prepared the data and set up the Experimenters, and the project's own code. What is not referred to will be missing from a notebook
- They are written with their number or version. Name the run the text is about, not simply the latest

**Text**

- Say why before what: the question, what was done, what it showed, what follows. Each section ends where the next begins
- State the conclusion and give the few numbers that carry it. A small table is good when things are compared. Leave long tables in the probe
- Write a formula as LaTeX: `$...$` in a sentence, `$$...$$` on lines of its own. In a table use `\mid` instead of `|`
- Take every number from its source, and use the same rounding everywhere
- Compare with the noise: a difference smaller than what another seed gives is not one
- Keep what was measured apart from what is guessed, and say what was not tried
- Explain a term of mllabs in one sentence where it first appears (Trial, Experimenter, Collector)
- Tell what was learned, not what the author went through. Failed attempts belong in only when they teach something
- Write in the language of the user

**Code** may be written in a ` ```python ` block when the project has no record of it. It is checked for syntax only and not run. Usually a probe with a reference is better, since its result is kept.

### 5. Check

```
mllabs content check
mllabs content toc
```

- Read the table of contents alone. Do the summaries tell the story?
- Compare each number with its source once more
- Look for statements that are stronger than their evidence. If a finding is `tentative`, the text may not sound certain
- If a finding turned out wrong or is missing while writing, tell the user rather than letting the two disagree

Tell the user what the content says, in the order of the sections, what was left out, and the places you are least sure about.
