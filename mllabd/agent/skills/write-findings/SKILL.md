---
name: write-findings
description: Write down what an mllabs project has shown as findings, and keep them true as new results come in. Use when the user asks to record, tidy up or update what was learned, e.g. "finding으로 정리해줘", "이슈 내용을 findings로 옮겨줘", "지금까지 알아낸 것 정리해줘", and after an experiment in an mllabs project changes what was held true.
---

# Findings

A finding is one thing the project has shown. It is read to choose the next direction and when writing about the project, mostly as a list of one-line conclusions. So the line has to be enough to decide whether to open it.

It says what is held true **now**. An issue grows in order of time, a finding is rewritten.

mllabd has to be running for the project.

## 1. Look at what is there

```
mllabs ls findings
mllabs finding search "sampling trees"      # has all these words
mllabs ls findings --ref trial:xgb_d2_n2400
```

If one already says it, change that one. Two findings about the same thing will disagree sooner or later.

## 2. Read the evidence, not a summary of it

Sources are closed and open issues with their notes, probes and the leaderboard.

```
mllabs show issue:3
mllabs show probe:sampling_effect/3
mllabs leaderboard cv5 auc
```

Take each number from the probe or the Trial itself. Issues can hold numbers that a later note corrected.

## 3. Decide what is a finding

It is one if it changes what someone would do next, or keeps them from trying something again.

| Make it a finding | Leave it where it is |
|---|---|
| Row sampling does not help shallow trees | The scores of eight sampling settings (probe) |
| Nothing can stand in for `cvv_retry_count` | The importance of all variables (probe) |
| What did not work, and under which conditions | What will be tried next (issue) |
| How large a difference has to be to count | How the library is used (guide) |

Split a conclusion that needs "and" between two claims that could turn out differently.

## 4. Write it

```
mllabs finding add "Row sampling does not help shallow trees" --tag model --tag sampling --status confirmed -m - <<'EOF'
With 60% of the rows XGBoost at depth 2 loses 0.0005, lower on all five folds. LightGBM with 4 leaves stays the same. @probe:sampling_effect/3

Open: 0.8 was not measured.
EOF
```

- **Conclusion**: a full statement that can be right or wrong, not a topic. "Sampling" says nothing. Name the condition when it does not hold in general
- **Evidence**: the one or two numbers that carry it, and a reference to where they come from. Not the whole table. When a chart says it better, put `@probe:name/key` on a line of its own and mllabd shows that result there. `{{probe:name/key}}` writes a small table or a number into the text, so do not copy them by hand. A formula goes between dollar signs as LaTeX: `$...$` in a sentence, `$$...$$` on lines of its own
- **Open**: what was not checked and could change the conclusion. Mark a guess at the reason as a guess
- **Tags**: use the ones that are there. A few topics are enough
- Write in the language the project uses

Status:

| | When |
|---|---|
| `tentative` | Seen once, smaller than the noise, measured on the split it was chosen on, or an explanation that was not tested |
| `confirmed` | Checked against the noise, fold by fold or on data that was not used to choose. Needs a reference |
| `overturned` | Shown to be wrong |

Take `tentative` when in doubt.

## 5. Keep them true

After new results, go through the list and ask of each: does it still hold?

```
mllabs finding update 13 --status confirmed --conclusion "..." -m -     # rewrites what is given
mllabs finding edit 11 --old "0.8 was not measured" --new "..."
```

- Rewrite the text so that it reads as true today. Do not add "Update:" under the old text
- When one turned out wrong, set `overturned`, keep the conclusion that was wrong, and say what showed it. It stays so that nobody tries it again
- Carry the change to findings that refer to it: `mllabs ls findings --ref finding:13`
- If the content says the same thing, tell the user which section: `mllabs content search "..."`

## 6. Check

```
mllabs finding check
mllabs ls findings
```

Read the list of conclusions alone, as someone who was not there. Each line should make sense without opening it.

Tell the user the conclusions that were added, changed or overturned, and the ones you are least sure about.
