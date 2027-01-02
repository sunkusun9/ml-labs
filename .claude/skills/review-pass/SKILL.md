---
name: review-pass
description: Review an existing area of the mllabs codebase (not a diff) for time/memory inefficiency, logic errors and code quality, or the structure of the whole codebase (responsibilities, dependencies, duplication, cost of change), track the findings as a section of a GitHub issue, and fix them with tests first. Use when the user asks to review a module/package/path for improvements, e.g. "/review-pass mllabs/collector 154", or the architecture, e.g. "/review-pass structure 154".
argument-hint: <scope | structure> [issue-number]
---

# Review pass

A review of an **existing area** of the code, tracked in a GitHub issue and fixed in steps.
`/code-review` and `/simplify` look at a diff; this looks at code that is already there.

Arguments: `$ARGUMENTS` — a scope (path, package, or a named part such as "the node build path"), or `structure`
for how the modules fit together, and optionally the tracking issue number. If no issue is given, ask which issue tracks it.

With `structure`, do step 1S instead of step 1. When several areas are to be reviewed, do the structure first:
a change there can make findings inside a module pointless.

Follow CLAUDE.md for everything it already covers (git language and commit rules, `gh issue view --json`,
no comments/docstrings, tests in `tests/` instead of ad-hoc runs). This skill only adds the review procedure.

The pass is spread over several turns. **Stop at each checkpoint** marked ⏸ and wait for the user.

## 1. Read-only review ⏸

- Read the whole scope. Change nothing.
- Three lenses: time/memory inefficiency, logic errors, code quality (dead code, duplication, empty error messages, wrong docs).
- Check what CLAUDE.md and the files in `.claude/rules/` say about the scope against the code — a mismatch is a finding.
  CLAUDE.md lists which file describes which module.
- Each finding: what is wrong, and the concrete case where it bites (inputs/state → wrong result, crash, cost).
  Say how big the cost really is; do not call something "small" without checking.
- Output a numbered list grouped as **Bugs / Efficiency / Quality**, then stop.
- A problem that reaches beyond the scope is listed separately as **Structure**, under the rules of step 1S.

## 1S. Read-only structure review ⏸

Looks across modules, over the whole codebase unless the user names a part. Change nothing.

- First map it: what each module is responsible for, and which modules import which. Take the imports from the code,
  not from CLAUDE.md. Then read the places the map points at; not every line has to be read. Say what was not read.
- Five questions:
  - **Responsibility**: does a module or class do several unrelated jobs? Is one job spread over several places?
  - **Dependencies**: are there cycles, lower layers that know upper ones, or modules that use another's `_private` parts?
  - **Duplication**: are stores, queries, checks or formats of the same shape written more than once?
  - **Excess**: are there layers that only pass calls on, or abstractions with a single user?
  - **Cost of change**: how many places must change together to add one thing of a kind that is often added
    (a reference kind, a Collector, an adapter, a store column, a command)? Would a forgotten place be noticed?
- The evidence of a finding is its cost: a change that was made and the places it touched (`git log --stat`), a bug that
  came from it, or the code that would go away. Without one of these it is taste, so leave it out. Size alone is no finding.
- CLAUDE.md and `.claude/rules/` give the reason for much of the structure. Where a finding goes against such a reason, say why it
  no longer holds, or drop the finding.
- Each finding: what it is, its cost, the structure proposed instead, what that touches, and what gets worse by it.
- Output a numbered list ordered by what it saves against what it takes, with a recommendation which to do and
  which to leave, then stop.

## 2. Register in the issue ⏸

On the user's go:
- Fetch the body: `gh issue view <n> --json body -q .body > <scratchpad>/issue<n>.md`.
- Add a new `## N. <title>` section **before the release section** (the release section stays last).
  Keep the numbered findings and the grouping.
- Write back with `gh issue edit <n> --body-file ...`. Re-fetch before every later edit — the body may have changed.

## 3. Triage

Sort each finding into one of three:
- **Confirmed bug**: goes to step 4 (repro test first).
- **Small fix**: one obvious fix, no behaviour choice. Fix directly in step 5.
- **Design decision**: several possible fixes, or the behaviour changes. Stop ⏸ and explain the finding, the trade-off,
  the options, and a recommendation. Do not edit code until the user decides. The user's reasoning can overturn
  your recommendation (or an earlier one) — take it and say plainly that the earlier claim was wrong.
  Every finding of a structure review is one of these.

When asked "what is left", list by these three kinds.

## 4. Repro test first

- Add a test to the matching `tests/*.py`, marked
  `@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#<issue> section N.M: ...")`.
- Run it with `--runxfail` and confirm it fails **at the intended assertion**. That is what proves the bug is real.
- String-ref test processors go in `tests/mock.py`.
- A structure change has no bug to reproduce. Check instead that tests cover the behaviour it must keep, and add the
  missing ones first; they pass before and after.

## 5. Fix

- Fix, remove the xfail marker, run the touched test files (and directly related ones).
- Do not launch the full suite per fix; it runs once before push. A structure change touches many modules, so run it
  once per such change too.
- A structure change is not mixed with changes of behaviour, and the old way is removed in the same commit. Redesign
  the code rather than wrapping the old one.
- Anything new found while fixing (a related path with the same gap, an error the new test exposed) is fixed
  if it is the same kind of problem, and recorded in the issue item either way.
- No schema/format migrations — existing project dirs are disposable. A format change goes under **Breaking** in CHANGELOG.

## 6. Docs in the same commit

- `CHANGELOG.md` `[Unreleased]`: Changed / Removed / Fixed / Performance / Breaking.
- `.claude/rules/<topic>.md`: current structure and the reason behind it, present tense. No history.
  `CLAUDE.md` only when something changes that every task needs, or a module is added or moved (its table and the `paths`).
- `docs/` guides: only when usage or visible behaviour changed.

## 7. Commit

- One commit per unit of work (one design fix, one batch of small fixes, ...). Message in English, ends with `(#<issue>)`.
- Push, PR and merge only when the user asks.

## 8. Update the issue

Mark each item at the start of its line:
- `**Fixed in \`<hash>\`.**` plus a note when the fix differs from what the item proposed or went further
- `**Kept by design; ...**` / `**Decided:** ...` with the decision and why
- `**Deferred, ...**` with a `Why deferred:` line

## Standing rules

- Re-check an item against the current code before working on it; the issue text can be stale or too narrow.
- Decisions recorded in the issue are not reopened.
- Doc-only work (docstrings, guides, stale wording) waits until the issue's code fixes are done.
- After a pass, report in Korean: commits, test results (and what was **not** verified), what is left, push state.
