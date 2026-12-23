---
name: review-pass
description: Review an existing area of the mllabs codebase (not a diff) for time/memory inefficiency, logic errors and code quality, track the findings as a section of a GitHub issue, and fix them with repro tests first. Use when the user asks to review a module/package/path for improvements, e.g. "/review-pass mllabs/collector 154".
argument-hint: <scope> [issue-number]
---

# Review pass

A review of an **existing area** of the code, tracked in a GitHub issue and fixed in steps.
`/code-review` and `/simplify` look at a diff; this looks at code that is already there.

Arguments: `$ARGUMENTS` — a scope (path, package, or a named part such as "the node build path")
and optionally the tracking issue number. If no issue is given, ask which issue tracks it.

Follow CLAUDE.md for everything it already covers (git language and commit rules, `gh issue view --json`,
no comments/docstrings, tests in `tests/` instead of ad-hoc runs). This skill only adds the review procedure.

The pass is spread over several turns. **Stop at each checkpoint** marked ⏸ and wait for the user.

## 1. Read-only review ⏸

- Read the whole scope. Change nothing.
- Three lenses: time/memory inefficiency, logic errors, code quality (dead code, duplication, empty error messages, wrong docs).
- Check what CLAUDE.md says about the scope against the code — a mismatch is a finding.
- Each finding: what is wrong, and the concrete case where it bites (inputs/state → wrong result, crash, cost).
  Say how big the cost really is; do not call something "small" without checking.
- Output a numbered list grouped as **Bugs / Efficiency / Quality**, then stop.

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

When asked "what is left", list by these three kinds.

## 4. Repro test first

- Add a test to the matching `tests/*.py`, marked
  `@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#<issue> section N.M: ...")`.
- Run it with `--runxfail` and confirm it fails **at the intended assertion**. That is what proves the bug is real.
- String-ref test processors go in `tests/mock.py`.

## 5. Fix

- Fix, remove the xfail marker, run the touched test files (and directly related ones).
- Do not launch the full suite per fix; it runs once before push.
- Anything new found while fixing (a related path with the same gap, an error the new test exposed) is fixed
  if it is the same kind of problem, and recorded in the issue item either way.
- No schema/format migrations — existing project dirs are disposable. A format change goes under **Breaking** in CHANGELOG.

## 6. Docs in the same commit

- `CHANGELOG.md` `[Unreleased]`: Changed / Removed / Fixed / Performance / Breaking.
- `CLAUDE.md`: current structure and the reason behind it, present tense. No history.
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
