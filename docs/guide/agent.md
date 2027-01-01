# ML Agent

ML Agent is a prompt and a set of skills for an AI agent that does machine learning work in a project with you. You give the direction and judge. The agent looks at the data, runs experiments through [mllabd](mllabd.md), and keeps what was done and learned in the project.

They are written for [Claude Code](https://claude.com/claude-code). The files are plain Markdown, so other agents can read them too.

## Start

In the folder that holds your project, or will hold it:

```
pip install "ml-labs[server]"
mllabs agent install
claude --agent ml-agent
```

Then say what you want, for example "Predict churn from data/train.csv. The metric is ROC AUC." The agent starts mllabd itself. Open `http://127.0.0.1:8765` in the browser to follow the work.

## What is installed

| File | What it is for |
|---|---|
| `.claude/agents/ml-agent.md` | How the agent works: what it records where, in which order, how it judges a result, what it asks first |
| `.claude/skills/write-findings` | Write down what was learned as [findings](findings.md), and keep them true |
| `.claude/skills/write-content` | Write or change the [content](content.md) of the project |
| `.claude/skills/publish-notebooks` | Make notebooks from the content, run and compare them, and publish them as an [artifact](artifacts.md) |

Plans and progress go into [issues](issues.md), and what was discovered goes into findings. So you can look at the findings to decide on the next direction, and at the issues to see how far the work is.

The agent asks before it deletes or replaces something, moves to another version, starts a run longer than about half an hour, trains the final models, or sends anything out, such as a submission.

## Change it and keep it up to date

The files are yours to change, for example to add the rules of your team. After an update of ml-labs, run `mllabs agent install` again:

- Files that you did not change are brought up to date
- Files that you changed are kept and named. `--force` replaces them

`--to DIR` puts the files in another folder than `.claude`.
