# How the code fits together

Read in this order: `prompts/research.md`, then `autodiscovery/pipeline.py`, then whatever it calls.

```
run.py                      command line
└─ pipeline.py              setup → train → test
   ├─ workspace.py          the run folder: every path
   ├─ spec.py               the case's spec: metric, fields, limits
   ├─ agent.py              the only code that calls the model
   ├─ research.py           TRAIN: keeps the agent working until it is done
   │    └─ tools.py         the agent's tools: experiment, bash, finish
   │         └─ notebook.py locks predictions, counts the budget
   ├─ exam.py               TEST: draw questions, predict, run, score, report
   └─ lab.py                trains conditions on the GPUs, for both steps
        └─ sandbox.py       runs code without network or access to your files
```

## Words
| Word | Meaning |
|---|---|
| case | a topic: a folder in `cases/` |
| condition | one full setting of everything that can be varied. Training it gives one value of the metric |
| hypothesis | a claim, with a predicted value for every condition of an experiment |
| experiment | a question, at least two hypotheses and 1 to 8 conditions |
| wiki | what the agent leaves behind |
| held out | values that only the test uses. The agent is refused if it tries them |

## What a run leaves
```
runs/grokking/
├─ report.md                the test result
├─ work/wiki/               the wiki
├─ results/E001/            one folder per experiment
│   ├─ plan.json            question, predictions and conditions, written before the run
│   ├─ results.json         what came out
│   └─ A/                   curves and checkpoints of condition A
├─ answers.json, truth.json predictions and outcomes of the test
├─ transcript.jsonl         everything the agent said and did
└─ spec.json, case.md       what this run was asked to do
```
All state is in these files, so the same command continues a run that stopped.

## Rules the code enforces
- **Predictions come first.** `notebook.py` writes `plan.json` before training. The agent sees `results/` read-only.
- **Hypotheses must disagree**, by at least `metric.differ`, or the experiment is refused.
- **The test is new.** Every question uses a held-out value, and the prediction is saved before the question is run.
- **The test is hidden.** The agent never sees `spec.json`, and nothing it is told mentions a test.
- **The agent's code is contained.** It runs as another user without network, `/home` or `/data`.

One thing is not enforced: the agent's own training code could write in the answers instead of learning them. The case text forbids it. The code is kept in every `plan.json`, so look at it.
