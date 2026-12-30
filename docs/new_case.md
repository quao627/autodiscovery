# Adding a case

A case is a folder in `cases/` with three files. `cases/self_distillation` is the smaller example.

## case.md
What the agent and the exam taker are told: the question, the setup, exactly how the metric is measured, and which files a run leaves. Do not mention the test or held-out values. The table of what can be varied is added from the spec.

## spec.yaml
```yaml
metric:
  name: ERR
  range: [0, 90]          # lowest and highest possible value
  scale: linear           # linear: compare by difference. log: compare by log2 ratio (the range must be above 0)
  differ: 0.5             # rival hypotheses must be this far apart somewhere
  show: [seeds]           # other keys of result.json to show the agent

fields:                   # every field needs `about` and `default`, and one of these four kinds
  rounds: {about: ..., default: 1, choices: [0, 1, 2, 3], held_out: [5, 7]}   # held_out is optional
  alpha:  {about: ..., default: 1, range: [0, 1]}                             # add integer: true for whole numbers
  lr:     {about: ..., default: [[0, 0.001]], schedule: [0, 0.1]}             # [[start_step, value], ...]
  code:   {about: ..., default: "", code: true}                               # Python that train.py executes

test:
  seed: 1                 # the questions depend on this alone
  always: {seed_block: 100}                      # the same in every question
  settings: [{n_train: 4000}, ...]               # each must contain a held-out value
  vary: {rounds: [0, 1, 3], alpha: [1, 0.5]}     # both runs of a question start from the same random draw
  groups:
    one change: {n: 16, change: 1}               # n questions; the two runs differ in `change` fields

gpus: [0]
runs_per_gpu: 2           # at the same time; each is billed for its share of the GPU
gpu_hours: 1              # the agent's budget. The test comes on top
max_minutes: 10           # for one condition
max_hours: 12             # after this the wiki is taken as it is
model: claude-opus-5-6
```

## train.py
Called as `python train.py condition.json outdir`. It gets every field, writes `outdir/result.json` with at least the metric, and can leave other files there for the agent. It has to stand alone, because the sandbox shows it nothing else from this repository. The agent can read it, so keep held-out values out of it.

## Before a long run
Try a short one: `gpu_hours=0.3`. Then check in `report.md` that the "no difference" error is well above zero. If it is not, the questions have nothing to predict.
