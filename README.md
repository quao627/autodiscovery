# autodiscovery

*[autoresearch](https://github.com/karpathy/autoresearch) lets an agent edit a recipe overnight and keeps what scores higher. autodiscovery lets an agent run experiments and keeps what **predicts** better.*

The agent does not hand you a tuned model. It hands you a wiki: what matters, by how much, and where it stops being true. Then the wiki is tested on experiments nobody has run.

## Quick start
You need Linux with systemd, an NVIDIA GPU, `sudo` without a password, and [Claude Code](https://claude.com/claude-code), logged in.

```bash
./setup.sh                                                              # once
.venv/bin/python autodiscovery.py --spec cases/grokking/spec.yaml       # setup, train, test
```
Results are in `runs/grokking/`: the wiki in `work/wiki/`, the test in `report.md`. If a run stops, the same command continues it. For a short first run, add `gpu_hours=0.5 'gpus=[0]'`.

## The pipeline

**1. Setup.** Makes the run folder: the training code, an empty wiki, and the spec. The agent is told what it can vary, but not that there will be a test.

**2. Train.** One agent follows [`program.md`](program.md) until its GPU budget is spent:

> ask → write rival hypotheses, each with numbers → **lock them** → run → compare → keep the hypothesis that predicted → update the wiki

Predictions are saved before the run and cannot be changed after it. An experiment is refused if its hypotheses all predict the same outcome.

**3. Test.** Each question is a pair of conditions with values the agent was never allowed to use.
1. A fresh model reads the wiki, and nothing else, and predicts both numbers ([`exam.md`](exam.md)).
2. Only then are the conditions trained.
3. The error is the gap between the predicted and the actual difference within each pair.

## Files
| | |
|---|---|
| `program.md` | the research prompt. **This is the heart of it: edit it to change how the agent works** |
| `exam.md` | the test prompt |
| `cases/` | the topics |
| `autodiscovery.py` | the pipeline: setup, train, test |
| `lab.py` | the agent's three tools: `experiment`, `bash`, `finish` |
| `sandbox.py` | runs everything the agent writes without network or access to your files |

## Two case studies
| | [`grokking`](cases/grokking) | [`self_distillation`](cases/self_distillation) |
|---|---|---|
| Question | What determines when a network groks, and why? | When does a student beat the teacher it copies, and why? |
| Trains | small transformers on modular arithmetic | small classifiers on noisy labels |
| Measures | G, the step at which it groks | ERR, the test error |
| Can vary | problem, network, optimiser, schedules, its own training code | noise, data, rounds, teacher weight, temperature, training length, weight decay |
| Held out for the test | two operations, two moduli | more noise, more data, more rounds |
| Budget | 4 GPU hours | 1 GPU hour |

## Your own case
Make a folder in `cases/` with three files:
- `case.md`: the question and the setup, in words.
- `spec.yaml`: the metric, what can be varied, what is held out, the test, the budget.
- `train.py`: takes one condition, writes `result.json` with the metric.
