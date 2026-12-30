# autodiscovery

Autoresearch keeps the recipe that scores higher. This keeps the hypothesis that predicts better, and tests whether that is worth anything.

## How it works
1. **Seal an exam.** Held-out questions are built from a fixed seed and answered by real training runs. Agents never learn that it exists.
2. **Research.** Each agent (headless Claude Code) gets a GPU budget and a goal. Before every experiment it must state at least two rival hypotheses with numeric predictions, which are locked. Results come back next to the predictions. It leaves a wiki.
3. **Take the exam.** A fresh model sees one wiki and nothing else. It predicts the held-out experiments, then chooses recipes for new settings.
4. **Score.** The chosen recipes are trained for real. Arms are compared with exact permutation tests, one wiki as one unit.

| Arm | Goal | Experiments |
|---|---|---|
| `score` | find the schedule with the best score | yes |
| `discovery` | find out when and why | yes |
| `memory` | same as discovery | none |

`score` and `discovery` get the same tools, budget and instructions; only the goal differs.

## Tasks
`aod/` and `guidance/` know nothing about any topic. A topic is a folder in `tasks/`:

| File | What |
|---|---|
| `task.yaml` | the spec: metric, fields of a condition and their allowed values, the two goals, the exam, budgets |
| `run.py` | `run(condition, outdir) -> {metric: value, ...}` |
| `brief.md`, `exam_brief.md` | the setup, as told to agents and to exam takers |
| `public/` | optional files agents may read |
| `hooks.py` | optional, for what the spec cannot say (see `aod/task.py`) |

- `grokking`: what decides when a small transformer generalises. Agents can change the problem, the network, the optimiser and its schedules, and can write their own training code (initialisation, network, loss, gradients, optimiser). The exam uses operations and moduli they cannot run. This open version has not been run as a study yet.
- `self_distillation`: when a network trained on its own predictions beats its teacher. Only a spec and training code, no hooks. Its ranges and exam have not been calibrated by a study.

## Setup
Linux with systemd, NVIDIA GPUs, passwordless sudo, and a logged-in `claude` CLI. Keep the environment and all runs under `/data`: that and `/home` are what the sandbox hides from agents.
```
sudo useradd --system --shell /usr/sbin/nologin aod-agent     # runs the agents' shell commands
python3.12 -m venv /data/aod/venv && . /data/aod/venv/bin/activate
pip install torch numpy scipy matplotlib pyyaml "mcp>=2" pytest
```

## Run
```
python autodiscovery.py --spec tasks/grokking/task.yaml --out /data/aod/runs/NAME
```
The same command resumes a study that stopped. `--service` runs it in the background and restarts it after a crash. Any top-level setting of the spec can be changed at the end, for example a small rehearsal:
```
python autodiscovery.py --spec grokking --out /data/aod/runs/TRY reps=1 takers=1 'exam_counts=[4,2,2]' agent_gpu_hours=0.3
```
The result is `report.md` in the output folder. `python -m pytest -q` checks the guarantees above on this machine.

## Layout
| Path | What |
|---|---|
| `autodiscovery.py` | the command |
| `aod/campaign.py` | the phases of a study |
| `aod/task.py`, `run.py` | read a spec; run its training code |
| `aod/controller.py`, `claude.py` | keep one agent going; call Claude Code with its built-in tools off |
| `aod/mcp_server.py`, `sandbox.py` | the agent's only tools; where its shell runs (no GPU, no network) and its own training code (one GPU, no network, no view of the exam) |
| `aod/ledger.py`, `scheduler.py` | locked predictions and budgets; the GPU queue |
| `aod/wiki.py`, `report.py` | form checks on the wiki; scoring |
| `guidance/` | what every agent is told |
