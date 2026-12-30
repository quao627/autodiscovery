# Task: weight decay and grokking

A small network memorises its training data within a few hundred steps, then much later, often suddenly, starts to generalise. That late jump is grokking. Here you control the **weight decay schedule**: when decay is on, for how long, and how strong.

**Setup.** One-layer transformer (width 128, 4 heads, ReLU MLP of 512, no layer norm) that reads `a b =` and outputs `(a + b) mod p`. A fraction `frac` of all p² pairs is the training set; the rest is the test set. Full-batch AdamW with decoupled decay: each step multiplies the weights by `1 - lr * lambda`. The learning rate is fixed at 1e-3, betas (0.9, 0.98).

**A condition** is one setting, run with 32 seeds by default:
`{"name": "A", "p": 97, "frac": 0.4, "wd": [[0, 1.0], [1500, 0.0]]}` means lambda = 1 from step 0 and 0 from step 1500 on.

| Field | Allowed |
|---|---|
| `p` | 59 or 97 |
| `frac` | 0.3 to 0.5 |
| `wd` | 1 or 2 segments `[start_step, lambda]`, lambda from 0 to 3 |
| `seeds` | 8, 16 or 32 (default) |
| `seed_block` | 0 to 3 (default 0); a different block is an independent repeat |
| `max_steps` | up to 30000 (default); a run stops early once every seed has grokked |
| `run_to_end` | true to keep training after all seeds have grokked |

**What is measured.** A seed groks at the first step where test accuracy is at least 95% for two evaluations in a row (one every 100 steps). **G** is the geometric mean of that step over seeds, where a seed that never groks counts as `max_steps`. So G mixes speed with the share of seeds that make it; look at both.

**Dose** means the sum of `lr * lambda` over steps. Lambda = 1 for 1500 steps is a dose of 1.5.

**Noise.** One seed can grok three times later than another, but a seed fixes both the data split and the initial weights, so the same seeds under two conditions are paired. Compare conditions seed by seed within a block. Repeating a condition on a fresh block moves G by roughly 10%.

**Files for each experiment**, in `results/E###/`: `summary.json`; `NAME_curves.npz` (arrays of seed × evaluation: train and test loss and accuracy, and weight norms for embed, attn, mlp, unembed); `NAME_step*.pt` (checkpoints of the first 4 seeds). `code/model.py` loads a checkpoint on the CPU.
