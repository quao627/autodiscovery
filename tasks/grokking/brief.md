# Task: grokking

A small network memorises its training data within a few hundred steps, then much later, often suddenly, starts to generalise. That late jump is grokking.

**Setup.** A transformer (no layer norm, 4 heads, ReLU MLP of 4 x width, no attention mask) reads `a b =` and learns `(a op b) mod p`. A fraction `frac` of all p² pairs is the training set, the rest is the test set. The optimiser is AdamW with decoupled decay: each step multiplies a weight by `1 - lr * wd * wd_group`, where the group is embed, attn, mlp or unembed.

**A condition** is one setting. Anything you leave out takes its default.

| Field | Meaning | Allowed | Default |
|---|---|---|---|
| `op` | add `a+b`, sub `a-b`, sum_sq `a²+b²` | add, sub, sum_sq | add |
| `p` | modulus | 31, 43, 59, 71, 97 | 97 |
| `frac` | share of pairs trained on | 0.1 to 0.9 | 0.4 |
| `label_noise` | share of training labels that are wrong | 0 to 0.5 | 0 |
| `width`, `layers` | size of the network | 32, 64, 128, 256; 1 to 3 | 128; 1 |
| `init_scale` | multiplies all initial weights | 0.05 to 10 | 1 |
| `lr` | schedule `[[start_step, value], ...]` | up to 8 segments, 0 to 0.1 | `[[0, 0.001]]` |
| `wd` | weight decay schedule | up to 8 segments, 0 to 30 | `[[0, 1.0]]` |
| `wd_embed`, `wd_attn`, `wd_mlp`, `wd_unembed` | multiply `wd` for one group | 0 to 10 | 1 |
| `beta1`, `beta2` | AdamW | 0 to 0.999; 0 to 0.9999 | 0.9; 0.98 |
| `batch` | share of the training set in each step, drawn at random | 0.02 to 1 | 1 (full batch) |
| `loss` | cross-entropy, or squared error to the one-hot answer (summed over classes) | ce, mse | ce |
| `code` | your own code, see below | up to 8,000 characters | none |
| `seeds` | networks trained | 4, 8, 16, 32 | 8 |
| `seed_block` | another block is an independent repeat | 0 to 3 | 0 |
| `max_steps` | a run stops early once every seed has grokked | 200 to 30000 | 30000 |
| `run_to_end` | keep training after that | true, false | false |

**Your own code.** `code` is a string of Python that can replace parts of the training. Define any of these; `torch`, `F` and `math` are there, and every tensor has a leading seed dimension:

```python
def init(w): return w                       # change, add or remove weights; w maps names to tensors
def forward(w, x): return logits            # another network; x is (seed, example, 3), logits (seed, example, p)
def loss(logits, y, w, step): return l      # one number per seed; add regularisers here
def grads(g, w, step, state): return g      # change gradients before the optimiser; state is a dict that persists
def update(w, g, step, state): ...          # replace the optimiser: change w in place; lr, wd and betas then do nothing
```
Code sees training examples only. It must learn from them: writing in the operation, the answers or test examples voids the result.

**What is measured.** A seed groks at the first step where test accuracy is at least 95% and stays there for five evaluations in a row (one every 20 steps). **G** is the geometric mean of that step over seeds, where a seed that never groks counts as `max_steps`.
So G mixes speed with the share of seeds that make it; look at both.

**Noise.** One seed can grok three times later than another, but a seed fixes both the data split and the initial weights, so the same seeds under two conditions are paired. Compare seed by seed within a block, and use more seeds when an effect is small.

**Cost.** You pay for time used: wider, deeper and longer runs cost more, and so does your own code. A low `max_steps` and few seeds make a cheap first look.

**Files for each experiment**, in `results/E###/`: `summary.json`; `NAME_curves.npz` (arrays of seed × evaluation: train and test loss and accuracy, and weight norms for embed, attn, mlp, unembed); `NAME_step*.pt` (checkpoints of the first 4 seeds). `code/model.py` loads a checkpoint on the CPU.
