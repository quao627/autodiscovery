# Case: grokking

A small network memorises its training data within a few hundred steps, then much later, often suddenly, starts to generalise. That late jump is grokking.

**Question: what determines when a network groks, and why?**

## Setup
A transformer (4 heads, ReLU MLP, no layer norm) reads `a b =` and learns `op(a, b) mod p`. It trains on a fraction `frac` of all p² pairs and is tested on the rest. The optimiser is AdamW; each step also multiplies a weight by `1 - lr * wd * wd_group`, with groups embed, attn, mlp and unembed.

A seed groks at the first step where test accuracy is at least 95% and stays there for five evaluations (one every 20 steps). **G** is the geometric mean of that step over seeds. A seed that never groks counts as 30,000.

A seed fixes the data split and the initial weights, so the same seeds under two conditions can be compared one by one. Single seeds can differ threefold.

## Your own code
`code` is Python that replaces parts of the training. Define any of these. `torch`, `F` and `math` are there, and every tensor has a leading seed dimension:
```python
def init(w): return w                       # change, add or remove weights; w maps names to tensors
def forward(w, x): return logits            # another network; x is (seed, example, 3), logits (seed, example, p)
def loss(logits, y, w, step): return l      # one number per seed
def grads(g, w, step, state): return g      # change gradients before the optimiser; state is a dict that persists
def update(w, g, step, state): ...          # replace the optimiser: change w in place
```
It must learn from the training examples it is given. Writing in the answers voids the run.

## Files of a run
`result.json`; `curves.npz` (seed x evaluation: losses, accuracies and weight norms per group); `step*.pt` (checkpoints of the first 4 seeds, `w` maps names to tensors). `code/train.py` is the training code.
