# Setting
A transformer (no layer norm, 4 heads, ReLU MLP of 4 x width, no attention mask) reads `a b =` and learns `(a op b) mod p`. A fraction `frac` of all p² pairs is the training set, the rest is the test set. The optimiser is AdamW with decoupled decay: each step multiplies a weight by `1 - lr * wd * wd_group`, where the group is embed, attn, mlp or unembed.

| Field | Meaning | Allowed | Default |
|---|---|---|---|
| `op` | add `a+b`, sub `a-b`, sum_sq `a²+b²`, mul `a*b`, quad `a²+ab+b²` | as given | add |
| `p` | modulus | as given | 97 |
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

**Your own code.** `code` is a string of Python that can replace parts of the training. Define any of these; `torch`, `F` and `math` are there, and every tensor has a leading seed dimension:

```python
def init(w): return w                       # change, add or remove weights; w maps names to tensors
def forward(w, x): return logits            # another network; x is (seed, example, 3), logits (seed, example, p)
def loss(logits, y, w, step): return l      # one number per seed; add regularisers here
def grads(g, w, step, state): return g      # change gradients before the optimiser; state is a dict that persists
def update(w, g, step, state): ...          # replace the optimiser: change w in place; lr, wd and betas then do nothing
```
Code sees training examples only. It must learn from them: writing in the operation, the answers or test examples voids the result.

A seed groks at the first step where test accuracy is at least 95% and stays there for five evaluations in a row (one every 20 steps). **G** is the geometric mean of that step over seeds, where a seed that never groks counts as 30,000.
Every network here is trained for up to 30,000 steps with 32 seeds.
