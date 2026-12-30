# Setting
A one-layer transformer (width 128, 4 heads, ReLU MLP of 512, no layer norm) reads `a b =` and learns `(a op b) mod p`, where op is add or mul. A fraction `frac` of all p² pairs is the training set, the rest is the test set. Full-batch AdamW, learning rate 1e-3, betas (0.9, 0.98), decoupled decay: each step multiplies the weights by `1 - lr * lambda`.

`wd` is the weight decay schedule: segments `[start_step, lambda]`. `[[0, 1.0], [1500, 0.0]]` means lambda = 1 from step 0 and 0 from step 1500 on.

A seed groks at the first step where test accuracy is at least 95% for two evaluations in a row (one every 100 steps). **G** is the geometric mean of that step over 32 seeds, where a seed that never groks within 30,000 steps counts as 30,000.

**Dose** means the sum of `lr * lambda` over steps. Lambda = 1 for 1500 steps is a dose of 1.5.
