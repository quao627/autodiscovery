# Task: self-distillation with noisy labels

A network is trained, then a fresh copy is trained on its outputs, and so on. Sometimes the copy beats its teacher.

**Setup.** A classifier (two ReLU hidden layers of 256) learns 10 classes from 32 inputs. Each class is 5 Gaussian clusters with random centres (unit variance) and spread 1. A fraction `noise` of the training labels is replaced by a wrong class. Full-batch AdamW, learning rate 1e-3, decoupled decay: each step multiplies the weights by `1 - 1e-3 * weight_decay`.

Round 0 trains on the given labels. In each later round a freshly initialised network of the same size learns from the previous one, with loss `(1 - alpha) * CE(given labels) + alpha * T^2 * CE(teacher softened at temperature T)`. Every round takes `steps` steps. `rounds: 0` means no distillation.

**ERR** is the test error in percent of the last round's network at its last step, on 4,000 correctly labelled examples, averaged over seeds.

**A condition** is one setting, run with 32 seeds by default:

| Field | Allowed |
|---|---|
| `noise` | 0 to 0.4 (default 0.3) |
| `n_train` | 500, 1000 (default) or 2000 |
| `rounds` | 0 to 3 (default 1) |
| `alpha` | 0 to 1 (default 1) |
| `temperature` | 0.5 to 8 (default 1) |
| `steps` | 20 to 500 per round, in steps of 10 (default 400) |
| `weight_decay` | 0 to 10 (default 0) |
| `seeds` | 8, 16 or 32 (default) |
| `seed_block` | 0 to 3 (default 0); a different block is an independent repeat |

**Noise.** A seed fixes the data, the wrong labels and the initial weights, so the same seeds under two conditions are paired.

**Files for each experiment**, in `results/E###/`: `summary.json` (with the error of every round and seed) and `NAME_curves.npz` (seed x evaluation, every 10 steps, for each round: test accuracy, fit to the given labels, fit to the true labels). `code/model.py` has the network.
