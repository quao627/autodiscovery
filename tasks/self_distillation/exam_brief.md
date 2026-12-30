# Setting
A classifier (two ReLU hidden layers of 256) learns 10 classes from 32 inputs. Each class is 5 Gaussian clusters with random centres (unit variance) and spread 1. A fraction `noise` of the training labels is replaced by a wrong class. Full-batch AdamW, learning rate 1e-3, decoupled decay: each step multiplies the weights by `1 - 1e-3 * weight_decay`.

Round 0 trains on the given labels. In each later round a freshly initialised network of the same size learns from the previous one, with loss `(1 - alpha) * CE(given labels) + alpha * T^2 * CE(teacher softened at temperature T)`. Every round takes `steps` steps. `rounds: 0` means no distillation.

**ERR** is the test error in percent of the last round's network at its last step, on 4,000 correctly labelled examples, averaged over seeds.
