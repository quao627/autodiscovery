# Case: self-distillation

A network is trained, then a fresh copy of it is trained on its outputs, and so on. Sometimes the copy beats its teacher.

**Question: when does self-distillation lower the test error, and why?**

## Setup
A classifier (two ReLU hidden layers of 256) learns 10 classes from 32 inputs. Each class is 5 Gaussian clusters with random centres (unit variance) and spread 1. A fraction `noise` of the training labels is wrong. The optimiser is full-batch AdamW with learning rate 0.001; each step also multiplies the weights by `1 - 0.001 * weight_decay`.

Round 0 trains on the given labels. Each later round starts a fresh network and learns from the previous one with loss `(1 - alpha) * CE(given labels) + alpha * T² * CE(teacher at temperature T)`.

**ERR** is the test error, in percent, of the last round's network on 4,000 correctly labelled examples, averaged over seeds.

A seed fixes the data, the wrong labels and the initial weights, so the same seeds under two conditions can be compared one by one.

## Files of a run
`result.json` (with the error of every round and seed); `curves.npz` (seed x evaluation, every 10 steps, for each round: test accuracy, fit to the given labels, fit to the true labels). `code/train.py` is the training code.
