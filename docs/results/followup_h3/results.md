# H3 follow-up results (3 seeds, 60 epochs)

FP32 minus configuration, test accuracy in points, averaged over the epochs and seeds shown.

| configuration | epochs 11-20 | epochs 21-30 | epochs 31-40 | epochs 41-50 | epochs 51-60 | rule |
|---|---|---|---|---|---|---|
| dgrad | +3.79 | +3.13 | +2.37 | +1.36 | +0.70 | gap closes (slower learning) |
| dgrad+sr | +0.72 | +0.39 | +0.39 | +0.27 | +0.50 | partly closes |

Per seed, epochs 51-60: dgrad: +0.44, +0.83, +0.82; dgrad+sr: +0.33, +0.79, +0.38

Final-epoch test accuracy (%), mean over seeds: fp32 53.00, dgrad 52.89, dgrad+sr 52.22

Best epoch (%), mean over seeds: fp32 54.20, dgrad 53.75, dgrad+sr 53.70

## Reading

* By the rule fixed in `README.md`, the round-to-nearest Dgrad gap **closes**: it falls from 3.8 points
  (epochs 11-20) to 0.7 (epochs 51-60), smaller in every seed. Round-to-nearest gradients mainly make this
  model learn more slowly; with enough epochs it gets close to FP32.
* SR stays within about 1 point of FP32 throughout. Its benefit here is speed: it is near FP32 from the
  first epochs, while round-to-nearest gets within 1 point only in the last 10 epochs.
* Caveat: after about epoch 40 all three configurations overfit (test loss rises, FP32 accuracy falls
  slightly), which also narrows the gap. Comparing each run's best epoch, Dgrad is 0.45 points below FP32.
* Epochs 1 to 20 of every run equal the CPU main study (`docs/results/extended/`) exactly.
* 3 seeds, CPU, decided after seeing the registered result: exploratory evidence, not a registered test.

Produced by running `apps/fp4_experiment.py --dataset cifar10 --device cpu --configs extended
--only fp32 dgrad dgrad+sr --epochs 60 --seed S` for S = 0, 1, 2 (logs: `h3_seed*.log`).
