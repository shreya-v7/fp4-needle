## Main run (20 epochs, metric A = mean test accuracy of the last 3 epochs)

| config | seeds | metric A (%) | final epoch (%) |
|---|---|---|---|
| fp32 | 5 | 52.32 ± 0.38 | 52.17 |
| dgrad | 5 | 48.31 ± 0.83 | 48.96 |
| dgrad+sr | 5 | 51.72 ± 0.27 | 51.75 |
| dgrad-dy | 5 | 48.25 ± 1.58 | 48.79 |
| dgrad-dy+sr | 5 | 51.92 ± 0.47 | 51.56 |
| dgrad-w | 5 | 52.17 ± 0.34 | 51.99 |
| fprop+dgrad+wgrad | 5 | 14.93 ± 2.46 | 13.94 |
| fprop+dgrad+wgrad+sr | 5 | 47.83 ± 1.42 | 48.33 |

### Pre-registered verdicts

* dgrad+sr vs dgrad: mean +3.42 points, sd 0.93, paired SE 0.41, positive in 5/5 seeds
* fprop+dgrad+wgrad+sr vs fprop+dgrad+wgrad: mean +32.90 points, sd 2.27, paired SE 1.02, positive in 5/5 seeds
* **H1 (round-to-nearest gradients hurt, SR fixes them): SUPPORTED**
* dgrad+sr vs fp32: mean -0.59 points, sd 0.40, paired SE 0.18, positive in 1/5 seeds
* fprop+dgrad+wgrad+sr vs fp32: mean -4.48 points, sd 1.53, paired SE 0.68, positive in 0/5 seeds
* **H1b (SR recovers FP32, within 1 point): NOT SUPPORTED**
* (a) dgrad-dy vs fp32: mean -4.07 points, sd 1.53, paired SE 0.68, positive in 0/5 seeds -> yes
* (b) dgrad-w vs fp32: mean -0.14 points, sd 0.56, paired SE 0.25, positive in 2/5 seeds -> yes
* (c) dgrad-dy+sr vs fp32: mean -0.39 points, sd 0.78, paired SE 0.35, positive in 1/5 seeds -> yes
* **H2 (it is the rounding of dY, not of W): SUPPORTED**
* **H3: FP32 minus dgrad is 6.16 points at epoch 3 and 3.20 at epoch 20: partly closes**

Gap to FP32 by epoch (mean over seeds, points):

| epoch | dgrad | dgrad+sr | dgrad-dy | dgrad-dy+sr | dgrad-w | fprop+dgrad+wgrad | fprop+dgrad+wgrad+sr |
|---|---|---|---|---|---|---|---|
| 1 | -1.3 | -0.1 | -2.8 | -0.3 | +0.2 | -11.2 | -0.6 |
| 2 | -3.2 | -0.2 | -5.3 | -0.0 | +0.1 | -18.3 | -0.3 |
| 3 | -6.2 | -0.2 | -3.8 | -0.1 | +0.1 | -21.0 | -0.2 |
| 4 | -3.3 | -0.4 | -3.4 | -0.3 | -0.2 | -25.6 | -1.3 |
| 5 | -6.7 | -0.2 | -4.2 | +0.1 | +0.0 | -28.1 | -1.4 |
| 6 | -5.0 | -0.1 | -3.6 | +0.2 | -0.0 | -29.0 | -1.3 |
| 7 | -4.4 | +0.0 | -2.3 | +0.3 | +0.1 | -29.1 | -1.6 |
| 8 | -6.3 | -0.4 | -5.2 | -0.7 | -0.3 | -32.6 | -2.2 |
| 9 | -5.1 | -0.5 | -5.5 | -0.9 | -0.4 | -31.1 | -4.2 |
| 10 | -4.5 | -0.6 | -3.5 | -0.3 | -0.6 | -31.9 | -6.8 |
| 11 | -4.1 | -0.3 | -4.7 | -0.4 | +0.2 | -32.9 | -5.3 |
| 12 | -5.5 | -0.3 | -5.6 | +0.1 | +0.2 | -37.8 | -6.0 |
| 13 | -3.7 | -0.4 | -6.0 | -0.4 | -0.1 | -36.6 | -5.9 |
| 14 | -3.0 | -0.9 | -4.3 | -0.5 | -0.2 | -39.0 | -4.4 |
| 15 | -5.2 | -0.4 | -4.3 | -0.2 | -0.5 | -37.6 | -5.7 |
| 16 | -4.6 | -0.9 | -4.0 | -1.0 | -0.6 | -38.9 | -6.2 |
| 17 | -3.6 | -0.6 | -3.6 | -0.5 | -0.5 | -38.6 | -4.8 |
| 18 | -4.5 | -0.6 | -4.7 | -0.2 | -0.2 | -38.2 | -4.1 |
| 19 | -4.3 | -0.8 | -4.2 | -0.4 | -0.1 | -35.7 | -5.5 |
| 20 | -3.2 | -0.4 | -3.4 | -0.6 | -0.2 | -38.2 | -3.8 |

## Learning rate (10 epochs, metric A over epochs 8 to 10)

| setting | fp32 (%) | dgrad (%) | dgrad+sr (%) | dgrad+sr minus dgrad | holds? |
|---|---|---|---|---|---|
| 0.01 | 45.78 | 34.26 | 45.14 | +10.88 (SE 1.87, 2/2 seeds) | yes |
| 0.05 | 49.40 | 44.09 | 48.88 | +4.79 (SE 0.55, 5/5 seeds) | yes |
| 0.1 | 49.14 | 46.22 | 48.83 | +2.61 (SE 0.24, 2/2 seeds) | yes |

## Hidden depth (10 epochs, metric A over epochs 8 to 10)

| setting | fp32 (%) | dgrad (%) | dgrad+sr (%) | dgrad+sr minus dgrad | holds? |
|---|---|---|---|---|---|
| 1 | 48.20 | 43.55 | 47.67 | +4.12 (SE 1.70, 3/3 seeds) | yes |
| 2 | 49.40 | 44.09 | 48.88 | +4.79 (SE 0.55, 5/5 seeds) | yes |
| 4 | 49.33 | 44.59 | 49.35 | +4.76 (SE 0.75, 3/3 seeds) | yes |