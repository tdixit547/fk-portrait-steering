# Can a portrait have two parents?

8 plain runs, 128 children. The costs are what the swap itself does to each score, in standard deviations between plain portraits, with standard errors. The last column compares the child's face with the same portrait without the swap (FaceNet, 1 = identical; two different portraits of one run: 0.41).

| Light swapped | Light that arrives | Likeness: cost | Lighting: cost | Quality: cost | Same face |
|---|---|---|---|---|---|
| cut 1, on finished pictures (quick test) | 70% | +0.01 | -0.03 | -0.31 |  |
| cut 1, light of step 9 given at step 9 | 73% | -0.35 ± 0.21 | +0.11 ± 0.18 | -0.41 ± 0.29 | 0.68 ± 0.08 |
| cut 1, light of step 9 given at step 18 | 79% | -0.03 ± 0.09 | +0.02 ± 0.18 | -0.18 ± 0.15 | 0.91 ± 0.03 |
| cut 1, light of step 18 given at step 18 | 77% | -0.04 ± 0.08 | +0.01 ± 0.17 | -0.17 ± 0.16 | 0.92 ± 0.03 |
| cut 1, light of step 24 given at step 24 | 78% | -0.04 ± 0.05 | +0.02 ± 0.17 | -0.02 ± 0.15 | 0.94 ± 0.01 |
| cut 2, on finished pictures (quick test) | 78% | +0.00 | +0.03 | -0.54 |  |
| cut 2, light of step 9 given at step 9 | 74% | -0.41 ± 0.30 | +0.11 ± 0.16 | -0.30 ± 0.42 | 0.62 ± 0.06 |
| cut 2, light of step 9 given at step 18 | 82% | +0.15 ± 0.12 | +0.04 ± 0.17 | -0.08 ± 0.22 | 0.89 ± 0.02 |
| cut 2, light of step 18 given at step 18 | 82% | +0.29 ± 0.15 | +0.04 ± 0.16 | -0.07 ± 0.23 | 0.89 ± 0.02 |
| cut 2, light of step 24 given at step 24 | 81% | +0.05 ± 0.08 | +0.04 ± 0.17 | -0.27 ± 0.18 | 0.92 ± 0.01 |

## Light of step 9, given at step 9

![parents and children](two_parents_09_09.jpg)

## Light of step 9, given at step 18

![parents and children](two_parents_09_18.jpg)

## Light of step 18, given at step 18

![parents and children](two_parents_18_18.jpg)

## Light of step 24, given at step 24

![parents and children](two_parents_24_24.jpg)
