# Can a portrait have two parents?

24 plain runs, 768 children. The costs are what the swap itself does to each score, in standard deviations between plain portraits, with standard errors. The last column compares the child's face with the same portrait without the swap (FaceNet, 1 = identical; two different portraits of one run: 0.84).

| Light swapped | Light that arrives | Likeness: cost | Lighting: cost | Quality: cost | Same face |
|---|---|---|---|---|---|
| cut 1, on finished pictures (quick test) | 69% | -0.04 | +0.01 | -0.17 |  |
| cut 1, light of step 15 given at step 15 | 62% | -0.01 ± 0.03 | +0.03 ± 0.08 | -0.05 ± 0.05 | 0.97 ± 0.01 |
| cut 1, light of step 15 given at step 30 | 68% | -0.01 ± 0.03 | -0.01 ± 0.08 | -0.09 ± 0.04 | 0.98 ± 0.00 |
| cut 1, light of step 30 given at step 30 | 69% | -0.02 ± 0.03 | -0.01 ± 0.08 | -0.09 ± 0.04 | 0.98 ± 0.00 |
| cut 1, light of step 40 given at step 40 | 70% | -0.00 ± 0.03 | +0.01 ± 0.08 | -0.12 ± 0.04 | 0.95 ± 0.02 |
| cut 2, on finished pictures (quick test) | 72% | -0.17 | +0.07 | -0.77 |  |
| cut 2, light of step 15 given at step 15 | 71% | -0.07 ± 0.06 | +0.06 ± 0.07 | -0.05 ± 0.08 | 0.95 ± 0.01 |
| cut 2, light of step 15 given at step 30 | 76% | -0.09 ± 0.04 | +0.01 ± 0.07 | -0.36 ± 0.08 | 0.96 ± 0.01 |
| cut 2, light of step 30 given at step 30 | 77% | -0.09 ± 0.04 | +0.01 ± 0.07 | -0.34 ± 0.08 | 0.96 ± 0.00 |
| cut 2, light of step 40 given at step 40 | 78% | -0.09 ± 0.04 | +0.03 ± 0.07 | -0.53 ± 0.07 | 0.95 ± 0.01 |

## Light of step 15, given at step 15

![parents and children](two_parents_15_15.jpg)

## Light of step 15, given at step 30

![parents and children](two_parents_15_30.jpg)

## Light of step 30, given at step 30

![parents and children](two_parents_30_30.jpg)

## Light of step 40, given at step 40

![parents and children](two_parents_40_40.jpg)
