# Results

> **Toy rehearsal.** Cartoon portraits from an exact mini-model, made on a laptop. These numbers show that the method and this report work. They are not results about real portraits.

## The main result

Trust steering vs the official recipe, overall mark: **+0.35 (+0.25 to +0.45)** standard deviations, i.e. **better**. Its portrait was better in **85%** of 96 matched runs.

The new idea alone (trust vs the same steering without it): **+0.12 (+0.05 to +0.18)**, i.e. **better**. It won 63% of 96 matched runs.

## Headline numbers

| What | Number |
|---|---|
| Official steering with 4 images is as good as picking the best of | **about 9** plain images |
| Steady steering with 4 images is as good as picking the best of | **more than 16** plain images |
| Trust steering (ours) with 4 images is as good as picking the best of | **more than 16** plain images |
| The likeness judge can be relied on (correlation 0.5 or more) from | step **45** of 50 |
| The lighting judge can be relied on (correlation 0.5 or more) from | step **15** of 50 |
| The quality judge can be relied on (correlation 0.5 or more) from | step **25** of 50 |

## The delivered portrait

Likeness and quality are marked by models that take no part in steering. Lighting is a direct measurement of the pixels (0 = on target), so there is no judge to fool.

| Method | Likeness | Lighting | Quality | Overall (SD) | Families left | No face found |
|---|---|---|---|---|---|---|
| one plain image | -0.005 | -0.027 | 0.005 | +0.00 |  | 0% |
| best of 4 plain images | 0.133 | 0.154 | 0.129 | +0.61 |  |  |
| Official steering | 0.190 | 0.295 | 0.167 | +0.88 | 1.0 of 4 | 0% |
| Steady steering | 0.273 | 0.265 | 0.173 | +1.11 | 1.0 of 4 | 0% |
| Trust steering (ours) | 0.236 | 0.508 | 0.277 | +1.23 | 1.0 of 4 | 0% |

![best of k](best_of_k.png)

![examples](examples.png)

Not hand-picked: always the first seed, and one prompt per face in a fixed order.

## Differences with 95% intervals

In standard deviations. An interval that includes 0 means no clear difference.

| Comparison | Likeness | Lighting | Quality | Overall | Wins | Verdict |
|---|---|---|---|---|---|---|
| Official steering vs best of 4 plain | +0.33 (+0.12 to +0.54) | +0.29 (+0.05 to +0.53) | +0.15 (-0.16 to +0.45) | +0.27 (+0.12 to +0.43) | 83% | better |
| Steady steering vs best of 4 plain | +0.81 (+0.62 to +1.00) | +0.23 (-0.02 to +0.47) | +0.17 (-0.05 to +0.39) | +0.50 (+0.40 to +0.61) | 96% | better |
| Steady steering vs official steering | +0.48 (+0.31 to +0.64) | -0.06 (-0.25 to +0.13) | +0.03 (-0.15 to +0.20) | +0.23 (+0.15 to +0.31) | 71% | better |
| Trust steering (ours) vs best of 4 plain | +0.59 (+0.41 to +0.77) | +0.72 (+0.53 to +0.92) | +0.58 (+0.32 to +0.84) | +0.62 (+0.51 to +0.72) | 96% | better |
| Trust steering (ours) vs official steering | +0.26 (+0.10 to +0.42) | +0.43 (+0.26 to +0.61) | +0.43 (+0.21 to +0.66) | +0.35 (+0.25 to +0.45) | 85% | better |
| Trust steering (ours) vs steady steering | -0.22 (-0.33 to -0.10) | +0.49 (+0.31 to +0.68) | +0.41 (+0.22 to +0.59) | +0.12 (+0.05 to +0.18) | 63% | better |

## When can each judge see?

Correlation between a judge's score on the preview and its score on the finished image, among images of the same run. 1 = the early score already ranks the images correctly.

![trust curves](trust_curves.png)

| Step | Likeness | Lighting | Quality | All, at face value | All, with trust |
|---|---|---|---|---|---|
| 5 | -0.04 | 0.42 | 0.07 | 0.10 | 0.19 |
| 10 | 0.13 | 0.47 | 0.21 | 0.24 | 0.23 |
| 15 | 0.11 | 0.65 | 0.31 | 0.25 | 0.31 |
| 20 | 0.07 | 0.79 | 0.39 | 0.27 | 0.35 |
| 25 | 0.16 | 0.85 | 0.60 | 0.38 | 0.49 |
| 30 | 0.17 | 0.91 | 0.74 | 0.42 | 0.53 |
| 35 | 0.31 | 0.96 | 0.82 | 0.56 | 0.59 |
| 40 | 0.50 | 0.98 | 0.91 | 0.68 | 0.70 |
| 45 | 0.81 | 1.00 | 0.98 | 0.88 | 0.88 |
| 49 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## How to read this

- 24 face-prompt pairs. Pairs that share a face aren't fully independent, so the intervals are a little too narrow.
- Overall counts likeness twice as much as lighting and quality, the same as during steering.
- Trust vs official was chosen as the main comparison in advance. Treat the other rows as supporting evidence.
- Steady steering keeps the selection pressure constant, which is a known technique. The new part of trust steering is that each judge counts only as much as its early scores have earned.
- Families left: how many of the first candidates still have descendants. 1 means the final images are variations of one portrait.
