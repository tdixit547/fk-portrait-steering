# Without FaceID

The same experiment, but the portraits only follow the words of the prompt ("a middle-aged white woman with short grey hair"). So their faces differ more, and the likeness judge can tell them apart earlier. 2 repeats per face and look. Everything else is as in [the main experiment](../results/RESULTS.md).

## The main result

Our steering (when + where) vs the official recipe, overall mark: **+0.15 (+0.02 to +0.27)** standard deviations, i.e. **better**. Its portrait was better in **62%** of 48 matched runs, and on average for **6 of 6** people.

The simplest alternative is to make 4 plain images and keep the best one. Against that, our steering scores **+0.36 (+0.19 to +0.53)**, i.e. **better**.

## Headline numbers

| What | Number |
|---|---|
| Official steering with 4 images is as good as picking the best of | **more than 8** plain images |
| When + where (ours) with 4 images is as good as picking the best of | **more than 8** plain images |
| The likeness judge can be relied on (correlation 0.5 or more) from | step **20** of 50 |
| The lighting judge can be relied on (correlation 0.5 or more) from | step **5** of 50 |
| The quality judge can be relied on (correlation 0.5 or more) from | step **20** of 50 |
| Share of the likeness score that comes with the light | **0%** |
| Share of the lighting score that comes with the light | **52%** |
| Share of the quality score that comes with the light | **2%** |
| Lights swapped per run of 4 images (when + where) | **1.6** |
| Official steering: time per run of 4 images | 41 s (47% more than plain) |
| When + where (ours): time per run of 4 images | 41 s (47% more than plain) |

## The delivered portrait

Likeness and quality are marked by models that take no part in steering. Lighting is a direct measurement of the pixels (0 = on target), by the same meter that steers: there is no judge to fool, but no second opinion either.

Among the plain portraits of one run, the judges that steer and those that mark agree at 0.43 for likeness and 0.51 for quality (correlation, 1 = perfectly).

| Method | Likeness | Lighting | Quality | Overall (SD) | Families left | No face found |
|---|---|---|---|---|---|---|
| one plain image | 0.521 | -1.236 | 0.913 | +0.00 |  | 2% |
| best of 4 plain images | 0.557 | -1.095 | 1.020 | +0.29 |  |  |
| Official steering | 0.622 | -1.152 | 1.010 | +0.50 | 1.0 of 4 | 0% |
| When + where (ours) | 0.621 | -0.969 | 1.053 | +0.65 | 1.0 of 4 | 0% |

![best of k](best_of_k.png)

![examples](examples.jpg)

Not hand-picked: always the first seed, and one prompt per face in a fixed order.

### Portraits with two parents

![families](families.jpg)

The same runs. For each delivered portrait: the moment it gained the most light from another portrait, both parents as the judges saw them, and what the child grew into.

## Differences with 95% intervals

In standard deviations. An interval that includes 0 means no clear difference.

| Comparison | Likeness | Lighting | Quality | Overall | Wins | Verdict |
|---|---|---|---|---|---|---|
| Official steering vs best of 4 plain | +0.51 (+0.22 to +0.80) | -0.17 (-0.42 to +0.08) | -0.02 (-0.41 to +0.37) | +0.21 (+0.03 to +0.38) | 75% | better |
| Official steering vs best of 5.9 plain (same time) | +0.42 (+0.12 to +0.73) | -0.28 (-0.56 to -0.00) | -0.10 (-0.54 to +0.33) | +0.11 (-0.07 to +0.30) | 58% | no clear difference |
| When + where (ours) vs best of 4 plain | +0.50 (+0.23 to +0.77) | +0.36 (+0.11 to +0.62) | +0.06 (-0.27 to +0.38) | +0.36 (+0.19 to +0.53) | 92% | better |
| When + where (ours) vs best of 5.9 plain (same time) | +0.42 (+0.13 to +0.70) | +0.25 (-0.03 to +0.53) | -0.03 (-0.36 to +0.31) | +0.26 (+0.09 to +0.44) | 67% | better |
| When + where (ours) vs official steering | -0.01 (-0.20 to +0.18) | +0.53 (+0.30 to +0.76) | +0.08 (-0.16 to +0.32) | +0.15 (+0.02 to +0.27) | 62% | better |

## Who decides what, and when?

![who decides what](who_decides.png)

Measured on the plain images. A judge's say is its importance, times how well its early score predicts its final one, times the share of its score that depends on this part of the picture. In the official recipe, every judge has its full say about the whole picture from the first check.

## When can each judge see?

Correlation between a judge's score on the preview and its score on the finished image, among images of the same run. 1 = the early score already ranks the images correctly.

![trust curves](trust_curves.png)

| Step | Likeness | Lighting | Quality | All, at face value | All, with trust |
|---|---|---|---|---|---|
| 5 | 0.14 | 0.85 | 0.22 | 0.32 | 0.36 |
| 10 | 0.36 | 0.92 | 0.26 | 0.46 | 0.48 |
| 15 | 0.48 | 0.97 | 0.32 | 0.52 | 0.57 |
| 20 | 0.53 | 0.98 | 0.57 | 0.61 | 0.62 |
| 25 | 0.61 | 0.99 | 0.64 | 0.69 | 0.70 |
| 30 | 0.78 | 0.99 | 0.75 | 0.80 | 0.81 |
| 35 | 0.83 | 1.00 | 0.86 | 0.86 | 0.86 |
| 40 | 0.88 | 1.00 | 0.93 | 0.92 | 0.92 |
| 45 | 0.92 | 1.00 | 0.98 | 0.95 | 0.95 |
| 49 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## When does steering settle on one face?

Every run starts with 4 different portraits, and every check may replace weak ones by copies of strong ones. The average number of first portraits that still have descendants after each check, and in brackets the share of the runs that have only one left. From then on, all that is left to choose from are variations of the same portrait.

| Step | Official steering | When + where (ours) |
|---|---|---|
| 15 | 1.4 (77%) | 1.6 (50%) |
| 20 | 1.2 (85%) | 1.1 (88%) |
| 25 | 1.0 (96%) | 1.1 (92%) |
| 30 | 1.0 (96%) | 1.0 (98%) |
| 35 | 1.0 (96%) | 1.0 (98%) |
| 40 | 1.0 (96%) | 1.0 (98%) |
| 49 | 1.0 (98%) | 1.0 (98%) |

How strict is a check? It weighs the 4 portraits before it copies them, and this many are left in the race on average (4 = all count the same, 1 = one takes it all):

| | Official steering | When + where (ours) |
|---|---|---|
| first check, step 15 | 1.3 | 1.6 |
| last check before the end, step 40 | 2.7 | 1.6 |

The 4 finished portraits of a steered run keep this much of the differences that 4 plain portraits have. The less is left, the less the final choice can still gain.

| | Official steering | When + where (ours) |
|---|---|---|
| Likeness | 48% | 39% |
| Lighting | 10% | 6% |
| Quality | 29% | 20% |

## Where does each judge look?

Measured by swapping the light between finished plain images: does a judge's score follow the light (1) or stay with the rest of the picture (0)? The cut-off says how much of the picture counts as light: the n x n coarsest spatial frequencies. Cost is what mixing itself does to the overall steering score. Gain is how much better the best child of any two parents should be than the best single image, in standard deviations.

![where each judge looks](part_curves.png)

| Cut-off | Likeness | Lighting | Quality | Cost of mixing | Expected gain |
|---|---|---|---|---|---|
| 1 (used) | 0.00 | 0.52 | 0.02 | -0.11 | +0.07 |
| 2 | 0.00 | 0.71 | 0.06 | -0.38 | +0.03 |
| 4 | 0.03 | 0.81 | 0.15 | -0.97 | +0.00 |
| 8 | 0.04 | 0.89 | 0.20 | -1.82 | +0.00 |
| 16 | 0.15 | 0.99 | 0.36 | -3.06 | +0.00 |

## How to read this

- 24 face-prompt pairs. Pairs that share a face aren't fully independent, so the intervals are a little too narrow.
- Overall counts likeness twice as much as lighting and quality, the same as during steering.
- When + where vs official was chosen as the main comparison in advance. Treat the other rows as supporting evidence.
- Families left: how many of the first candidates still have descendants. 1 means the final images are variations of one portrait.
