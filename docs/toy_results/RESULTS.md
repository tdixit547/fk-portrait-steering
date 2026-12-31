# Results

> **Toy rehearsal.** Cartoon portraits from an exact mini-model, made on a laptop. These numbers show that the method and this report work. They are not results about real portraits.

## The main result

Our steering (when + where) vs the official recipe, overall mark: **+0.52 (+0.43 to +0.61)** standard deviations, i.e. **better**. Its portrait was better in **90%** of 96 matched runs, and on average for **6 of 6** people.

The simplest alternative is to make 4 plain images and keep the best one. Against that, our steering scores **+0.86 (+0.74 to +0.99)**, i.e. **better**.

What each step adds, on top of the row above it:

| Added | Overall mark (SD) | Matched runs won | Verdict |
|---|---|---|---|
| The same selection pressure at every check (a known technique) | **+0.26 (+0.14 to +0.38)** | 71% | better |
| **When:** a judge counts only once it can see | **+0.10 (+0.03 to +0.17)** | 59% | better |
| **Where:** every face is judged in the best light on offer, so a child can have two parents | **+0.16 (+0.09 to +0.23)** | 74% | better |

## Headline numbers

| What | Number |
|---|---|
| Official steering with 4 images is as good as picking the best of | **about 11** plain images |
| Steady steering with 4 images is as good as picking the best of | **more than 16** plain images |
| When (ours) with 4 images is as good as picking the best of | **more than 16** plain images |
| When + where (ours) with 4 images is as good as picking the best of | **more than 16** plain images |
| The likeness judge can be relied on (correlation 0.5 or more) from | step **30** of 50 |
| The lighting judge can be relied on (correlation 0.5 or more) from | step **5** of 50 |
| The quality judge can be relied on (correlation 0.5 or more) from | step **35** of 50 |
| Share of the likeness score that comes with the light | **6%** |
| Share of the lighting score that comes with the light | **100%** |
| Share of the quality score that comes with the light | **11%** |
| Lights swapped per run of 4 images (when + where) | **7.6** |

## The delivered portrait

Likeness and quality are marked by models that take no part in steering. Lighting is a direct measurement of the pixels (0 = on target), by the same meter that steers: there is no judge to fool, but no second opinion either.

Among the plain portraits of one run, the judges that steer and those that mark agree at 0.93 for likeness and 0.96 for quality (correlation, 1 = perfectly).

| Method | Likeness | Lighting | Quality | Overall (SD) | Families left | No face found |
|---|---|---|---|---|---|---|
| one plain image | -0.003 | -0.026 | -0.000 | +0.00 |  | 0% |
| best of 4 plain images | 0.135 | 0.148 | 0.119 | +0.63 |  |  |
| Official steering | 0.214 | 0.223 | 0.184 | +0.97 | 1.1 of 4 | 0% |
| Steady steering | 0.293 | 0.171 | 0.230 | +1.23 | 1.0 of 4 | 0% |
| When (ours) | 0.291 | 0.391 | 0.228 | +1.33 | 1.0 of 4 | 0% |
| When + where (ours) | 0.312 | 0.575 | 0.230 | +1.49 | 1.0 of 4 | 0% |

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
| Official steering vs best of 4 plain | +0.48 (+0.24 to +0.72) | +0.15 (-0.15 to +0.45) | +0.26 (+0.03 to +0.49) | +0.34 (+0.19 to +0.49) | 88% | better |
| Steady steering vs best of 4 plain | +0.96 (+0.75 to +1.17) | +0.05 (-0.23 to +0.32) | +0.44 (+0.21 to +0.68) | +0.60 (+0.50 to +0.70) | 100% | better |
| Steady steering vs official steering | +0.48 (+0.24 to +0.72) | -0.10 (-0.33 to +0.12) | +0.18 (-0.03 to +0.39) | +0.26 (+0.14 to +0.38) | 71% | better |
| When (ours) vs best of 4 plain | +0.95 (+0.75 to +1.15) | +0.49 (+0.26 to +0.71) | +0.44 (+0.21 to +0.66) | +0.71 (+0.59 to +0.82) | 100% | better |
| When (ours) vs official steering | +0.47 (+0.31 to +0.64) | +0.34 (+0.07 to +0.61) | +0.18 (+0.01 to +0.35) | +0.36 (+0.25 to +0.47) | 85% | better |
| When (ours) vs steady steering | -0.01 (-0.18 to +0.15) | +0.44 (+0.25 to +0.63) | -0.01 (-0.17 to +0.15) | +0.10 (+0.03 to +0.17) | 59% | better |
| When + where (ours) vs best of 4 plain | +1.07 (+0.85 to +1.30) | +0.86 (+0.64 to +1.07) | +0.45 (+0.18 to +0.71) | +0.86 (+0.74 to +0.99) | 100% | better |
| When + where (ours) vs official steering | +0.60 (+0.42 to +0.77) | +0.71 (+0.48 to +0.93) | +0.19 (-0.01 to +0.39) | +0.52 (+0.43 to +0.61) | 90% | better |
| When + where (ours) vs steady steering | +0.11 (-0.03 to +0.25) | +0.81 (+0.64 to +0.98) | +0.00 (-0.13 to +0.14) | +0.26 (+0.17 to +0.35) | 73% | better |
| When + where (ours) vs when (ours) | +0.13 (-0.00 to +0.26) | +0.37 (+0.24 to +0.50) | +0.01 (-0.13 to +0.15) | +0.16 (+0.09 to +0.23) | 74% | better |

## Who decides what, and when?

![who decides what](who_decides.png)

Measured on the plain images. A judge's say is its importance, times how well its early score predicts its final one, times the share of its score that depends on this part of the picture. In the official recipe, every judge has its full say about the whole picture from the first check.

## When can each judge see?

Correlation between a judge's score on the preview and its score on the finished image, among images of the same run. 1 = the early score already ranks the images correctly.

![trust curves](trust_curves.png)

| Step | Likeness | Lighting | Quality | All, at face value | All, with trust |
|---|---|---|---|---|---|
| 5 | 0.03 | 0.81 | -0.00 | 0.14 | 0.31 |
| 10 | 0.24 | 0.90 | 0.14 | 0.34 | 0.41 |
| 15 | 0.25 | 0.94 | 0.19 | 0.37 | 0.44 |
| 20 | 0.34 | 0.97 | 0.22 | 0.46 | 0.49 |
| 25 | 0.49 | 0.98 | 0.38 | 0.57 | 0.59 |
| 30 | 0.58 | 0.99 | 0.48 | 0.64 | 0.66 |
| 35 | 0.72 | 1.00 | 0.56 | 0.76 | 0.77 |
| 40 | 0.84 | 1.00 | 0.71 | 0.86 | 0.86 |
| 45 | 0.96 | 1.00 | 0.90 | 0.96 | 0.96 |
| 49 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## When does steering settle on one face?

Every run starts with 4 different portraits, and every check may replace weak ones by copies of strong ones. The average number of first portraits that still have descendants after each check, and in brackets the share of the runs that have only one left. From then on, all that is left to choose from are variations of the same portrait.

| Step | Official steering | Steady steering | When (ours) | When + where (ours) |
|---|---|---|---|---|
| 15 | 1.6 (67%) | 1.7 (43%) | 1.9 (34%) | 1.9 (39%) |
| 20 | 1.3 (79%) | 1.2 (76%) | 1.3 (75%) | 1.4 (64%) |
| 25 | 1.2 (83%) | 1.1 (95%) | 1.1 (89%) | 1.1 (86%) |
| 30 | 1.2 (89%) | 1.0 (99%) | 1.0 (97%) | 1.0 (96%) |
| 35 | 1.1 (92%) | 1.0 (99%) | 1.0 (98%) | 1.0 (99%) |
| 40 | 1.1 (92%) | 1.0 (99%) | 1.0 (100%) | 1.0 (100%) |
| 49 | 1.1 (94%) | 1.0 (99%) | 1.0 (100%) | 1.0 (100%) |

How strict is a check? It weighs the 4 portraits before it copies them, and this many are left in the race on average (4 = all count the same, 1 = one takes it all):

| | Official steering | Steady steering | When (ours) | When + where (ours) |
|---|---|---|---|---|
| first check, step 15 | 1.4 | 1.5 | 1.6 | 1.7 |
| last check before the end, step 40 | 3.1 | 1.6 | 1.6 | 1.6 |

The 4 finished portraits of a steered run keep this much of the differences that 4 plain portraits have. The less is left, the less the final choice can still gain.

| | Official steering | Steady steering | When (ours) | When + where (ours) |
|---|---|---|---|---|
| Likeness | 82% | 54% | 52% | 50% |
| Lighting | 21% | 6% | 5% | 4% |
| Quality | 91% | 75% | 73% | 74% |

## Where does each judge look?

Measured by swapping the light between finished plain images: does a judge's score follow the light (1) or stay with the rest of the picture (0)? The cut-off says how much of the picture counts as light: the n x n coarsest spatial frequencies. Cost is what mixing itself does to the overall steering score. Gain is how much better the best child of any two parents should be than the best single image, in standard deviations.

![where each judge looks](part_curves.png)

| Cut-off | Likeness | Lighting | Quality | Cost of mixing | Expected gain |
|---|---|---|---|---|---|
| 1 | 0.02 | 0.26 | 0.03 | +0.00 | +0.06 |
| 2 (used) | 0.06 | 1.00 | 0.11 | +0.00 | +0.28 |
| 4 | 0.05 | 1.00 | 0.78 | +0.00 | +0.26 |
| 8 | 1.00 | 1.00 | 1.00 | +0.00 | +0.00 |
| 16 | 1.00 | 1.00 | 1.00 | -0.00 | +0.00 |

## How to read this

- 24 face-prompt pairs. Pairs that share a face aren't fully independent, so the intervals are a little too narrow.
- Overall counts likeness twice as much as lighting and quality, the same as during steering.
- When + where vs official was chosen as the main comparison in advance. Treat the other rows as supporting evidence.
- Families left: how many of the first candidates still have descendants. 1 means the final images are variations of one portrait.
