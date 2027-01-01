# Results

## The main result

Our steering (when + where) vs the official recipe, overall mark: **+0.15 (+0.06 to +0.24)** standard deviations, i.e. **better**. Its portrait was better in **68%** of 96 matched runs, and on average for **6 of 6** people.

The simplest alternative is to make 4 plain images and keep the best one. Against that, our steering scores **-0.08 (-0.18 to +0.02)**, i.e. **no clear difference**.

What each step adds, on top of the row above it:

| Added | Overall mark (SD) | Matched runs won | Verdict |
|---|---|---|---|
| The same selection pressure at every check (a known technique) | **-0.07 (-0.18 to +0.04)** | 53% | no clear difference |
| **When:** a judge counts only once it can see | **+0.13 (+0.04 to +0.22)** | 59% | better |
| **Where:** every face is judged in the best light on offer, so a child can have two parents | **+0.09 (+0.01 to +0.17)** | 58% | better |

## Headline numbers

| What | Number |
|---|---|
| Official steering with 4 images is as good as picking the best of | **about 2** plain images |
| Steady steering with 4 images is as good as picking the best of | **about 1** plain image |
| When (ours) with 4 images is as good as picking the best of | **about 2** plain images |
| When + where (ours) with 4 images is as good as picking the best of | **about 3** plain images |
| When + diversity penalty with 4 images is as good as picking the best of | **about 2** plain images |
| The likeness judge can be relied on (correlation 0.5 or more) from | step **40** of 50 |
| The lighting judge can be relied on (correlation 0.5 or more) from | step **5** of 50 |
| The quality judge can be relied on (correlation 0.5 or more) from | step **35** of 50 |
| Share of the likeness score that comes with the light | **1%** |
| Share of the lighting score that comes with the light | **68%** |
| Share of the quality score that comes with the light | **2%** |
| Lights swapped per run of 4 images (when + where) | **3.8** |
| Official steering: time per run of 4 images | 39 s (50% more than plain) |
| Steady steering: time per run of 4 images | 39 s (50% more than plain) |
| When (ours): time per run of 4 images | 39 s (50% more than plain) |
| When + where (ours): time per run of 4 images | 39 s (50% more than plain) |
| When + diversity penalty: time per run of 4 images | 41 s (55% more than plain) |

## The delivered portrait

Likeness and quality are marked by models that take no part in steering. Lighting is a direct measurement of the pixels (0 = on target), by the same meter that steers: there is no judge to fool, but no second opinion either.

Among the plain portraits of one run, the judges that steer and those that mark agree at 0.37 for likeness and 0.43 for quality (correlation, 1 = perfectly).

| Method | Likeness | Lighting | Quality | Overall (SD) | Families left | No face found |
|---|---|---|---|---|---|---|
| one plain image | 0.770 | -1.123 | 1.210 | +0.00 |  | 1% |
| best of 4 plain images | 0.799 | -1.014 | 1.333 | +0.36 |  |  |
| Official steering | 0.788 | -1.071 | 1.172 | +0.13 | 1.0 of 4 | 0% |
| Steady steering | 0.787 | -1.110 | 1.133 | +0.06 | 1.0 of 4 | 0% |
| When (ours) | 0.780 | -0.971 | 1.177 | +0.19 | 1.1 of 4 | 0% |
| When + where (ours) | 0.786 | -0.925 | 1.187 | +0.28 | 1.0 of 4 | 0% |
| When + diversity penalty | 0.779 | -0.975 | 1.196 | +0.19 | 1.0 of 4 | 0% |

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
| Official steering vs best of 4 plain | -0.13 (-0.26 to +0.01) | -0.23 (-0.41 to -0.06) | -0.43 (-0.78 to -0.08) | -0.23 (-0.37 to -0.09) | 21% | worse |
| Official steering vs best of 6 plain (same time) | -0.19 (-0.31 to -0.06) | -0.33 (-0.52 to -0.14) | -0.48 (-0.86 to -0.10) | -0.30 (-0.43 to -0.16) | 21% | worse |
| Steady steering vs best of 4 plain | -0.13 (-0.26 to -0.01) | -0.39 (-0.66 to -0.12) | -0.53 (-0.86 to -0.20) | -0.30 (-0.42 to -0.18) | 17% | worse |
| Steady steering vs best of 6 plain (same time) | -0.19 (-0.31 to -0.07) | -0.49 (-0.78 to -0.20) | -0.58 (-0.93 to -0.23) | -0.36 (-0.49 to -0.24) | 17% | worse |
| Steady steering vs official steering | -0.01 (-0.11 to +0.09) | -0.16 (-0.39 to +0.07) | -0.10 (-0.28 to +0.08) | -0.07 (-0.18 to +0.04) | 53% | no clear difference |
| When (ours) vs best of 4 plain | -0.22 (-0.36 to -0.08) | +0.18 (-0.03 to +0.39) | -0.41 (-0.70 to -0.13) | -0.17 (-0.28 to -0.05) | 21% | worse |
| When (ours) vs best of 6 plain (same time) | -0.27 (-0.41 to -0.14) | +0.08 (-0.14 to +0.31) | -0.47 (-0.77 to -0.17) | -0.23 (-0.35 to -0.12) | 21% | worse |
| When (ours) vs official steering | -0.09 (-0.21 to +0.03) | +0.41 (+0.21 to +0.61) | +0.01 (-0.22 to +0.25) | +0.06 (-0.04 to +0.16) | 58% | no clear difference |
| When (ours) vs steady steering | -0.08 (-0.21 to +0.04) | +0.57 (+0.33 to +0.82) | +0.12 (-0.11 to +0.35) | +0.13 (+0.04 to +0.22) | 59% | better |
| When + where (ours) vs best of 4 plain | -0.15 (-0.26 to -0.03) | +0.37 (+0.16 to +0.57) | -0.39 (-0.60 to -0.18) | -0.08 (-0.18 to +0.02) | 50% | no clear difference |
| When + where (ours) vs best of 6 plain (same time) | -0.21 (-0.32 to -0.09) | +0.27 (+0.05 to +0.50) | -0.44 (-0.68 to -0.21) | -0.15 (-0.25 to -0.04) | 33% | worse |
| When + where (ours) vs official steering | -0.02 (-0.11 to +0.07) | +0.60 (+0.40 to +0.80) | +0.04 (-0.16 to +0.24) | +0.15 (+0.06 to +0.24) | 68% | better |
| When + where (ours) vs steady steering | -0.01 (-0.10 to +0.07) | +0.76 (+0.50 to +1.03) | +0.14 (-0.02 to +0.30) | +0.22 (+0.13 to +0.30) | 69% | better |
| When + where (ours) vs when (ours) | +0.07 (-0.04 to +0.18) | +0.19 (+0.08 to +0.30) | +0.03 (-0.14 to +0.20) | +0.09 (+0.01 to +0.17) | 58% | better |
| When + diversity penalty vs best of 4 plain | -0.22 (-0.37 to -0.08) | +0.16 (-0.03 to +0.36) | -0.36 (-0.60 to -0.13) | -0.16 (-0.26 to -0.07) | 25% | worse |
| When + diversity penalty vs best of 6.2 plain (same time) | -0.29 (-0.44 to -0.13) | +0.06 (-0.17 to +0.29) | -0.42 (-0.69 to -0.15) | -0.23 (-0.34 to -0.13) | 12% | worse |
| When + diversity penalty vs official steering | -0.10 (-0.27 to +0.07) | +0.40 (+0.17 to +0.62) | +0.06 (-0.16 to +0.28) | +0.07 (-0.06 to +0.19) | 53% | no clear difference |
| When + diversity penalty vs steady steering | -0.09 (-0.22 to +0.04) | +0.56 (+0.27 to +0.84) | +0.17 (-0.03 to +0.37) | +0.14 (+0.02 to +0.25) | 57% | better |
| When + diversity penalty vs when (ours) | -0.01 (-0.17 to +0.16) | -0.02 (-0.16 to +0.13) | +0.05 (-0.10 to +0.20) | +0.00 (-0.11 to +0.11) | 48% | no clear difference |
| When + diversity penalty vs when + where (ours) | -0.08 (-0.22 to +0.06) | -0.21 (-0.35 to -0.07) | +0.02 (-0.12 to +0.16) | -0.08 (-0.18 to +0.01) | 38% | no clear difference |

## Who decides what, and when?

![who decides what](who_decides.png)

Measured on the plain images. A judge's say is its importance, times how well its early score predicts its final one, times the share of its score that depends on this part of the picture. In the official recipe, every judge has its full say about the whole picture from the first check.

## When can each judge see?

Correlation between a judge's score on the preview and its score on the finished image, among images of the same run. 1 = the early score already ranks the images correctly.

![trust curves](trust_curves.png)

| Step | Likeness | Lighting | Quality | All, at face value | All, with trust |
|---|---|---|---|---|---|
| 5 | -0.11 | 0.74 | 0.03 | -0.14 | 0.29 |
| 10 | 0.18 | 0.88 | 0.07 | 0.13 | 0.34 |
| 15 | 0.33 | 0.94 | 0.21 | 0.38 | 0.42 |
| 20 | 0.31 | 0.97 | 0.06 | 0.33 | 0.45 |
| 25 | 0.32 | 0.98 | 0.15 | 0.34 | 0.43 |
| 30 | 0.39 | 0.99 | 0.30 | 0.43 | 0.49 |
| 35 | 0.49 | 1.00 | 0.55 | 0.55 | 0.60 |
| 40 | 0.63 | 1.00 | 0.79 | 0.73 | 0.74 |
| 45 | 0.87 | 1.00 | 0.95 | 0.92 | 0.92 |
| 49 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |

## When does steering settle on one face?

Every run starts with 4 different portraits, and every check may replace weak ones by copies of strong ones. The average number of first portraits that still have descendants after each check, and in brackets the share of the runs that have only one left. From then on, all that is left to choose from are variations of the same portrait.

| Step | Official steering | Steady steering | When (ours) | When + where (ours) | When + diversity penalty |
|---|---|---|---|---|---|
| 15 | 1.5 (70%) | 1.7 (39%) | 1.8 (32%) | 1.9 (33%) | 1.8 (34%) |
| 20 | 1.2 (84%) | 1.2 (76%) | 1.4 (62%) | 1.4 (61%) | 1.4 (65%) |
| 25 | 1.0 (96%) | 1.1 (91%) | 1.2 (82%) | 1.2 (81%) | 1.2 (83%) |
| 30 | 1.0 (97%) | 1.0 (96%) | 1.1 (89%) | 1.1 (92%) | 1.1 (92%) |
| 35 | 1.0 (98%) | 1.0 (96%) | 1.1 (94%) | 1.1 (95%) | 1.1 (94%) |
| 40 | 1.0 (100%) | 1.0 (100%) | 1.1 (95%) | 1.0 (98%) | 1.0 (98%) |
| 49 | 1.0 (100%) | 1.0 (100%) | 1.1 (95%) | 1.0 (98%) | 1.0 (98%) |

How strict is a check? It weighs the 4 portraits before it copies them, and this many are left in the race on average (4 = all count the same, 1 = one takes it all):

| | Official steering | Steady steering | When (ours) | When + where (ours) | When + diversity penalty |
|---|---|---|---|---|---|
| first check, step 15 | 1.3 | 1.5 | 1.6 | 1.7 | 1.6 |
| last check before the end, step 40 | 2.1 | 1.5 | 1.6 | 1.6 | 1.6 |

The 4 finished portraits of a steered run keep this much of the differences that 4 plain portraits have. The less is left, the less the final choice can still gain.

| | Official steering | Steady steering | When (ours) | When + where (ours) | When + diversity penalty |
|---|---|---|---|---|---|
| Likeness | 28% | 33% | 37% | 42% | 37% |
| Lighting | 5% | 7% | 9% | 6% | 8% |
| Quality | 21% | 24% | 25% | 25% | 28% |

## Where does each judge look?

Measured by swapping the light between finished plain images: does a judge's score follow the light (1) or stay with the rest of the picture (0)? The cut-off says how much of the picture counts as light: the n x n coarsest spatial frequencies. Cost is what mixing itself does to the overall steering score. Gain is how much better the best child of any two parents should be than the best single image, in standard deviations.

![where each judge looks](part_curves.png)

| Cut-off | Likeness | Lighting | Quality | Cost of mixing | Expected gain |
|---|---|---|---|---|---|
| 1 (used) | 0.01 | 0.68 | 0.02 | -0.04 | +0.13 |
| 2 | 0.00 | 0.73 | 0.03 | -0.25 | +0.05 |
| 4 | 0.01 | 0.82 | 0.06 | -0.90 | +0.00 |
| 8 | 0.02 | 0.91 | 0.21 | -2.45 | +0.00 |
| 16 | 0.00 | 0.97 | 0.28 | -5.42 | +0.00 |

## How to read this

- 24 face-prompt pairs. Pairs that share a face aren't fully independent, so the intervals are a little too narrow.
- Overall counts likeness twice as much as lighting and quality, the same as during steering.
- When + where vs official was chosen as the main comparison in advance. Treat the other rows as supporting evidence.
- Families left: how many of the first candidates still have descendants. 1 means the final images are variations of one portrait.
