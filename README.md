# When and where: portraits with two parents

[![tests](https://github.com/tdixit547/fk-portrait-steering/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/tdixit547/fk-portrait-steering/actions/workflows/tests.yml)

![Every face in every light](docs/every_light.jpg)

*Four unfinished portraits hold sixteen: every face (rows) in every light (columns). The framed ones are the four as they were. All people here are invented. These are the first two of [four sheets](docs/mix), not hand-picked.*

An image generator turns noise into a picture in 30 to 50 small steps. **Steering** makes several pictures at once, lets judges score the blurry previews along the way, drops the weak ones and copies the strong ones ([FK steering, Singhal et al. 2025](https://arxiv.org/abs/2501.06848)).

A good portrait needs the right **person**, the right **light** and good **quality**, and each has its own judge. The usual recipe adds up all scores at every check. This project gets more out of the same judges with two ideas, and a third that came out of the experiment:

| | The usual recipe | Here |
|---|---|---|
| **When** | every judge counts from the first check, even while it is guessing | a judge counts only as much as its early scores have turned out to be right |
| **Where** | one total per picture, so a perfect face in bad light is thrown away | every face is judged in the best light on offer and then gets that light, so a portrait can have **two parents** |
| **Who** | weak portraits are dropped along the way, before any judge can tell whose face it is | nobody is dropped: all four get the best light of the four, and the choice waits until the end |

When a judge can see, and which part of the picture it looks at, is not set by hand. It is measured first, on portraits that nobody steers.

**What came out.** For the second, third and fourth point, the test and a prediction were written down before the run ([not every prediction was right](#are-the-steered-portraits-better)):

- **A portrait can have two parents.** The light of one and the face of another grow into one picture.
- **Four faces in one light beat the best of four.** Against simply keeping the best of the very same four portraits: **+0.12 standard deviations** (95% interval +0.04 to +0.20). The light gets better (+0.43), the face and the quality stay as they were.
- **A simple edit at the end does that just as well.** Giving the finished portraits the average colour of the best lit one, as any photo editor can, also brings **+0.12** (+0.08 to +0.15). So for the light alone, [nobody has to steer](#could-the-colours-be-changed-afterwards).
- **Dropping weak portraits along the way does not pay here.** Our steering beats the official recipe (+0.15, interval +0.06 to +0.24), but neither beats making four portraits and keeping the best (ours -0.08, the official one -0.23). Steering settles on one face [before any judge can tell whose it is](#why-is-the-best-of-4-so-hard-to-beat).
- **It does pay where the judges can see earlier.** Without FaceID, our steering beats the best of four by +0.36 (+0.19 to +0.53), and the official recipe by +0.15 once more.
- **One person's taste in light can be learned from 8 pairs of pictures** ("this one I like, this one I don't"), and steering follows it. Real people's choices between pictures of all kinds are another matter: there, knowing the person adds almost nothing to knowing what people like on average.

![Every method compared with the best of 4 plain portraits](docs/summary.png)

*The overall mark of the delivered portrait: likeness counts half, light and quality a quarter each. Not in the chart: setting exactly the light that was asked for (+0.71), because that sets [what the light meter reads](#could-the-colours-be-changed-afterwards).*

## How it works

```mermaid
flowchart TB
    subgraph W["1. Watch: plain portraits, nobody steers"]
        P["Score every blurry preview"] --> T["WHEN<br/>Does a judge's early score<br/>predict its final score?"]
        F["Swap the light between<br/>finished portraits"] --> S["WHERE<br/>Does a judge's score follow<br/>the light or the face?"]
    end
    subgraph G["2. Make 4 portraits at once"]
        X["60% finished:<br/>predict their final scores,<br/>split into light and rest"] --> J["Which of the 4 lights is the best,<br/>and whom does it help?"]
        J --> K["They get that light.<br/>Everyone keeps their own face"]
        K --> L["Finish all 4"]
    end
    T --> X
    S --> X
    L --> D["3. Deliver the best one,<br/>now that every judge can see"]
```

- **When.** For each judge and step, fit `final score = a + b x early score`. A judge that can't see yet gets `b` near 0, so it predicts the same for everyone and has no say.
- **Where.** The light of a picture is in its coarsest spatial frequencies, the face in the finer ones. After swapping the coarse part between two finished portraits, a judge's score either follows the light or stays with the face. That share splits every score into a light part and a rest part.
- **Two parents.** Each portrait is judged by the best child it could have: its own face in the best light that any of the four has, minus what mixing costs. The child has the coarse part of one unfinished picture and the rest of another. This is an orthogonal projection, so the noise in the mix is still ordinary noise, and the model finishes both halves as one picture.
- **With steering**, as in the main experiment, the same judging happens at six checks, from 30% to 80% of the way. At each of them, weak portraits are dropped and strong ones copied. The best light is remembered from the first check on, even if its owner is dropped, and handed over from 60% on.

When and where in one picture, measured on 384 plain portraits: the lighting judge has its say about the light almost from the start. The likeness and quality judges get most of theirs only after the middle.

![Who decides what, and when](docs/results/who_decides.png)

No training is needed. What is learned for one person is always measured on the *other* people.

## Results

The real portraits below were made by the full model, on the two free graphics cards that Kaggle offers. First came the main experiment: [all numbers](docs/results/RESULTS.md), [the same with 8 repeats](docs/results/EIGHT_REPEATS.md), [every portrait's marks](docs/results/images.csv). Its outcome led to the other tests.

| Question | Answer |
|---|---|
| Does our steering beat the official recipe? (the main comparison) | **Yes, by a little:** +0.15 standard deviations (95% interval +0.06 to +0.24), better in 68% of 96 matched runs, and on average for all 6 people |
| Does it beat making 4 portraits and keeping the best? | **No:** -0.08 (-0.18 to +0.02). Without FaceID **yes:** +0.36 (+0.19 to +0.53) |
| Does anything beat that with FaceID? | **Yes, giving all four the best light:** +0.12 (+0.04 to +0.20), better in 67% of 192 matched runs, and on average for 5 of 6 people |
| Does that need steering? | **No:** copying the average colour of the best lit portrait at the end brings the same: +0.12 (+0.08 to +0.15), better in 67% of the same runs, and on average for all 6 people |
| Can a portrait have two parents? | **Yes:** 69% of the light arrives (51 to 85%), and the face stays the same (0.98 of 1) |
| When and where can each judge see? | **Very differently:** the light can be judged at 10% of the way, quality from 70% and likeness from 80%, and only the lighting judge looks at the light |
| Can it learn somebody's taste from 8 pairs of pictures? | **In light, yes:** right in 99% (warm or cold) and 96% (bright or dark) of the cases. **For real people's choices, hardly:** +1% (-3 to +5%) compared with the average taste |

### Four faces, one light

Steering drops faces before anyone can recognise them ([see below](#why-is-the-best-of-4-so-hard-to-beat)). So here nobody is dropped. When the four portraits are 60% finished, each one gets the best light of the four, if that is expected to pay. The best portrait is chosen at the end.

![Four faces, one light](docs/four_faces/four_faces.jpg)

*Left: four portraits as they were. Right: the same four with one shared light. Framed: the one that is delivered. Not hand-picked: always the first noise, and one look per person in a fixed order.*

| Compared with the best of the very same 4 portraits | Likeness | Light | Quality | Overall |
|---|---|---|---|---|
| Predicted from the plain portraits of the main experiment (`scripts/next_idea.py`) | | | | +0.07 (+0.02 to +0.12) |
| **Measured** on new portraits | +0.04 (-0.09 to +0.16) | **+0.43** (+0.32 to +0.54) | -0.02 (-0.11 to +0.08) | **+0.12** (+0.04 to +0.20) |

Most portraits (72%) got another one's light, and 71% of that light arrived. Against the official recipe, this method scores +0.28 (+0.18 to +0.39), and against our own steering +0.13 (+0.05 to +0.22). It takes 13% longer than four plain portraits. Half a plain portrait more, in the same time, would bring only +0.02. [All numbers](docs/four_faces/FOUR_FACES.md).

### Could the colours be changed afterwards?

Yes, and that works just as well. We tried the simplest alternative on the same 192 runs: finish the four portraits as they are, try each one with other colours too, and let the same judges choose ([all numbers](docs/colours/COLOURS.md)).

| Compared with the best of the very same 4 portraits | Likeness | Light | Quality | Overall |
|---|---|---|---|---|
| Four faces, one light | +0.03 (-0.09 to +0.15) | +0.43 (+0.32 to +0.54) | -0.01 (-0.10 to +0.08) | **+0.12** (+0.04 to +0.20) |
| **Afterwards:** the average colour of the best lit one | -0.01 (-0.07 to +0.04) | +0.48 (+0.36 to +0.60) | +0.01 (-0.08 to +0.10) | **+0.12** (+0.08 to +0.15) |
| **Afterwards:** exactly the light that was asked for | **-0.43** (-0.84 to -0.02) | +3.79 (+2.68 to +4.90) | -0.08 (-0.20 to +0.03) | +0.71 (+0.41 to +1.01) |

*The saved pictures were marked again for this test, so the first row differs a little from the table above.*

- **Copying the colour brings the same, without any steering.** Most of the light is in the average colour ([see below](#when-and-where-can-each-judge-see)), so we had expected this. Both ways share what counts: keep all four faces, give everyone the best light, and choose at the end.
- **Setting the light exactly satisfies the meter, not the eye.** The overall mark jumps, because this edit sets the very numbers that the light meter reads. But the likeness falls, which we had not expected, above all in the bright look "sunlit cafe" (FaceNet 0.70 instead of 0.80): the portraits turn milky. A perfect light mark doesn't make a good picture.
- **Doing both** adds next to nothing to setting the light exactly: +0.04 (-0.00 to +0.09).

![The same portraits with their colours changed halfway or afterwards](docs/colours/colours.jpg)

*Not hand-picked: always the first noise, and one look per person in a fixed order.*

### Are the steered portraits better?

![The delivered portraits side by side](docs/results/examples.jpg)

*Not hand-picked: always the first run, and one look per person in a fixed order.*

Differences between the delivered portraits, in standard deviations, with 95% intervals:

| When + where compared with | Likeness | Light | Quality | Overall |
|---|---|---|---|---|
| **the official recipe** (main comparison) | -0.02 (-0.11 to +0.07) | **+0.60** (+0.40 to +0.80) | +0.04 (-0.16 to +0.24) | **+0.15** (+0.06 to +0.24) |
| the best of 4 plain portraits | -0.15 (-0.26 to -0.03) | +0.37 (+0.16 to +0.57) | -0.39 (-0.60 to -0.18) | -0.08 (-0.18 to +0.02) |

Likeness and quality are marked by judges that take no part in steering. Light is a measurement, made with the same meter that steers.

**What we expected.** The prediction was written down before anyone had looked at a single mark of a steered portrait, and so was the decision to add four more repeats for the main comparison:

| Overall mark | Predicted | Measured | With 8 repeats |
|---|---|---|---|
| **When + where vs the official recipe** | +0.19 | **+0.15** (+0.06 to +0.24) | +0.12 (+0.02 to +0.22) |
| Equal pressure at every check vs the official recipe | +0.07 | -0.07 (-0.18 to +0.04) | |
| + when | +0.10 | +0.13 (+0.04 to +0.22) | |
| + where | +0.01 | +0.09 (+0.01 to +0.17) | |
| Official recipe vs the best of 4 plain portraits | +0.10 | **-0.23** (-0.37 to -0.09) | -0.22 (-0.33 to -0.12) |
| When + where vs the best of 4 plain portraits | +0.29 | **-0.08** (-0.18 to +0.02) | -0.10 (-0.20 to -0.01) |

The main comparison came out as predicted. The comparisons with plain portraits did not: we expected steering to win them.

### Why is the best of 4 so hard to beat?

![One steered run](docs/viewer_demo.png)

*One real run in the viewer. Each column is a check. The bars show how far each judge is believed, dimmed portraits were dropped, and the orange line is the family of the delivered portrait. At the first check, the third portrait is copied four times. The other three faces are gone for good; only the light of the first one comes back (dashed).*

This is the rule, not the exception. **Halfway through, 96% of the official runs and 81% of ours have only one face left.** At that moment the likeness judge's early scores say little about its final ones (correlation 0.32). From then on, the run makes variations of one portrait: at the end, the four differ in likeness only 28 to 42% as much as four plain ones do. Whoever makes four portraits and chooses at the end chooses among four real alternatives, and by then every judge can see.

Part of this is our own design. We made every check equally strict, so on average each one leaves about 1.7 of the 4 portraits in the race: the first check as well as the last, although the judges know far less at the first.

The toy world did not warn us. Steering settles just as early there, but the copies keep changing (50 to 82% of the differences are left), and the judges that steer agree almost perfectly with those that give the marks (0.93 for likeness, against 0.37 for the real ones). So there steering wins by a lot.

So we tried it without dropping anyone: that is [four faces, one light](#four-faces-one-light).

### When does steering beat the best of 4?

If this explanation is right, steering should do better where the judges can see earlier. Without FaceID they can. Then the portraits only follow the words of the prompt, and their likeness varies more than twice as much. Halfway through, the likeness judge's early scores agree with its final ones at 0.61 instead of 0.32, those of the quality judge at 0.64 instead of 0.15. The same experiment without FaceID, with 2 repeats ([all numbers](docs/no_faceid/RESULTS.md)):

| With FaceID | Without FaceID |
|---|---|
| ![With FaceID, the dots are below the line](docs/results/best_of_k.png) | ![Without FaceID, the dots are above the line](docs/no_faceid/best_of_k.png) |

| Overall mark | With FaceID | Without FaceID |
|---|---|---|
| When + where vs the official recipe | **+0.15** (+0.06 to +0.24) | **+0.15** (+0.02 to +0.27) |
| When + where vs the best of 4 plain portraits | -0.08 (-0.18 to +0.02) | **+0.36** (+0.19 to +0.53) |
| When + where vs the best of about 6 plain portraits, which take just as long | -0.15 (-0.25 to -0.04) | **+0.26** (+0.09 to +0.44) |
| Official recipe vs the best of 4 plain portraits | -0.23 (-0.37 to -0.09) | **+0.21** (+0.03 to +0.38) |

So steering pays when the judges can see while there is still something to choose from, and our way beats the official recipe in both cases. Two cases are not a law, but how early the judges can see is cheap to measure on a few plain runs, before steering anything.

For a portrait of one certain person, FaceID is still worth more than any steering: one plain portrait with it has a likeness of 0.77 (FaceNet), a steered one without it 0.62.

**A penalty for look-alikes** was part of the original plan, to keep different faces in the race. It changed nothing: +0.00 (-0.11 to +0.11) compared with "when" alone, and the four finished portraits are just as alike. Every check is equally strict, whatever the scores say. So the penalty can change who is copied, but not how many are dropped.

### Can a portrait have two parents?

Yes. 24 plain runs of the full model were taken back to a point halfway, and all 96 portraits finished twice with the same noise: once as they were, once with the light of another portrait ([all numbers and pictures](docs/two_parents_full_model/TWO_PARENTS.md), made by `scripts/two_parent_test.py`).

| The light changes hands | How much of the light arrives | Same face | Cost in quality |
|---|---|---|---|
| when 30% finished | 62% | 0.97 ± 0.01 | 0.05 ± 0.05 SD |
| **when 60% finished** (used) | **69%** (95% interval 51 to 85%) | **0.98** | 0.09 ± 0.04 SD |
| when 80% finished | 70% | 0.95 ± 0.02 | 0.12 ± 0.04 SD |

Same face is FaceNet's similarity to the portrait without the swap: 1 is identical, and two different portraits of the same person get 0.84. A light that was seen at 30%, remembered, and handed over at 60% does as well as a fresh one (68%, same face 0.98).

The smaller laptop model gave the same answer at 60% ([77% arrives, same face 0.92](docs/two_parents/TWO_PARENTS.md)). There, a light that came at 30% also changed hair, clothes and face; one portrait even got sunglasses.

**So four unfinished portraits hold sixteen:** every face in every light. `viewer/mix.html` lets you choose a face and a light.

### Can it learn somebody's taste?

You show 8 pairs of pictures: this one I like, this one I don't. What the liked ones have in common becomes one more judge.

| How often is the judge right? (guessing: 50%) | Warm or cold light | Bright or dark light | Real people |
|---|---|---|---|
| **Small** (the one in the portrait tool): the direction from the disliked to the liked pictures, in the eyes of PickScore and a light meter. No training | **99%** (98 to 100%) | **96%** (92 to 100%) | 62% (57 to 67%) |
| The same without the light meter | 65% (58 to 72%) | 57% (50 to 64%) | 66% (62 to 71%) |
| **Large:** [learn-user-pref](https://arxiv.org/abs/2508.08220), a published model with 8 billion numbers, trained for this | 50% | 50% | 65% (60 to 70%) |
| The average taste (PickScore), knowing nothing about the person | 50% | 50% | 68% (63 to 73%) |

*The first two columns: four invented users whose taste is known exactly, and portraits of people who weren't in their 8 pairs. The last one: 70 real people from the website Pick-a-Pic, 456 questions, pictures of any kind ([all numbers](docs/taste/TASTE.md)).*

- **A taste in light is easy, for a judge that can see light.** The large model didn't notice what these users wanted: it gave two users with opposite tastes the same answers almost every time.
- **Real people are hard.** Next to the average taste, the small judge adds +1% (-3 to +5%) and the large one +1% (-2 to +4%). The large one works as it should: its authors report 62% for it.
- **Steering follows the taste.** Here are the same people from the same noise, made for a user who likes warm light and for one who likes cold light. With four faces in one light, the first user's portraits are 1.2 standard deviations warmer (+0.8 to +1.6), and likeness, light and quality are at least as good as in an average plain portrait. Choosing from four plain portraits does it as well (1.2), and so does steering that drops portraits (1.4).

![Portraits for two users with opposite tastes](docs/taste/taste.jpg)

*Not hand-picked: one look per person in a fixed order. "When" drops weak portraits along the way, "one light" drops nobody.*

### When and where can each judge see?

Measured on 96 plain runs of 4 portraits: 6 invented people, each in 4 looks. The first four columns say how well a judge's score at that moment already predicts its final score, among the portraits of one run (correlation: 1 = perfectly, 0 = it is guessing). The last one says how much of the score moves along when the light of two finished portraits is swapped.

| Judge | 10% finished | 30% | 60% | 90% | Follows the light |
|---|---|---|---|---|---|
| Lighting | **0.74** | **0.94** | 0.99 | 1.00 | **68%** |
| Likeness | -0.11 | 0.33 | 0.39 | 0.87 | 1% |
| Quality | 0.03 | 0.21 | 0.30 | 0.95 | 2% |

Most of the light is in the average colour: 4 of the 16,384 numbers of an unfinished picture carry 68% of what the lighting judge sees in it. The smaller laptop model showed the same order in 24 runs, but there likeness and quality could be seen earlier (0.81 and 0.67 at 60%).

### Toy world

Cartoon portraits from an exact mini-model: 1,920 images in two minutes, with the same steering code, and judges that see about as early as those of the laptop model did. This shows that the method does what it should, not what it is worth on real portraits: there the gain was +0.15, not +0.52 ([full page](docs/toy_results/RESULTS.md)). Overall marks in standard deviations, 96 matched runs per method:

| Toy world | Known technique | + when | + where | When + where vs the official recipe |
|---|---|---|---|---|
| judges like the real ones | +0.26 | **+0.10** | **+0.16** | **+0.52** (95% interval +0.43 to +0.61), better in 90% of the runs |
| judges that don't overrate blurry previews (`--toy-caution 1`) | +0.27 | -0.01 | **+0.18** | +0.44 (+0.34 to +0.54) |
| light and face that can't be separated (`--toy-leak 1`) | +0.26 | **+0.10** | 0.00 | +0.37 (+0.26 to +0.47) |

So each idea pays when its condition holds, and does no harm when it doesn't.

### Other checks

| Check | Result | What it shows |
|---|---|---|
| Light meter on one real photo, relit in 40 known ways, simulated previews | early and final scores agree (correlation above 0.9) from step 5 of 50 | lighting can be judged very early |
| ArcFace on 160 real photos of 20 people, simulated previews | correlation 0.41 at step 10, 0.39 at 20, 0.61 at 30, 0.64 at 40; score differences are 1.4 to 2 times too large | likeness is judged late, and overconfidently |
| CLIP text prompts as a lighting judge, same relit photo | agrees with the true lighting at +0.52, -0.11 and -0.07, and changes its mind under invisible noise | it doesn't measure lighting, so the light meter replaced it |
| Resampling code | same decisions as the official `FKD` class for all four potentials | the baseline is the real one |
| ImageReward with its real weights, on the authors' four example pictures | the scores they publish, within 0.003 | the judge that marks quality is loaded correctly |
| PickScore | its published weights fit the model built here, name by name and shape by shape; in the full run it agreed with ImageReward at +0.43 | it works, and the two mean something related by quality, not the same |
| Likeness judges in the full run | ArcFace, which steers, agreed with FaceNet, which marks, at +0.37 | the two often disagree about small differences, so part of what steering gains doesn't show in the marks |

Repeat the judge checks with `python scripts/check_judges.py lighting` (or `likeness`), one to two minutes each on a laptop.

## How new is it?

Literature searches in December 2026 and on 1 January 2027 found no paper that measures when and where each judge can see, or that builds one picture from the parts different judges liked in different pictures. The closest work:

| Work | What it does | What is different here |
|---|---|---|
| [IAFS](https://arxiv.org/abs/2512.23532) | sharpening small pictures: one score picks the best image at every step, a fixed schedule decides which of two metrics counts in which phase, and the winner's low frequencies are adapted to those of its look-alikes | each judge picks the part it looks at, so the parents can be two different portraits; when and where are measured, not set by hand |
| [Spectral Evolution Search](https://arxiv.org/abs/2602.03208) | searches the low frequencies of the *starting noise*, for one reward at a time | light changes hands between unfinished pictures, while other judges choose the face |
| [Jajal et al.](https://arxiv.org/abs/2506.00299) | evolutionary search that randomly crosses the starting noise of two images | parents are combined halfway, part by part, and on purpose |
| [Optimal mixing](https://arxiv.org/abs/2109.05259) (evolutionary computing) | tries out groups of values from one solution in another, and keeps them if the result isn't worse | which swap pays is predicted from measured shares instead of tried out, while the picture is still forming |
| [Local particle filters](https://arxiv.org/abs/1301.6585) | large tracking problems: every region is selected on its own | the same principle for pictures: coarse and fine instead of regions, judges instead of sensors |
| [OT-Steering](https://arxiv.org/abs/2612.16641) | moves whole unfinished pictures towards better ones that are close to them (optimal transport), for one reward | only a part changes hands, and each judge decides about the part it looks at |
| [ReCAST](https://arxiv.org/abs/2609.13425) | weights per reward and per step, for *training* a model | nothing is trained; the weights act while the image is being made |
| [TTSnap](https://arxiv.org/abs/2511.22242v1) (renamed in later versions) | trains reward models to read noisy previews, and sums their ranks equally | existing judges as they are, each with its own measured trust |
| [Su et al.](https://arxiv.org/abs/2508.12361) | one steering-strength ramp over time, for one reward | a ramp turns all judges down together; trust changes *which* image wins |
| [FK steering for crystals](https://arxiv.org/abs/2610.24828) | several rewards, each divided once by its spread among unsteered samples, then fixed | the weights follow what each judge can see |

Three parts are borrowed. Mixing the coarse part of one image with the fine part of another is an old trick ([StyleGAN](https://arxiv.org/abs/1812.04948), [ILVR](https://arxiv.org/abs/2108.02938), [FreeInit](https://arxiv.org/abs/2312.07537)); new here is that judges pick the parents. Dividing each judge by its spread among plain images is also done in the crystals paper. Keeping the selection pressure constant ("steady steering" in the results) is known as adaptive tempering. A fair baseline matters because steering [doesn't always beat](https://arxiv.org/abs/2605.19804) simply making N images and keeping the best. Here it did so only without FaceID.

## Run it

**On Colab, for free:** [open the notebook](https://colab.research.google.com/github/tdixit547/fk-portrait-steering/blob/main/notebooks/colab_quickstart.ipynb) and choose **Runtime > Run all**. It saves everything on your Google Drive, and continues where it stopped if you run it again.

**On Kaggle, for free, on two graphics cards:** make a new notebook there, paste [kaggle_run.py](notebooks/kaggle_run.py) into its first cell, choose **GPU T4 x2** and **Internet on** in its settings, then **Save & Run All**. This is how the results above were made. The waiting line for the cards can be long (up to one and a half hours for us). The run then takes 5 hours, and your computer can be off. The tests that came afterwards are two more parts of the same file (3 and 2 hours): change `PART` in its first lines.

**On your own NVIDIA graphics card**, with PyTorch installed:

```bash
bash scripts/setup_gpu.sh                          # once
QUICK=1 bash scripts/run_experiment.sh runs/main   # 40 images: tries every part and estimates the full run's time
bash scripts/run_experiment.sh runs/main           # 1,920 images; run it again after an interruption, it continues
bash scripts/run_two_gpus.sh runs/main             # the same and the two extra tests, on two cards
bash scripts/run_follow_up.sh light runs/main runs/light      # afterwards, on two cards: four faces in one light, and somebody's taste
bash scripts/run_follow_up.sh extras runs/main runs/extras    # the diversity penalty, and steering without FaceID
```

**On a laptop with an Intel graphics chip**, no NVIDIA GPU needed:

```bash
bash scripts/setup_laptop.sh                       # once
bash scripts/run_laptop.sh runs/laptop             # 576 real portraits in about 5 hours; needs 3 GB of free memory, pauses on battery, continues after an interruption
```

If no faces are given, synthetic ones are generated, so no real person's photo is needed.

**A portrait of one person**, made with four faces in one light. What the experiment measured about the judges of both models is in `configs/`. Choose one of the four looks, or give any picture: it becomes the second parent, so the portrait gets its light. Say in a few words who it is: the photo passes on the face, but hardly the hair or the age. The photos stay on your computer.

![One person in the light of two pictures](docs/light_from_a_picture.jpg)

*An invented person in the light of two photos: a rocket at dusk (SpaceX, public domain) and a cup of coffee (Rachel Michetti, CC0).*

```bash
python -m portrait_fk.studio me.jpg --person "a man with a beard" --look "golden hour" --laptop       # about 3 minutes
python -m portrait_fk.studio me.jpg --person "a man with a beard" --light-from sunset.jpg --laptop
python -m portrait_fk.studio me.jpg --person "a man with a beard" --likes yes/ --dislikes no/ --laptop
```

Without `--laptop` it uses the full model on an NVIDIA card. `--likes` and `--dislikes` are two folders with about 8 pictures each, best in pairs with the same names: of these two, I like this one more. Then your own taste gets a vote that counts as much as likeness. Expect it to work for a taste in light and colour, not for finer points ([why](#can-it-learn-somebodys-taste)).

**Without downloading any models** (after one of the setups above): the tests, the toy world (two minutes) and the viewer.

```bash
source .venv/Scripts/activate      # after the laptop setup on Windows; Linux and Mac: .venv/bin/activate
python -m pytest -q
python -m portrait_fk.eval.experiment --out runs/toy --toy && python -m portrait_fk.eval.report runs/toy
python -m http.server              # then open http://localhost:8000/viewer/?run=../runs/demo_portraits
```

## The experiment

6 synthetic faces x 4 looks (golden hour, neon night, dark studio, sunlit cafe), 4 images per run. The prompt says in a few words who it is ("a middle-aged white woman with short grey hair"), because FaceID alone passes on little more than the face:

![Portraits from the face alone, and from the face and a few words](docs/words.jpg)

*The first portrait of each person, not hand-picked. Both rows have the same noise and the same reference photo; only the words "a person" were replaced by a description.*

Each method adds one thing to the one before:

| Method | What it is |
|---|---|
| plain | no steering, previews only watched; gives the best of N, and when and where each judge looks |
| official | the paper's recipe: running-max potential at the paper's strength (about 5 per standard deviation of the reward) |
| steady | the same selection pressure at every check, early scores at face value |
| trust ("when") | steady + a judge counts only once it can see |
| two_parents ("when + where") | trust + every face is judged in the best light on offer, and gets it |

Two methods came afterwards: **one_light** ("four faces, one light": nobody is dropped, one check at 60% gives everyone the best light) and **trust_diverse** (trust + a penalty for look-alikes).

**two_parents vs official is the main comparison, fixed before any real result.** All methods share the same starting noise, check steps (30% to 80% of the way, every 10%) and reward weights.

| | Steers on a GPU | Steers on a laptop | Marks the results |
|---|---|---|---|
| Likeness | ArcFace | ArcFace | FaceNet |
| Quality | PickScore | LAION aesthetic score | ImageReward |
| Lighting | light meter (brightness, contrast, warmth, tint, colour) | the same | the same, because it is a measurement |

| | GPU | Laptop |
|---|---|---|
| Image model | SD1.5 with IP-Adapter-FaceID, 50 steps, 512 x 512 | [BK-SDM-Tiny](https://arxiv.org/abs/2305.15798), a distilled SD1.5, with the same FaceID adapter fitted to its layers, 30 steps, 384 x 512 |
| Runs | 96 per method, 192 for the two of the main comparison | 24 per method |

`python -m portrait_fk.eval.report runs/main` turns a run into one page of numbers: the main comparison, what each step adds, how many plain images steering is worth, when and where each judge looks, and a picture sheet that isn't hand-picked.

## Files

```
portrait_fk/
  trust.py             when: trust curves and balanced reward weights
  parts.py             where: light and rest, swap tests, mixing two unfinished pictures
  tracing.py           the resampler: official rule, steady rule, two parents, watch mode, family tree
  generate.py          steer(): one run
  studio.py            one portrait of one person
  laptop.py            real portraits on an Intel graphics chip
  memo.py              matched methods share the work they have in common
  eval/                experiment.py (all runs), mark.py and metrics.py (independent marks), report.py (numbers and charts)
  rewards/             identity, lighting, quality, diversity, composite, personal, vibe
  toy.py               the cartoon world
  faceid.py vendor.py  IP-Adapter-FaceID and the official FK steering code (not modified)
viewer/                index.html, the family tree of a run (?run=...), and mix.html, every face in every light
scripts/               setup and run scripts for one or two GPUs and for a laptop, the tests of single ideas (two_parent_test.py, four_faces.py, colours_afterwards.py, taste_test.py, check_judges.py, next_idea.py), the chart at the top (summary_chart.py), and helpers
notebooks/             the whole experiment on Colab and on Kaggle
configs/               the four looks, and what the experiment measured about the judges of both models
docs/                  all results: numbers, pictures and every portrait's marks
```

## Traps found along the way

| Trap | Handling |
|---|---|
| Face detection at the usual 640 pixels finds **no face** when it fills the picture (0 of 60 close-ups), so good portraits would score zero likeness | detect at 320 first, then 256 and 640 |
| The official `max` potential starts at 0, so negative rewards all become 0 and steering silently stops | start far below any reward; compute weights in log space |
| With 2 images per run, the official rule (resample when the effective count is below N/2) can never trigger | at least 3 images per run |
| Judges use very different scales, so equal weights are not equal influence | every judge is divided by its typical spread between plain images |
| Steering with the model that also gives the marks looks better than it is | separate models for likeness and quality |
| Images without a detectable face were left out of the averages | they count as zero likeness, and their share is reported |
| The same seed for every face and prompt makes "independent" comparisons share their luck | noise differs per face and prompt, and is identical between methods |
| FaceID's LoRA weights are silently skipped without `peft` | loading stops with an error |
| FaceID passes on a face, but hardly the hair, the age, or whether it is a man or a woman. The portraits of a grey-haired woman showed a young man, and steering can only choose among what is there | the prompt says who it is (`people.json` next to the photos), and FaceID works at full strength. The words alone raised FaceNet's likeness from 0.47 to 0.78 in 8 runs with the same noise |
| Copies of one image never separate when sampling is deterministic | DDIM with `eta=1`, as in the paper |
| Prompts that begin with the light ("neon portrait") often gave no person at all in the small model | prompts name the person first, then the light |
| Light handed over at 30% of the way also changed hair, clothes and face | it is remembered from the first check on and handed over at 60% |
| The judges of the toy world saw earlier than real ones, so its gains looked too good | the toy world is sized so that its judges see when the real ones did. It was still too kind: its copies change more and its judges agree better, so it promised +0.52 where real portraits gave +0.15 |
| Steering drops faces before anyone can recognise them. At the end, all four portraits are one face | the report counts how many faces are left after every check, and always compares with the best of the same number of plain portraits. "Four faces, one light" drops nobody |
| ONNX Runtime can't run one of the face models on a T4 card with CUDA 13 | it moves that model to the processor by itself; the marks were checked again on another computer and agree within 0.001 |
| The light meter reads averages, and an edit can set those directly. The mark gets almost perfect, while a bright portrait turns milky | this edit is reported next to the methods, with its pictures, and its mark isn't counted as a success |
| CLIP, the usual pair of eyes for judging pictures, hardly sees light. A judge of taste that only had CLIP was guessing whether somebody likes warm or cold light | it also gets the readings of the light meter |
| In the test set for judges of taste, one question in seven contains a picture that was already among the examples | only questions with two new pictures are asked, spread evenly over the people |
| Two programs that start together both download the face models, and one of them reads a half-finished file | they are downloaded once before anything starts |
| A prompt given as text where a list was expected was split into single letters. No error, but the invented faces had nothing to do with their descriptions | both work now, and a number of texts that doesn't fit stops the run |

## Limits

- 6 synthetic faces and one image model at a time. Pairs that share a face aren't fully independent.
- The gains are small, and with FaceID they are all in the light, the one mark that is measured with the same meter that steers. A simple colour edit at the end brings as much as four faces in one light. Whether it would also close the gap between our steering and the official recipe wasn't tested.
- "Better" is what the judges measure. No people were asked.
- "Light" is broad light and colour, not where a shadow falls. An edit can set exactly what the light meter reads, so a perfect mark doesn't prove that the light looks good.
- When and where are measured per judge, not per prompt. A judge that sees early in one kind of scene and late in another gets the average.
- Strong selection leaves variations of one portrait. The report shows how many families survive.
- Only use photos of people who agreed to it.
- The face models ([InsightFace](https://github.com/deepinsight/insightface#license), [IP-Adapter-FaceID](https://huggingface.co/h94/IP-Adapter-FaceID)) are for non-commercial research only.
