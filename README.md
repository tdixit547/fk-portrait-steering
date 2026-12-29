# When and where: portraits with two parents

[![tests](https://github.com/tdixit547/fk-portrait-steering/actions/workflows/tests.yml/badge.svg?branch=two-parents)](https://github.com/tdixit547/fk-portrait-steering/actions/workflows/tests.yml)

![Eight portraits with two parents](docs/two_parents/two_parents_18_18.jpg)

*One portrait from each of eight plain runs, not hand-picked. The bottom row is the portrait above it in the light of the top row, which it got when it was 60% finished.*

An image generator turns noise into a picture in 30 to 50 small steps. **Steering** makes several pictures at once, lets judges score the blurry previews along the way, drops the weak ones and copies the strong ones ([FK steering, Singhal et al. 2025](https://arxiv.org/abs/2501.06848)).

A good portrait needs the right **person**, the right **light** and good **quality**, and each has its own judge. The usual recipe adds up all scores at every check. This project gets more out of the same judges with two ideas:

| | The usual recipe | Here |
|---|---|---|
| **When** | every judge counts from the first check, even while it is guessing | a judge counts only as much as its early scores have turned out to be right |
| **Where** | one total per picture, so a perfect face in bad light is thrown away | every face is judged in the best light on offer and then gets that light, so a portrait can have **two parents** |

Neither is set by hand. When a judge can see, and which part of the picture it looks at, is measured first, on portraits that nobody steers.

## How it works

```mermaid
flowchart TB
    subgraph W["1. Watch: plain portraits, nobody steers"]
        P["Score every blurry preview"] --> T["WHEN<br/>Does a judge's early score<br/>predict its final score?"]
        F["Swap the light between<br/>finished portraits"] --> S["WHERE<br/>Does a judge's score follow<br/>the light or the face?"]
    end
    subgraph G["2. Steer: 4 portraits at once"]
        X["Predict the final scores,<br/>split into light and rest"] --> J["Judge every face in the<br/>best light that any of the 4 has"]
        J --> K["Keep the best faces.<br/>From 60% of the way on,<br/>give them that light"]
        K -->|"a few more steps,<br/>with new noise"| C["Score the 4 previews"]
        C --> X
    end
    T --> X
    S --> X
    K --> D["Deliver the best<br/>finished portrait"]
```

- **When.** For each judge and step, fit `final score = a + b x early score`. A judge that can't see yet gets `b` near 0, so it predicts the same for everyone and has no say.
- **Where.** The light of a picture is in its coarsest spatial frequencies, the face in the finer ones. After swapping the coarse part between two finished portraits, a judge's score either follows the light or stays with the face. That share splits every score into a light part and a rest part.
- **Two parents.** Each portrait is judged by the best child it could have: its own face in the best light that any of the four has, minus what mixing costs. The best light is remembered, and handed over once the picture is 60% finished. The child then has the coarse part of one unfinished picture and the rest of another. This is an orthogonal projection, so the noise in the mix is still ordinary noise, and the model finishes both halves as one picture.

Both ideas in one picture, measured on 96 plain portraits: the light is settled early, by the judge that can see it in a blur, and the face is decided later, once somebody can tell whose it is.

![Who decides what, and when](docs/who_decides.png)

No training is needed. What is learned for one person is always measured on the *other* people.

## Results

| Question | Answer so far |
|---|---|
| Can a portrait have two parents? | **Yes**, tested on real portraits: the light arrives and the face stays |
| When and where can each judge see? | **Very differently**, measured on 384 real portraits: the light can be judged at 10% of the way, quality from 70% and likeness from 80%, and only the lighting judge looks at the light |
| Does steering this way work better? | **in the toy world, yes; on real portraits not known yet.** That experiment has 1,920 portraits and one main comparison, fixed in advance. It is ready to run on Colab, and its numbers will go here, whatever they show |

### Can a portrait have two parents?

Yes. 8 plain runs were taken back to a point halfway, and 16 of their portraits finished twice with the same noise: once as they were, once with the light of another portrait ([all numbers](docs/two_parents/TWO_PARENTS.md), made by `scripts/two_parent_test.py`).

| The light changes hands | How much of the light arrives | Same face | Cost in quality |
|---|---|---|---|
| when 30% finished | 73% | 0.68 ± 0.08 | 0.41 ± 0.29 SD |
| **when 60% finished** (used) | **77%** (95% interval 45 to 100%) | **0.92 ± 0.03** | 0.17 ± 0.16 SD |
| when 80% finished | 78% | 0.94 ± 0.01 | 0.02 ± 0.15 SD |

Same face is FaceNet's similarity to the portrait without the swap: 1 is identical, and two different portraits of the same person get 0.41. A light that comes too early also changes hair, clothes and face; one portrait even got sunglasses. A light that was seen at 30%, remembered, and handed over at 60% does as well as a fresh one (79% arrives, same face 0.91).

**So four unfinished portraits hold sixteen:** every face in every light. The experiment makes them for four people, and `viewer/mix.html` then lets you choose a face and a light.

### When and where can each judge see?

Measured on 96 plain runs of 4 portraits with the full model: 6 invented people, each in 4 looks. The first four columns say how well a judge's score at that moment already predicts its final score, among the portraits of one run (correlation: 1 = perfectly, 0 = it is guessing). The last one says how much of the score moves along when the light of two finished portraits is swapped.

| Judge | 10% finished | 30% | 60% | 90% | Follows the light |
|---|---|---|---|---|---|
| Lighting | **0.74** | **0.94** | 0.99 | 1.00 | **69%** |
| Likeness | -0.08 | 0.34 | 0.41 | 0.86 | 1% |
| Quality | 0.06 | 0.22 | 0.35 | 0.95 | 2% |

Most of the light is in the average colour: 4 of the 16,384 numbers of an unfinished picture carry 69% of what the lighting judge sees in it. The smaller laptop model showed the same order in 24 runs, but there likeness and quality could be seen earlier (0.81 and 0.67 at 60%).

### Toy world

Cartoon portraits from an exact mini-model: 1,920 images in two minutes, with the same steering code, and judges that see about as early as the real ones did in the 8 runs above. This shows that the method does what it should, not that real portraits get better ([full page](docs/toy_results/RESULTS.md)). Overall marks in standard deviations, 96 matched runs per method:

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
| PickScore | its published weights fit the model built here, name by name and shape by shape | it should load; it hasn't scored an image yet |

Repeat the judge checks with `python scripts/check_judges.py lighting` (or `likeness`), one to two minutes each on a laptop.

## How new is it?

A literature search in December 2026 found no paper that measures when and where each judge can see, or that builds one picture from the parts different judges liked in different pictures. The closest work:

| Work | What it does | What is different here |
|---|---|---|
| [IAFS](https://arxiv.org/abs/2512.23532) | sharpening small pictures: one score picks the best image at every step, a fixed schedule decides which of two metrics counts in which phase, and the winner's low frequencies are adapted to those of its look-alikes | each judge picks the part it looks at, so the parents can be two different portraits; when and where are measured, not set by hand |
| [Spectral Evolution Search](https://arxiv.org/abs/2602.03208) | searches the low frequencies of the *starting noise*, for one reward at a time | light changes hands between unfinished pictures, while other judges choose the face |
| [Jajal et al.](https://arxiv.org/abs/2506.00299) | evolutionary search that randomly crosses the starting noise of two images | parents are combined halfway, part by part, and on purpose |
| [Optimal mixing](https://arxiv.org/abs/2109.05259) (evolutionary computing) | tries out groups of values from one solution in another, and keeps them if the result isn't worse | which swap pays is predicted from measured shares instead of tried out, while the picture is still forming |
| [Local particle filters](https://arxiv.org/abs/1301.6585) | large tracking problems: every region is selected on its own | the same principle for pictures: coarse and fine instead of regions, judges instead of sensors |
| [ReCAST](https://arxiv.org/abs/2609.13425) | weights per reward and per step, for *training* a model | nothing is trained; the weights act while the image is being made |
| [TTSnap](https://arxiv.org/abs/2511.22242v1) (renamed in later versions) | trains reward models to read noisy previews, and sums their ranks equally | existing judges as they are, each with its own measured trust |
| [Su et al.](https://arxiv.org/abs/2508.12361) | one steering-strength ramp over time, for one reward | a ramp turns all judges down together; trust changes *which* image wins |
| [FK steering for crystals](https://arxiv.org/abs/2610.24828) | several rewards, each divided once by its spread among unsteered samples, then fixed | the weights follow what each judge can see |

Three parts are borrowed. Mixing the coarse part of one image with the fine part of another is an old trick ([StyleGAN](https://arxiv.org/abs/1812.04948), [ILVR](https://arxiv.org/abs/2108.02938), [FreeInit](https://arxiv.org/abs/2312.07537)); new here is that judges pick the parents. Dividing each judge by its spread among plain images is also done in the crystals paper. Keeping the selection pressure constant ("steady steering" in the results) is known as adaptive tempering. A fair baseline matters because steering [doesn't always beat](https://arxiv.org/abs/2605.19804) simply making N images and keeping the best.

## Run it

**On Colab, for free:** [open the notebook](https://colab.research.google.com/github/tdixit547/fk-portrait-steering/blob/two-parents/notebooks/colab_quickstart.ipynb) and choose **Runtime > Run all**. It saves everything on your Google Drive, and continues where it stopped if you run it again.

**On your own NVIDIA graphics card**, with PyTorch installed:

```bash
bash scripts/setup_gpu.sh                          # once
QUICK=1 bash scripts/run_experiment.sh runs/main   # 40 images: tries every part and estimates the full run's time
bash scripts/run_experiment.sh runs/main           # 1,920 images; run it again after an interruption, it continues
```

**On a laptop with an Intel graphics chip**, no NVIDIA GPU needed:

```bash
bash scripts/setup_laptop.sh                       # once
bash scripts/run_laptop.sh runs/laptop             # 576 real portraits in about 5 hours; needs 3 GB of free memory, pauses on battery, continues after an interruption
```

If no faces are given, synthetic ones are generated, so no real person's photo is needed.

**A portrait of one person**, steered by what the experiment measured. Choose one of the four looks, or give any picture: it becomes the second parent, so the portrait gets its light. Say in a few words who it is: the photo passes on the face, but hardly the hair or the age. The photos stay on your computer.

![One person in the light of two pictures](docs/light_from_a_picture.jpg)

*An invented person in the light of two photos: a rocket at dusk (SpaceX, public domain) and a cup of coffee (Rachel Michetti, CC0).*

```bash
python -m portrait_fk.studio me.jpg --person "a man with a beard" --look "golden hour" --laptop       # about 3 minutes
python -m portrait_fk.studio me.jpg --person "a man with a beard" --light-from sunset.jpg --laptop
```

**Without downloading any models** (after one of the setups above): the tests, the toy world (two minutes) and the viewer.

```bash
source .venv/Scripts/activate      # after the laptop setup on Windows; Linux and Mac: .venv/bin/activate
python -m pytest -q
python -m portrait_fk.eval.experiment --out runs/toy --toy && python -m portrait_fk.eval.report runs/toy
python -m http.server              # then open http://localhost:8000/viewer/?run=../runs/demo_synthetic
```

![The viewer](docs/viewer_demo.png)

*One steered run of cartoon portraits in the viewer. Each column is a check. The bars show how far each judge is believed, dimmed portraits were dropped, the orange line is the family of the delivered portrait, and a dashed line leads to the portrait that gave its light.*

## The experiment

6 synthetic faces x 4 looks (golden hour, neon night, dark studio, sunlit cafe), 4 images per run. The prompt says in a few words who it is ("a middle-aged white woman with short grey hair"), because FaceID alone passes on little more than the face:

![Portraits from the face alone, and from the face and a few words](docs/words.jpg)

*The first portrait of each person, not hand-picked. Both rows have the same noise and the same reference photo; only the words "a person" were replaced by a description.*

Each method adds one thing to the one before:

| Method | What it is |
|---|---|
| plain | no steering, previews only watched; gives best-of-N, and when and where each judge looks |
| official | the paper's recipe: running-max potential at the paper's strength (about 5 per standard deviation of the reward) |
| steady | the same selection pressure at every check, early scores at face value |
| trust ("when") | steady + a judge counts only once it can see |
| two_parents ("when + where") | trust + every face is judged in the best light on offer, and gets it |

**two_parents vs official is the main comparison, fixed before any real result.** All methods share the same starting noise, check steps (30% to 80% of the way, every 10%) and reward weights.

| | Steers on a GPU | Steers on a laptop | Marks the results |
|---|---|---|---|
| Likeness | ArcFace | ArcFace | FaceNet |
| Quality | PickScore | LAION aesthetic score | ImageReward |
| Lighting | light meter (brightness, contrast, warmth, tint, colour) | the same | the same, because it is a measurement |

| | GPU | Laptop |
|---|---|---|
| Image model | SD1.5 with IP-Adapter-FaceID, 50 steps, 512 x 512 | [BK-SDM-Tiny](https://arxiv.org/abs/2305.15798), a distilled SD1.5, with the same FaceID adapter fitted to its layers, 30 steps, 384 x 512 |
| Runs | 96 per method | 24 per method |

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
scripts/               setup and run scripts for a GPU and for a laptop, two_parent_test.py, check_judges.py and helpers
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
| The judges of the toy world saw earlier than real ones, so its gains looked too good | the toy world is sized so that its judges see when the real ones did |
| A prompt given as text where a list was expected was split into single letters. No error, but the invented faces had nothing to do with their descriptions | both work now, and a number of texts that doesn't fit stops the run |

## Limits

- 6 synthetic faces and one image model at a time. Pairs that share a face aren't fully independent.
- "Light" is broad light and colour, not where a shadow falls. If only the light mattered, editing the colours afterwards could do it too; the point is that the judges choose it together with the face, while the picture is still being made.
- When and where are measured per judge, not per prompt. A judge that sees early in one kind of scene and late in another gets the average.
- Strong selection leaves variations of one portrait. The report shows how many families survive.
- Only use photos of people who agreed to it.
- The face models ([InsightFace](https://github.com/deepinsight/insightface#license), [IP-Adapter-FaceID](https://huggingface.co/h94/IP-Adapter-FaceID)) are for non-commercial research only.
