# Trust steering: judges that count only once they can see

An image generator turns noise into a picture in about 50 small steps. **Steering** makes several pictures at once, lets judges score the blurry previews along the way, drops the weak ones and copies the strong ones ([FK steering, Singhal et al. 2025](https://arxiv.org/abs/2501.06848)).

A good portrait needs the right **person**, the right **light** and good **quality**, and each has its own judge. Those judges don't become useful at the same moment: lighting is visible in a blur, a likeness is not. The usual recipe adds up all scores at every check, so early decisions are partly made by judges that are guessing.

**The idea tested here:** first measure, for every judge and every step, how well its early score predicts its final score. Then let each judge count only as much as it has earned.

![One steered run](docs/viewer_demo.png)

*One steered run in the toy world (cartoon portraits), shown in the included viewer. Each column is a check. The bars on top show how far each judge is believed: lighting early, likeness late. Dimmed portraits were dropped, and the orange line is the family tree of the winner.*

## How it works

1. **Watch.** Make portraits without steering, but score every preview. For each judge and step, fit `final score = a + b x early score`. A judge that can't see yet gets `b` near 0. This needs no training, and the same images serve as the baseline.
2. **Steer.** At each check, turn early scores into predicted final scores and let those decide who continues. A judge with `b` near 0 predicts the same for everyone, so it has no say yet.
3. **Compare.** Give every method the same starting noise, let models that took no part in steering mark likeness and quality, and write the numbers to one page.

What is learned for one person is always measured on the *other* people.

## What comes out at the end

`python -m portrait_fk.eval.report runs/main` writes `RESULTS.md`, `numbers.json`, two charts and a picture sheet:

- trust steering vs the paper's recipe: difference, 95% interval and share of matched runs won. **This is the main comparison, fixed before any real result.**
- trust steering vs the same steering without trust: what the new idea adds on its own
- "4 steered images are as good as picking the best of ... plain images", for every method
- the step from which each judge can be believed
- likeness, lighting and quality of the delivered portraits, extra time per run, and how many of the first candidates still have descendants

[Here is that page for the toy rehearsal](docs/toy_results/RESULTS.md).

## Status

**There are no results on real portraits yet.** They need a GPU run. What has been checked so far:

| Check | Result | What it shows |
|---|---|---|
| Whole experiment in a toy world: 1,536 cartoon portraits, exact mini-model, the real steering code | trust vs official **+0.35 SD** (95% interval +0.25 to +0.45), better in 85% of 96 matched runs; trust vs the same steering without it **+0.12** (+0.05 to +0.18) | the method and the report work |
| The same with judges that aren't overconfident on blurry previews | the idea adds **nothing**: -0.04 (-0.10 to +0.02) | it helps only if real judges misjudge early previews |
| Light meter on one real photo, relit in 40 known ways, simulated previews | early and final scores agree (correlation above 0.9) from step 5 of 50 | lighting can be judged very early |
| ArcFace on 160 real photos of 20 people, simulated previews | correlation 0.41 at step 10, 0.39 at 20, 0.61 at 30, 0.64 at 40; score differences are 1.4 to 2 times too large | likeness is judged late, and overconfidently |
| CLIP text prompts as a lighting judge, same relit photo | agrees with the true lighting at +0.52, -0.11 and -0.07, and changes its mind under invisible noise | it doesn't measure lighting, so the light meter replaced it |
| Resampling code | same decisions as the official `FKD` class for all four potentials | the baseline is the real one |
| SD pipeline, FaceID adapter, taste model | run end to end on tiny random models | wiring only |
| ImageReward with its real weights, on the authors' four example pictures | the scores they publish, within 0.003 | the judge that marks quality is loaded correctly |
| PickScore | its published weights fit the model built here, name by name and shape by shape | it should load; it hasn't scored an image yet |
| SD1.5 with FaceID, real weights | **not run** | |

Repeat the judge checks with `python scripts/check_judges.py lighting` (or `likeness`), one to two minutes each on a laptop.

## How new is it?

A literature search in December 2026 found no paper that does this. The closest ones:

| Work | What it does | What is different here |
|---|---|---|
| [ReCAST](https://arxiv.org/abs/2609.13425) | weights per reward and per step, for *training* a model | nothing is trained; the weights act while the image is being made |
| [TTSnap](https://arxiv.org/abs/2511.22242v1) (renamed in later versions) | trains reward models to read noisy previews, and sums their ranks equally | existing judges as they are, each with its own measured trust |
| [Su et al.](https://arxiv.org/abs/2508.12361) | one steering-strength ramp over time, for one reward | a ramp turns all judges down together; trust changes *which* image wins |
| [FK steering for crystals](https://arxiv.org/abs/2610.24828) | several rewards, each divided once by its spread among unsteered samples, then fixed | the weights follow what each judge can see |

Two parts are borrowed. Dividing each judge by its spread among plain images is also done in the crystals paper. Keeping the selection pressure constant ("steady steering" in the results) is a known technique called adaptive tempering. A fair baseline matters because steering [doesn't always beat](https://arxiv.org/abs/2605.19804) simply making N images and keeping the best.

## Run it

**On a GPU:** open `notebooks/colab_quickstart.ipynb` in Colab with a T4, or:

```bash
bash scripts/setup_vendor.sh
pip install -r requirements.txt && pip install --no-deps -r requirements-judges.txt
QUICK=1 bash scripts/run_experiment.sh runs/main   # 32 images: tries every part and estimates the full run's time
bash scripts/run_experiment.sh runs/main           # 1,536 images; run it again after an interruption, it continues
```

If `data/faces` is empty, synthetic faces are generated, so no real person's photo is needed.

**On a laptop, without a GPU:**

```bash
bash scripts/setup_vendor.sh
python -m venv .venv && source .venv/Scripts/activate      # Linux and Mac: .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install diffusers==0.32.2 transformers==4.47.1 huggingface_hub==0.29.3 "peft>=0.13,<0.15" accelerate pandas scipy matplotlib scikit-image pytest
python -m pytest -q
python -m portrait_fk.eval.experiment --out runs/toy --toy && python -m portrait_fk.eval.report runs/toy   # about a minute
python scripts/make_demo_trace.py && python -m http.server   # http://localhost:8000/viewer/?run=../runs/demo_synthetic
```

## The experiment

6 synthetic faces x 4 prompts, 4 images per run, SD1.5 with IP-Adapter-FaceID, 50 steps.

| Method | Runs x images | What it is |
|---|---|---|
| plain | 96 x 4 | no steering, previews only watched; gives best-of-N and the trust curves |
| official | 96 x 4 | the paper's recipe: running-max potential at the paper's strength (about 5 per standard deviation of the reward) |
| steady | 96 x 4 | same selection pressure at every check, early scores at face value |
| trust | 96 x 4 | steady + trust |
| trust_diverse | 96 x 4, optional | trust + a penalty for look-alikes |

All methods share the same check steps (15 to 40, every 5), reward weights and noise.

| | Steers | Marks the results |
|---|---|---|
| Likeness | ArcFace | FaceNet |
| Quality | PickScore | ImageReward |
| Lighting | light meter (pixel brightness, contrast, warmth, tint, colour) | the same meter, because it is a measurement |

## Files

```
portrait_fk/
  trust.py             trust curves and balanced reward weights
  tracing.py           the resampler: official rule, steady rule, watch mode, family tree
  generate.py          steer(): one run
  eval/                experiment.py (all runs), metrics.py (marks), report.py (numbers and charts)
  rewards/             identity, lighting, quality, diversity, composite, personal, vibe
  toy.py               the cartoon world
  faceid.py vendor.py  IP-Adapter-FaceID and the official FK steering code (not modified)
viewer/index.html      particle-tree viewer: open a run folder, or ?run=...
scripts/               run_experiment.sh, check_judges.py, make_reference_faces.py, make_demo_trace.py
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
| Copies of one image never separate when sampling is deterministic | DDIM with `eta=1`, as in the paper |

## Limits

- 6 synthetic faces and one image model. Pairs that share a face aren't fully independent.
- Trust is measured per judge and step, not per prompt. A judge that sees early in one kind of scene and late in another gets the average.
- Strong selection leaves variations of one portrait. The report shows how many families survive.
- Only use photos of people who agreed to it.
