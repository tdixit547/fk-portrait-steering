# FK portrait steering

Inference-time steering of Stable Diffusion portraits with **Feynman-Kac particle
resampling** ([Singhal et al. 2025, arXiv:2501.06848](https://arxiv.org/abs/2501.06848)),
built on the official code ([zacharyhorvitz/Fk-Diffusion-Steering](https://github.com/zacharyhorvitz/Fk-Diffusion-Steering)).

Additions on top of the official code:

- **Composite portrait reward**: ArcFace identity, lighting/colour vibe (CLIP text + LAB palette), PickScore quality, and a per-particle diversity penalty
- **IP-Adapter-FaceID conditioning**, so the identity reward chooses among particles that already resemble the reference
- **Genealogy tracing** of every resampling step, plus a **particle-tree viewer** (`viewer/index.html`)
- An **eval harness** comparing FK steering to unsteered best-of-N at matched particle counts

![viewer](docs/viewer_demo.png)

## Layout

```
portrait_fk/
  vendor.py        loads the official pipeline, swaps in our rewards + TracedFKD (no vendored files edited)
  tracing.py       TracedFKD (same math as official FKD, tested for equivalence) + RunTracer
  generate.py      steer(): one traced run; SteerConfig holds the FK hyperparameters
  faceid.py        IP-Adapter-FaceID loading + face embeddings
  rewards/         identity, vibe, diversity, quality, composite, personal (learn-user-pref)
  eval/            metrics.py, sweep.py (grid -> results.csv), analyze.py (tables + scaling plots)
viewer/index.html  particle-tree UI (open a run folder or ?run=...)
notebooks/         colab_quickstart.ipynb
scripts/           setup_vendor.sh, run_experiment.sh, make_reference_faces.py, make_demo_trace.py
```

## Status

**No image-quality results yet.** The code is tested on CPU with tiny random models; real portraits still need a GPU run.

| Part | Checked so far |
|---|---|
| FK resampling + particle tree | same decisions as the official `FKD` class for all four potentials |
| Vendored pipeline, reward hook, `steer()` | end to end on a tiny random SD model |
| IP-Adapter-FaceID | adapter in the real file format, on the tiny model; not run with SD1.5 |
| ArcFace / FaceNet | real weights, on a public test photo |
| Vibe, palette, diversity rewards | real CLIP-B/32 on one recoloured photo: palette and diversity rank as expected; vibe picks the right image for warm and neon prompts but **not for low-key lighting** |
| PickScore reward | **not run** |
| learn-user-pref reward | cached scoring equals full scoring on a tiny random Idefics2; the 8B model has not been run |
| Sweep, resume, paired analysis | end to end with stand-in scorers |

## Quickstart

**GPU (Colab/Kaggle T4):** open `notebooks/colab_quickstart.ipynb`, or from a terminal:

```bash
bash scripts/setup_vendor.sh
pip install -r requirements.txt && pip install --no-deps facenet-pytorch
QUICK=1 bash scripts/run_experiment.sh runs/quick   # short end-to-end check first
bash scripts/run_experiment.sh                      # full sweep; re-run to resume
```

The script stops immediately if there is no GPU. If `data/faces` is empty it generates synthetic
reference faces, so no real person's photo is needed.

**No GPU (tests and viewer):**

```bash
bash scripts/setup_vendor.sh
python -m venv .venv
.venv/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install diffusers==0.32.2 transformers==4.47.1 huggingface_hub==0.29.3 "peft>=0.13,<0.15" accelerate pandas scipy matplotlib pytest
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m http.server   # http://localhost:8000/viewer/?run=../runs/demo_synthetic
```

## Design notes / known pitfalls

| Issue | Handling |
|---|---|
| FK can only *select* particles, not create an identity | IP-Adapter-FaceID conditioning (`--no-faceid` turns it off for the ablation) |
| Early x0 predictions contain no detectable face | resampling starts at step 15/50; undetected faces get `no_face_score` |
| Copies of a resampled particle stay identical when sampling is deterministic | DDIM `eta=1.0` (as in the paper) |
| The diversity term depends on the whole population, which breaks the FK target | treated as a heuristic and measured: `unique_lineages`, `clip_pairwise_sim` |
| Reward hacking: eval scored with the same model used for steering | identity is evaluated with FaceNet (steering uses ArcFace), vibe with CLIP-B/16 (steering uses CLIP-L/14); PickScore is in both by default, so use `--quality-metric ImageReward` for an independent quality number |
| The official `max` potential starts at 0, so negative rewards all clamp to 0 and steering silently stops | running max starts at -1e6; weights computed in log space (`tests/test_numerics.py`) |
| Unfair selection between methods | every method's image is picked by the same per-image reward, excluding diversity |
| FaceID LoRA weights are silently skipped without `peft` | `load_faceid_adapter` refuses to run without it |
| Reward terms on different scales | terms have different offsets, which cancel in the weights, but their spreads differ, so tune the weights in `build_portrait_reward` |

## Research questions the sweep is built to answer

1. Does FK beat best-of-N at the same N on identity, vibe and quality of the selected image? (`analyze.py` scaling plots)
2. How does λ trade reward against diversity and mode collapse?
3. Does the diversity penalty keep more lineages alive without hurting the selected image?
4. Steering vs conditioning: FK without FaceID, FaceID without FK, and both together.
5. *(stretch)* A personalised reward (`rewards/personal.py`): steering toward one Pick-a-Pic user's taste.
