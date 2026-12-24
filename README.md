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
  rewards/         identity, vibe, diversity, quality, composite, personal (learn-user-pref stub)
  eval/            metrics.py, sweep.py (grid -> results.csv), analyze.py (tables + scaling plots)
viewer/index.html  particle-tree UI (open a run folder or ?run=...)
notebooks/         colab_quickstart.ipynb
scripts/           setup_vendor.sh, make_demo_trace.py
```

## Quickstart

**On a GPU (Colab/Kaggle T4):** open `notebooks/colab_quickstart.ipynb`.

**Locally (no GPU), for tests and the viewer:**

```bash
bash scripts/setup_vendor.sh
python -m venv .venv && .venv/Scripts/pip install torch numpy pillow pytest --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/make_demo_trace.py
python -m http.server   # then open http://localhost:8000/viewer/?run=../runs/demo_synthetic
```

## Design notes / known pitfalls

| Issue | Handling |
|---|---|
| FK can only *select* particles, not create an identity | IP-Adapter-FaceID conditioning (`--no-faceid` turns it off for the ablation) |
| Early x0 predictions contain no detectable face | resampling starts at step 15/50; undetected faces get `no_face_score` |
| Copies of a resampled particle stay identical when sampling is deterministic | DDIM `eta=1.0` (as in the paper) |
| The diversity term depends on the whole population, which breaks the FK target | treated as a heuristic and measured: `unique_lineages`, `clip_pairwise_sim` |
| Reward hacking: eval scored with the same model used for steering | eval uses buffalo_s and CLIP-B/16 (steering uses buffalo_l and CLIP-L/14); use `--quality-metric ImageReward` when PickScore is in the reward |
| Reward terms on different scales | each term is scaled to roughly [-1, 1] (documented per module); weights in `build_portrait_reward` |

## Research questions the sweep answers

1. Does FK beat best-of-N at the same N on identity, vibe and quality of the selected image? (`analyze.py` scaling plots)
2. How does λ trade reward against diversity and mode collapse?
3. Does the diversity penalty keep more lineages alive without hurting the selected image?
4. Steering vs conditioning: FK without FaceID, FaceID without FK, and both together.
5. *(stretch)* A personalised reward (`rewards/personal.py`): steering toward one Pick-a-Pic user's taste.
