from portrait_fk.eval.metrics import select_best


def test_selection_ignores_diversity():
    comps = {"identity": [0.5, 0.6], "diversity": [0.0, -1.0]}
    assert select_best(comps, {"identity": 1.0, "diversity": 0.3}) == 1


def test_selection_uses_weights():
    comps = {"identity": [0.5, 0.6], "quality": [0.9, 0.1]}
    assert select_best(comps, {"identity": 1.0, "quality": 0.5}) == 0


def test_schedule_scales_with_steps():
    from portrait_fk.generate import SteerConfig

    assert SteerConfig.for_steps(50) == SteerConfig()  # defaults are the 50-step schedule
    c = SteerConfig.for_steps(20)
    assert (c.resampling_t_start, c.resampling_t_end, c.resample_frequency) == (6, 16, 2)


def test_paired_difference_recovers_known_effect():
    import pandas as pd

    from portrait_fk.eval.analyze import paired_vs_baseline

    rows = []
    for f in range(3):
        for s in range(2):
            level = f + 0.1 * s  # large between-face differences that pairing must cancel
            common = {"face": f, "prompt_idx": 0, "seed": s, "cfg_num_particles": 4}
            rows.append({**common, "config": "base", "cfg_use_smc": False, "selected_identity": level})
            rows.append({**common, "config": "fk", "cfg_use_smc": True, "selected_identity": level + 0.2})
    out = paired_vs_baseline(pd.DataFrame(rows)).iloc[0]
    assert abs(out["diff"] - 0.2) < 1e-9 and out["n_pairs"] == 3 and out["win_rate"] == 1.0
    assert abs(out["ci_high"] - out["ci_low"]) < 1e-6
