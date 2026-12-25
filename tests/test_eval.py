from portrait_fk.eval.metrics import select_best


def test_selection_ignores_diversity():
    comps = {"identity": [0.5, 0.6], "diversity": [0.0, -1.0]}
    assert select_best(comps, {"identity": 1.0, "diversity": 0.3}) == 1


def test_selection_uses_weights():
    comps = {"identity": [0.5, 0.6], "quality": [0.9, 0.1]}
    assert select_best(comps, {"identity": 1.0, "quality": 0.5}) == 0
