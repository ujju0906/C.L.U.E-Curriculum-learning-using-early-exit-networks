import numpy as np
import pytest

from cifar10_early_exit.eval import COMPUTE_GRID, FINE_THETAS, anytime_auc, threshold_sweep


def test_grids():
    assert len(COMPUTE_GRID) == 15 and COMPUTE_GRID[0] == 0.30 and COMPUTE_GRID[-1] == 1.00
    assert len(FINE_THETAS) == 102 and FINE_THETAS[0] == 0.0 and FINE_THETAS[-2] == 1.0 and FINE_THETAS[-1] == 1.01


def test_auc_toy_curve_known_answer():
    curve = [{"compute": 0.29, "acc": 0.5}, {"compute": 0.5, "acc": 0.6}, {"compute": 0.8, "acc": 0.7},
             {"compute": 1.0, "acc": 0.75}, {"compute": 1.03, "acc": 0.9}]  # >1.00 must be ignored
    auc, best = anytime_auc(curve)
    assert best[:4] == [0.5] * 4 and best[4:10] == [0.6] * 6 and best[10:14] == [0.7] * 4 and best[14] == 0.75
    assert auc == pytest.approx((4 * 0.5 + 6 * 0.6 + 4 * 0.7 + 0.75) / 15)


def test_auc_raises_when_budget_unreachable():
    with pytest.raises(ValueError):
        anytime_auc([{"compute": 0.31, "acc": 0.5}])


def test_threshold_sweep_routing():
    # 4 exits, 3 samples, 2 classes
    probs = np.zeros((4, 3, 2))
    probs[:, :, 0] = [[0.95, 0.6, 0.55], [0.9, 0.97, 0.6], [0.9, 0.9, 0.6], [0.9, 0.9, 0.7]]
    probs[:, :, 1] = 1 - probs[:, :, 0]
    labels = np.array([0, 0, 1])
    cost = [0.3, 0.5, 0.75, 1.03]
    res = {r["theta"]: r for r in threshold_sweep(probs, labels, cost, [0.0, 0.96, 1.01])}
    assert res[0.0]["exit_fractions"] == [1.0, 0, 0, 0] and res[0.0]["compute"] == pytest.approx(0.3)
    # theta .96: sample0 conf .95/.9/.9 -> final; sample1 exits at 2; sample2 -> final
    assert res[0.96]["exit_fractions"] == pytest.approx([0, 1 / 3, 0, 2 / 3])
    assert res[0.96]["compute"] == pytest.approx((1.03 + 0.5 + 1.03) / 3)
    assert res[1.01]["exit_fractions"] == [0, 0, 0, 1.0]
    assert res[1.01]["acc"] == pytest.approx(2 / 3)
