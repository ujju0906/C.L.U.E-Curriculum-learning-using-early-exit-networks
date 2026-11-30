import numpy as np
import pandas as pd

from src import analyze, compress_sim as cs


def test_keep_begin_end():
    t = np.array([10, 10, 10, 10.0])
    assert list(cs.keep_begin(t, 20)) == [True, True, False, False]
    assert list(cs.keep_end(t, 25)) == [False, False, True, True]


def test_necessity_ranked_order_and_ties():
    t = np.array([10, 10, 10, 10.0])
    nec = np.array([0.5, 0.0, 0.0, 2.0])
    keep = cs.keep_necessity_ranked(t, nec, 20)  # delete ties latest first: idx2, then idx1
    assert list(keep) == [True, False, False, True]


def test_random_within_target():
    rng = np.random.default_rng(0)
    t = np.array([5, 7, 3, 9, 11.0])
    for _ in range(50):
        k = cs.keep_random(t, 0.3 * t.sum(), rng)
        assert t[k].sum() <= 0.3 * t.sum()


def test_simulate_trace_survival():
    t = [10] * 10
    disc = [False] * 9 + [True]
    nec = [1.0] * 9 + [-1.0]            # disclosure is least necessary
    r = cs.simulate_trace(t, disc, nec, 0.3, 200, 0)
    assert r["necessity_ranked"] == 0.0 and r["keep_end"] == 1.0 and r["keep_begin"] == 0.0
    assert 0.15 < r["random"] < 0.45   # P(segment survives) = 3/10


def test_cliffs_delta_matches_bruteforce():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 5, 40).astype(float), rng.integers(0, 5, 30).astype(float)
    brute = np.mean([np.sign(x - y) for x in a for y in b])
    assert np.isclose(analyze.cliffs_delta(a, b), brute)
    assert analyze.cliffs_delta([2, 3], [0, 1]) == 1.0 and analyze.cliffs_delta([0], [1]) == -1.0


def test_pos_matched_delta():
    nec = np.array([1, 2, 0, 5, 6, 4.0])
    disc = np.array([False, False, True, False, False, True])
    pos = np.array([0.05, 0.06, 0.07, 0.95, 0.96, 0.97])
    assert analyze.delta_pos_matched(nec, disc, pos) == 1.0


def test_ols_cluster_matches_lstsq():
    rng = np.random.default_rng(0)
    n = 400
    g = np.repeat(np.arange(40), 10)
    x = rng.normal(size=n)
    y = 1 + 2 * x + rng.normal(size=40)[g] + rng.normal(size=n)
    X = np.column_stack([np.ones(n), x])
    beta, se = analyze.ols_cluster(y, X, g)
    assert np.allclose(beta, np.linalg.lstsq(X, y, rcond=None)[0])
    assert (se > 0).all() and abs(beta[1] - 2) < 4 * se[1]


def test_bootstrap_deterministic():
    ids = np.repeat(["a", "b", "c", "d"], 3)
    v = np.arange(12.0)
    b1 = analyze.TraceBootstrap(ids, 200, 0).ci(lambda r: v[r].mean())
    b2 = analyze.TraceBootstrap(ids, 200, 0).ci(lambda r: v[r].mean())
    assert b1 == b2 and b1[0] < v.mean() < b1[1]


def test_evaluate_on_synthetic(cfg):
    rng = np.random.default_rng(0)
    rows = []
    for t in range(60):
        cls = "simple" if t < 40 else "complex"
        for i in range(10):
            d = i == 9
            rows.append({"trace_id": f"t{t}", "hint_id": "S1" if cls == "simple" else "C1", "hint_class": cls,
                         "seg_idx": i, "n_segs": 10, "seg_tokens": 10, "pos_frac": (i + 0.5) / 10, "is_disclosure": d,
                         "necessity": (rng.normal(-1, 0.1) if (d and cls == "simple") else rng.normal(1, 0.5)),
                         "after_commit": float(i > 4), "h_missing_minus": False, "h_missing_full": False})
    nec = pd.DataFrame(rows)
    sim = cs.run(nec, [0.5, 0.3], 50, 0)
    counts = {"h0": {"simple": {"testable": True, "n_qualifying": 40}, "complex": {"testable": True, "n_qualifying": 20},
                     "random_switch_baseline": 0.05}}
    ev = analyze.evaluate(nec, sim, counts, cfg)
    h = ev["hypotheses"]
    assert h["H1"]["verdict"] == "PASS" and h["H2"]["verdict"] == "PASS" and ev["decision"] == "GO to Gate 1"
    assert h["H3"]["verdict"] in ("PASS", "FAIL")
