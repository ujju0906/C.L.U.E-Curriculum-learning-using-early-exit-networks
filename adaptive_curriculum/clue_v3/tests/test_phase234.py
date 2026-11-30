"""Tests for halting gates, objectives, curricula, joint model routing.  python -m pytest clue_v3/tests -q"""
import numpy as np
import pytest
import torch

from cifar10_early_exit.model import MultiExitResNet18
from clue_v3.models.halting import GateSet, HaltingResNet, backbone_forward, stop_probs
from clue_v3.training import curriculum as CU
from clue_v3.training.objectives import cost_schedule, expected_objective, oracle_stop_targets

C = np.array([0.29, 0.54, 0.785, 1.027])


def test_stop_probs_normalised_and_extremes():
    h = torch.rand(100, 3)
    p = stop_probs(h)
    assert torch.allclose(p.sum(-1), torch.ones(100), atol=1e-6) and (p >= 0).all()
    assert torch.equal(stop_probs(torch.ones(1, 3)), torch.tensor([[1.0, 0, 0, 0]]))
    assert torch.equal(stop_probs(torch.zeros(1, 3)), torch.tensor([[0.0, 0, 0, 1]]))   # final exit forced
    hp = torch.tensor([[0.5, 0.5, 0.5]])
    assert torch.allclose(stop_probs(hp), torch.tensor([[0.5, 0.25, 0.125, 0.125]]))


def test_expected_objective_hand():
    p = torch.tensor([[0.5, 0.25, 0.125, 0.125]])
    L = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
    Ct = torch.tensor(C, dtype=torch.float32)
    lam = 0.3
    want = 0.5 * (1 + lam * C[0]) + 0.25 * lam * C[1] + 0.125 * lam * C[2] + 0.125 * (1 + lam * C[3])
    assert expected_objective(p, L, Ct, lam).item() == pytest.approx(want, rel=1e-6)
    w = torch.tensor([2.0])
    assert expected_objective(p, L, Ct, lam, w).item() == pytest.approx(2 * want, rel=1e-6)


def test_decision_gain_and_oracle_targets():
    corr = np.array([[1, 1, 1, 1], [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0]], bool)
    G = CU.decision_gain(1.0 - corr, C, 0.3)
    assert G[0, 0] == pytest.approx(-0.3 * (C[1] - C[0]))            # correct now and next: stop, small margin
    assert G[1, 0] == pytest.approx(1 - 0.3 * (C[2] - C[0]))         # rescued at exit 3: continue
    assert G[2, 0] == pytest.approx(-1 - 0.3 * (C[1] - C[0]))        # overthinking: clearest stop
    assert (G[3] < 0).all()                                          # all wrong: stop everywhere
    tgt, msk, k = oracle_stop_targets(corr, C, 0.3)
    assert k.tolist() == [0, 2, 0, 0]
    assert msk[1].tolist() == [1, 1, 1] and tgt[1].tolist() == [0, 0, 1]
    assert msk[0].tolist() == [1, 0, 0] and tgt[0].tolist() == [1, 0, 0]   # later states unreachable: not 'continue'
    r, rs, diag = CU.decision_scores(corr, C, 0.3)
    assert ((r >= 0) & (r <= 1)).all() and diag["frac_all_wrong"] == 0.25


def test_curriculum_weights_endpoints():
    r = np.random.default_rng(0).random(1000)
    w0 = CU.curriculum_weights(r, 0.0, floor=0.5)
    assert w0.mean() == pytest.approx(1.0)
    assert np.corrcoef(w0, r)[0, 1] == pytest.approx(1.0)             # start: weights follow clarity
    w1 = CU.curriculum_weights(r, 0.5, floor=0.5)
    assert np.allclose(w1, 1.0)                                        # after ramp_end: uniform
    assert CU.curriculum_weights(None, 0.1) is None and CU.ess_frac(None) == 1.0
    assert 0.9 < CU.ess_frac(w0) < 1.0
    rp, _ = CU.make_scores("permuted", np.random.default_rng(1).random((500, 4)) < 0.6, C, 0.3, np.ones((500, 4)))
    rd, _ = CU.make_scores("decision", np.random.default_rng(1).random((500, 4)) < 0.6, C, 0.3, np.ones((500, 4)))
    assert np.allclose(np.sort(rp), np.sort(rd)) and not np.allclose(rp, rd)   # same distribution, different samples


def test_cost_schedules():
    assert cost_schedule(0.1, 1.0, "warmup") == 0 and cost_schedule(0.45, 1.0, "warmup") == pytest.approx(0.5)
    assert cost_schedule(0.9, 1.0, "warmup") == 1.0 and cost_schedule(0.3, 2.0, "constant") == 2.0
    u = np.linspace(0, 1, 100001)
    iw = np.mean([cost_schedule(x, 1.0, "warmup") for x in u]); istep = np.mean([cost_schedule(x, 1.0, "step") for x in u])
    assert iw == pytest.approx(0.55, abs=1e-3) and istep == pytest.approx(0.55, abs=1e-3)


def _model():
    torch.manual_seed(0)
    m = MultiExitResNet18(num_classes=10)
    m.train()
    for _ in range(2):
        m(torch.randn(8, 3, 32, 32))
    return m.eval()


def test_backbone_forward_matches_model():
    m = _model()
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        a = m(x)
        b, f = backbone_forward(m, x)
    assert all(torch.allclose(u, v, atol=1e-5) for u, v in zip(a, b))
    assert [t.shape[1] for t in f] == [128, 128, 128, 512]


@pytest.mark.parametrize("use_feats,history", [(False, False), (True, True)])
def test_no_future_information_in_gates(use_feats, history):
    m = _model()
    net = HaltingResNet(m, GateSet((128, 128, 128), 16, use_feats, history)).eval()
    x = torch.randn(6, 3, 32, 32)
    with torch.no_grad():
        _, h0 = net(x)
        for p in list(m.stages[3].parameters()) + list(m.final.parameters()):
            p.add_(torch.randn_like(p))
        _, h1 = net(x)
        assert torch.allclose(h0, h1)                                    # stage 4 / exit 4 never feed a gate
        for p in list(m.stages[2].parameters()) + list(m.exits[2].parameters()):
            p.add_(torch.randn_like(p))
        _, h2 = net(x)
        assert torch.allclose(h0[:, :2], h2[:, :2])                      # gates 1-2 ignore stage 3 / exit 3


def test_simulated_and_real_routing_agree():
    m = _model()
    net = HaltingResNet(m, GateSet((128, 128, 128), 16, False, True)).eval()
    x = torch.randn(64, 3, 32, 32)
    with torch.no_grad():
        logits, sl = net(x)
        h = torch.sigmoid(sl)
    tau = [float(h[:, k].median()) for k in range(3)]
    ok = torch.cat([h >= torch.tensor(tau)[None], torch.ones(64, 1, dtype=torch.bool)], 1)
    k_sim = ok.float().argmax(1)
    pred_sim = torch.stack([l.argmax(-1) for l in logits], 1).gather(1, k_sim[:, None]).squeeze(1)
    pred, k_real = net.forward_early(x, tau)
    assert torch.equal(k_sim, k_real) and torch.equal(pred_sim, pred)
    assert len(set(k_real.tolist())) > 1


def test_train_gate_never_reads_test(tmp_path, monkeypatch):
    """Synthetic cache; np.load raises on any test split access."""
    from clue_v3.training import train_gate as TG
    rng = np.random.default_rng(0)
    N = 200
    logits = rng.normal(size=(N, 4, 10)).astype(np.float32)
    y = rng.integers(0, 10, N)
    from clue_v3.data.cache_exits import derived
    d = derived(logits, y)
    arr = {"sample_id": np.arange(N), "label": y.astype(np.int16), "logits": logits, **d,
           "cum_macs": np.array([161165824, 299590656, 435918336, 570187264]), "plain_macs": np.int64(555468800)}
    for k in range(3):
        arr[f"feat{k + 1}"] = rng.normal(size=(N, 128)).astype(np.float16)
    np.savez(tmp_path / "val.npz", **arr)
    np.savez(tmp_path / "test.npz", **arr)
    real = np.load

    def guarded(p, *a, **k):
        assert not str(p).endswith("test.npz"), f"test split accessed: {p}"
        return real(p, *a, **k)
    monkeypatch.setattr(np, "load", guarded)
    cfg = {"name": "t", "arm": "A", "seed": 0, "out_dir": str(tmp_path / "run"), "backbone": {"cache_dir": str(tmp_path)},
           "split": {"gate_split_seed": 1}, "gate": {"use_feats": True, "history": True, "hidden": 8},
           "loss": {"kind": "expected", "L": "zero_one"}, "lam": {"max": 0.3, "schedule": "warmup"},
           "curriculum": {"kind": "decision", "floor": 0.5, "ramp_end": 0.5, "lam_ref": None},
           "train": {"epochs": 2, "batch_size": 32, "lr": 1e-3, "wd": 0.0}, "target": {"drop": 0.01}}
    TG.run(cfg)
    assert (tmp_path / "run" / "eval.json").exists()
    TG.run(cfg)                                                           # skip-if-exists path
