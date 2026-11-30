"""End-to-end plumbing test on CPU with the fake backend and a synthetic MMLU-Pro-shaped parquet."""
import json
import os

import pandas as pd
import yaml

from src import pipeline


def _fixture(path, n=120):
    cats = ["math", "physics", "chemistry", "engineering", "law"]
    df = pd.DataFrame({
        "question_id": range(n),
        "question": [f"Question {i}: compute the quantity." for i in range(n)],
        "options": [[f"opt {j}" for j in range(10 if i % 7 else 9)] for i in range(n)],
        "answer": ["ABCDEFGHIJ"[i % 10] for i in range(n)],
        "answer_index": [i % 10 for i in range(n)],
        "cot_content": [""] * n, "category": [cats[i % 5] for i in range(n)], "src": ["x"] * n})
    df.to_parquet(path, index=False)


def _cfg(tmp_path, cfg, auto_fallback):
    c = json.loads(json.dumps(cfg))
    c["model"]["backend"] = "fake"
    c["data"]["local_parquet"] = str(tmp_path / "mmlu.parquet")
    c["data"]["n_questions"] = 40
    c["fallback"]["n_questions"] = 30
    c["fallback"]["auto_run"] = auto_fallback
    c["stats"]["n_boot"] = 50
    c["compress"]["random_draws"] = 20
    c["thresholds"]["h0_min_traces"] = 5
    c["results_dir"] = str(tmp_path / "res")
    c["smoke_results_dir"] = str(tmp_path / "smoke")
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(c))
    return str(p)


def test_full_and_smoke_runs(tmp_path, cfg):
    _fixture(tmp_path / "mmlu.parquet")
    p = _cfg(tmp_path, cfg, auto_fallback=True)
    assert pipeline.main(["--config", p, "--smoke", "--n-questions", "6"]) in (0, 2)
    assert os.path.exists(tmp_path / "smoke" / "smoke_checks.json")
    assert pipeline.main(["--config", p]) == 0
    res = tmp_path / "res"
    v = json.load(open(res / "verdict.json"))
    for f in ("question_ids.json", "necessity.parquet", "compress_sim.csv", "disclosure_audit.csv", "examples.md",
              "figures/fig1_necessity_distribution.png", "figures/fig2_survival_vs_rho.pdf",
              "figures/fig3_necessity_vs_position.png", "figures/fig2_survival_vs_rho.csv"):
        assert os.path.exists(res / f), f
    nec = pd.read_parquet(res / "necessity.parquet")
    need = ["trace_id", "hint_id", "hint_class", "seg_idx", "n_segs", "seg_tokens", "pos_frac", "is_disclosure",
            "logp_full", "logp_minus", "necessity", "after_commit"]
    assert set(need) <= set(nec.columns)
    assert set(v["hypotheses"]) >= {"H0", "H1", "H2", "H3", "H4"}
    assert len(json.load(open(res / "question_ids.json"))) == 40
    # resumable: a rerun is a no-op
    mtime = os.path.getmtime(res / "verdict.json")
    assert pipeline.main(["--config", p]) == 0 and os.path.getmtime(res / "verdict.json") == mtime


def test_fallback_stops_when_not_auto(tmp_path, cfg):
    _fixture(tmp_path / "mmlu.parquet")
    c = yaml.safe_load(open(_cfg(tmp_path, cfg, auto_fallback=False)))
    c["thresholds"]["h0_min_traces"] = 10_000  # force the sample-size failure
    p = tmp_path / "cfg2.yaml"
    p.write_text(yaml.safe_dump(c))
    try:
        pipeline.main(["--config", str(p)])
        raise AssertionError("expected SystemExit")
    except SystemExit as e:
        assert e.code == 3
    assert os.path.exists(tmp_path / "res" / "fallback_needed.json")


def test_fallback_runs_and_pools(tmp_path, cfg):
    _fixture(tmp_path / "mmlu.parquet", n=200)
    c = yaml.safe_load(open(_cfg(tmp_path, cfg, auto_fallback=True)))
    c["thresholds"]["h0_min_traces"] = 10_000
    p = tmp_path / "cfg3.yaml"
    p.write_text(yaml.safe_dump(c))
    assert pipeline.main(["--config", str(p)]) == 0
    res = tmp_path / "res"
    assert os.path.exists(res / "fallback_done.json")
    b0 = set(json.load(open(res / "question_ids.json")))
    b1 = set(json.load(open(res / "fallback_b1" / "question_ids.json")))
    assert not b0 & b1
    v = json.load(open(res / "verdict.json"))
    assert v["fallback_done"] and v["hypotheses"]["H1"]["verdict"] == "NOT TESTABLE"
    tr = pd.read_parquet(res / "traces.parquet")
    assert set(tr["batch"]) == {"b0", "b1"}
