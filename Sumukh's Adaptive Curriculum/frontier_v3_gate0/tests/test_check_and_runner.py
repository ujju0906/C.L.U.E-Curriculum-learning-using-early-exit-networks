import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import check_expectations_v3 as chk  # noqa: E402
from collect import FIELDS  # noqa: E402

from cifar10_early_exit.analysis import beats, holm, load_summary, paired  # noqa: E402

NOISE = [0.001, -0.002, 0.0, 0.002, -0.001]
BASE = [0.60, 0.66, 0.72, 0.75]


def write_summary(path, arms):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for arm, (accs, auc) in arms.items():
            for s in range(5):
                r = {k: "" for k in FIELDS}
                r.update(arm=arm, seed=s, regime="joint")
                for k in range(4):
                    r[f"acc_exit{k + 1}"] = accs[k] + NOISE[s] * (0.5 + 0.1 * k) + 0.0003 * ((s * (k + 3)) % 3)
                    r[f"ess_exit{k + 1}"] = 0.9
                r["auc"] = auc + NOISE[(s + 1) % 5] * 0.5
                w.writerow(r)


def scenario(h3_break=False):
    j_exit = list(BASE)
    if h3_break:
        j_exit[3] -= 0.01
    return {
        "J_shuffled": (BASE, 0.650),
        "J_global_f25": ([BASE[0] - 0.02] + BASE[1:], 0.650),
        "J_global_f50": ([BASE[0] - 0.005] + BASE[1:], 0.650),
        "J_exit_f25": (j_exit, 0.670),
        "J_exit_f50": (BASE, 0.660),
        "J_routing_f25": (BASE, 0.668),
        "F0_backbone": ([0.1, 0.1, 0.1, 0.76], 0.5),
        "F_shuffled": ([0.55, 0.62, 0.70, 0.76], 0.62),
        "F_global_f25": ([0.55, 0.62, 0.70, 0.76], 0.62),
    }


def test_holm_known():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_beats_requires_effect_and_ci():
    r = paired({0: 0.7, 1: 0.71, 2: 0.72}, {0: 0.69, 1: 0.70, 2: 0.71})
    assert r["mean_d"] == pytest.approx(0.01) and beats(r)
    r2 = paired({0: 0.701, 1: 0.711}, {0: 0.70, 1: 0.71})
    assert not beats(r2)  # 0.1 pt < 0.3 pt


def test_synthetic_summary_known_verdicts(tmp_path):
    p = tmp_path / "summary.csv"
    write_summary(p, scenario())
    v = chk.check(tmp_path, load_summary(p), skip_h0=True)
    assert v["S1"]["verdict"] == "PASS"
    assert v["S2"]["verdict"] == "PASS"
    assert v["H1a"]["verdict"] == "PASS"
    assert [r["lowers"] for r in v["H1a"]["per_exit"]] == [True, False, False, False]
    assert v["H1b"]["verdict"] == "PASS"
    assert v["H2a"]["verdict"] == "PASS"
    assert v["H2b"]["verdict"] == "FAIL"  # +0.2 pt AUC < 0.3 pt
    assert v["H3"]["verdict"] == "PASS"
    assert v["H4"]["i_worst_mean_delta_global"]["f25_more_negative"] is True
    assert v["H4"]["ii_auc_gain_exit"]["f25_larger"] is True
    v["H0"] = {"verdict": "PASS"}
    d = chk.decision(v)
    assert d.startswith("H0 PASS + H2a PASS + H3 PASS: GO") and "H2b FAIL" in d
    v["H0"] = {"verdict": "KILL"}
    assert chk.decision(v).startswith("H0 KILL")
    v["H0"] = {"verdict": "AMBIGUOUS"}
    assert chk.decision(v).startswith("H0 AMBIGUOUS")


def test_synthetic_h3_failure(tmp_path):
    p = tmp_path / "summary.csv"
    write_summary(p, scenario(h3_break=True))
    v = chk.check(tmp_path, load_summary(p), skip_h0=True)
    assert v["H3"]["verdict"] == "FAIL"
    v["H0"] = {"verdict": "PASS"}
    v["H2a"] = {"verdict": "FAIL"}
    assert chk.decision(v).startswith("H0 PASS + H1a PASS + H2a FAIL")


def test_incomplete_flags_insufficient(tmp_path):
    p = tmp_path / "summary.csv"
    write_summary(p, {"J_shuffled": (BASE, 0.65)})
    v = chk.check(tmp_path, load_summary(p), allow=True, skip_h0=True)
    assert v["H2a"]["verdict"] == chk.NA
    with pytest.raises(KeyError):
        chk.check(tmp_path, load_summary(p), allow=False, skip_h0=True)


def test_runner_skips_finished_and_reports_failure(tmp_path):
    fake = tmp_path / "fakepy.sh"
    marker = tmp_path / "ran.txt"
    fake.write_text(f'#!/bin/sh\necho "$4" >> {marker}\ncase "$4" in *fail*) exit 1;; esac\nexit 0\n')
    fake.chmod(0o755)
    done = tmp_path / "res/A/s0"
    done.mkdir(parents=True)
    (done / "eval.json").write_text("{}")
    tasks = tmp_path / "tasks.txt"
    tasks.write_text(f"A 0 cfg_done.yaml {done}\nB 0 cfg_todo.yaml {tmp_path}/res/B/s0\n")
    env = dict(os.environ, PY=str(fake), LOG_DIR=str(tmp_path / "logs"))
    r = subprocess.run(["bash", str(ROOT / "scripts/run_local.sh"), str(tasks), "2"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert marker.read_text().split() == ["cfg_todo.yaml"]
    assert "[skip] A s0" in r.stdout
    tasks.write_text(f"C 0 cfg_fail.yaml {tmp_path}/res/C/s0\n")
    r = subprocess.run(["bash", str(ROOT / "scripts/run_local.sh"), str(tasks), "1"], env=env, capture_output=True, text=True)
    assert r.returncode != 0
