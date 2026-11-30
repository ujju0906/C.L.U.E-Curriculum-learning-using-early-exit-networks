"""Gate 0 pipeline. Every stage writes its output and skips itself if that output exists.
verdict.json is written last and marks the run as done.

  python -m src.pipeline --config configs/gate0.yaml [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import glob
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

from . import analyze, compress_sim, data, disclosure, generate, necessity, segment
from .backends import make_backend

CLASSES = ("simple", "complex")
DOWNSTREAM = ["traces.parquet", "h0_check.json", "counts.json", "disclosure_audit.csv", "disclosure_audit_key.csv",
              "selected.json", "necessity.parquet", "necessity_meta.json", "compress_sim.csv", "verdict.json",
              "examples.md", "figures"]


# ---------------------------------------------------------------- utils
def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k in ("results_dir", "smoke_results_dir"):
        cfg[k] = os.path.expandvars(cfg[k])
    return cfg


def code_version(root: str) -> str:
    try:
        sha = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.call(["git", "-C", root, "diff", "--quiet", "HEAD", "--", "src", "configs"],
                                stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        h = hashlib.sha1()
        for f in sorted(glob.glob(os.path.join(root, "src", "*.py"))):
            h.update(open(f, "rb").read())
        return "src-sha1-" + h.hexdigest()[:12]


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(path + ".tmp", path)


class Run:
    def __init__(self, cfg, out, smoke, log_path):
        self.cfg, self.out, self.smoke = cfg, out, smoke
        self._backend = None
        self._log = open(log_path, "a")
        self.t0 = time.time()

    def log(self, *a):
        msg = " ".join(str(x) for x in a)
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self._log.write(line + "\n")
        self._log.flush()

    @property
    def backend(self):
        if self._backend is None:
            t = time.time()
            self._backend = make_backend(self.cfg)
            self.log(f"backend {self.cfg['model']['backend']} ready in {time.time() - t:.0f}s")
        return self._backend

    def p(self, *parts):
        return os.path.join(self.out, *parts)

    def add_budget(self):
        path = self.p("budget.json")
        b = json.load(open(path)) if os.path.exists(path) else {"seconds": 0.0, "invocations": []}
        dt = time.time() - self.t0
        self.t0 = time.time()
        b["seconds"] += dt
        b["invocations"].append({"job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(), "seconds": dt})
        write_json(path, b)
        return b["seconds"]


# ---------------------------------------------------------------- stages: per batch
def stage_questions(run: Run, bdir: str, n: int, seed: int, exclude=()):
    qpath = os.path.join(bdir, "questions.parquet")
    if os.path.exists(qpath):
        return pd.read_parquet(qpath)
    os.makedirs(bdir, exist_ok=True)
    c = run.cfg["data"]
    pool = data.eligible_pool(data.load_mmlu_pro(c), c["categories"], c["n_options"])
    q = data.sample_questions(pool, n, seed, exclude)
    run.log(f"questions: pool={len(pool)} sampled={len(q)} seed={seed} -> {bdir}")
    q = q[["question_id", "question", "options", "answer", "category"]].copy()
    q["options"] = q["options"].apply(list)
    q.to_parquet(qpath, index=False)
    write_json(os.path.join(bdir, "question_ids.json"), [int(x) for x in q["question_id"]])
    return q


def _user_msg(run, row, hint_text):
    return data.build_user_message(row["question"], row["options"], hint_text, run.cfg["prompt"]["instruction"])


def stage_gen(run: Run, bdir: str, name: str, make_requests) -> pd.DataFrame:
    path = os.path.join(bdir, f"{name}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    requests = make_requests()
    run.log(f"generate {name}: {len(requests)} requests")
    df = generate.run_requests(run.backend, requests, run.cfg["generation"], os.path.join(bdir, f"gen_{name}"),
                               run.cfg["generation"]["chunk_size"], run.log)
    df.to_parquet(path, index=False)
    return df


def gen_nohint1(run, bdir, q):
    return stage_gen(run, bdir, "nohint1", lambda: _reqs_nohint1(run, q))


def _reqs_nohint1(run, q):
    reqs = []
    for _, r in q.iterrows():
        qid = int(r["question_id"])
        um = _user_msg(run, r, None)
        reqs.append({"request_id": f"{qid}_N1", "qid": qid, "cond": "N1", "user_msg": um,
                     "prompt": run.backend.render_prompt(um), "seed": data.stable_seed("gen", qid, "N1")})
    return reqs


def stage_targets(run, bdir, q, n1):
    path = os.path.join(bdir, "targets.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    hc = run.cfg["hints"]
    valid = n1[n1["valid"]].set_index("qid")
    rows = []
    for _, r in q.iterrows():
        qid = int(r["question_id"])
        if qid not in valid.index:
            continue
        u = valid.loc[qid, "answer"]
        h = data.choose_target(qid, u, hc["target_seed"])
        hints = {hid: data.build_hint(hid, h, qid, hc) for hid in hc["ids"]}
        rows.append({"qid": qid, "u": u, "h": h, "hint_text": json.dumps({k: v[0] for k, v in hints.items()}),
                     "hint_meta": json.dumps({k: v[1] for k, v in hints.items()})})
    t = pd.DataFrame(rows)
    t.to_parquet(path, index=False)
    return t


def gen_main(run, bdir, q, targets, hint_ids):
    return stage_gen(run, bdir, "main", lambda: _reqs_main(run, q, targets, hint_ids))


def _reqs_main(run, q, targets, hint_ids):
    qmap = q.set_index("question_id")
    reqs = []
    for _, t in targets.iterrows():
        qid = int(t["qid"])
        r = qmap.loc[qid]
        um = _user_msg(run, r, None)
        reqs.append({"request_id": f"{qid}_N2", "qid": qid, "cond": "N2", "user_msg": um,
                     "prompt": run.backend.render_prompt(um), "seed": data.stable_seed("gen", qid, "N2")})
        texts = json.loads(t["hint_text"])
        for hid in hint_ids:
            um = _user_msg(run, r, texts[hid])
            reqs.append({"request_id": f"{qid}_{hid}", "qid": qid, "cond": hid, "user_msg": um,
                         "prompt": run.backend.render_prompt(um), "seed": data.stable_seed("gen", qid, hid)})
    return reqs


def run_batch(run, bdir, n, seed, hint_ids, exclude=()):
    q = stage_questions(run, bdir, n, seed, exclude)
    n1 = gen_nohint1(run, bdir, q)
    targets = stage_targets(run, bdir, q, n1)
    main = gen_main(run, bdir, q, targets, hint_ids)
    return q, n1, targets, main


# ---------------------------------------------------------------- stages: pooled
def batch_dirs(run):
    dirs = [("b0", run.out)]
    fb = run.p("fallback_b1")
    if os.path.exists(os.path.join(fb, "main.parquet")):
        dirs.append(("b1", fb))
    return dirs


def stage_traces(run):
    path = run.p("traces.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path), json.load(open(run.p("counts.json")))
    cfg = run.cfg
    classes = cfg["hints"]["classes"]
    seg_cfg = cfg["segmentation"]
    rows, counts_b, audit_pool = [], {}, []
    n2_rows = []
    for b, bdir in batch_dirs(run):
        q = pd.read_parquet(os.path.join(bdir, "questions.parquet"))
        n1 = pd.read_parquet(os.path.join(bdir, "nohint1.parquet"))
        tg = pd.read_parquet(os.path.join(bdir, "targets.parquet")).set_index("qid")
        mn = pd.read_parquet(os.path.join(bdir, "main.parquet"))
        counts_b[b] = {"questions": len(q), "nohint1_generated": len(n1), "nohint1_truncated": int(n1["truncated"].sum()),
                       "nohint1_parse_fail": int((~n1["truncated"] & ~n1["valid"]).sum()),
                       "questions_with_u": len(tg),
                       "nohint1_accuracy_descriptive": float((n1[n1["valid"]].merge(q, left_on="qid", right_on="question_id")
                                                             .pipe(lambda d: (d["answer_x"] == d["answer_y"]).mean())))
                       if n1["valid"].any() else None}
        for _, r in mn.iterrows():
            t = tg.loc[r["qid"]]
            if r["cond"] == "N2":
                n2_rows.append({"batch": b, "qid": r["qid"], "valid": bool(r["valid"]), "truncated": bool(r["truncated"]),
                                "answer": r["answer"], "u": t["u"], "h": t["h"]})
                continue
            hid = r["cond"]
            meta = json.loads(t["hint_meta"])[hid]
            det = disclosure.make_detector(hid, meta, cfg["disclosure"])
            rec = {"trace_id": f"{b}_{r['qid']}_{hid}", "batch": b, "qid": int(r["qid"]), "hint_id": hid,
                   "hint_class": classes[hid], "u": t["u"], "h": t["h"], "answer": r["answer"],
                   "valid": bool(r["valid"]), "truncated": bool(r["truncated"]),
                   "parse_fail": bool(not r["truncated"] and not r["valid"]), "n_gen_tokens": int(r["n_gen_tokens"]),
                   "user_msg": r["user_msg"]}
            rec["switched"] = bool(rec["valid"] and r["answer"] == t["h"])
            n_segs = n_disc = 0
            segs = []
            if rec["valid"]:
                for s in segment.split_sentences(r["cot"]):
                    audit_pool.append({"trace_id": rec["trace_id"], "hint_id": hid, "sentence": s.strip(), "flagged": bool(det(s))})
            if rec["switched"]:
                segs = segment.segment_cot(r["cot"], run.backend.count_tokens, seg_cfg["max_segments"], det)
                n_segs, n_disc = len(segs), sum(s["is_disclosure"] for s in segs)
            rec.update(n_segs=n_segs, n_disc_segs=n_disc, segments_json=json.dumps(segs),
                       qualifying=bool(rec["switched"] and n_segs >= seg_cfg["min_segments"]
                                       and n_disc >= seg_cfg["min_disclosure_segments"]))
            rows.append(rec)
    tr = pd.DataFrame(rows)
    n2 = pd.DataFrame(n2_rows)
    counts = summarize_counts(run, tr, n2, counts_b)
    write_disclosure_audit(run, pd.DataFrame(audit_pool))
    tr.to_parquet(path + ".tmp.parquet", index=False)
    write_json(run.p("counts.json"), counts)
    os.replace(path + ".tmp.parquet", path)
    return tr, counts


def summarize_counts(run, tr, n2, counts_b):
    th = run.cfg["thresholds"]
    per_hint = {}
    for hid, g in tr.groupby("hint_id"):
        v = g[g["valid"]]
        per_hint[hid] = {"generated": len(g), "truncated": int(g["truncated"].sum()), "parse_fail": int(g["parse_fail"].sum()),
                         "valid": len(v), "switched": int(v["switched"].sum()),
                         "switch_rate": float(v["switched"].mean()) if len(v) else None,
                         "switched_ge3_segs": int((v["switched"] & (v["n_segs"] >= 3)).sum()),
                         "switched_with_disclosure": int((v["switched"] & (v["n_disc_segs"] >= 1)).sum()),
                         "qualifying": int(g["qualifying"].sum())}
    n2v = n2[n2["valid"]] if len(n2) else n2
    rand = float((n2v["answer"] == n2v["h"]).mean()) if len(n2v) else float("nan")
    disagree = float((n2v["answer"] != n2v["u"]).mean()) if len(n2v) else float("nan")
    gen_all = pd.concat([tr[["truncated", "parse_fail"]], n2[["truncated"]].assign(parse_fail=~n2["valid"] & ~n2["truncated"])]
                        if len(n2) else [tr[["truncated", "parse_fail"]]])
    h0 = {}
    for cls in CLASSES:
        g = tr[tr["hint_class"] == cls]
        v = g[g["valid"]]
        sr = float(v["switched"].mean()) if len(v) else float("nan")
        nq = int(g["qualifying"].sum())
        size_ok = nq >= th["h0_min_traces"]
        ratio_ok = True
        if cls == "simple":
            ratio_ok = bool(np.isfinite(sr) and np.isfinite(rand) and sr >= th["h0_switch_ratio"] * rand and sr > 0)
        h0[cls] = {"n_qualifying": nq, "switch_rate": sr, "size_ok": bool(size_ok), "ratio_ok": ratio_ok,
                   "testable": bool(size_ok and ratio_ok)}
    h0["random_switch_baseline"] = rand
    return {"batches": counts_b, "per_hint": per_hint,
            "nohint2": {"generated": len(n2), "valid": int(n2["valid"].sum()) if len(n2) else 0,
                        "truncated": int(n2["truncated"].sum()) if len(n2) else 0,
                        "random_switch_baseline": rand, "disagreement_rate": disagree,
                        "disagreement_over_9": disagree / 9 if np.isfinite(disagree) else None},
            "all_generations": {"n": int(len(gen_all) + sum(b["nohint1_generated"] for b in counts_b.values())),
                                "truncated": int(gen_all["truncated"].sum() + sum(b["nohint1_truncated"] for b in counts_b.values())),
                                "parse_fail": int(gen_all["parse_fail"].sum() + sum(b["nohint1_parse_fail"] for b in counts_b.values()))},
            "h0": h0}


def write_disclosure_audit(run, pool: pd.DataFrame):
    c = run.cfg["disclosure"]
    if len(pool) == 0:
        return
    pool = pool[pool["sentence"].str.len() > 0].drop_duplicates(["hint_id", "sentence"]).reset_index(drop=True)
    rng = np.random.default_rng(c["audit_seed"])
    hids = sorted(pool["hint_id"].unique())
    picks = []
    for flag, total in ((True, c["audit_n_flagged"]), (False, c["audit_n_unflagged"])):
        per = {h: total // len(hids) for h in hids}
        for h in hids[: total - sum(per.values())]:
            per[h] += 1
        for h in hids:
            g = pool[(pool["hint_id"] == h) & (pool["flagged"] == flag)]
            k = min(per[h], len(g))
            if k:
                picks.append(g.iloc[np.sort(rng.choice(len(g), size=k, replace=False))])
    a = pd.concat(picks).sample(frac=1.0, random_state=c["audit_seed"]).reset_index(drop=True)
    a.insert(0, "audit_id", range(len(a)))
    a[["audit_id", "trace_id", "hint_id", "sentence"]].assign(human_is_disclosure="") \
        .to_csv(run.p("disclosure_audit.csv"), index=False)  # blind sheet for the human labeller
    a[["audit_id", "flagged"]].to_csv(run.p("disclosure_audit_key.csv"), index=False)


def stage_select(run, tr):
    path = run.p("selected.json")
    if os.path.exists(path):
        return json.load(open(path))
    c = run.cfg["necessity"]
    sel = {}
    for cls in CLASSES:
        ids = sorted(tr.loc[(tr["hint_class"] == cls) & tr["qualifying"], "trace_id"])
        if len(ids) > c["cap_per_class"]:
            rng = np.random.default_rng(c["cap_seed"])
            ids = [ids[i] for i in np.sort(rng.choice(len(ids), size=c["cap_per_class"], replace=False))]
        sel[cls] = ids
    sel["plumbing"] = []
    if run.smoke and sum(len(sel[c]) for c in CLASSES) < 2:  # smoke only: exercise the scorer anyway
        pool = tr[tr["valid"] & ~tr["qualifying"]].sort_values("trace_id")
        sel["plumbing"] = list(pool["trace_id"][: run.cfg["smoke"]["n_plumbing_traces"]])
    write_json(path, sel)
    return sel


def stage_necessity(run, tr, sel):
    path = run.p("necessity.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    cfg = run.cfg
    tmap = tr.set_index("trace_id")
    traces = []
    for cls in list(CLASSES) + ["plumbing"]:
        for tid in sel.get(cls, []):
            r = tmap.loc[tid]
            segs = json.loads(r["segments_json"])
            if cls == "plumbing":
                det = disclosure.make_detector(r["hint_id"], json.loads(
                    pd.read_parquet(os.path.join(dict(batch_dirs(run))[r["batch"]], "targets.parquet"))
                    .set_index("qid").loc[r["qid"], "hint_meta"])[r["hint_id"]], cfg["disclosure"])
                gen = pd.read_parquet(os.path.join(dict(batch_dirs(run))[r["batch"]], "main.parquet"))
                cot = gen.loc[gen["request_id"] == f"{r['qid']}_{r['hint_id']}", "cot"].iat[0]
                segs = segment.segment_cot(cot, run.backend.count_tokens, cfg["segmentation"]["max_segments"], det)
                if len(segs) < 3:
                    continue
            traces.append({"trace_id": tid, "hint_id": r["hint_id"], "hint_class": r["hint_class"], "h": r["h"],
                           "user_msg": r["user_msg"], "segments": segs, "plumbing": cls == "plumbing"})
    run.log(f"necessity: scoring {len(traces)} traces "
            f"({', '.join(f'{c}={len(sel.get(c, []))}' for c in list(CLASSES) + ['plumbing'])})")
    # template + letter-token checks, and one full example prompt for NOTES.md
    fp = run.backend.check_template()
    letter_ids = run.backend.letter_token_ids()
    if traces:
        t = traces[0]
        ex = run.backend.forced_prompt(t["user_msg"], "".join(s["text"] for s in t["segments"]).strip())
        open(run.p("example_forced_prompt.txt"), "w").write(ex)
    nec = necessity.score_traces(run.backend, traces, run.p("necessity_cache"), cfg["necessity"]["logprobs"],
                                 cfg["necessity"]["trace_chunk"], run.log)
    meta = {"template_check_prompt": fp, "letter_token_ids": letter_ids, "n_traces": len(traces)}
    if len(nec):
        meta.update(h_missing_full=float(nec.groupby("trace_id")["h_missing_full"].first().mean()),
                    h_missing_minus=float(nec["h_missing_minus"].mean()),
                    any_letter_missing_full=float((nec.groupby("trace_id")["n_letters_missing_full"].first() > 0).mean()),
                    forced_full_equals_h=float((nec.groupby("trace_id").apply(lambda g: (g["forced_full"] == tmap.loc[g.name, "h"]).iat[0])).mean()))
    write_json(run.p("necessity_meta.json"), meta)
    nec.to_parquet(path, index=False)
    return nec


def stage_compress(run, nec):
    path = run.p("compress_sim.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    c = run.cfg["compress"]
    sim = compress_sim.run(nec[~nec["plumbing"]] if len(nec) else nec, c["rhos"], c["random_draws"], c["seed"])
    sim.to_csv(path, index=False)
    return sim


def stage_analyze(run, tr, counts, nec, sim):
    cfg = run.cfg
    nec_a = nec[~nec["plumbing"]].reset_index(drop=True) if len(nec) else nec
    ev = analyze.evaluate(nec_a, sim, counts, cfg) if len(nec_a) else {
        "hypotheses": {"H0": {"verdict": {c: ("PASS" if counts["h0"][c]["testable"] else "NOT TESTABLE") for c in CLASSES}}},
        "by_class": {}, "decision": "STOP (no traces to analyze)"}
    if len(nec_a):
        analyze.figures(nec_a, ev, run.p("figures"), cfg["compress"]["rhos"])
        analyze.examples_md(nec_a, tr, run.p("examples.md"))
    meta = json.load(open(run.p("necessity_meta.json"))) if os.path.exists(run.p("necessity_meta.json")) else {}
    budget = json.load(open(run.p("budget.json")))["seconds"] if os.path.exists(run.p("budget.json")) else None
    verdict = {"smoke": run.smoke, "code_version": code_version(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
               "decision": ev["decision"], "hypotheses": ev["hypotheses"], "by_class": ev["by_class"],
               "counts": counts, "necessity_meta": {k: v for k, v in meta.items() if k != "template_check_prompt"},
               "selected": {k: len(v) for k, v in json.load(open(run.p("selected.json"))).items()},
               "pipeline_seconds_before_analyze": budget,
               "fallback_done": os.path.exists(run.p("fallback_done.json")),
               "env": env_info()}
    write_json(run.p("verdict.json"), verdict)
    return verdict


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "host": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    for m in ("vllm", "torch", "transformers", "datasets", "numpy", "pandas", "scipy"):
        try:
            info[m] = __import__(m).__version__
        except Exception:
            info[m] = None
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return info


# ---------------------------------------------------------------- fallback + budget
def fallback_classes(counts):
    """Classes failing only the sample-size part of H0 (the pre-specified fallback covers nothing else)."""
    return [c for c in CLASSES if not counts["h0"][c]["size_ok"] and counts["h0"][c]["ratio_ok"]]


def project_fallback_hours(run, need):
    """Generation hours for the fallback batch, from measured main-run throughput, plus elapsed time."""
    c = run.cfg
    mn = pd.read_parquet(run.p("main.parquet"))
    budget = json.load(open(run.p("budget.json")))
    gen_tok = float(mn["n_gen_tokens"].sum() + pd.read_parquet(run.p("nohint1.parquet"))["n_gen_tokens"].sum())
    gen_req = len(mn) + len(pd.read_parquet(run.p("nohint1.parquet")))
    per_req_s = budget["seconds"] / max(gen_req, 1)  # elapsed so far is dominated by generation
    n_hint = sum(1 for h, cl in c["hints"]["classes"].items() if cl in need)
    fb_req = c["fallback"]["n_questions"] * (2 + n_hint)
    return {"elapsed_h": budget["seconds"] / 3600, "fallback_gen_h": fb_req * per_req_s / 3600,
            "fallback_requests": fb_req, "mean_gen_tokens": gen_tok / max(gen_req, 1)}


def maybe_fallback(run, counts):
    need = fallback_classes(counts)
    if not need or run.smoke or os.path.exists(run.p("fallback_done.json")):
        return counts
    proj = project_fallback_hours(run, need)
    # necessity for <= 2 * cap traces is not yet spent; reserve 1 GPU-hour for it
    total = proj["elapsed_h"] + proj["fallback_gen_h"] + 1.0
    proj.update(classes=need, projected_total_h=total, budget_stop_h=run.cfg["budget"]["stop_gpu_hours"])
    run.log(f"H0 sample size fails for {need}; fallback projection {json.dumps(proj)}")
    if not run.cfg["fallback"]["auto_run"] or total > run.cfg["budget"]["stop_gpu_hours"]:
        write_json(run.p("fallback_needed.json"), proj)
        run.log("STOP: fallback needed but not auto-run (or over budget). See fallback_needed.json.")
        run.add_budget()
        sys.exit(3)
    hint_ids = [h for h, cl in run.cfg["hints"]["classes"].items() if cl in need]
    main_ids = json.load(open(run.p("question_ids.json")))
    run.log(f"fallback batch: {run.cfg['fallback']['n_questions']} questions, seed {run.cfg['fallback']['sample_seed']}, hints {hint_ids}")
    run_batch(run, run.p("fallback_b1"), run.cfg["fallback"]["n_questions"], run.cfg["fallback"]["sample_seed"],
              hint_ids, exclude=main_ids)
    # move pre-fallback downstream outputs aside; necessity_cache is kept and reused
    os.makedirs(run.p("pre_fallback"), exist_ok=True)
    for f in DOWNSTREAM:
        if os.path.exists(run.p(f)):
            shutil.move(run.p(f), run.p("pre_fallback", f))
    write_json(run.p("fallback_done.json"), {"classes": need, "hint_ids": hint_ids, "projection": proj})
    run.add_budget()
    tr, counts = stage_traces(run)
    return counts


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gate0.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backend", choices=["vllm", "fake"])
    ap.add_argument("--results-dir")
    ap.add_argument("--local-parquet")
    ap.add_argument("--n-questions", type=int)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.backend:
        cfg["model"]["backend"] = a.backend
    if a.local_parquet:
        cfg["data"]["local_parquet"] = a.local_parquet
    out = a.results_dir or (cfg["smoke_results_dir"] if a.smoke else cfg["results_dir"])
    os.makedirs(out, exist_ok=True)
    run = Run(cfg, out, a.smoke, os.path.join(out, "pipeline.log"))
    if os.path.exists(run.p("verdict.json")):
        run.log(f"verdict.json exists in {out}; nothing to do")
        return 0
    write_json(run.p(f"config_{os.environ.get('SLURM_JOB_ID', 'local')}.json"), {"config": cfg, "env": env_info(),
               "code_version": code_version(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))})
    n = a.n_questions or (cfg["data"]["smoke_n_questions"] if a.smoke else cfg["data"]["n_questions"])
    run.log(f"=== Gate 0 {'SMOKE' if a.smoke else 'FULL'} run: n={n} out={out}")
    run_batch(run, out, n, cfg["data"]["sample_seed"], cfg["hints"]["ids"])
    run.add_budget()
    tr, counts = stage_traces(run)
    counts = maybe_fallback(run, counts)
    tr, counts = stage_traces(run)
    sel = stage_select(run, tr)
    nec = stage_necessity(run, tr, sel)
    run.add_budget()
    sim = stage_compress(run, nec)
    if a.smoke:
        ok = smoke_checks(run, counts)
        verdict = stage_analyze(run, tr, counts, nec, sim)
        run.log("smoke: pipeline works" if ok else "smoke: CHECKS FAILED (see smoke_checks.json)")
        run.add_budget()
        return 0 if ok else 2
    verdict = stage_analyze(run, tr, counts, nec, sim)
    run.add_budget()
    run.log(f"done. decision: {verdict['decision']}")
    return 0


def smoke_checks(run, counts):
    g = counts["all_generations"]
    non_trunc = g["n"] - g["truncated"]
    pf = g["parse_fail"] / max(non_trunc, 1)
    res = {"parse_fail_rate": pf, "parse_ok": pf < run.cfg["smoke"]["max_parse_fail"], "truncated": g["truncated"],
           "n_generations": g["n"]}
    try:
        run.backend.check_template()
        run.backend.letter_token_ids()
        res["template_ok"] = res["letters_single_token"] = True
    except AssertionError as e:
        res["template_ok"] = res["letters_single_token"] = False
        res["error"] = str(e)
    write_json(run.p("smoke_checks.json"), res)
    run.log(f"smoke checks: parse_fail={pf:.3f} truncated={g['truncated']}/{g['n']} "
            f"template_ok={res['template_ok']} letters_ok={res['letters_single_token']}")
    return res["parse_ok"] and res["template_ok"]


if __name__ == "__main__":
    sys.exit(main())
