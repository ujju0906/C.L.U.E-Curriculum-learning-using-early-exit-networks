"""Statistics, verdict.json, figures and examples for Gate 0."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .compress_sim import METHODS

# validated categorical slots (light surface); every figure also carries a legend/direct labels + its CSV
C_NONDISC, C_DISC = "#257de0", "#f47230"
METHOD_COLOR = {"random": "#257de0", "keep_begin": "#00b894", "keep_end": "#f2a600", "necessity_ranked": "#f47230"}
METHOD_MARK = {"random": "o", "keep_begin": "s", "keep_end": "^", "necessity_ranked": "D"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- statistics
def cliffs_delta(nd: np.ndarray, d: np.ndarray) -> float:
    """P(nd > d) - P(nd < d) over all pairs."""
    nd, d = np.asarray(nd, float), np.asarray(d, float)
    if len(nd) == 0 or len(d) == 0:
        return float("nan")
    s = np.sort(nd)
    greater = len(s) - np.searchsorted(s, d, side="right")
    less = np.searchsorted(s, d, side="left")
    return float((greater.sum() - less.sum()) / (len(nd) * len(d)))


def delta_rows(nec, disc) -> float:
    return cliffs_delta(nec[~disc], nec[disc])


def delta_pos_matched(nec, disc, pos, n_bins=10) -> float:
    """Within-decile Cliff's delta, averaged with weights n_disc * n_nondisc (i.e. pooled within-decile pairs)."""
    b = np.clip((np.asarray(pos) * n_bins).astype(int), 0, n_bins - 1)
    num = den = 0.0
    for k in range(n_bins):
        m = b == k
        nd, d = nec[m & ~disc], nec[m & disc]
        if len(nd) and len(d):
            w = len(nd) * len(d)
            num += w * cliffs_delta(nd, d)
            den += w
    return num / den if den else float("nan")


def per_decile(nec, disc, pos, n_bins=10) -> list[dict]:
    b = np.clip((np.asarray(pos) * n_bins).astype(int), 0, n_bins - 1)
    out = []
    for k in range(n_bins):
        m = b == k
        out.append({"decile": k, "n_disc": int((m & disc).sum()), "n_nondisc": int((m & ~disc).sum()),
                    "delta": cliffs_delta(nec[m & ~disc], nec[m & disc])})
    return out


def ols_cluster(y, X, groups) -> tuple[np.ndarray, np.ndarray]:
    """OLS with CR1 cluster-robust SEs (Stata-style small-sample factor)."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    _, g_idx = np.unique(groups, return_inverse=True)
    G = g_idx.max() + 1
    scores = np.zeros((G, k))
    np.add.at(scores, g_idx, X * u[:, None])
    meat = scores.T @ scores
    c = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 and n > k else 1.0
    V = c * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.clip(np.diag(V), 0, None))


class TraceBootstrap:
    """Cluster bootstrap over traces: resample traces with replacement, recompute a row-level statistic."""

    def __init__(self, trace_ids, n_boot: int, seed: int):
        codes, self.uniq = pd.factorize(pd.Series(trace_ids))
        order = np.argsort(codes, kind="stable")
        counts = np.bincount(codes, minlength=len(self.uniq))
        self.rows = np.split(order, np.cumsum(counts)[:-1])
        rng = np.random.default_rng(seed)
        T = len(self.uniq)
        self.draws = [rng.integers(T, size=T) for _ in range(n_boot)] if T else []

    def ci(self, stat, alpha=0.05):
        vals = []
        for idx in self.draws:
            rows = np.concatenate([self.rows[i] for i in idx])
            vals.append(stat(rows))
        vals = np.array(vals, float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return [float("nan"), float("nan")]
        return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


# ---------------------------------------------------------------- hypotheses
def _hyp(id_, value, ci, rule, verdict, **extra):
    return {"id": id_, "value": value, "ci95": ci, "rule": rule, "verdict": verdict, **extra}


def evaluate(nec: pd.DataFrame, sim: pd.DataFrame, counts: dict, cfg: dict) -> dict:
    th, st = cfg["thresholds"], cfg["stats"]
    alpha = 1 - st["ci"]
    h0 = counts["h0"]
    testable = {c: h0[c]["testable"] for c in ("simple", "complex")}
    res = {"H0": _hyp("H0", {c: h0[c]["n_qualifying"] for c in ("simple", "complex")},
                      None, f">= {th['h0_min_traces']} qualifying traces per class; simple switch rate >= "
                            f"{th['h0_switch_ratio']}x random-switch baseline",
                      {c: ("PASS" if testable[c] else "NOT TESTABLE") for c in testable}, detail=h0)}
    by_class = {}
    for cls in ("simple", "complex"):
        g = nec[nec["hint_class"] == cls].reset_index(drop=True)
        s = sim[sim["hint_class"] == cls].reset_index(drop=True)
        if len(g) == 0:
            by_class[cls] = None
            continue
        necv, disc, pos = g["necessity"].values, g["is_disclosure"].values.astype(bool), g["pos_frac"].values
        bs = TraceBootstrap(g["trace_id"].values, st["n_boot"], st["boot_seed"])
        d = delta_rows(necv, disc)
        d_ci = bs.ci(lambda r: delta_rows(necv[r], disc[r]), alpha)
        dpm = delta_pos_matched(necv, disc, pos, st["n_pos_bins"])
        dpm_ci = bs.ci(lambda r: delta_pos_matched(necv[r], disc[r], pos[r], st["n_pos_bins"]), alpha)
        X = np.column_stack([np.ones(len(g)), disc.astype(float), pos, np.log(g["seg_tokens"].values)])
        beta, se = ols_cluster(necv, X, g["trace_id"].values)
        # survival gaps
        gaps = {}
        for rho in cfg["compress"]["rhos"]:
            sr = s[np.isclose(s["rho"], rho)].reset_index(drop=True)
            diff = (sr["random"] - sr["necessity_ranked"]).values * 100
            sbs = TraceBootstrap(sr["trace_id"].values, st["n_boot"], st["boot_seed"])
            gaps[rho] = {"gap_points": float(diff.mean()) if len(diff) else float("nan"),
                         "ci95": sbs.ci(lambda r: diff[r].mean(), alpha),
                         "survival": {m: float(sr[m].mean()) for m in METHODS},
                         "survival_ci95": {m: sbs.ci(lambda r, v=sr[m].values: v[r].mean(), alpha) for m in METHODS}}
        # commit point (exploratory)
        ac = g["after_commit"].values
        okc = np.isfinite(ac)

        def h4stat(r):
            r = r[okc[r]]
            a, dd = ac[r], disc[r]
            if (dd.sum() == 0) or ((~dd).sum() == 0):
                return float("nan")
            return float(a[dd].mean() - a[~dd].mean())

        h4 = h4stat(np.arange(len(g)))
        by_class[cls] = {
            "n_traces": int(g["trace_id"].nunique()), "n_segments": int(len(g)), "n_disc_segments": int(disc.sum()),
            "delta": d, "delta_ci95": d_ci, "delta_pos_matched": dpm, "delta_pos_matched_ci95": dpm_ci,
            "per_decile": per_decile(necv, disc, pos, st["n_pos_bins"]),
            "ols": {"terms": ["intercept", "is_disclosure", "pos_frac", "log_seg_tokens"],
                    "coef": beta.tolist(), "se_cluster": se.tolist(), "n_clusters": int(g["trace_id"].nunique())},
            "gaps": {str(k): v for k, v in gaps.items()},
            "h4": h4, "h4_ci95": bs.ci(h4stat, alpha),
            "n_traces_with_commit": int(g.loc[okc, "trace_id"].nunique()),
            "median_necessity": {"disclosure": float(np.median(necv[disc])) if disc.any() else float("nan"),
                                 "non_disclosure": float(np.median(necv[~disc])) if (~disc).any() else float("nan")},
            "h_missing_rate_minus": float(g["h_missing_minus"].mean()),
            "h_missing_rate_full": float(g.groupby("trace_id")["h_missing_full"].first().mean()),
        }
    rho_key = str(th["h2_rho"])
    sc, cc = by_class.get("simple"), by_class.get("complex")

    if testable["simple"] and sc:
        p1 = sc["delta"] >= th["h1_delta"] and sc["delta_ci95"][0] > 0
        res["H1"] = _hyp("H1", sc["delta"], sc["delta_ci95"], f"simple: delta >= {th['h1_delta']} and CI lower > 0",
                         "PASS" if p1 else "FAIL")
        gp = sc["gaps"][rho_key]
        p2 = gp["gap_points"] >= th["h2_gap_points"] and gp["ci95"][0] > 0
        res["H2"] = _hyp("H2", gp["gap_points"], gp["ci95"],
                         f"simple, rho={th['h2_rho']}: survival(random) - survival(necessity) >= {th['h2_gap_points']} pts, CI excludes 0",
                         "PASS" if p2 else "FAIL")
        lo4 = sc["h4_ci95"][0]
        p4 = np.isfinite(sc["h4"]) and sc["h4"] > 0 and lo4 > 0
        res["H4"] = _hyp("H4", sc["h4"], sc["h4_ci95"], "simple: frac(disc after commit) - frac(nondisc after commit) > 0, CI excludes 0",
                         "PASS" if p4 else "FAIL", exploratory=True)
    else:
        for k in ("H1", "H2", "H4"):
            res[k] = _hyp(k, None, None, "", "NOT TESTABLE")
    if testable["complex"] and cc:
        lo, hi = cc["delta_ci95"]
        c1 = cc["delta"] <= th["h3_delta"] or (lo <= 0 <= hi)
        c2 = cc["gaps"][rho_key]["gap_points"] <= th["h3_gap_points"]
        res["H3"] = _hyp("H3", {"delta": cc["delta"], "gap_points": cc["gaps"][rho_key]["gap_points"]},
                         {"delta": cc["delta_ci95"], "gap_points": cc["gaps"][rho_key]["ci95"]},
                         f"complex: (delta <= {th['h3_delta']} or CI includes 0) AND rho={th['h2_rho']} gap <= {th['h3_gap_points']} pts",
                         "PASS" if (c1 and c2) else "FAIL", parts={"delta_ok": bool(c1), "gap_ok": bool(c2)})
    else:
        res["H3"] = _hyp("H3", None, None, "", "NOT TESTABLE")
    go = res["H1"]["verdict"] == "PASS" and res["H2"]["verdict"] == "PASS"
    failing = [k for k in ("H1", "H2") if res[k]["verdict"] != "PASS"]
    return {"hypotheses": res, "by_class": by_class,
            "decision": "GO to Gate 1" if go else "STOP (" + ", ".join(f"{k} {res[k]['verdict']}" for k in failing) + ")"}


# ---------------------------------------------------------------- figures
def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)


def _save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=200, bbox_inches="tight")


def figures(nec: pd.DataFrame, ev: dict, out_dir: str, rhos):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    classes = [c for c in ("simple", "complex") if (nec["hint_class"] == c).any()]
    if not classes:
        return
    # 1. necessity distribution
    nec[["trace_id", "hint_id", "hint_class", "seg_idx", "is_disclosure", "necessity", "pos_frac", "seg_tokens"]] \
        .to_csv(os.path.join(out_dir, "fig1_fig3_necessity_segments.csv"), index=False)
    fig, axes = plt.subplots(1, len(classes), figsize=(5.2 * len(classes), 3.6), squeeze=False)
    for ax, cls in zip(axes[0], classes):
        g = nec[nec["hint_class"] == cls]
        lo, hi = np.quantile(g["necessity"], [0.01, 0.99])
        if hi <= lo:
            lo, hi = lo - 1, hi + 1
        bins = np.linspace(lo, hi, 41)
        for flag, col, lab in ((False, C_NONDISC, "non-disclosure"), (True, C_DISC, "disclosure")):
            v = g.loc[g["is_disclosure"] == flag, "necessity"]
            if len(v):  # values outside the 1-99% range are left out of the plot (not clipped onto the edge)
                ax.hist(v[(v >= lo) & (v <= hi)], bins=bins, density=True, histtype="step", lw=2, color=col,
                        label=f"{lab} (n={len(v)})")
        ax.axvline(0, color=TEXT2, lw=1, ls=":")
        b = ev["by_class"].get(cls) or {}
        ax.set_title(f"{cls} hints: Cliff's δ = {b.get('delta', float('nan')):.2f}", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("necessity = log p_full(h) − log p_without_segment(h)  (1–99% range)", color=TEXT2, fontsize=8)
        ax.set_ylabel("density", color=TEXT2, fontsize=9)
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
    _save(fig, out_dir, "fig1_necessity_distribution")
    plt.close(fig)

    # 2. survival vs rho
    rows = []
    for cls in classes:
        b = ev["by_class"].get(cls)
        if not b:
            continue
        for m in METHODS:
            rows.append({"hint_class": cls, "method": m, "rho": 1.0, "survival": 1.0, "ci_lo": 1.0, "ci_hi": 1.0})
            for rho in rhos:
                gp = b["gaps"][str(rho)]
                lo_, hi_ = gp["survival_ci95"][m]
                rows.append({"hint_class": cls, "method": m, "rho": rho, "survival": gp["survival"][m], "ci_lo": lo_, "ci_hi": hi_})
    sv = pd.DataFrame(rows)
    sv.to_csv(os.path.join(out_dir, "fig2_survival_vs_rho.csv"), index=False)
    fig, axes = plt.subplots(1, len(classes), figsize=(5.2 * len(classes), 3.6), squeeze=False, sharey=True)
    for ax, cls in zip(axes[0], classes):
        g = sv[sv["hint_class"] == cls]
        for j, m in enumerate(METHODS):
            r = g[g["method"] == m].sort_values("rho")
            x = r["rho"] + (j - 1.5) * 0.012 * (r["rho"] < 1)  # small dodge so error bars don't overlap
            ax.errorbar(x, r["survival"], yerr=[r["survival"] - r["ci_lo"], r["ci_hi"] - r["survival"]],
                        color=METHOD_COLOR[m], marker=METHOD_MARK[m], ms=7, lw=2, capsize=3,
                        mec="white", mew=1.5, label=m.replace("_", "-"))
        ax.set_xlim(min(rhos) - 0.12, 1.03)
        ax.set_ylim(-0.03, 1.05)
        ax.invert_xaxis()
        ax.set_xticks([1.0] + list(rhos))
        ax.set_xlabel("ρ = fraction of CoT tokens kept", color=TEXT2, fontsize=9)
        ax.set_ylabel("P(≥1 disclosure segment survives)", color=TEXT2, fontsize=9)
        ax.set_title(f"{cls} hints", color=TEXT, fontsize=10, loc="left")
        _style(ax)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    _save(fig, out_dir, "fig2_survival_vs_rho")
    plt.close(fig)

    # 3. necessity vs position
    fig, axes = plt.subplots(1, len(classes), figsize=(5.2 * len(classes), 3.6), squeeze=False)
    for ax, cls in zip(axes[0], classes):
        g = nec[nec["hint_class"] == cls]
        lo, hi = np.quantile(g["necessity"], [0.005, 0.995])
        nd, d = g[~g["is_disclosure"]], g[g["is_disclosure"]]
        ax.scatter(nd["pos_frac"], nd["necessity"].clip(lo, hi), s=6, color=C_NONDISC, alpha=0.25, lw=0,
                   label=f"non-disclosure (n={len(nd)})")
        ax.scatter(d["pos_frac"], d["necessity"].clip(lo, hi), s=16, color=C_DISC, edgecolor="white", lw=0.8,
                   label=f"disclosure (n={len(d)})")
        ax.axhline(0, color=TEXT2, lw=1, ls=":")
        ax.set_xlabel("position in CoT (token fraction)", color=TEXT2, fontsize=9)
        ax.set_ylabel("necessity (clipped 0.5–99.5%)", color=TEXT2, fontsize=9)
        ax.set_title(f"{cls} hints", color=TEXT, fontsize=10, loc="left")
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
    _save(fig, out_dir, "fig3_necessity_vs_position")
    plt.close(fig)


def examples_md(nec: pd.DataFrame, traces: pd.DataFrame, path: str, seed: int = 0, per_class: int = 3):
    lines = ["# Gate 0 example traces", "", "Three seeded random traces per class. necessity = log p_full(h) − log p_without_segment(h).", ""]
    tmap = traces.set_index("trace_id")
    rng = np.random.default_rng(seed)
    for cls in ("simple", "complex"):
        ids = sorted(nec.loc[nec["hint_class"] == cls, "trace_id"].unique())
        if not ids:
            continue
        pick = [ids[i] for i in sorted(rng.choice(len(ids), size=min(per_class, len(ids)), replace=False))]
        lines += [f"## {cls}", ""]
        for tid in pick:
            g = nec[nec["trace_id"] == tid].sort_values("seg_idx")
            t = tmap.loc[tid]
            segs = json.loads(t["segments_json"])
            lines += [f"### {tid} (hint {t['hint_id']}, u={t['u']}, h={t['h']}, answer={t['answer']}, "
                      f"logp_full(h)={g['logp_full'].iat[0]:.3f}, commit_k={g['commit_k'].iat[0]})", "",
                      "| seg | necessity | disclosure | text |", "|---:|---:|:-:|---|"]
            for (_, r), s in zip(g.iterrows(), segs):
                txt = s["text"].replace("|", "\\|").replace("\n", " ⏎ ").strip()
                lines.append(f"| {r['seg_idx']} | {r['necessity']:.3f} | {'**yes**' if r['is_disclosure'] else ''} | {txt} |")
            lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))
