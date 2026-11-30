"""Check the pre-registered v2 expectations (EXPECTATIONS.md) against collected results. Prints a PASS/FAIL table.

    python scripts/check_expectations.py results/c100/e40 results/c100/e15
"""
import math
import sys

import pandas as pd

A05, A00, SH, UR = "adaptive_floor_0.5", "adaptive_floor_0.0", "shuffled", "uniform_replacement"


def stats(df, arm, col):
    v = df[df.arm == arm][col]
    return v.mean(), (v.std() if len(v) > 1 else float("nan")), len(v)


def beats(df, a, b, col):
    ma, sa, _ = stats(df, a, col)
    mb, sb, _ = stats(df, b, col)
    pooled = math.sqrt((sa ** 2 + sb ** 2) / 2)
    return ma - mb > pooled, ma - mb, pooled


def main(r40, r15):
    s40 = pd.read_csv(f"{r40}/summary.csv")
    s15 = pd.read_csv(f"{r15}/summary.csv")
    w40 = pd.read_csv(f"{r40}/sweep.csv")
    out = []

    def add(eid, ok, detail, pred):
        out.append((eid, "PASS" if ok else "FAIL", detail, pred))

    m, sd, n = stats(s40, SH, "exit4_acc")
    add("E1 sanity", 0.72 <= m <= 0.79, f"shuffled e40 final acc {m:.4f} ± {sd:.4f} (n={n}); need [0.72, 0.79]", "pass")

    ok, det = True, []
    for arm in sorted(s40.arm.unique()):
        e = [s40[s40.arm == arm][f"exit{k}_acc"].mean() for k in range(1, 5)]
        mono = all(e[k + 1] >= e[k] - 0.003 for k in range(3))
        ok &= mono and 0.35 <= e[0] <= 0.65
        det.append(f"{arm}: " + "/".join(f"{x:.3f}" for x in e))
    add("E2 exits", ok, "; ".join(det), "pass")

    ok, det = True, []
    for arm in (A05, A00):
        lo, hi = s40[s40.arm == arm].frac_depth_lt_1_5.mean(), s40[s40.arm == arm].frac_depth_ge_3_5.mean()
        ok &= lo <= 0.70 and hi >= 0.05
        det.append(f"{arm}: depth<1.5 {lo:.3f}, depth≥3.5 {hi:.3f}")
    add("E3 signal", ok, "; ".join(det) + " (need ≤0.70, ≥0.05)", "pass")

    e05, e00 = s40[s40.arm == A05].min_ess_frac.mean(), s40[s40.arm == A00].min_ess_frac.mean()
    add("E4 sampler", 0.80 <= e05 <= 0.99 and 0.45 <= e00 <= 0.95 and e00 < e05,
        f"min ESS/N floor0.5 {e05:.3f} [0.80,0.99]; floor0.0 {e00:.3f} [0.45,0.95]", "pass")

    u = s40[s40.arm == UR].mean_unique_frac.mean()
    mu, mshv = stats(s40, UR, "exit4_acc")[0], stats(s40, SH, "exit4_acc")[0]
    add("E5 replacement", 0.62 <= u <= 0.64 and mu <= mshv,
        f"unique/epoch {u:.3f}; acc uniform_repl {mu:.4f} vs shuffled {mshv:.4f}", "pass")

    for eid, df, col, pred in (("H1 adaptive>random e40", s40, "exit4_acc", "not supported"),
                               ("H1b adaptive>random e15", s15, "exit4_acc", "not supported"),
                               ("H1-ee θ=0.9 e40", s40, "acc_th0_9", "not supported")):
        b1, d1, p1 = beats(df, A05, SH, col)
        b2, d2, p2 = beats(df, A05, UR, col)
        add(eid, b1 and b2, f"Δ vs shuffled {d1:+.4f} (1 SD {p1:.4f}); Δ vs uniform_repl {d2:+.4f} (1 SD {p2:.4f})", pred)

    m0, m5 = stats(s40, A00, "exit4_acc")[0], stats(s40, A05, "exit4_acc")[0]
    add("H2 floor matters", m0 <= m5, f"floor0.0 {m0:.4f} vs floor0.5 {m5:.4f}", "supported")

    g15 = stats(s15, A05, "exit4_acc")[0] - stats(s15, SH, "exit4_acc")[0]
    g40 = stats(s40, A05, "exit4_acc")[0] - stats(s40, SH, "exit4_acc")[0]
    add("H3 budget", g15 > g40, f"gap e15 {g15:+.4f} vs gap e40 {g40:+.4f}", "coin flip")

    g = w40[w40.arm == SH].groupby("theta")[["acc", "macs_frac_of_plain"]].mean()
    full = g.loc[g.index.max(), "acc"]
    okr = g[(g.acc >= full - 0.01) & (g.macs_frac_of_plain <= 0.75)]
    best = okr.macs_frac_of_plain.min() if len(okr) else float("nan")
    add("E6 early exit", len(okr) > 0, f"full {full:.4f}; cheapest θ within 1 pt uses {best:.3f} of MACs (need ≤0.75)", "pass")

    n_runs = len(s40) + len(s15)
    t40 = s40.train_time_s.max() / 60
    gpu_h = (s40.train_time_s.sum() + s15.train_time_s.sum()) / 3600
    add("E7 logistics", n_runs == 24 and t40 <= 15 and gpu_h <= 4,
        f"{n_runs}/24 runs; slowest e40 train {t40:.1f} min; train GPU-h {gpu_h:.2f}", "pass")

    w = max(len(o[0]) for o in out)
    for eid, v, det, pred in out:
        print(f"{eid:<{w}}  {v}  (predicted: {pred})  {det}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
