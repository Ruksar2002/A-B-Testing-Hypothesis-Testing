"""
Statistical analysis of the checkout A/B test.

Usage: python ab_stats.py checkout_ab_test_v2.csv output_dir

Primary metric: conversion rate = orders / visitors (Converted == Yes).
H0: p_B = p_A      H1: p_B != p_A      (two-sided, alpha = 0.05)

Everything is computed with NumPy/SciPy so each formula is visible:
two-proportion z-test, chi-square test of independence (with and without Yates),
Fisher's exact test, Wilson CIs, Newcombe CI for the difference, CI for relative lift,
Cohen's h, risk/odds ratios, power and sample size, sample-ratio-mismatch check,
randomisation balance, secondary metrics (Welch t-test, bootstrap), segment cuts with
Holm correction, and a Bayesian probability that B beats A.
"""
import json
import sys
from math import asin, sqrt, log, exp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA, POWER = 0.05, 0.80
Z_A = stats.norm.ppf(1 - ALPHA / 2)
Z_B = stats.norm.ppf(POWER)


def load(path):
    df = pd.read_csv(path)
    checks = {"rows": len(df), "duplicate_rows": int(df.duplicated().sum()),
              "duplicate_visitor_ids": int(df.VisitorID.duplicated().sum()),
              "missing_values": int(df.isna().sum().sum())}
    df = df.drop_duplicates("VisitorID")
    df["Timestamp"] = pd.to_datetime(df.Timestamp)
    df["Date"] = df.Timestamp.dt.normalize()
    for c in ["CheckoutStarted", "Converted"]:
        df[c] = (df[c].str.strip().str.lower() == "yes").astype(int)
    checks["converted_without_checkout_start"] = int(((df.Converted == 1) & (df.CheckoutStarted == 0)).sum())
    checks["order_value_mismatch"] = int(((df.Converted == 1) & (df.OrderValueINR <= 0)).sum()
                                         + ((df.Converted == 0) & (df.OrderValueINR > 0)).sum())
    checks["date_min"], checks["date_max"] = str(df.Timestamp.min()), str(df.Timestamp.max())
    return df, checks


def wilson(x, n, z=Z_A):
    p = x / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half


def two_prop(xa, na, xb, nb):
    pa, pb = xa / na, xb / nb
    pool = (xa + xb) / (na + nb)
    se0 = sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
    z = (pb - pa) / se0
    p_two = 2 * stats.norm.sf(abs(z))
    p_one = stats.norm.sf(z)                       # H1: pB > pA
    se1 = sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    wald = (pb - pa - Z_A * se1, pb - pa + Z_A * se1)
    la, ua = wilson(xa, na)
    lb, ub = wilson(xb, nb)
    d = pb - pa
    newcombe = (d - sqrt((pb - lb) ** 2 + (ua - pa) ** 2), d + sqrt((ub - pb) ** 2 + (pa - la) ** 2))
    rr = pb / pa
    se_log_rr = sqrt(1 / xb - 1 / nb + 1 / xa - 1 / na)
    rr_ci = (exp(log(rr) - Z_A * se_log_rr), exp(log(rr) + Z_A * se_log_rr))
    orr = (xb / (nb - xb)) / (xa / (na - xa))
    se_log_or = sqrt(1 / xa + 1 / (na - xa) + 1 / xb + 1 / (nb - xb))
    or_ci = (exp(log(orr) - Z_A * se_log_or), exp(log(orr) + Z_A * se_log_or))
    h = 2 * asin(sqrt(pb)) - 2 * asin(sqrt(pa))
    return {"pa": pa, "pb": pb, "diff": d, "z": z, "p_two_sided": p_two, "p_one_sided": p_one,
            "se_pooled": se0, "se_unpooled": se1, "wald_ci": wald, "newcombe_ci": newcombe,
            "ci_a": (la, ua), "ci_b": (lb, ub), "rel_lift": rr - 1, "rel_lift_ci": (rr_ci[0] - 1, rr_ci[1] - 1),
            "risk_ratio": rr, "odds_ratio": orr, "odds_ratio_ci": or_ci, "cohens_h": h}


def chi_square(xa, na, xb, nb):
    table = np.array([[xa, na - xa], [xb, nb - xb]])
    chi2, p, dof, exp_ = stats.chi2_contingency(table, correction=False)
    chi2_y, p_y, _, _ = stats.chi2_contingency(table, correction=True)
    _, p_fisher = stats.fisher_exact(table)
    n = table.sum()
    return {"table": table.tolist(), "expected": exp_.round(2).tolist(), "chi2": chi2, "p": p, "dof": dof,
            "chi2_yates": chi2_y, "p_yates": p_y, "p_fisher": p_fisher, "cramers_v": sqrt(chi2 / n),
            "min_expected": float(exp_.min())}


def power_for(pa, pb, n):
    """Power of a two-sided two-proportion z-test with n per arm."""
    pbar = (pa + pb) / 2
    se0 = sqrt(2 * pbar * (1 - pbar) / n)
    se1 = sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    d = abs(pb - pa)
    return stats.norm.cdf((d - Z_A * se0) / se1) + stats.norm.cdf((-d - Z_A * se0) / se1)


def n_required(pa, pb):
    pbar = (pa + pb) / 2
    num = (Z_A * sqrt(2 * pbar * (1 - pbar)) + Z_B * sqrt(pa * (1 - pa) + pb * (1 - pb))) ** 2
    return int(np.ceil(num / (pb - pa) ** 2))


def mde(pa, n):
    """Smallest absolute lift detectable with 80% power at n per arm (solved numerically)."""
    lo, hi = 1e-5, 0.5
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power_for(pa, pa + mid, n) < POWER else (lo, mid)
    return hi


def bootstrap_diff(a, b, n_boot=20000, seed=7):
    rng = np.random.default_rng(seed)
    da = rng.choice(a, (n_boot, len(a))).mean(axis=1)
    db = rng.choice(b, (n_boot, len(b))).mean(axis=1)
    d = db - da
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def bayes_prob_b_better(xa, na, xb, nb, draws=400000, seed=11):
    rng = np.random.default_rng(seed)
    a = rng.beta(1 + xa, 1 + na - xa, draws)
    b = rng.beta(1 + xb, 1 + nb - xb, draws)
    lift = b / a - 1
    return {"p_b_better": float((b > a).mean()), "expected_rel_lift": float(lift.mean()),
            "lift_ci": (float(np.percentile(lift, 2.5)), float(np.percentile(lift, 97.5))),
            "p_lift_gt_10pct": float((lift > 0.10).mean()),
            "expected_loss_if_launch_B": float(np.maximum(a - b, 0).mean())}


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def analyse(df):
    g = df.groupby("Variant").agg(visitors=("VisitorID", "size"), started=("CheckoutStarted", "sum"),
                                  orders=("Converted", "sum"), revenue=("OrderValueINR", "sum"))
    g["conversion"] = g.orders / g.visitors
    g["start_rate"] = g.started / g.visitors
    g["completion"] = g.orders / g.started
    g["aov"] = g.revenue / g.orders
    g["rpv"] = g.revenue / g.visitors
    xa, na, xb, nb = int(g.loc["A", "orders"]), int(g.loc["A", "visitors"]), int(g.loc["B", "orders"]), int(g.loc["B", "visitors"])

    res = {"summary": g.reset_index().to_dict("records")}
    res["z_test"] = two_prop(xa, na, xb, nb)
    res["chi_square"] = chi_square(xa, na, xb, nb)
    pa, pb = res["z_test"]["pa"], res["z_test"]["pb"]

    # sample ratio mismatch + randomisation balance
    srm = stats.chisquare([na, nb])
    res["srm"] = {"chi2": float(srm.statistic), "p": float(srm.pvalue)}
    res["balance"] = {}
    for col in ["Device", "TrafficSource"]:
        t = pd.crosstab(df[col], df.Variant)
        chi2, p, *_ = stats.chi2_contingency(t)
        res["balance"][col] = {"p": float(p), "table": t.to_dict()}
    days = df.groupby("Variant").Date.agg(["min", "max"])
    res["balance"]["daily_split_p"] = float(stats.chi2_contingency(pd.crosstab(df.Date, df.Variant))[1])

    # power and sample size
    days_run = (df.Timestamp.max() - df.Timestamp.min()).total_seconds() / 86400
    per_arm_per_day = (na + nb) / 2 / days_run
    res["power"] = {
        "observed_power": power_for(pa, pb, min(na, nb)),
        "n_per_arm_for_observed_lift": n_required(pa, pb),
        "n_per_arm_for_10pct_rel_lift": n_required(pa, pa * 1.10),
        "n_per_arm_for_20pct_rel_lift": n_required(pa, pa * 1.20),
        "mde_abs_at_current_n": mde(pa, min(na, nb)),
        "days_run": days_run, "visitors_per_arm_per_day": per_arm_per_day,
    }
    res["power"]["mde_rel_at_current_n"] = res["power"]["mde_abs_at_current_n"] / pa
    res["power"]["extra_days_for_observed_lift"] = max(0.0, (res["power"]["n_per_arm_for_observed_lift"] - min(na, nb)) / per_arm_per_day)

    # secondary metrics
    a = df[df.Variant == "A"]
    b = df[df.Variant == "B"]
    s = {}
    s["start_rate"] = two_prop(int(a.CheckoutStarted.sum()), len(a), int(b.CheckoutStarted.sum()), len(b))
    s["completion_given_start"] = two_prop(int(a.Converted.sum()), int(a.CheckoutStarted.sum()),
                                           int(b.Converted.sum()), int(b.CheckoutStarted.sum()))
    rpv_t = stats.ttest_ind(b.OrderValueINR, a.OrderValueINR, equal_var=False)
    s["revenue_per_visitor"] = {"a": a.OrderValueINR.mean(), "b": b.OrderValueINR.mean(),
                                "diff": b.OrderValueINR.mean() - a.OrderValueINR.mean(),
                                "welch_t": rpv_t.statistic, "p": rpv_t.pvalue,
                                "bootstrap_ci": bootstrap_diff(a.OrderValueINR.values, b.OrderValueINR.values)}
    oa, ob = a.loc[a.Converted == 1, "OrderValueINR"], b.loc[b.Converted == 1, "OrderValueINR"]
    aov_t = stats.ttest_ind(ob, oa, equal_var=False)
    s["aov"] = {"a": oa.mean(), "b": ob.mean(), "diff": ob.mean() - oa.mean(), "welch_t": aov_t.statistic,
                "p": aov_t.pvalue, "mann_whitney_p": stats.mannwhitneyu(ob, oa).pvalue,
                "bootstrap_ci": bootstrap_diff(oa.values, ob.values),
                "mix_a": oa.value_counts().sort_index().to_dict(), "mix_b": ob.value_counts().sort_index().to_dict()}
    res["secondary"] = s

    # segments (exploratory, Holm-adjusted)
    seg_rows = []
    for col in ["Device", "TrafficSource"]:
        for k, d in df.groupby(col):
            da, db = d[d.Variant == "A"], d[d.Variant == "B"]
            r = two_prop(int(da.Converted.sum()), len(da), int(db.Converted.sum()), len(db))
            seg_rows.append({"dimension": col, "segment": k, "n_a": len(da), "n_b": len(db),
                             "conv_a": r["pa"], "conv_b": r["pb"], "diff": r["diff"], "p": r["p_two_sided"],
                             "ci_low": r["wald_ci"][0], "ci_high": r["wald_ci"][1]})
    seg = pd.DataFrame(seg_rows)
    seg["p_holm"] = holm(seg.p.values)
    res["segments"] = seg.to_dict("records")
    # interaction: does the lift differ by device? (Breslow-Day style via logistic-free chi-square on diffs)
    res["bayes"] = bayes_prob_b_better(xa, na, xb, nb)
    return res, g, seg


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, pd.Timestamp):
        return str(o)
    return str(o)


def main(path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, checks = load(path)
    res, g, seg = analyse(df)
    res["checks"] = checks
    (out / "ab_results.json").write_text(json.dumps(res, indent=2, default=json_default))
    seg.to_csv(out / "segments.csv", index=False)
    z, c, pw, b = res["z_test"], res["chi_square"], res["power"], res["bayes"]
    print(json.dumps(checks))
    print(g.round(4).to_string())
    print(f"z={z['z']:.3f} p2={z['p_two_sided']:.4f} p1={z['p_one_sided']:.4f} diff={z['diff']:.4f} "
          f"newcombe={tuple(round(x, 4) for x in z['newcombe_ci'])} wald={tuple(round(x, 4) for x in z['wald_ci'])}")
    print(f"rel lift {z['rel_lift']:.3f} ci {tuple(round(x, 3) for x in z['rel_lift_ci'])} h={z['cohens_h']:.4f} "
          f"OR={z['odds_ratio']:.3f} {tuple(round(x, 3) for x in z['odds_ratio_ci'])}")
    print(f"chi2={c['chi2']:.3f} p={c['p']:.4f} yates p={c['p_yates']:.4f} fisher p={c['p_fisher']:.4f} V={c['cramers_v']:.4f} minexp={c['min_expected']}")
    print("srm", res["srm"], "balance", {k: (v["p"] if isinstance(v, dict) else v) for k, v in res["balance"].items()})
    print("power", {k: round(v, 4) for k, v in pw.items()})
    print("bayes", b)
    print("secondary", json.dumps(res["secondary"], default=json_default, indent=0)[:1500])
    print(seg.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
