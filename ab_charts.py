"""Charts for the A/B test report. Usage: python ab_charts.py checkout_ab_test_v2.csv output_dir"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_stats as S  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
A_COL, B_COL, ORANGE = "#9dc8f7", "#1b64be", "#f47230"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 200})
pctfmt = plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%")


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main(path, out_dir):
    out = Path(out_dir)
    df, _ = S.load(path)
    r = json.loads((out / "ab_results.json").read_text())
    z = r["z_test"]

    # 1. Conversion with Wilson CIs
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    rates = [z["pa"], z["pb"]]
    cis = [z["ci_a"], z["ci_b"]]
    ax.bar([0, 1], rates, color=[A_COL, B_COL], width=0.55, zorder=2)
    for i, (p, (lo, hi)) in enumerate(zip(rates, cis)):
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color=INK, capsize=6, lw=1.4, zorder=3)
        ax.text(i, hi + 0.004, f"{p * 100:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold", zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["A · control\n57 / 600", "B · variant\n71 / 600"])
    ax.yaxis.set_major_formatter(pctfmt)
    ax.set_ylim(0, 0.18)
    ax.grid(axis="x", visible=False)
    ax.set_title("Conversion rate with 95% CI (Wilson)", pad=8)
    save(fig, out, "fig_conversion.png")

    # 2. Difference with CI vs MDE
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    lo, hi = z["newcombe_ci"]
    mde = r["power"]["mde_abs_at_current_n"]
    ax.axvspan(-mde, mde, color="#f1f1f1", zorder=0)
    ax.axvline(0, color=INK2, lw=1)
    ax.plot([lo, hi], [0, 0], color=B_COL, lw=4, solid_capstyle="round", zorder=2)
    ax.plot(z["diff"], 0, "o", ms=11, color=B_COL, mec="white", mew=2, zorder=3)
    ax.text(z["diff"], 0.28, f"+{z['diff'] * 100:.1f} pts", ha="center", fontsize=10, fontweight="bold")
    ax.text(lo, -0.3, f"{lo * 100:+.1f}", ha="center", fontsize=8.5, color=INK2)
    ax.text(hi, -0.3, f"{hi * 100:+.1f}", ha="center", fontsize=8.5, color=INK2)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xlim(-0.07, 0.09)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:+.0f}"))
    ax.set_xlabel(f"Difference in conversion, B − A (percentage points), 95% CI (Newcombe) · "
                  f"grey = below the ±{mde * 100:.1f}-pt MDE", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_title("The confidence interval crosses zero", pad=8)
    save(fig, out, "fig_diff_ci.png")

    # 3. Cumulative conversion over time
    d = df.groupby(["Date", "Variant"]).agg(v=("VisitorID", "size"), o=("Converted", "sum")).groupby(level="Variant").cumsum().reset_index()
    d["rate"] = d.o / d.v
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for v, col in [("A", A_COL), ("B", B_COL)]:
        s = d[d.Variant == v]
        se = np.sqrt(s.rate * (1 - s.rate) / s.v)
        ax.fill_between(s.Date, s.rate - 1.96 * se, s.rate + 1.96 * se, color=col, alpha=0.15, lw=0)
        ax.plot(s.Date, s.rate, color=col if v == "B" else "#5b9be0", lw=2.2, label=f"Variant {v}")
    ax.yaxis.set_major_formatter(pctfmt)
    ax.set_ylim(0, 0.25)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.set_title("Cumulative conversion by day (bands = 95% CI)", pad=8)
    save(fig, out, "fig_cumulative.png")

    # 4. Funnel by variant
    g = pd.DataFrame(r["summary"]).set_index("Variant")
    metrics = [("start_rate", "Checkout start rate\n(started ÷ visitors)"), ("completion", "Checkout completion\n(orders ÷ started)"),
               ("conversion", "Conversion\n(orders ÷ visitors)")]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    x = np.arange(len(metrics))
    for j, (v, col) in enumerate([("A", A_COL), ("B", B_COL)]):
        vals = [g.loc[v, m] for m, _ in metrics]
        ax.bar(x + (j - 0.5) * 0.36, vals, width=0.34, color=col, label=f"Variant {v}", zorder=2)
        for xi, val in zip(x, vals):
            ax.text(xi + (j - 0.5) * 0.36, val + 0.008, f"{val * 100:.1f}%", ha="center", fontsize=8.5)
    ps = [r["secondary"]["start_rate"]["p_two_sided"], r["secondary"]["completion_given_start"]["p_two_sided"], z["p_two_sided"]]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab}\np = {p:.2f}" for (_, lab), p in zip(metrics, ps)], fontsize=8.5)
    ax.yaxis.set_major_formatter(pctfmt)
    ax.set_ylim(0, 0.45)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.set_title("Where B gains: completion, not checkout starts", pad=8)
    save(fig, out, "fig_funnel.png")

    # 5. Power curve
    pa, pb = z["pa"], z["pb"]
    ns = np.arange(100, 6001, 25)
    pw = [S.power_for(pa, pb, n) for n in ns]
    need = r["power"]["n_per_arm_for_observed_lift"]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.plot(ns, pw, color=B_COL, lw=2.2)
    ax.axhline(0.8, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.plot(600, S.power_for(pa, pb, 600), "o", ms=9, color=ORANGE, mec="white", mew=2, zorder=3)
    ax.annotate(f"This test: 600/arm\npower {S.power_for(pa, pb, 600) * 100:.0f}%", (600, S.power_for(pa, pb, 600)),
                xytext=(14, -26), textcoords="offset points", fontsize=8.5, color=INK)
    ax.plot(need, 0.8, "o", ms=9, color=B_COL, mec="white", mew=2, zorder=3)
    ax.annotate(f"Needed: {need:,}/arm for 80%", (need, 0.8), xytext=(10, -20), textcoords="offset points",
                fontsize=8.5, color=INK)
    ax.yaxis.set_major_formatter(pctfmt)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Visitors per variant")
    ax.set_title("Power to detect a 9.5% → 11.8% lift (α = 0.05, two-sided)", pad=8)
    save(fig, out, "fig_power.png")

    # 6. Segment forest
    seg = pd.DataFrame(r["segments"])
    seg["label"] = seg.segment + "  (" + (seg.n_a + seg.n_b).astype(str) + ")"
    seg = seg.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(z["diff"], color=B_COL, lw=1, ls=(0, (4, 3)))
    for i, row in seg.iterrows():
        ax.plot([row.ci_low, row.ci_high], [i, i], color=A_COL, lw=3, solid_capstyle="round")
        ax.plot(row["diff"], i, "o", ms=8, color=B_COL, mec="white", mew=1.5)
        ax.text(0.155, i, f"{row.conv_a * 100:.1f}% → {row.conv_b * 100:.1f}%   p={row.p:.2f}  (Holm {row.p_holm:.2f})",
                va="center", fontsize=7.8, color=INK)
    ax.set_yticks(range(len(seg)))
    ax.set_yticklabels(seg.label, fontsize=8.5)
    ax.axhline(3.5, color=GRID, lw=1)
    ax.set_xlim(-0.11, 0.30)
    ax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:+.0f}"))
    ax.set_xlabel("Difference B − A (pts), 95% CI · dashed = overall")
    ax.grid(axis="y", visible=False)
    ax.set_title("Lift by segment (exploratory)", pad=8)
    save(fig, out, "fig_segments.png")

    # 7. Posterior distributions
    xs = np.linspace(0.05, 0.18, 500)
    xa, na, xb, nb = 57, 600, 71, 600
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for (x, n, col, lab) in [(xa, na, "#5b9be0", "A"), (xb, nb, B_COL, "B")]:
        y = stats.beta.pdf(xs, 1 + x, 1 + n - x)
        ax.fill_between(xs, y, color=col, alpha=0.18 if lab == "A" else 0.25, lw=0)
        ax.plot(xs, y, color=col, lw=2, label=f"Variant {lab}")
    ax.xaxis.set_major_formatter(pctfmt)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("True conversion rate (posterior, Beta(1,1) prior)")
    ax.set_title(f"Bayesian view: P(B > A) = {r['bayes']['p_b_better'] * 100:.0f}%", pad=8)
    save(fig, out, "fig_posterior.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
