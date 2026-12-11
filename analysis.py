"""
Statistical analysis, 300-dpi visualization, and summary generation for the
Ward Source-Segregation ABM.

Reads CSV outputs from ./results and generates:
1. Statistical tests: Kruskal-Wallis across scenarios, pairwise Mann-Whitney U
   with Bonferroni correction, 95% confidence intervals, and Cliff's delta.
2. Eight 300-dpi academic PNG figures in ./results/figures/.
3. ./results/results_summary.md populated directly from the CSV numbers, plus
   five plain-language findings.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, t as student_t

from simulation import WardConfig, WardModel


SCENARIO_ORDER: List[str] = [
    "Baseline",
    "Fine",
    "PAYT",
    "Reward",
    "Campaign",
    "Door-to-door",
    "Fine+Campaign",
    "PAYT+Reward",
    "All combined",
]

PALETTE: Dict[str, str] = {
    "Baseline": "#4D4D4D",
    "Fine": "#D95F02",
    "PAYT": "#1B9E77",
    "Reward": "#7570B3",
    "Campaign": "#E7298A",
    "Door-to-door": "#66A61E",
    "Fine+Campaign": "#E6AB02",
    "PAYT+Reward": "#A6761D",
    "All combined": "#1F78B4",
}


def set_academic_style() -> None:
    """Configure consistent publication-quality Matplotlib aesthetics."""
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> Tuple[float, str]:
    """Compute Cliff's delta effect size P(x>y) - P(x<y) and magnitude label."""
    diff = x[:, None] - y[None, :]
    delta = float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return delta, mag


def mean_ci95(arr: np.ndarray) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using Student-t 95% CI."""
    n = len(arr)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(n))
    h = float(student_t.ppf(0.975, df=n - 1) * se)
    return m, m - h, m + h


def run_statistical_tests(
    df_e1: pd.DataFrame, results_dir: Path
) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Run Kruskal-Wallis, 95% CIs, and Bonferroni Mann-Whitney + Cliff's delta."""
    per_seed = (
        df_e1.groupby(["scenario", "seed"], sort=False)
        .agg(
            seg_mean36=("seg_rate", "mean"),
            hh_cost_mean36=("household_cost", "mean"),
        )
        .reset_index()
    )
    m36 = df_e1[df_e1["month"] == 36][
        ["scenario", "seed", "seg_rate", "contamination"]
    ].rename(columns={"seg_rate": "seg_m36", "contamination": "contam_m36"})
    per_seed = per_seed.merge(m36, on=["scenario", "seed"])

    # Kruskal-Wallis across all 9 scenarios
    groups_mean36 = [
        per_seed[per_seed["scenario"] == s]["seg_mean36"].to_numpy()
        for s in SCENARIO_ORDER
    ]
    groups_m36 = [
        per_seed[per_seed["scenario"] == s]["seg_m36"].to_numpy()
        for s in SCENARIO_ORDER
    ]
    kw_h_mean, kw_p_mean = kruskal(*groups_mean36)
    kw_h_m36, kw_p_m36 = kruskal(*groups_m36)
    kw_stats = {
        "kw_h_mean36": float(kw_h_mean),
        "kw_p_mean36": float(kw_p_mean),
        "kw_h_m36": float(kw_h_m36),
        "kw_p_m36": float(kw_p_m36),
    }

    # Per-scenario 95% CIs
    ci_rows = []
    for s in SCENARIO_ORDER:
        sub = per_seed[per_seed["scenario"] == s]
        m_mean, lo_mean, hi_mean = mean_ci95(sub["seg_mean36"].to_numpy())
        m_36, lo_36, hi_36 = mean_ci95(sub["seg_m36"].to_numpy())
        m_cont, lo_cont, hi_cont = mean_ci95(sub["contam_m36"].to_numpy())
        m_hc, lo_hc, hi_hc = mean_ci95(sub["hh_cost_mean36"].to_numpy())
        ci_rows.append({
            "scenario": s,
            "n_seeds": len(sub),
            "seg_mean36": m_mean,
            "seg_mean36_ci_low": lo_mean,
            "seg_mean36_ci_high": hi_mean,
            "seg_m36": m_36,
            "seg_m36_ci_low": lo_36,
            "seg_m36_ci_high": hi_36,
            "contam_m36": m_cont,
            "contam_m36_ci_low": lo_cont,
            "contam_m36_ci_high": hi_cont,
            "hh_cost_mean36": m_hc,
            "hh_cost_ci_low": lo_hc,
            "hh_cost_ci_high": hi_hc,
        })
    df_ci = pd.DataFrame(ci_rows)
    df_ci.to_csv(results_dir / "stats_scenario_ci.csv", index=False)

    # Pairwise Mann-Whitney U with Bonferroni correction (36 pairs) + Cliff's delta
    pairs = list(combinations(SCENARIO_ORDER, 2))
    n_tests = len(pairs)
    pair_rows = []
    for s1, s2 in pairs:
        for metric in ["seg_mean36", "seg_m36"]:
            x = per_seed[per_seed["scenario"] == s1][metric].to_numpy()
            y = per_seed[per_seed["scenario"] == s2][metric].to_numpy()
            u_stat, p_raw = mannwhitneyu(x, y, alternative="two-sided")
            p_bonf = min(1.0, float(p_raw) * n_tests)
            delta, mag = cliffs_delta(x, y)
            pair_rows.append({
                "metric": metric,
                "scenario_a": s1,
                "scenario_b": s2,
                "mean_diff_a_minus_b": float(np.mean(x) - np.mean(y)),
                "mannwhitney_u": float(u_stat),
                "p_raw": float(p_raw),
                "p_bonferroni": p_bonf,
                "significant_bonf_05": p_bonf < 0.05,
                "cliffs_delta": delta,
                "effect_magnitude": mag,
            })
    df_pairs = pd.DataFrame(pair_rows)
    df_pairs.to_csv(results_dir / "stats_pairwise_tests.csv", index=False)
    return kw_stats, df_ci, df_pairs


def plot_fig1_trajectories(df_e1: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 1: Monthly segregation rate over 36 months with 95% CI bands."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for scen in SCENARIO_ORDER:
        sub = df_e1[df_e1["scenario"] == scen]
        grp = sub.groupby("month")["seg_rate"]
        months = np.array(sorted(sub["month"].unique()))
        means = grp.mean().to_numpy() * 100.0
        stds = grp.std(ddof=1).to_numpy() * 100.0
        n = grp.count().to_numpy()
        ci = student_t.ppf(0.975, df=n - 1) * stds / np.sqrt(n)
        ax.plot(months, means, label=scen, color=PALETTE[scen], linewidth=2.0)
        ax.fill_between(
            months, means - ci, means + ci, color=PALETTE[scen], alpha=0.14
        )

    ax.set_xlabel("Time (Months)")
    ax.set_ylabel("Household Source Segregation Rate (%)")
    ax.set_title("Monthly Source-Segregation Trajectories Across Policy Scenarios (95% CI)")
    ax.set_xlim(1, 36)
    ax.set_ylim(0, 105)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        title="Policy Scenario",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_segregation_trajectories.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_final_segregation(df_ci: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 2: Bar chart of Month-36 final segregation rate with 95% CI."""
    ordered = df_ci.sort_values("seg_m36", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(ordered))
    vals = ordered["seg_m36"].to_numpy() * 100.0
    err_lo = vals - ordered["seg_m36_ci_low"].to_numpy() * 100.0
    err_hi = ordered["seg_m36_ci_high"].to_numpy() * 100.0 - vals
    colors = [PALETTE[s] for s in ordered["scenario"]]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.barh(
        y_pos, vals, xerr=[err_lo, err_hi], capsize=4, color=colors, alpha=0.9
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ordered["scenario"])
    ax.set_xlabel("Month-36 Source Segregation Rate (%)")
    ax.set_title("Final (Month-36) Source Segregation Rate by Policy Scenario (95% CI)")
    ax.set_xlim(0, 112)

    for bar, v in zip(bars, vals):
        ax.text(
            v + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.1f}%",
            va="center",
            fontsize=8.5,
        )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_final_segregation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_cost_effectiveness(e2_df: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 3: Cost-effectiveness (extra pp gained per Rs 1 lakh total spend)."""
    sub = e2_df[e2_df["scenario"] != "Baseline"].sort_values(
        "ce_m36_pp_per_lakh_total", ascending=True
    )
    y_pos = np.arange(len(sub))
    h = 0.38

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    b1 = ax.barh(
        y_pos + h / 2,
        sub["ce_m36_pp_per_lakh_total"],
        height=h,
        label="Month-36 Gain / Rs 1L Total Spend",
        color="#1B9E77",
    )
    b2 = ax.barh(
        y_pos - h / 2,
        sub["ce_mean36_pp_per_lakh_total"],
        height=h,
        label="36m-Mean Gain / Rs 1L Total Spend",
        color="#7570B3",
        alpha=0.85,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["scenario"])
    ax.set_xlabel("Extra Segregation Percentage Points Gained per INR 1 Lakh Spend (pp / INR 1L)")
    ax.set_title("Policy Cost-Effectiveness Relative to Baseline (36-Month Gross Municipal Spend)")
    ax.set_xlim(0, float(sub["ce_m36_pp_per_lakh_total"].max()) * 1.18)

    for bar in b1:
        w = bar.get_width()
        ax.text(w + 0.08, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=8)
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 0.08, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=8)

    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_cost_effectiveness.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_tipping_point(e3_df: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 4: E3 S-curve at both 36 and 120 months on one chart."""
    s0_pct = e3_df["s0"].to_numpy() * 100.0
    y36 = e3_df["final_seg_36m"].to_numpy() * 100.0
    y120 = e3_df["final_seg_120m"].to_numpy() * 100.0
    ci36 = student_t.ppf(0.975, df=29) * e3_df["final_seg_36m_std"].to_numpy() * 100.0 / np.sqrt(30)
    ci120 = student_t.ppf(0.975, df=29) * e3_df["final_seg_120m_std"].to_numpy() * 100.0 / np.sqrt(30)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(s0_pct, y36, "o-", color="#D95F02", lw=2.2, label="Month-36 Horizon (95% CI)")
    ax.fill_between(s0_pct, y36 - ci36, y36 + ci36, color="#D95F02", alpha=0.18)

    ax.plot(s0_pct, y120, "s-", color="#1F78B4", lw=2.2, label="Month-120 Horizon (95% CI)")
    ax.fill_between(s0_pct, y120 - ci120, y120 + ci120, color="#1F78B4", alpha=0.18)

    ax.plot([0, 60], [0, 60], ":", color="#666666", lw=1.2, label="45-deg Break-Even Line (Final = s0)")

    # Highlight steepest 5% step on 120m curve
    steep_row = e3_df[e3_df["is_steepest_step"]].iloc[0]
    s_hi = float(steep_row["s0"]) * 100.0
    s_lo = s_hi - 5.0
    jump_pp = float(steep_row["delta_120m_from_prev"]) * 100.0
    ax.axvspan(s_lo, s_hi, color="#1F78B4", alpha=0.10)
    ax.annotate(
        f"Smooth S-curve (no sharp jump)\nSteepest 5% step: s0={s_lo:.0f}%->{s_hi:.0f}% (+{jump_pp:.2f} pp)",
        xy=(s_hi, float(steep_row["final_seg_120m"]) * 100.0),
        xytext=(33, 27),
        arrowprops={"arrowstyle": "->", "color": "#1F78B4", "lw": 1.2},
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#1F78B4", "alpha": 0.9},
    )

    ax.set_xlabel("Initial Segregating Household Share s0 (%)")
    ax.set_ylabel("Final Segregation Rate (%)")
    ax.set_title("Baseline Tipping-Point Sweep Across Horizons (36 vs. 120 Months)")
    ax.set_xlim(0, 60)
    ax.set_ylim(10, 75)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_tipping_point_scurve.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_synergy(e4_df: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 5: Bliss-independence synergy heatmap (main) & simple ratio (secondary)."""
    combos = ["Fine+Campaign", "Fine+Campaign+Reward", "PAYT+Reward", "All combined"]
    metrics = ["mean36", "m36"]
    metric_labels = ["36-Month Mean", "Month-36 Final"]

    bliss_mat = np.zeros((len(combos), len(metrics)))
    bliss_text = np.empty((len(combos), len(metrics)), dtype=object)
    ratio_mat = np.zeros((len(combos), len(metrics)))
    ratio_text = np.empty((len(combos), len(metrics)), dtype=object)

    for i, c in enumerate(combos):
        for j, m in enumerate(metrics):
            row = e4_df[(e4_df["combination"] == c) & (e4_df["metric"] == m)].iloc[0]
            b_val = float(row["bliss_synergy_pp"])
            b_lo = float(row["bliss_ci_95_low"])
            b_hi = float(row["bliss_ci_95_high"])
            bliss_mat[i, j] = b_val
            bliss_text[i, j] = f"{b_val:+.2f} pp\n[{b_lo:+.2f}, {b_hi:+.2f}]"

            r_val = float(row["synergy_index"])
            r_lo = float(row["ci_95_low"])
            r_hi = float(row["ci_95_high"])
            ratio_mat[i, j] = r_val
            ratio_text[i, j] = f"{r_val:.3f}\n[{r_lo:.3f}, {r_hi:.3f}]"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Panel A (Primary): Bliss-Independence Synergy (Actual - Expected, pp)
    vmax = max(5.0, float(np.max(np.abs(bliss_mat))))
    im1 = ax1.imshow(bliss_mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.set_xticks(np.arange(len(metrics)))
    ax1.set_xticklabels(metric_labels)
    ax1.set_yticks(np.arange(len(combos)))
    ax1.set_yticklabels(combos)
    ax1.set_title("Primary: Bliss-Independence Synergy (pp, 95% CI)\n(> 0 = Synergy; < 0 = Redundancy)")
    ax1.grid(False)
    for i in range(len(combos)):
        for j in range(len(metrics)):
            txt_color = "white" if abs(bliss_mat[i, j]) > 0.55 * vmax else "black"
            ax1.text(
                j, i, bliss_text[i, j], ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold"
            )
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Actual - Expected Bliss (pp)")

    # Panel B (Secondary): Simple Additive Ratio
    im2 = ax2.imshow(ratio_mat, cmap="YlOrRd_r", vmin=0.2, vmax=1.0, aspect="auto")
    ax2.set_xticks(np.arange(len(metrics)))
    ax2.set_xticklabels(metric_labels)
    ax2.set_yticks(np.arange(len(combos)))
    ax2.set_yticklabels(["" for _ in combos])
    ax2.set_title("Secondary: Simple Additive Ratio\n(< 1.0 = Sub-additive)")
    ax2.grid(False)
    for i in range(len(combos)):
        for j in range(len(metrics)):
            txt_color = "white" if ratio_mat[i, j] < 0.48 else "black"
            ax2.text(j, i, ratio_text[i, j], ha="center", va="center", color=txt_color, fontsize=8.5)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Combined / Sum Single")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_synergy_bliss.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_equity(e5_df: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 6: Grouped bar charts of Month-36 segregation & net household cost by income."""
    df = e5_df.set_index("scenario").loc[SCENARIO_ORDER].reset_index()
    x = np.arange(len(df))
    w = 0.26

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.6), sharex=True)

    # Panel A: Month-36 segregation by income group
    ax1.bar(x - w, df["seg_low_m36"] * 100, width=w, label="Low Income (40%)", color="#D95F02")
    ax1.bar(x, df["seg_mid_m36"] * 100, width=w, label="Middle Income (40%)", color="#7570B3")
    ax1.bar(x + w, df["seg_high_m36"] * 100, width=w, label="High Income (20%)", color="#1B9E77")
    ax1.set_ylabel("Month-36 Segregation Rate (%)")
    ax1.set_title("Distributional Equity Across Income Groups (Segregation & Monthly Cost)")
    ax1.set_ylim(0, 108)
    ax1.legend(loc="upper left", ncol=3, frameon=True)

    # Panel B: 36-month mean net household cost by income group
    ax2.bar(x - w, df["hh_cost_low_mean36"], width=w, label="Low Income", color="#D95F02")
    ax2.bar(x, df["hh_cost_mid_mean36"], width=w, label="Middle Income", color="#7570B3")
    ax2.bar(x + w, df["hh_cost_high_mean36"], width=w, label="High Income", color="#1B9E77")
    ax2.axhline(60.0, color="#333333", linestyle="--", lw=1.2, label="Baseline User Fee (INR 60/mo)")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_ylabel("Mean Net Household Cost (INR / month)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["scenario"], rotation=25, ha="right")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_equity_by_income.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_sensitivity(
    oat_df: pd.DataFrame, lhs_df: pd.DataFrame, fig_dir: Path
) -> None:
    """Fig 7: OAT Tornado plot and LHS global Spearman rank correlations."""
    # Extract Low, Base, High per parameter
    label_map = {
        "conformity_mean": "Conformity Mean (0.30 - 0.70)",
        "effort_sensitivity": "Effort Sensitivity (0.70 - 1.30)",
        "p_det_0": "Fine Detection Prob (0.06 - 0.24)",
        "fine_amount": "Fine Amount (INR 125 - 500)",
        "ws_p": "Network Rewiring p (0.02 - 0.50)",
    }
    rows = []
    for param, grp in oat_df.groupby("parameter"):
        low_val = float(grp[grp["level"].str.startswith("Low")]["seg_m36"].iloc[0]) * 100
        base_val = float(grp[grp["level"].str.startswith("Base")]["seg_m36"].iloc[0]) * 100
        high_val = float(grp[grp["level"].str.startswith("High")]["seg_m36"].iloc[0]) * 100
        rows.append({
            "param": param,
            "label": label_map.get(param, param),
            "low": low_val,
            "base": base_val,
            "high": high_val,
            "swing": abs(high_val - low_val),
        })
    tdf = pd.DataFrame(rows).sort_values("swing", ascending=True).reset_index(drop=True)
    base_ref = float(tdf["base"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.0, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    y = np.arange(len(tdf))
    for i, r in tdf.iterrows():
        # Draw Low-to-Base and Base-to-High bars relative to base_ref
        ax1.barh(i, r["low"] - base_ref, left=base_ref, height=0.55, color="#D95F02", alpha=0.85, label="Low Level" if i == 0 else "")
        ax1.barh(i, r["high"] - base_ref, left=base_ref, height=0.55, color="#1B9E77", alpha=0.85, label="High Level" if i == 0 else "")
        lo_x = min(r["low"], r["high"])
        hi_x = max(r["low"], r["high"])
        ax1.text(hi_x + 1.2, i, f"Swing: {r['swing']:.1f} pp", va="center", fontsize=8)

    ax1.axvline(base_ref, color="black", linestyle="--", lw=1.2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(tdf["label"])
    ax1.set_xlabel("Month-36 Segregation Rate under 'Fine' Scenario (%)")
    ax1.set_title(f"OAT Tornado Sensitivity (Base = {base_ref:.1f}%)")
    ax1.set_xlim(0, 118)
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: Global LHS Spearman rho
    lhs_sorted = lhs_df.sort_values("spearman_rho_m36", key=np.abs, ascending=True).reset_index(drop=True)
    lhs_labels = [
        label_map.get(p, "Effort Sensitivity" if p == "effort_sens_mean" else p).split(" (")[0]
        for p in lhs_sorted["parameter"]
    ]
    colors_lhs = ["#1F78B4" if v >= 0 else "#D95F02" for v in lhs_sorted["spearman_rho_m36"]]
    y2 = np.arange(len(lhs_sorted))
    bars2 = ax2.barh(y2, lhs_sorted["spearman_rho_m36"], height=0.55, color=colors_lhs, alpha=0.88)
    ax2.axvline(0.0, color="black", lw=1.0)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(lhs_labels)
    ax2.set_xlabel("Spearman Rank Correlation with Month-36 Seg Rate")
    ax2.set_title("Global LHS Sensitivity (n=48 x 5 seeds)")
    ax2.set_xlim(-0.85, 0.95)
    for bar, (_, r) in zip(bars2, lhs_sorted.iterrows()):
        rho = float(r["spearman_rho_m36"])
        sig = "*" if float(r["p_value_m36"]) < 0.05 else "ns"
        offset = 0.03 if rho >= 0 else -0.03
        ha = "left" if rho >= 0 else "right"
        ax2.text(rho + offset, bar.get_y() + bar.get_height() / 2, f"{rho:+.2f} ({sig})", va="center", ha=ha, fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_sensitivity_tornado.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig8_network(fig_dir: Path) -> None:
    """Fig 8: 200 sampled households colored by segregation state at Months 0, 12, 36."""
    scen = "Fine+Campaign"
    seed = 100
    sample_nodes = list(range(200))

    snapshots: List[Tuple[int, np.ndarray, float]] = []
    graph_sub = None
    for m in (0, 12, 36):
        cfg = WardConfig(n_months=m, params_log_path="")
        model = WardModel(config=cfg, scenario=scen, seed=seed)
        if m > 0:
            model.run()
        if graph_sub is None:
            graph_sub = model.graph.subgraph(sample_nodes).copy()
        states = model.segregates[sample_nodes].copy()
        full_pct = float(np.mean(model.segregates) * 100.0)
        snapshots.append((m, states, full_pct))

    assert graph_sub is not None
    # Fixed spring layout anchored near ring coordinates for clean visual clusters
    init_pos = nx.circular_layout(graph_sub)
    pos = nx.spring_layout(graph_sub, pos=init_pos, iterations=35, seed=seed, k=0.25)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.6))
    for ax, (m, states, full_pct) in zip(axes, snapshots):
        node_colors = ["#1B9E77" if s == 1 else "#D95F02" for s in states]
        nx.draw_networkx_edges(graph_sub, pos, ax=ax, alpha=0.22, width=0.6, edge_color="#888888")
        nx.draw_networkx_nodes(
            graph_sub, pos, ax=ax, node_color=node_colors, node_size=32, linewidths=0.3, edgecolors="white"
        )
        sample_pct = float(np.mean(states) * 100.0)
        ax.set_title(f"Month {m}\nSample(200): {sample_pct:.1f}% | Ward(5,000): {full_pct:.1f}%")
        ax.axis("off")

    # Shared legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", label="Segregating", markerfacecolor="#1B9E77", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Non-segregating", markerfacecolor="#D95F02", markersize=8),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Neighborhood Diffusion on 200 Sampled Households ('{scen}', Seed={seed})", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig8_network_evolution.png", bbox_inches="tight")
    plt.close(fig)


def write_results_summary(
    results_dir: Path,
    kw_stats: Dict[str, float],
    df_ci: pd.DataFrame,
    df_pairs: pd.DataFrame,
    e2_df: pd.DataFrame,
    e3_df: pd.DataFrame,
    e4_df: pd.DataFrame,
    e5_df: pd.DataFrame,
    e6_oat: pd.DataFrame,
    e6_lhs: pd.DataFrame,
    rob_df: pd.DataFrame | None,
) -> None:
    """Write results/results_summary.md populated directly from CSV outputs."""
    # Pull exact numbers programmatically from dataframes
    e2_sorted = e2_df[e2_df["scenario"] != "Baseline"].sort_values(
        "ce_m36_pp_per_lakh_total", ascending=False
    )
    best_ce = e2_sorted.iloc[0]
    second_ce = e2_sorted.iloc[1]
    best_abs_single = e2_df[
        e2_df["scenario"].isin(["Fine", "PAYT", "Reward", "Campaign", "Door-to-door"])
    ].sort_values("seg_m36", ascending=False).iloc[0]

    steep_row = e3_df[e3_df["is_steepest_step"]].iloc[0]
    s0_hi = float(steep_row["s0"])
    s0_lo = s0_hi - 0.05
    jump_pp = float(steep_row["delta_120m_from_prev"]) * 100.0
    med_jump_pp = float(e3_df["delta_120m_from_prev"].dropna().median()) * 100.0
    s0_0 = e3_df[e3_df["s0"] == 0.0].iloc[0]
    s0_60 = e3_df[e3_df["s0"] == 0.6].iloc[0]

    # Count significant Bonferroni pairs
    m36_pairs = df_pairs[df_pairs["metric"] == "seg_m36"]
    n_sig_m36 = int(m36_pairs["significant_bonf_05"].sum())

    # Top OAT and LHS drivers
    oat_swings = (
        e6_oat.groupby("parameter")["tornado_swing_m36"]
        .first()
        .sort_values(ascending=False)
    )
    top_oat_param = str(oat_swings.index[0])
    top_oat_swing = float(oat_swings.iloc[0]) * 100.0
    top_lhs = e6_lhs.sort_values("spearman_rho_m36", key=np.abs, ascending=False).iloc[0]

    lines = [
        "# Quantitative Results Summary (Verified Against CSV Outputs)",
        "",
        "## 1. Omnibus & Pairwise Statistical Tests (30 Common Seeds)",
        f"- **Kruskal-Wallis (36-month mean segregation):** $H = {kw_stats['kw_h_mean36']:.2f}$, $p = {kw_stats['kw_p_mean36']:.3e}$",
        f"- **Kruskal-Wallis (Month-36 segregation):** $H = {kw_stats['kw_h_m36']:.2f}$, $p = {kw_stats['kw_p_m36']:.3e}$",
        f"- **Pairwise Mann-Whitney U (Bonferroni-corrected $\\alpha = 0.05 / 36$):** {n_sig_m36} of {len(m36_pairs)} pairs differ significantly at Month 36.",
        "",
        "### Scenario Performance & 95% Confidence Intervals",
        "| Scenario | 36m Mean Seg (95% CI) | Month-36 Seg (95% CI) | Month-36 Contam (95% CI) | Mean HH Cost (INR/mo) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df_ci.iterrows():
        lines.append(
            f"| {r['scenario']} | {r['seg_mean36']*100:.2f}% [{r['seg_mean36_ci_low']*100:.2f}, {r['seg_mean36_ci_high']*100:.2f}] "
            f"| {r['seg_m36']*100:.2f}% [{r['seg_m36_ci_low']*100:.2f}, {r['seg_m36_ci_high']*100:.2f}] "
            f"| {r['contam_m36']*100:.2f}% [{r['contam_m36_ci_low']*100:.2f}, {r['contam_m36_ci_high']*100:.2f}] "
            f"| {r['hh_cost_mean36']:.2f} |"
        )

    lines.extend([
        "",
        "## 2. Cost-Effectiveness (E2, Gain Over Baseline per INR 1 Lakh Spend)",
        "| Scenario | M36 Gain (pp) | 36m Mean Gain (pp) | Total Spend (INR Lakh) | M36 Gain / INR 1L | 36m Mean Gain / INR 1L |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in e2_df.iterrows():
        ce_m36 = f"{r['ce_m36_pp_per_lakh_total']:.3f}" if pd.notna(r["ce_m36_pp_per_lakh_total"]) else "—"
        ce_m = f"{r['ce_mean36_pp_per_lakh_total']:.3f}" if pd.notna(r["ce_mean36_pp_per_lakh_total"]) else "—"
        lines.append(
            f"| {r['scenario']} | {r['gain_m36_pp']:+.2f} | {r['gain_mean36_pp']:+.2f} "
            f"| {r['total_spend_lakhs']:.3f} | {ce_m36} | {ce_m} |"
        )

    lines.extend([
        "",
        "## 3. Tipping-Point Sweep (E3: s0 = 0% to 60%)",
        f"- **36-month range:** {s0_0['final_seg_36m']*100:.2f}% (at s0=0%) to {s0_60['final_seg_36m']*100:.2f}% (at s0=60%).",
        f"- **120-month range:** {s0_0['final_seg_120m']*100:.2f}% (at s0=0%) to {s0_60['final_seg_120m']*100:.2f}% (at s0=60%).",
        f"- **Steepest 5% step (120m):** +{jump_pp:.2f} pp between s0={s0_lo*100:.0f}% and s0={s0_hi*100:.0f}% (median step: +{med_jump_pp:.2f} pp). Curve is a smooth S-curve without a sharp discontinuous jump.",
        "",
        "## 4. Policy Synergy: Bliss Independence (Main) & Simple Ratio (Secondary)",
        "| Combination | Metric | Actual Seg | Expected Bliss Seg | Bliss Synergy (pp, 95% CI) | Simple Ratio (95% CI) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in e4_df.iterrows():
        lines.append(
            f"| {r['combination']} | {r['metric']} | {r['actual_comb_seg']*100:.2f}% | {r['expected_bliss_seg']*100:.2f}% "
            f"| {r['bliss_synergy_pp']:+.2f} [{r['bliss_ci_95_low']:+.2f}, {r['bliss_ci_95_high']:+.2f}] "
            f"| {r['synergy_index']:.3f} [{r['ci_95_low']:.3f}, {r['ci_95_high']:.3f}] |"
        )

    lines.extend([
        "",
        "## 5. Equity by Income Group (E5)",
        "| Scenario | M36 Low | M36 Mid | M36 High | M36 Gap (High-Low, pp) | Mean HH Cost Low (INR) | Mean HH Cost High (INR) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in e5_df.iterrows():
        lines.append(
            f"| {r['scenario']} | {r['seg_low_m36']*100:.2f}% | {r['seg_mid_m36']*100:.2f}% | {r['seg_high_m36']*100:.2f}% "
            f"| {r['seg_gap_high_minus_low_m36']*100:+.2f} | {r['hh_cost_low_mean36']:.2f} | {r['hh_cost_high_mean36']:.2f} |"
        )

    if rob_df is not None:
        lines.extend([
            "",
            "## 6. Parameter Robustness Across (b0, b2, b3) Sets",
            "| Parameter Set | Spearman rho (Mean Seg Rank) | Spearman rho (M36 CE Rank) | Top Policy by M36 CE |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for pset, grp in rob_df.groupby("param_set", sort=False):
            rho_s = float(grp["spearman_rho_mean_seg"].iloc[0])
            rho_c = float(grp["spearman_rho_ce_m36"].iloc[0])
            top_ce_scen = str(
                grp.dropna(subset=["ce_m36_pp_per_lakh_total"])
                .sort_values("ce_m36_pp_per_lakh_total", ascending=False)["scenario"]
                .iloc[0]
            )
            lines.append(f"| {pset} | {rho_s:.4f} | {rho_c:.4f} | {top_ce_scen} |")

    # Five plain-language findings grounded in the exact numbers
    all_bliss_m36 = e4_df[(e4_df["combination"] == "All combined") & (e4_df["metric"] == "m36")].iloc[0]
    fc_bliss_mean36 = e4_df[(e4_df["combination"] == "Fine+Campaign") & (e4_df["metric"] == "mean36")].iloc[0]
    fc_bliss_m36 = e4_df[(e4_df["combination"] == "Fine+Campaign") & (e4_df["metric"] == "m36")].iloc[0]
    payt_eq = e5_df[e5_df["scenario"] == "PAYT"].iloc[0]
    fine_eq = e5_df[e5_df["scenario"] == "Fine"].iloc[0]
    rew_eq = e5_df[e5_df["scenario"] == "Reward"].iloc[0]

    lines.extend([
        "",
        "## Five Plain-Language Findings",
        f"1. **PAYT and Awareness Campaigns deliver the most segregation per rupee spent (RQ1):** "
        f"`{best_ce['scenario']}` gains **{best_ce['ce_m36_pp_per_lakh_total']:.2f} pp** at Month 36 per INR 1 lakh of total municipal expenditure "
        f"(+{best_ce['gain_m36_pp']:.2f} pp on INR {best_ce['total_spend_lakhs']:.2f} lakh), followed by `{second_ce['scenario']}` "
        f"(**{second_ce['ce_m36_pp_per_lakh_total']:.2f} pp/lakh**). `{best_abs_single['scenario']}` reaches the highest single-policy rate "
        f"(**{best_abs_single['seg_m36']*100:.1f}%**) but costs INR {best_abs_single['total_spend_lakhs']:.1f} lakh.",
        f"2. **Fine+Campaign shows transient Bliss synergy over 36 months, whereas larger bundles show redundancy (RQ2):** "
        f"Measured against Bliss independence, `Fine+Campaign` exceeds expected combined segregation by "
        f"**{fc_bliss_mean36['bliss_synergy_pp']:+.2f} pp** on the 36-month average (95% CI [{fc_bliss_mean36['bliss_ci_95_low']:+.2f}, {fc_bliss_mean36['bliss_ci_95_high']:+.2f}]), "
        f"showing faster early ramp-up when fines reinforce outreach; by Month 36 (`{fc_bliss_m36['bliss_synergy_pp']:+.2f} pp`) and across all larger bundles "
        f"(`All combined` Month-36 Bliss difference **{all_bliss_m36['bliss_synergy_pp']:+.2f} pp**, simple ratio {all_bliss_m36['synergy_index']:.3f}), "
        f"policies exhibit sub-additive redundancy because individual levers already approach 90%.",
        f"3. **Peer influence produces a smooth S-curve rather than a sudden knife-edge jump (RQ3):** "
        f"Raising initial segregators `s0` from 0% to 60% lifts 120-month Baseline adoption smoothly from {s0_0['final_seg_120m']*100:.1f}% to {s0_60['final_seg_120m']*100:.1f}%, "
        f"with a maximum 5%-step increase of only **+{jump_pp:.2f} pp** (between {s0_lo*100:.0f}% and {s0_hi*100:.0f}%), reflecting heterogeneous household thresholds and stochastic choice.",
        f"4. **Financial levers reverse the income segregation gap, but differ sharply in household burden (RQ4):** "
        f"Under `Fine`, Low-income households segregate less ({fine_eq['seg_low_m36']*100:.1f}% vs {fine_eq['seg_high_m36']*100:.1f}% High) while paying slightly more "
        f"(INR {fine_eq['hh_cost_low_mean36']:.2f} vs INR {fine_eq['hh_cost_high_mean36']:.2f}/mo). `PAYT` reverses the participation gap "
        f"({payt_eq['seg_low_m36']*100:.1f}% Low vs {payt_eq['seg_high_m36']*100:.1f}% High) but raises Low-income costs to INR {payt_eq['hh_cost_low_mean36']:.2f}/mo, "
        f"whereas `Reward` achieves high adoption ({rew_eq['seg_low_m36']*100:.1f}% Low) while cutting Low-income monthly cost to INR {rew_eq['hh_cost_low_mean36']:.2f}.",
        f"5. **Behavioral conformity and effort dominate enforcement fine size:** "
        f"In sensitivity analysis on `Fine`, `{top_oat_param}` produces a **{top_oat_swing:.1f} pp** OAT swing and `{top_lhs['parameter']}` has the strongest "
        f"global Spearman correlation ($\\rho = {top_lhs['spearman_rho_m36']:+.3f}$, $p = {top_lhs['p_value_m36']:.2e}$), whereas nominal `fine_amount` "
        f"is weak globally when detection probability is below credibility.",
    ])

    (results_dir / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze results and generate 300-dpi figures.")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    set_academic_style()

    df_e1 = pd.read_csv(results_dir / "results.csv")
    e2_df = pd.read_csv(results_dir / "e2_cost_effectiveness.csv")
    e3_df = pd.read_csv(results_dir / "e3_tipping_point.csv")
    e4_df = pd.read_csv(results_dir / "e4_synergy.csv")
    e5_df = pd.read_csv(results_dir / "e5_equity.csv")
    e6_oat = pd.read_csv(results_dir / "e6_sensitivity_oat.csv")
    e6_lhs = pd.read_csv(results_dir / "e6_sensitivity_lhs.csv")
    rob_path = results_dir / "robustness.csv"
    rob_df = pd.read_csv(rob_path) if rob_path.exists() else None

    kw_stats, df_ci, df_pairs = run_statistical_tests(df_e1, results_dir)

    plot_fig1_trajectories(df_e1, fig_dir)
    plot_fig2_final_segregation(df_ci, fig_dir)
    plot_fig3_cost_effectiveness(e2_df, fig_dir)
    plot_fig4_tipping_point(e3_df, fig_dir)
    plot_fig5_synergy(e4_df, fig_dir)
    plot_fig6_equity(e5_df, fig_dir)
    plot_fig7_sensitivity(e6_oat, e6_lhs, fig_dir)
    plot_fig8_network(fig_dir)

    write_results_summary(
        results_dir=results_dir,
        kw_stats=kw_stats,
        df_ci=df_ci,
        df_pairs=df_pairs,
        e2_df=e2_df,
        e3_df=e3_df,
        e4_df=e4_df,
        e5_df=e5_df,
        e6_oat=e6_oat,
        e6_lhs=e6_lhs,
        rob_df=rob_df,
    )
    print(f"Generated 8 figures in {fig_dir}, statistical CSVs, and {results_dir / 'results_summary.md'}.")


if __name__ == "__main__":
    main()
