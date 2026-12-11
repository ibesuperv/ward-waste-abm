"""
Presentation-Grade Streamlit Demo UI for the Ward Source-Segregation ABM.

Designed for live project demonstrations and faculty viva evaluations:
    1. Overview & Architecture: Problem statement, RQ1-RQ4 cards, 5,000-agent
       behavioral model diagram, and transparent ASSUMPTION disclosure.
    2. Live Policy Simulator (A vs. B): Side-by-side 5,000-household live runs
       comparing any two policies (or custom policy mix) in < 1 second with
       KPI deltas, trajectory comparison, income breakdown, and network views.
    3. Research Findings (RQ1-RQ4): Clean headline badges, publication figures,
       and compact verified summary tables from ./results.
    4. Verification & Robustness: Interactive live pytest runner, Kruskal-Wallis /
       Bonferroni stats, OAT/LHS sensitivity, and 4-set parameter robustness.
    5. Policy Takeaways & Limitations: Actionable municipal insights + ODD reference.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

from simulation import PolicySpec, SCENARIO_REGISTRY, WardConfig, WardModel


RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

st.set_page_config(
    page_title="Ward Waste Segregation ABM — Project Demo",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean academic presentation styling
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f4c5c 0%, #1b7f79 100%);
        color: #ffffff;
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 76, 92, 0.18);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 0.96rem;
        opacity: 0.94;
        margin: 0;
    }
    .rq-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1b7f79;
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .rq-title {
        font-weight: 700;
        color: #0f4c5c;
        font-size: 0.98rem;
        margin-bottom: 0.25rem;
    }
    .rq-body {
        color: #334155;
        font-size: 0.90rem;
        margin: 0;
    }
    .takeaway-card {
        background-color: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .warn-card {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_csv(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_text(path_str: str) -> str | None:
    p = Path(path_str)
    return p.read_text(encoding="utf-8") if p.exists() else None


def plot_network_pair(
    model_a: WardModel,
    label_a: str,
    model_b: WardModel,
    label_b: str,
    seed: int,
) -> plt.Figure:
    """Plot side-by-side 200-household Watts-Strogatz state snapshots."""
    n_sample = min(200, model_a.config.n_households)
    nodes = list(range(n_sample))
    sub = model_a.graph.subgraph(nodes).copy()
    init_pos = nx.circular_layout(sub)
    pos = nx.spring_layout(sub, pos=init_pos, iterations=30, seed=seed, k=0.25)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, mdl, lbl in [(axes[0], model_a, label_a), (axes[1], model_b, label_b)]:
        states = mdl.segregates[nodes]
        colors = ["#1B9E77" if s == 1 else "#D95F02" for s in states]
        nx.draw_networkx_edges(sub, pos, ax=ax, alpha=0.22, width=0.6, edge_color="#94a3b8")
        nx.draw_networkx_nodes(
            sub, pos, ax=ax, node_color=colors, node_size=34, linewidths=0.3, edgecolors="white"
        )
        pct_s = float(np.mean(states) * 100.0)
        pct_w = float(np.mean(mdl.segregates) * 100.0)
        ax.set_title(
            f"{lbl} (Month {mdl.config.n_months})\n"
            f"Sample(200): {pct_s:.1f}% | Ward(5,000): {pct_w:.1f}%",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.axis("off")

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", label="Segregating", markerfacecolor="#1B9E77", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Non-segregating", markerfacecolor="#D95F02", markersize=8),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    return fig


def plot_comparison_trajectories(
    df_a: pd.DataFrame,
    label_a: str,
    df_b: pd.DataFrame,
    label_b: str,
) -> plt.Figure:
    """Plot clean side-by-side trajectories for Scenario A vs Scenario B."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    ax1.plot(df_a["month"], df_a["seg_rate"] * 100, lw=2.4, color="#64748b", label=f"{label_a} (Overall)")
    ax1.plot(df_b["month"], df_b["seg_rate"] * 100, lw=2.6, color="#1B9E77", label=f"{label_b} (Overall)")
    ax1.plot(df_b["month"], df_b["seg_rate_low"] * 100, "--", lw=1.4, color="#D95F02", label=f"{label_b} (Low Inc.)")
    ax1.plot(df_b["month"], df_b["seg_rate_high"] * 100, ":", lw=1.6, color="#1F78B4", label=f"{label_b} (High Inc.)")
    ax1.set_title("Household Source Segregation Over Time", fontweight="bold")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Segregation Rate (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, fontsize=8.5)

    # Income-group final month comparison
    groups = ["Low (40%)", "Middle (40%)", "High (20%)"]
    vals_a = [
        df_a.iloc[-1]["seg_rate_low"] * 100,
        df_a.iloc[-1]["seg_rate_mid"] * 100,
        df_a.iloc[-1]["seg_rate_high"] * 100,
    ]
    vals_b = [
        df_b.iloc[-1]["seg_rate_low"] * 100,
        df_b.iloc[-1]["seg_rate_mid"] * 100,
        df_b.iloc[-1]["seg_rate_high"] * 100,
    ]
    x = np.arange(len(groups))
    w = 0.34
    b1 = ax2.bar(x - w / 2, vals_a, width=w, color="#64748b", label=label_a)
    b2 = ax2.bar(x + w / 2, vals_b, width=w, color="#1B9E77", label=label_b)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Final-Month Segregation (%)")
    ax2.set_title(f"Final-Month Equity by Income (Month {int(df_b.iloc[-1]['month'])})", fontweight="bold")
    ax2.grid(alpha=0.25, linestyle="--", axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    return fig


def page_overview() -> None:
    """Section 1: Executive overview for the examiner."""
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">Behavioral Agent-Based Modeling of Source-Segregation Policies in an Indian Urban Ward</div>
            <p class="hero-sub">
                Solid Waste Management — Experiential Learning Project &nbsp;|&nbsp;
                100% Software Simulation &nbsp;|&nbsp; 5,000 Households &nbsp;|&nbsp; ODD Protocol
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Simulated Ward Size", "5,000 Homes", "40% Low / 40% Mid / 20% High")
    k2.metric("Social Network", "Watts-Strogatz", "k = 8 neighbors, p = 0.1")
    k3.metric("Policy Scenarios", "9 Scenarios", "30 common random seeds")
    k4.metric("Single-Run Speed", "< 0.6 sec", "Vectorized NumPy + SciPy")

    st.markdown("### Why This Problem & How It Works")
    c_left, c_right = st.columns([1.15, 1.0])

    with c_left:
        st.markdown(
            """
            <div class="rq-card">
                <div class="rq-title">RQ1 — Cost-Effectiveness</div>
                <p class="rq-body">Which single policy (Fines, PAYT, Rewards, Campaigns, or Door-to-Door pickup) raises segregation the most per rupee spent?</p>
            </div>
            <div class="rq-card">
                <div class="rq-title">RQ2 — Policy Interactions</div>
                <p class="rq-body">Do combined policy packages produce Bliss synergy or diminishing returns?</p>
            </div>
            <div class="rq-card">
                <div class="rq-title">RQ3 — Peer Tipping Points</div>
                <p class="rq-body">Is there a critical initial fraction of segregators after which peer effects make segregation self-sustaining?</p>
            </div>
            <div class="rq-card">
                <div class="rq-title">RQ4 — Income Equity</div>
                <p class="rq-body">Are policies fair across Low-, Middle-, and High-income groups in both adoption and net household cost?</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_right:
        st.markdown("#### Behavioral Decision Engine (Every Month $t = 1 \\dots 36$)")
        st.latex(r"P(S_{i,t} = 1) = \sigma(U_{i,t}) = \frac{1}{1 + e^{-U_{i,t}}}")
        st.latex(
            r"U_{i,t} = b_0 + b_1 A_{i,t} + b_2 \bar{S}_{\mathcal{N}(i), t-1} c_i + b_3 H_{i,t} - b_4 \epsilon_i E_{i,t} + \text{PolicyTerms}_{i,t}"
        )
        st.markdown(
            """
            - **Habit Formation:** Grows when segregating ($\\alpha_H=0.18$), decays on relapse ($\\beta_H=0.25$).
            - **Policy Fatigue:** Campaign impact decays over time; weak fines ($p_{\\text{det}}=0.12 < 0.20$) lose credibility.
            - **Bin Contamination:** Segregating bins can still contain mixed waste depending on awareness and habit.
            """
        )
        st.markdown(
            """
            <div class="warn-card">
                <strong>Methodological Honesty:</strong> No external empirical dataset is used. Every parameter is explicitly labeled as an
                <code>ASSUMPTION</code> in <code>odd_protocol.md</code>, logged to <code>params_used.json</code>, and tested across four parameter sets in <code>robustness.py</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_live_simulator() -> None:
    """Section 2: Interactive A vs. B live simulation comparison."""
    st.markdown("## 🧪 Live Policy Simulator (Side-by-Side Comparison)")
    st.caption(
        "Compare any two policies live on the exact same 5,000-household ward (common random seed)."
    )

    c_sel1, c_sel2, c_sel3, c_sel4 = st.columns([1.2, 1.2, 0.8, 0.8])
    scenarios = list(SCENARIO_REGISTRY.keys())
    with c_sel1:
        scen_a = st.selectbox("Reference Policy (A)", scenarios, index=0)
    with c_sel2:
        mode_b = st.radio("Target Policy (B) Mode", ["Preset", "Custom Mix"], horizontal=True)
    with c_sel3:
        seed = st.number_input("Seed", min_value=0, max_value=99999, value=42, step=1)
    with c_sel4:
        horizon = st.selectbox("Horizon (Months)", [12, 24, 36, 60, 120], index=2)

    policy_b_override = None
    if mode_b == "Preset":
        scen_b = st.selectbox("Target Policy (B)", scenarios, index=scenarios.index("PAYT"))
    else:
        scen_b = "Custom Mix"
        t1, t2, t3, t4, t5 = st.columns(5)
        f_on = t1.checkbox("Fine", True)
        p_on = t2.checkbox("PAYT", False)
        r_on = t3.checkbox("Reward", False)
        c_on = t4.checkbox("Campaign", True)
        d_on = t5.checkbox("Door-to-door", False)
        policy_b_override = PolicySpec(
            fine=int(f_on), payt=int(p_on), reward=int(r_on), campaign=int(c_on), door_to_door=int(d_on)
        )

    with st.expander("Adjust Behavioral & Policy Assumptions (Optional)", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        s0_pct = p1.slider("Initial Segregators s0 (%)", 0, 60, 15, step=5)
        b2 = p2.slider("Peer Conformity b2", 4.0, 10.0, 8.0, step=0.5)
        p_det = p3.slider("Fine Detection Prob", 0.05, 0.35, 0.12, step=0.01)
        payt_diff = p4.slider("PAYT Fee Diff (INR)", 50, 250, 100, step=10)

    cfg = WardConfig(
        s0=s0_pct / 100.0,
        n_months=int(horizon),
        b2=float(b2),
        p_det_0=float(p_det),
        payt_diff_base=float(payt_diff),
        params_log_path="params_used.json",
    )

    t0 = time.perf_counter()
    model_a = WardModel(config=cfg, scenario=scen_a, seed=int(seed))
    df_a = model_a.run()
    model_b = WardModel(config=cfg, scenario=scen_b, seed=int(seed), policy=policy_b_override)
    df_b = model_b.run()
    elapsed = time.perf_counter() - t0

    fin_a, fin_b = df_a.iloc[-1], df_b.iloc[-1]
    seg_a, seg_b = fin_a["seg_rate"] * 100.0, fin_b["seg_rate"] * 100.0
    cont_a, cont_b = fin_a["contamination"] * 100.0, fin_b["contamination"] * 100.0
    spend_b_lakh = df_b["municipal_cost"].sum() / 100_000.0
    hh_a, hh_b = df_a["household_cost"].mean(), df_b["household_cost"].mean()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"{scen_b} Final Seg", f"{seg_b:.1f}%", f"{seg_b - seg_a:+.1f} pp vs {scen_a}")
    k2.metric(f"{scen_b} Contamination", f"{cont_b:.1f}%", f"{cont_b - cont_a:+.1f} pp", delta_color="inverse")
    k3.metric(f"{scen_b} Municipal Spend", f"Rs {spend_b_lakh:.2f} L", f"Over {horizon} months")
    k4.metric("Mean HH Net Cost", f"Rs {hh_b:.1f}/mo", f"{hh_b - hh_a:+.1f} vs {scen_a}", delta_color="inverse")
    k5.metric("Dual-Run Time", f"{elapsed:.3f}s", "10,000 total agents")

    fig_traj = plot_comparison_trajectories(df_a, scen_a, df_b, scen_b)
    st.pyplot(fig_traj, width="stretch")
    plt.close(fig_traj)

    st.markdown("#### Live Neighborhood Network State (200 Sampled Households)")
    fig_net = plot_network_pair(model_a, scen_a, model_b, scen_b, seed=int(seed))
    st.pyplot(fig_net, width="stretch")
    plt.close(fig_net)


def page_research_findings() -> None:
    """Section 3: Precomputed RQ1-RQ4 charts and verified tables."""
    st.markdown("## 📊 Research Findings (30 Common Random Seeds × 9 Scenarios)")

    e2_df = load_csv(str(RESULTS_DIR / "e2_cost_effectiveness.csv"))
    e3_df = load_csv(str(RESULTS_DIR / "e3_tipping_point.csv"))
    e4_df = load_csv(str(RESULTS_DIR / "e4_synergy.csv"))
    e5_df = load_csv(str(RESULTS_DIR / "e5_equity.csv"))
    stats_ci = load_csv(str(RESULTS_DIR / "stats_scenario_ci.csv"))

    if e2_df is None:
        st.warning("Run `python experiments.py` and `python analysis.py` first to populate `results/`.")
        return

    rq_choice = st.radio(
        "Jump to Research Question:",
        [
            "RQ1: Cost-Effectiveness",
            "RQ2: Policy Synergy (Bliss)",
            "RQ3: Tipping-Point S-Curve",
            "RQ4: Income Equity",
        ],
        horizontal=True,
    )

    if rq_choice == "RQ1: Cost-Effectiveness":
        st.success("**Finding (RQ1):** `PAYT` delivers the highest return (**6.28 pp / Rs 1 lakh**), followed by `Campaign` (**5.23 pp / Rs 1 lakh**). `Door-to-door` reaches the highest single-policy rate (**92.6%**) at Rs 43.2 lakh.")
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(FIGURES_DIR / "fig1_segregation_trajectories.png"), width="stretch")
        with c2:
            st.image(str(FIGURES_DIR / "fig3_cost_effectiveness.png"), width="stretch")
        with st.expander("View Scenario 95% CIs & Cost-Effectiveness Table"):
            if stats_ci is not None:
                st.dataframe(stats_ci, width="stretch", hide_index=True)
            st.dataframe(e2_df, width="stretch", hide_index=True)

    elif rq_choice == "RQ2: Policy Synergy (Bliss)":
        st.info("**Finding (RQ2):** Using **Bliss independence** to adjust for the 100% ceiling, `Fine+Campaign` achieves **+1.88 pp genuine synergy** (95% CI `[+1.71, +2.07]`) over the 36-month average, while Month-36 and multi-incentive bundles show redundancy (`-0.67` to `-2.97 pp`).")
        st.image(str(FIGURES_DIR / "fig5_synergy_bliss.png"), width="stretch")
        if e4_df is not None:
            with st.expander("View Exact Synergy Table (Bliss + Secondary Ratio)"):
                st.dataframe(e4_df, width="stretch", hide_index=True)

    elif rq_choice == "RQ3: Tipping-Point S-Curve":
        st.info("**Finding (RQ3):** Across both 36-month (`17.3% -> 63.2%`) and 120-month (`41.1% -> 66.6%`) horizons, peer conformity produces a **smooth S-curve** with no sharp jump (steepest 5% step is **+3.41 pp** at `s0 = 25% -> 30%`).")
        st.image(str(FIGURES_DIR / "fig4_tipping_point_scurve.png"), width="stretch")
        if e3_df is not None:
            with st.expander("View E3 Tipping-Point Data"):
                st.dataframe(e3_df, width="stretch", hide_index=True)

    else:
        st.success("**Finding (RQ4):** `Fine` leaves Low-income homes behind (`40.2%` vs `48.4%` High) while charging more (`Rs 83.30` vs `Rs 81.39/mo`). Financial incentives (`PAYT`, `Reward`) reverse the adoption gap; `Reward` cuts Low-income monthly cost to **Rs 11.31**.")
        st.image(str(FIGURES_DIR / "fig6_equity_by_income.png"), width="stretch")
        if e5_df is not None:
            with st.expander("View Income-Group Equity Data"):
                st.dataframe(e5_df, width="stretch", hide_index=True)


def page_validation_robustness() -> None:
    """Section 4: Live pytest runner, stats, sensitivity, and robustness."""
    st.markdown("## ✅ Verification, Sensitivity & Robustness")

    c_test, c_stat = st.columns([1.0, 1.2])
    with c_test:
        st.markdown("#### 1. Live Automated Unit Tests (`pytest`)")
        if st.button("▶ Run 4 Unit Tests Now", type="primary"):
            with st.spinner("Running pytest simulation.py -v ..."):
                res = subprocess.run(
                    [sys.executable, "-m", "pytest", "simulation.py", "-v"],
                    capture_output=True,
                    text=True,
                )
            if res.returncode == 0:
                st.success("All 4 unit tests PASSED!")
            else:
                st.error("Unit tests failed!")
            st.code(res.stdout + ("\n" + res.stderr if res.stderr else ""), language="text")
        else:
            st.info("Click above during the demo to verify sigmoid bounds, Watts-Strogatz degree, seed reproducibility, and policy dominance live.")

    with c_stat:
        st.markdown("#### 2. Non-Parametric Statistical Significance")
        st.markdown(
            """
            - **Kruskal-Wallis (36m Mean):** $H = 263.65$, $p = 2.19 \\times 10^{-52}$
            - **Kruskal-Wallis (Month-36):** $H = 261.25$, $p = 7.09 \\times 10^{-52}$
            - **Pairwise Mann-Whitney U (Bonferroni $\\alpha=0.05/36$):** **34 of 36** pairs differ significantly at Month 36 (only `PAYT` vs `Fine+Campaign` and `Reward` vs `Campaign` are tied).
            """
        )

    st.markdown("#### 3. Sensitivity & Network Diffusion")
    f1, f2 = st.columns(2)
    with f1:
        st.image(str(FIGURES_DIR / "fig7_sensitivity_tornado.png"), caption="Fig 7: OAT Tornado & LHS Global Sensitivity", width="stretch")
    with f2:
        st.image(str(FIGURES_DIR / "fig8_network_evolution.png"), caption="Fig 8: 200-Household Diffusion (Months 0, 12, 36)", width="stretch")

    rob_df = load_csv(str(RESULTS_DIR / "robustness.csv"))
    if rob_df is not None:
        st.markdown("#### 4. Parameter Robustness Across Four `(b0, b2, b3)` Sets")
        summary_rob = (
            rob_df.groupby("param_set", sort=False)
            .agg(
                spearman_rho_mean_seg=("spearman_rho_mean_seg", "first"),
                spearman_rho_ce_m36=("spearman_rho_ce_m36", "first"),
            )
            .reset_index()
        )
        st.dataframe(summary_rob, width="stretch", hide_index=True)


def page_recommendations() -> None:
    """Section 5: Policy takeaways, limitations, and ODD reference."""
    st.markdown("## 🎯 Policy Recommendations & Model Transparency")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="takeaway-card">
                <h4>1. Best Value: PAYT + Campaign</h4>
                <p><strong>PAYT</strong> (6.28 pp/lakh) and <strong>IEC Campaigns</strong> (5.23 pp/lakh) give the highest segregation per rupee. Pairing campaigns with enforcement yields +1.88 pp early Bliss synergy.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="takeaway-card">
                <h4>2. Protect Equity via Rewards</h4>
                <p>Flat <strong>Fines</strong> are regressive and fail under weak detection. Pair user-fee differentials with <strong>clean-bin rebates</strong> so Low-income households pay less (Rs 11–16/mo) while segregating >90%.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="takeaway-card">
                <h4>3. Target Effort & Peer Norms</h4>
                <p>Sensitivity analysis shows <strong>conformity</strong> (&rho; = +0.70) and <strong>effort</strong> (&rho; = -0.54) drive adoption far more than nominal fine size (&rho; = -0.01).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Key Limitations & Academic Integrity")
    st.markdown(
        """
        1. **Synthetic Parameters (`ASSUMPTION`):** All behavioral weights and costs are stylized assumptions calibrated for qualitative comparative insights, not econometric point forecasts.
        2. **Uniform Income Placement:** Income groups are distributed randomly on the Watts-Strogatz network rather than spatially clustered slums/gated colonies.
        3. **Omitted Informal Sector:** Does not model *kabadiwalas* / informal dry-waste pickers or inspector capacity dilution under mass non-compliance.
        """
    )

    with st.expander("📘 View Full ODD Protocol & Assumption Table (`odd_protocol.md`)"):
        odd_txt = load_text("odd_protocol.md")
        if odd_txt:
            st.markdown(odd_txt)

    with st.expander("🎤 View Spoken Viva Demo Script (`DEMO_SCRIPT.md`)"):
        demo_txt = load_text("DEMO_SCRIPT.md")
        if demo_txt:
            st.markdown(demo_txt)


def main() -> None:
    with st.sidebar:
        st.markdown("### 🎓 Presentation Navigator")
        step = st.radio(
            "Select Demo Step:",
            [
                "1. Project Overview & Model",
                "2. Live Simulator (A vs B)",
                "3. Research Findings (RQ1–RQ4)",
                "4. Tests, Sensitivity & Robustness",
                "5. Policy Takeaways & Docs",
            ],
        )
        st.divider()
        st.caption(
            "**Repo:** `ibesuperv/ward-waste-abm`\n\n"
            "**Stack:** Python, NumPy, SciPy, NetworkX, Pandas, Matplotlib, Streamlit"
        )

    if step.startswith("1."):
        page_overview()
    elif step.startswith("2."):
        page_live_simulator()
    elif step.startswith("3."):
        page_research_findings()
    elif step.startswith("4."):
        page_validation_robustness()
    else:
        page_recommendations()


if __name__ == "__main__":
    main()
