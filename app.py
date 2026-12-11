"""
Interactive Streamlit Dashboard for the Ward Source-Segregation ABM.

Provides:
    1. Live Simulation Lab: run WardModel interactively with scenario selection,
       custom policy toggles, parameter sliders, KPI cards, trajectory charts,
       and a 200-household network state snapshot.
    2. Research Findings (RQ1-RQ4): interactive tables and 300-dpi figures from
       ./results (E1-E6, Bliss synergy, Kruskal-Wallis/Mann-Whitney stats, and
       parameter robustness).
    3. ODD Protocol & Equations viewer (from odd_protocol.md).
    4. Live Viva & Demo Script viewer (from DEMO_SCRIPT.md).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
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
    page_title="Ward Waste Segregation ABM",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_csv(path_str: str) -> pd.DataFrame | None:
    """Load a CSV file if present on disk."""
    p = Path(path_str)
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data
def load_text(path_str: str) -> str | None:
    """Load a Markdown or text file if present on disk."""
    p = Path(path_str)
    if not p.exists():
        return None
    return p.read_text(encoding="utf-8")


def render_network_snapshot(model: WardModel, seed: int) -> plt.Figure:
    """Render a 200-node Watts-Strogatz snapshot colored by final segregation state."""
    sample_nodes = list(range(min(200, model.config.n_households)))
    sub = model.graph.subgraph(sample_nodes).copy()
    states = model.segregates[sample_nodes]

    init_pos = nx.circular_layout(sub)
    pos = nx.spring_layout(sub, pos=init_pos, iterations=30, seed=seed, k=0.25)
    colors = ["#1B9E77" if s == 1 else "#D95F02" for s in states]

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    nx.draw_networkx_edges(sub, pos, ax=ax, alpha=0.22, width=0.6, edge_color="#888888")
    nx.draw_networkx_nodes(
        sub, pos, ax=ax, node_color=colors, node_size=36, linewidths=0.3, edgecolors="white"
    )
    sample_pct = float(np.mean(states) * 100.0)
    ward_pct = float(np.mean(model.segregates) * 100.0)
    ax.set_title(
        f"200-Household Sample at Month {model.config.n_months}\n"
        f"Sample: {sample_pct:.1f}% Segregating | Full Ward (5,000): {ward_pct:.1f}%",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.axis("off")
    fig.tight_layout()
    return fig


def render_live_lab() -> None:
    """Tab 1: Interactive live WardModel runner."""
    st.subheader("Live Simulation Lab (Vectorized 5,000-Household Ward ABM)")
    st.caption(
        "Runs `WardModel` from `simulation.py` live in ~0.5s. "
        "All default parameters are `ASSUMPTION` values calibrated in `odd_protocol.md`."
    )

    with st.sidebar:
        st.header("Simulation Controls")
        mode = st.radio(
            "Policy Mode",
            ["Preset Scenario", "Custom Policy Mix"],
            horizontal=True,
        )
        if mode == "Preset Scenario":
            scenario_name = st.selectbox(
                "Select Scenario",
                list(SCENARIO_REGISTRY.keys()),
                index=list(SCENARIO_REGISTRY.keys()).index("PAYT"),
            )
            policy_override = None
        else:
            scenario_name = "Custom"
            c_fine = st.checkbox("Fine Enforcement", value=True)
            c_payt = st.checkbox("PAYT Fee Differential", value=False)
            c_rew = st.checkbox("Clean-Bin Reward", value=False)
            c_camp = st.checkbox("Awareness Campaign", value=True)
            c_d2d = st.checkbox("Door-to-Door Segregated Pickup", value=False)
            policy_override = PolicySpec(
                fine=int(c_fine),
                payt=int(c_payt),
                reward=int(c_rew),
                campaign=int(c_camp),
                door_to_door=int(c_d2d),
            )

        seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)
        s0_pct = st.slider("Initial Segregating Households s0 (%)", 0, 60, 15, step=5)
        n_months = st.slider("Time Horizon (Months)", 12, 120, 36, step=12)

        with st.expander("Behavioral & Policy Parameters (ASSUMPTION)", expanded=False):
            b0 = st.slider("Baseline intercept b0", -3.0, -1.0, -2.3, step=0.1)
            b2 = st.slider("Peer conformity weight b2", 4.0, 10.0, 8.0, step=0.5)
            b3 = st.slider("Habit weight b3", 1.0, 4.0, 3.0, step=0.2)
            fine_amt = st.slider("Fine amount (INR)", 100, 1000, 250, step=50)
            p_det_0 = st.slider("Detection probability p_det_0", 0.05, 0.35, 0.12, step=0.01)
            payt_diff = st.slider("PAYT base fee differential (INR)", 50, 250, 100, step=10)
            rew_amt = st.slider("Monthly reward (INR)", 40, 200, 80, step=10)
            eta_d2d = st.slider("D2D effort reduction", 0.35, 0.75, 0.55, step=0.05)

    cfg = WardConfig(
        s0=s0_pct / 100.0,
        n_months=n_months,
        b0=b0,
        b2=b2,
        b3=b3,
        fine_amount=float(fine_amt),
        p_det_0=float(p_det_0),
        payt_diff_base=float(payt_diff),
        reward_amount=float(rew_amt),
        eta_d2d=float(eta_d2d),
        params_log_path="params_used.json",
    )

    t0 = time.perf_counter()
    model = WardModel(config=cfg, scenario=scenario_name, seed=int(seed), policy=policy_override)
    df = model.run()
    elapsed = time.perf_counter() - t0

    final_row = df.iloc[-1]
    mean_seg = float(df["seg_rate"].mean() * 100.0)
    final_seg = float(final_row["seg_rate"] * 100.0)
    final_contam = float(final_row["contamination"] * 100.0)
    total_spend_lakh = float(df["municipal_cost"].sum() / 100_000.0)
    mean_hh_cost = float(df["household_cost"].mean())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"Month-{n_months} Segregation", f"{final_seg:.1f}%", f"Mean: {mean_seg:.1f}%")
    k2.metric(f"Month-{n_months} Contamination", f"{final_contam:.1f}%")
    k3.metric("Gross Municipal Spend", f"Rs {total_spend_lakh:.2f} L")
    k4.metric("Mean Household Cost", f"Rs {mean_hh_cost:.1f}/mo")
    k5.metric("Simulation Runtime", f"{elapsed:.3f}s", "5,000 agents")

    col_left, col_right = st.columns([1.35, 1.0])

    with col_left:
        st.markdown("#### Monthly Segregation Trajectory (Overall & by Income Group)")
        chart_df = pd.DataFrame({
            "Overall (%)": df["seg_rate"] * 100.0,
            "Low Income 40% (%)": df["seg_rate_low"] * 100.0,
            "Middle Income 40% (%)": df["seg_rate_mid"] * 100.0,
            "High Income 20% (%)": df["seg_rate_high"] * 100.0,
        }).set_index(df["month"])
        st.line_chart(chart_df, height=310)

        st.markdown("#### Contamination Rate & Mean Household Cost Over Time")
        sub_df = pd.DataFrame({
            "Contamination (%)": df["contamination"] * 100.0,
            "Low-Income HH Cost (INR)": df["household_cost_low"],
            "High-Income HH Cost (INR)": df["household_cost_high"],
        }).set_index(df["month"])
        st.line_chart(sub_df, height=240)

    with col_right:
        st.markdown("#### Neighborhood Network Diffusion Snapshot")
        fig_net = render_network_snapshot(model, seed=int(seed))
        st.pyplot(fig_net, width="stretch")
        plt.close(fig_net)

        with st.expander("View Monthly Output Table (Last 12 Months)"):
            st.dataframe(df.tail(12), width="stretch", hide_index=True)


def render_research_findings() -> None:
    """Tab 2: Precomputed RQ1-RQ4 CSVs, stats, and 300-dpi PNG figures."""
    st.subheader("Research Results Across 30 Common Random Seeds (RQ1–RQ4)")

    e2_df = load_csv(str(RESULTS_DIR / "e2_cost_effectiveness.csv"))
    e3_df = load_csv(str(RESULTS_DIR / "e3_tipping_point.csv"))
    e4_df = load_csv(str(RESULTS_DIR / "e4_synergy.csv"))
    e5_df = load_csv(str(RESULTS_DIR / "e5_equity.csv"))
    stats_ci = load_csv(str(RESULTS_DIR / "stats_scenario_ci.csv"))
    rob_df = load_csv(str(RESULTS_DIR / "robustness.csv"))

    if e2_df is None:
        st.warning("No files found in `results/`. Run `python experiments.py` and `python analysis.py` first.")
        return

    # Top headline metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Top Cost-Effective (RQ1)", "PAYT", "6.28 pp / Rs 1L")
    m2.metric("Early Bliss Synergy (RQ2)", "Fine+Campaign", "+1.88 pp (36m mean)")
    m3.metric("Tipping Sweep (RQ3)", "Smooth S-Curve", "Max 5% step: +3.41 pp")
    m4.metric("Robustness Rank Corr", "rho = 1.0000", "Across all 4 param sets")

    rq_tab1, rq_tab2, rq_tab3, rq_tab4, rq_tab5 = st.tabs([
        "RQ1: Effectiveness & Cost",
        "RQ2: Bliss Synergy",
        "RQ3: Tipping Point",
        "RQ4: Income Equity",
        "Sensitivity & Robustness",
    ])

    with rq_tab1:
        c1, c2 = st.columns(2)
        with c1:
            p1 = FIGURES_DIR / "fig1_segregation_trajectories.png"
            if p1.exists():
                st.image(str(p1), caption="Fig 1: Monthly Segregation Trajectories (95% CI)", width="stretch")
        with c2:
            p3 = FIGURES_DIR / "fig3_cost_effectiveness.png"
            if p3.exists():
                st.image(str(p3), caption="Fig 3: Cost-Effectiveness per Rs 1 Lakh Spend", width="stretch")

        p2 = FIGURES_DIR / "fig2_final_segregation.png"
        if p2.exists():
            st.image(str(p2), caption="Fig 2: Month-36 Final Segregation Rate (95% CI)", width="stretch")

        st.markdown("#### Cost-Effectiveness & 95% Confidence Intervals")
        if stats_ci is not None:
            st.dataframe(stats_ci, width="stretch", hide_index=True)
        st.dataframe(e2_df, width="stretch", hide_index=True)

    with rq_tab2:
        p5 = FIGURES_DIR / "fig5_synergy_bliss.png"
        if p5.exists():
            st.image(
                str(p5),
                caption="Fig 5: Primary Bliss-Independence Synergy (pp) & Secondary Simple Ratio",
                width="stretch",
            )
        if e4_df is not None:
            st.dataframe(e4_df, width="stretch", hide_index=True)

    with rq_tab3:
        p4 = FIGURES_DIR / "fig4_tipping_point_scurve.png"
        if p4.exists():
            st.image(
                str(p4),
                caption="Fig 4: Tipping-Point Sweep Across 36m & 120m Horizons",
                width="stretch",
            )
        if e3_df is not None:
            st.dataframe(e3_df, width="stretch", hide_index=True)

    with rq_tab4:
        p6 = FIGURES_DIR / "fig6_equity_by_income.png"
        if p6.exists():
            st.image(
                str(p6),
                caption="Fig 6: Segregation & Net Household Cost Across Income Groups",
                width="stretch",
            )
        if e5_df is not None:
            st.dataframe(e5_df, width="stretch", hide_index=True)

    with rq_tab5:
        p7 = FIGURES_DIR / "fig7_sensitivity_tornado.png"
        if p7.exists():
            st.image(
                str(p7),
                caption="Fig 7: OAT Tornado & Global LHS Spearman Sensitivity",
                width="stretch",
            )
        p8 = FIGURES_DIR / "fig8_network_evolution.png"
        if p8.exists():
            st.image(
                str(p8),
                caption="Fig 8: Spatial-Social Diffusion on 200 Sampled Households",
                width="stretch",
            )
        if rob_df is not None:
            st.markdown("#### Parameter Robustness Across Four (b0, b2, b3) Sets")
            st.dataframe(rob_df, width="stretch", hide_index=True)


def render_markdown_tab(path_str: str, fallback: str) -> None:
    """Render a project Markdown document cleanly inside a tab."""
    txt = load_text(path_str)
    if txt is None:
        st.info(fallback)
    else:
        st.markdown(txt)


def main() -> None:
    st.title("♻️ Behavioral ABM of Source-Segregation Policies in an Indian Urban Ward")
    st.markdown(
        "100% software, reproducible simulation of **5,000 urban households** on a "
        "**Watts-Strogatz network ($k=8, p=0.1$)** under India's **SWM Rules, 2016**."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "🧪 Live Simulation Lab",
        "📊 Research Findings (RQ1–RQ4)",
        "📘 ODD Protocol & Equations",
        "🎤 Viva & Demo Script",
    ])

    with tab1:
        render_live_lab()
    with tab2:
        render_research_findings()
    with tab3:
        render_markdown_tab(
            "odd_protocol.md",
            "Place `odd_protocol.md` in the project directory to view it here.",
        )
    with tab4:
        render_markdown_tab(
            "DEMO_SCRIPT.md",
            "Place `DEMO_SCRIPT.md` in the project directory to view it here.",
        )


if __name__ == "__main__":
    main()
