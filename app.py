"""
Interactive Graphical Web Simulator for the Ward Source-Segregation ABM.

Designed in the style of a MATLAB App Designer / NetLogo Web simulator:
    - Left Control Panel: Interactive policy switches, preset loader, ward &
      behavioral parameter sliders, and seed/horizon controls.
    - Main Graphical Canvas: Live KPI readouts and a 2x2 interactive plot grid
      (Altair interactive hover/zoom charts + 200-household network map)
      comparing the configured policy against the Baseline counterfactual.
    - On-Page Explanation Panel: Concise, readable summary of the model logic,
      equations, ASSUMPTION parameters, and RQ1-RQ4 research benchmarks.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

import altair as alt
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

from simulation import PolicySpec, SCENARIO_REGISTRY, WardConfig, WardModel


RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

st.set_page_config(
    page_title="Ward Waste Segregation Simulator",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# MATLAB / engineering simulator visual styling
st.markdown(
    """
    <style>
    .sim-header {
        background: linear-gradient(90deg, #0b3954 0%, #087e8b 100%);
        color: #ffffff;
        padding: 1.0rem 1.4rem;
        border-radius: 10px;
        margin-bottom: 0.9rem;
    }
    .sim-title {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
    }
    .sim-sub {
        font-size: 0.88rem;
        opacity: 0.92;
        margin: 0;
    }
    .explain-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #087e8b;
        border-radius: 8px;
        padding: 0.95rem 1.15rem;
        margin-top: 0.6rem;
        font-size: 0.91rem;
        color: #1e293b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_csv(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    return pd.read_csv(p) if p.exists() else None


def plot_network_canvas(model: WardModel, label: str, seed: int) -> plt.Figure:
    """Graphical Watts-Strogatz network snapshot of 200 sampled households."""
    n_sample = min(200, model.config.n_households)
    nodes = list(range(n_sample))
    sub = model.graph.subgraph(nodes).copy()
    states = model.segregates[nodes]

    init_pos = nx.circular_layout(sub)
    pos = nx.spring_layout(sub, pos=init_pos, iterations=28, seed=seed, k=0.25)
    colors = ["#087e8b" if s == 1 else "#e05a47" for s in states]

    fig, ax = plt.subplots(figsize=(5.6, 3.35))
    nx.draw_networkx_edges(sub, pos, ax=ax, alpha=0.22, width=0.6, edge_color="#94a3b8")
    nx.draw_networkx_nodes(
        sub, pos, ax=ax, node_color=colors, node_size=30, linewidths=0.3, edgecolors="white"
    )
    sample_pct = float(np.mean(states) * 100.0)
    ward_pct = float(np.mean(model.segregates) * 100.0)
    ax.set_title(
        f"Ward Social Network ({n_sample} Sampled Homes, Month {model.config.n_months})\n"
        f"Sample: {sample_pct:.1f}% Segregating | Full Ward ({model.config.n_households:,}): {ward_pct:.1f}%",
        fontsize=9.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.axis("off")

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", label="Segregating", markerfacecolor="#087e8b", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Non-segregating", markerfacecolor="#e05a47", markersize=7),
    ]
    ax.legend(handles=handles, loc="lower center", ncol=2, frameon=True, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return fig


def build_trajectory_chart(df_pol: pd.DataFrame, df_base: pd.DataFrame, label: str) -> alt.Chart:
    """Interactive Altair line plot: Policy vs. Baseline segregation trajectory."""
    long_df = pd.concat([
        pd.DataFrame({
            "Month": df_pol["month"],
            "Segregation (%)": df_pol["seg_rate"] * 100.0,
            "Series": f"{label} (Overall)",
        }),
        pd.DataFrame({
            "Month": df_base["month"],
            "Segregation (%)": df_base["seg_rate"] * 100.0,
            "Series": "Baseline (Counterfactual)",
        }),
        pd.DataFrame({
            "Month": df_pol["month"],
            "Segregation (%)": df_pol["seg_rate_low"] * 100.0,
            "Series": f"{label} (Low Income)",
        }),
        pd.DataFrame({
            "Month": df_pol["month"],
            "Segregation (%)": df_pol["seg_rate_high"] * 100.0,
            "Series": f"{label} (High Income)",
        }),
    ], ignore_index=True)

    return (
        alt.Chart(long_df)
        .mark_line(point=alt.OverlayMarkDef(size=24))
        .encode(
            x=alt.X("Month:Q", title="Simulation Month"),
            y=alt.Y("Segregation (%):Q", scale=alt.Scale(domain=[0, 100]), title="Segregation Rate (%)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    range=["#087e8b", "#64748b", "#e05a47", "#1f78b4"]
                ),
                legend=alt.Legend(orient="bottom", columns=2, title=None),
            ),
            tooltip=["Month:Q", "Series:N", alt.Tooltip("Segregation (%):Q", format=".2f")],
        )
        .properties(height=280)
        .interactive()
    )


def build_income_chart(df_pol: pd.DataFrame, df_base: pd.DataFrame, label: str) -> alt.Chart:
    """Interactive Altair grouped bar chart: Final-month equity & cost by income."""
    fin_p = df_pol.iloc[-1]
    fin_b = df_base.iloc[-1]
    eq_df = pd.DataFrame([
        {"Income Group": "Low (40%)", "Scenario": "Baseline", "Segregation (%)": fin_b["seg_rate_low"] * 100.0, "Mean HH Cost (INR/mo)": df_base["household_cost_low"].mean()},
        {"Income Group": "Low (40%)", "Scenario": label, "Segregation (%)": fin_p["seg_rate_low"] * 100.0, "Mean HH Cost (INR/mo)": df_pol["household_cost_low"].mean()},
        {"Income Group": "Middle (40%)", "Scenario": "Baseline", "Segregation (%)": fin_b["seg_rate_mid"] * 100.0, "Mean HH Cost (INR/mo)": df_base["household_cost_mid"].mean()},
        {"Income Group": "Middle (40%)", "Scenario": label, "Segregation (%)": fin_p["seg_rate_mid"] * 100.0, "Mean HH Cost (INR/mo)": df_pol["household_cost_mid"].mean()},
        {"Income Group": "High (20%)", "Scenario": "Baseline", "Segregation (%)": fin_b["seg_rate_high"] * 100.0, "Mean HH Cost (INR/mo)": df_base["household_cost_high"].mean()},
        {"Income Group": "High (20%)", "Scenario": label, "Segregation (%)": fin_p["seg_rate_high"] * 100.0, "Mean HH Cost (INR/mo)": df_pol["household_cost_high"].mean()},
    ])

    return (
        alt.Chart(eq_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Income Group:N", sort=["Low (40%)", "Middle (40%)", "High (20%)"], title=None),
            xOffset="Scenario:N",
            y=alt.Y("Segregation (%):Q", scale=alt.Scale(domain=[0, 100]), title="Final Segregation (%)"),
            color=alt.Color(
                "Scenario:N",
                scale=alt.Scale(domain=["Baseline", label], range=["#94a3b8", "#087e8b"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=[
                "Income Group:N",
                "Scenario:N",
                alt.Tooltip("Segregation (%):Q", format=".1f"),
                alt.Tooltip("Mean HH Cost (INR/mo):Q", format=".2f"),
            ],
        )
        .properties(height=280)
    )


def build_contam_cost_chart(df_pol: pd.DataFrame) -> alt.Chart:
    """Interactive Altair dual-series chart: Contamination (%) & Household Cost."""
    c_df = pd.concat([
        pd.DataFrame({
            "Month": df_pol["month"],
            "Value": df_pol["contamination"] * 100.0,
            "Metric": "Bin Contamination (%)",
        }),
        pd.DataFrame({
            "Month": df_pol["month"],
            "Value": df_pol["household_cost"],
            "Metric": "Mean Household Cost (INR/mo)",
        }),
    ], ignore_index=True)

    return (
        alt.Chart(c_df)
        .mark_line(point=alt.OverlayMarkDef(size=22))
        .encode(
            x=alt.X("Month:Q", title="Simulation Month"),
            y=alt.Y("Value:Q", title="Rate (%) / Monthly Cost (INR)"),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(range=["#e05a47", "#7570b3"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Month:Q", "Metric:N", alt.Tooltip("Value:Q", format=".2f")],
        )
        .properties(height=265)
        .interactive()
    )


def main() -> None:
    st.markdown(
        """
        <div class="sim-header">
            <div class="sim-title">♻️ Ward Solid-Waste Segregation Simulator (Interactive Web App)</div>
            <p class="sim-sub">
                Behavioral Agent-Based Model (ODD Protocol) &nbsp;|&nbsp;
                Configure policy levers &amp; behavioral inputs on the left to inspect live ward dynamics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- LEFT SIMULATOR CONTROL PANEL ----------------
    with st.sidebar:
        st.header("🎛️ Simulator Inputs")

        preset = st.selectbox(
            "Load Policy Preset",
            list(SCENARIO_REGISTRY.keys()) + ["Custom"],
            index=list(SCENARIO_REGISTRY.keys()).index("PAYT"),
        )

        if preset != "Custom":
            p_spec = SCENARIO_REGISTRY[preset]
            st.caption("Active policy levers for selected preset (switch to `Custom` to toggle individually):")
            i_fine = bool(p_spec.fine)
            i_payt = bool(p_spec.payt)
            i_rew = bool(p_spec.reward)
            i_camp = bool(p_spec.campaign)
            i_d2d = bool(p_spec.door_to_door)
            st.markdown(
                f"- Fine: **{'ON' if i_fine else 'OFF'}** | PAYT: **{'ON' if i_payt else 'OFF'}**\n"
                f"- Reward: **{'ON' if i_rew else 'OFF'}** | Campaign: **{'ON' if i_camp else 'OFF'}**\n"
                f"- Door-to-Door: **{'ON' if i_d2d else 'OFF'}**"
            )
            active_label = preset
            policy_override = None
        else:
            st.markdown("**Toggle Policy Instruments**")
            i_fine = st.checkbox("Spot Fine Enforcement", value=True)
            i_payt = st.checkbox("Pay-As-You-Throw (PAYT)", value=False)
            i_rew = st.checkbox("Clean-Bin Reward", value=False)
            i_camp = st.checkbox("Awareness Campaign (IEC)", value=True)
            i_d2d = st.checkbox("Door-to-Door Segregated Pickup", value=False)
            active_parts = [
                name for flag, name in [
                    (i_fine, "Fine"), (i_payt, "PAYT"), (i_rew, "Reward"),
                    (i_camp, "Campaign"), (i_d2d, "D2D")
                ] if flag
            ]
            active_label = "+".join(active_parts) if active_parts else "Custom (None)"
            policy_override = PolicySpec(
                fine=int(i_fine), payt=int(i_payt), reward=int(i_rew),
                campaign=int(i_camp), door_to_door=int(i_d2d),
            )

        st.divider()
        st.markdown("**Ward & Simulation Parameters**")
        n_households = st.slider("Ward Households (N)", 1000, 5000, 5000, step=500)
        s0_pct = st.slider("Initial Segregators s0 (%)", 0, 60, 15, step=5)
        n_months = st.slider("Time Horizon (Months)", 12, 120, 36, step=12)
        seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)

        with st.expander("Behavioral & Network Parameters", expanded=False):
            b0 = st.slider("Baseline Intercept b0", -3.0, -1.0, -2.3, step=0.1)
            b2 = st.slider("Peer Conformity Weight b2", 4.0, 10.0, 8.0, step=0.5)
            b3 = st.slider("Habit Strength Weight b3", 1.0, 4.0, 3.0, step=0.2)
            ws_k = st.slider("Neighbors per Home (WS k)", 4, 12, 8, step=2)
            ws_p = st.slider("Network Rewiring (WS p)", 0.0, 0.5, 0.10, step=0.05)

        with st.expander("Policy Intensity Parameters (INR)", expanded=False):
            fine_amt = st.slider("Fine Amount (INR)", 100, 1000, 250, step=50)
            p_det_0 = st.slider("Fine Detection Prob", 0.05, 0.35, 0.12, step=0.01)
            payt_diff = st.slider("PAYT Fee Differential (INR)", 50, 250, 100, step=10)
            rew_amt = st.slider("Monthly Clean Reward (INR)", 40, 200, 80, step=10)
            eta_d2d = st.slider("Door-to-Door Effort Reduction", 0.35, 0.75, 0.55, step=0.05)

    # ---------------- RUN LIVE SIMULATION ----------------
    cfg = WardConfig(
        n_households=int(n_households),
        ws_k=int(ws_k),
        ws_p=float(ws_p),
        s0=s0_pct / 100.0,
        n_months=int(n_months),
        b0=float(b0),
        b2=float(b2),
        b3=float(b3),
        fine_amount=float(fine_amt),
        p_det_0=float(p_det_0),
        payt_diff_base=float(payt_diff),
        reward_amount=float(rew_amt),
        eta_d2d=float(eta_d2d),
        params_log_path="params_used.json",
    )

    t0 = time.perf_counter()
    model_base = WardModel(config=cfg, scenario="Baseline", seed=int(seed))
    df_base = model_base.run()
    model_pol = WardModel(config=cfg, scenario=active_label, seed=int(seed), policy=policy_override)
    df_pol = model_pol.run()
    elapsed = time.perf_counter() - t0

    # ---------------- TOP KPI GAUGE STRIP ----------------
    fin_p, fin_b = df_pol.iloc[-1], df_base.iloc[-1]
    seg_p, seg_b = fin_p["seg_rate"] * 100.0, fin_b["seg_rate"] * 100.0
    cont_p, cont_b = fin_p["contamination"] * 100.0, fin_b["contamination"] * 100.0
    spend_lakh = df_pol["municipal_cost"].sum() / 100_000.0
    hh_p, hh_b = df_pol["household_cost"].mean(), df_base["household_cost"].mean()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"Month-{n_months} Segregation", f"{seg_p:.1f}%", f"{seg_p - seg_b:+.1f} pp vs Baseline")
    k2.metric("Bin Contamination", f"{cont_p:.1f}%", f"{cont_p - cont_b:+.1f} pp", delta_color="inverse")
    k3.metric("Gross Municipal Spend", f"Rs {spend_lakh:.2f} L", f"{n_months} months total")
    k4.metric("Mean Household Cost", f"Rs {hh_p:.1f}/mo", f"{hh_p - hh_b:+.1f} vs Baseline", delta_color="inverse")
    k5.metric("Simulation Speed", f"{elapsed:.3f}s", f"{n_households:,} agents x 2")

    # ---------------- 2x2 INTERACTIVE GRAPHICAL PLOT GRID ----------------
    row1_left, row1_right = st.columns(2)
    with row1_left:
        st.markdown("**1. Source Segregation Trajectory vs. Baseline**")
        st.altair_chart(build_trajectory_chart(df_pol, df_base, active_label), width="stretch")
    with row1_right:
        st.markdown(f"**2. Income-Group Equity (Month {n_months})**")
        st.altair_chart(build_income_chart(df_pol, df_base, active_label), width="stretch")

    row2_left, row2_right = st.columns(2)
    with row2_left:
        st.markdown("**3. Bin Contamination & Household Cost Dynamics**")
        st.altair_chart(build_contam_cost_chart(df_pol), width="stretch")
    with row2_right:
        st.markdown("**4. Spatial-Social Network State (200-Household Sample)**")
        fig_net = plot_network_canvas(model_pol, active_label, seed=int(seed))
        st.pyplot(fig_net, width="stretch")
        plt.close(fig_net)

    # ---------------- CONCISE ON-PAGE EXPLANATION ----------------
    st.markdown(
        f"""
        <div class="explain-box">
            <strong>How This Simulator Works (Plain-Language Explanation):</strong><br/>
            Each household agent ({n_households:,} total: 40% Low, 40% Middle, 20% High income) is connected to
            {ws_k} neighbors on a <strong>Watts-Strogatz small-world network</strong> (rewiring <em>p</em> = {ws_p:.2f}).
            Every month, households decide whether to segregate waste at source with probability
            <code>sigmoid(U)</code>, where utility <code>U</code> combines awareness, neighbor conformity, habit strength,
            physical effort, and monetary policy incentives. Habits strengthen when segregating and decay on relapse;
            campaigns lose effectiveness over time (policy fatigue), and weak fines lose deterrence when detection is low.
            All numerical parameters are explicitly labeled as <code>ASSUMPTION</code> values and logged to <code>params_used.json</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- COLLAPSIBLE RESEARCH & TEST DRAWER ----------------
    with st.expander("📚 Full 30-Seed Research Findings (RQ1–RQ4), Figures & Unit Tests", expanded=False):
        t_rq, t_fig, t_test = st.tabs([
            "RQ1–RQ4 Verified Summary",
            "All 8 Publication Figures (300 dpi)",
            "Run Pytest Unit Tests",
        ])
        with t_rq:
            e2 = load_csv(str(RESULTS_DIR / "e2_cost_effectiveness.csv"))
            e4 = load_csv(str(RESULTS_DIR / "e4_synergy.csv"))
            e5 = load_csv(str(RESULTS_DIR / "e5_equity.csv"))
            st.markdown(
                """
                - **RQ1 (Best Bang per Rupee):** `PAYT` gains **6.28 pp / Rs 1 lakh** (90.3% at Month 36), followed by `Campaign` (**5.23 pp / Rs 1 lakh**).
                - **RQ2 (Bliss Synergy):** `Fine+Campaign` shows **+1.88 pp** early Bliss synergy on the 36-month average, while larger bundles show redundancy near the 90%+ ceiling.
                - **RQ3 (Tipping Point):** Sweeping `s0` from `0%` to `60%` yields a **smooth S-curve** (`41.1%` to `66.6%` at 120 months; steepest 5% step `+3.41 pp`).
                - **RQ4 (Equity):** Financial incentives reverse the income gap (`PAYT` 91.6% Low vs 88.2% High); `Reward` lowers Low-income monthly cost to **Rs 11.31**.
                """
            )
            if e2 is not None:
                st.dataframe(e2, width="stretch", hide_index=True)
            if e4 is not None:
                st.dataframe(e4, width="stretch", hide_index=True)
            if e5 is not None:
                st.dataframe(e5, width="stretch", hide_index=True)

        with t_fig:
            figs = [
                ("Fig 1: Monthly Trajectories", "fig1_segregation_trajectories.png"),
                ("Fig 2: Final Month-36 Segregation", "fig2_final_segregation.png"),
                ("Fig 3: Cost-Effectiveness (RQ1)", "fig3_cost_effectiveness.png"),
                ("Fig 4: Tipping-Point S-Curve (RQ3)", "fig4_tipping_point_scurve.png"),
                ("Fig 5: Bliss Synergy Heatmap (RQ2)", "fig5_synergy_bliss.png"),
                ("Fig 6: Income Equity (RQ4)", "fig6_equity_by_income.png"),
                ("Fig 7: Sensitivity Tornado & LHS", "fig7_sensitivity_tornado.png"),
                ("Fig 8: Network Diffusion (Months 0/12/36)", "fig8_network_evolution.png"),
            ]
            for idx in range(0, len(figs), 2):
                c_a, c_b = st.columns(2)
                for col, (cap, fname) in zip([c_a, c_b], figs[idx:idx + 2]):
                    fpath = FIGURES_DIR / fname
                    if fpath.exists():
                        col.image(str(fpath), caption=cap, width="stretch")

        with t_test:
            if st.button("▶ Run Pytest Suite (`simulation.py`)"):
                res = subprocess.run(
                    [sys.executable, "-m", "pytest", "simulation.py", "-v"],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0:
                    st.success("All 4 unit tests PASSED!")
                else:
                    st.error("Test failure!")
                st.code(res.stdout + ("\n" + res.stderr if res.stderr else ""), language="text")


if __name__ == "__main__":
    main()
