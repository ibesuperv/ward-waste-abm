# Behavioral Agent-Based Modeling of Source-Segregation Policies in an Indian Urban Ward

A 100% software, reproducible Agent-Based Model (ABM) in Python simulating household municipal solid waste source segregation across **5,000 households** in an Indian urban ward over **36 months**, following the **ODD protocol** (Overview, Design concepts, Details) and aligned with India's **Solid Waste Management (SWM) Rules, 2016**.

> **Epistemic Transparency:** This project uses no external empirical dataset. All numerical parameters are explicitly labeled as `ASSUMPTION` values in [`odd_protocol.md`](odd_protocol.md) and logged to [`params_used.json`](params_used.json). Behavioral weights `(b0, b2, b3) = (-2.3, 8.0, 3.0)` were calibrated for peer-driven threshold dynamics and evaluated across four alternative parameter sets in [`robustness.py`](robustness.py).

---

## Research Questions
- **RQ1 (Cost-Effectiveness):** Which single policy (*Fine*, *Pay-As-You-Throw (PAYT)*, *Reward*, *Awareness Campaign*, or *Door-to-Door Segregated Collection*) raises household source segregation the most per rupee of municipal spend?
- **RQ2 (Policy Interactions):** Do combined policy packages show synergy or diminishing returns (evaluated via **Bliss independence** as primary and simple additive ratio as secondary)?
- **RQ3 (Tipping Points):** Is there a critical initial fraction of segregating households ($s_0$) beyond which peer effects make segregation self-sustaining?
- **RQ4 (Distributional Equity):** How do segregation adoption rates and net household costs distribute across Low- (40%), Middle- (40%), and High-income (20%) households?

---

## Repository Structure

| File / Folder | Purpose |
| :--- | :--- |
| [`odd_protocol.md`](odd_protocol.md) | Full ODD design document, `ASSUMPTION` parameter table, equations, Mermaid flowchart, design justifications, and limitations |
| [`simulation.py`](simulation.py) | Vectorized `WardModel` (5,000 agents, Watts-Strogatz $k=8, p=0.1$), `WardConfig`, 9-scenario registry, and `pytest` unit tests |
| [`calibrate.py`](calibrate.py) | 30-seed Baseline calibration and bistability diagnostic (`s0 = 0.05` vs `s0 = 0.60`, plus `--quick` 5-seed mode) |
| [`experiments.py`](experiments.py) | Full E1–E6 Monte Carlo suite across 30 common random seeds with multiprocessing |
| [`robustness.py`](robustness.py) | Structural robustness across 4 `(b0, b2, b3)` parameter sets with Spearman rank correlations |
| [`analysis.py`](analysis.py) | Kruskal-Wallis, Bonferroni-corrected Mann-Whitney U, 95% CIs, Cliff's delta, 8 300-dpi plots, and `results_summary.md` |
| [`app.py`](app.py) | Interactive Streamlit UI: live 5,000-agent simulator, RQ1–RQ4 figures/tables, ODD viewer, and viva demo guide |
| [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) | Complete ~8–10 minute presentation & live terminal demo script with Q&A cheat sheet |
| [`results/`](results/) | All CSV outputs (`results.csv`, `e1`–`e6`, `stats_*.csv`, `robustness.csv`) and [`results/results_summary.md`](results/results_summary.md) |
| [`results/figures/`](results/figures/) | Eight publication-ready 300-dpi PNG figures (`fig1`–`fig8`) |

---

## Key Verified Findings (30 Common Seeds)

- **RQ1 (Most Cost-Effective Single Policy):** `PAYT` delivers **6.28 pp** gained at Month 36 per INR 1 lakh of total municipal expenditure (`+67.86 pp` to `90.28%` on INR `10.80` lakh), followed by `Campaign` (**5.23 pp/lakh**, `88.38%` on INR `12.60` lakh). `Door-to-door` reaches the highest single-policy rate (**92.58%**, lowest single-policy contamination **7.47%**) at INR `43.20` lakh (`1.62 pp/lakh`).
- **RQ2 (Bliss Synergy vs. Redundancy):** On the 36-month average, `Fine+Campaign` exhibits **+1.88 pp** Bliss synergy (`95% CI [+1.71, +2.07]`), whereas by Month 36 (`-1.13 pp`) and across larger bundles (`PAYT+Reward`: `-2.97 pp`; `All combined`: `-0.67 pp`, simple ratio `0.264`), interventions show sub-additive redundancy near the 90%+ ceiling.
- **RQ3 (Smooth S-Curve vs. Sharp Jump):** Sweeping `s0` from `0%` to `60%` yields a smooth S-curve (`41.11%` to `66.62%` at 120 months; steepest 5% step `+3.41 pp` between `s0 = 25%` and `30%`).
- **RQ4 (Income Equity):** `Fine` leaves Low-income households behind (`40.20%` vs `48.37%` High) while charging slightly more (`INR 83.30` vs `INR 81.39/mo`). `PAYT` and `Reward` reverse the participation gap (`91.57%` and `90.45%` Low), with `Reward` cutting Low-income net monthly waste cost to `INR 11.31` (vs `INR 89.83` under `PAYT`).
- **Robustness:** Mean segregation rank order is **100% invariant ($\rho = 1.0000$)** and `PAYT` remains **#1 in Month-36 cost-effectiveness** across all four `(b0, b2, b3)` parameter sets.

---

## Visual Outputs

| Trajectories (Fig 1) | Cost-Effectiveness (Fig 3) |
| :---: | :---: |
| ![Trajectories](results/figures/fig1_segregation_trajectories.png) | ![Cost-Effectiveness](results/figures/fig3_cost_effectiveness.png) |

| Tipping-Point S-Curve (Fig 4) | Bliss Synergy Heatmap (Fig 5) |
| :---: | :---: |
| ![Tipping Point](results/figures/fig4_tipping_point_scurve.png) | ![Synergy](results/figures/fig5_synergy_bliss.png) |

| Income Equity (Fig 6) | Sensitivity Analysis (Fig 7) |
| :---: | :---: |
| ![Equity](results/figures/fig6_equity_by_income.png) | ![Sensitivity](results/figures/fig7_sensitivity_tornado.png) |

| Network Diffusion (Fig 8) |
| :---: |
| ![Network Diffusion](results/figures/fig8_network_evolution.png) |

---

## How to Run

```bash
pip install -r requirements.txt

# Launch the interactive web UI (recommended for live demo)
streamlit run app.py

# 1. Run unit tests
pytest simulation.py -v

# 2. Run a single 36-month scenario
python simulation.py --scenario "PAYT" --seed 42

# 3. Run calibration & bistability check (30 seeds, or --quick for 5 seeds)
python calibrate.py --quick
python calibrate.py

# 4. Run full E1-E6 experiment suite, robustness check, and figures/stats
python experiments.py
python robustness.py
python analysis.py
```
