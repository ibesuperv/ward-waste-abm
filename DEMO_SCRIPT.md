# Presentation & Live Demo Script
**Project:** *Behavioral Agent-Based Modeling of Source-Segregation Policies in an Indian Urban Ward*  
**Duration:** ~8–10 minutes (Presentation + Live Terminal Demo + Results Walkthrough)  
**Working Directory:** `C:\Users\varun\.gemini\antigravity\scratch\ward-waste-abm`

---

## Pre-Demo Setup Checklist (Do Before Examiners Arrive)
1. Open PowerShell and navigate to the project folder:
   ```powershell
   cd "C:\Users\varun\.gemini\antigravity\scratch\ward-waste-abm"
   ```
2. Open two tabs/windows or split screen:
   - **Left:** PowerShell terminal (clean prompt, font size 14–16pt so panel members can read it).
   - **Right:** File Explorer / Image Viewer open to `results\figures\` and VS Code open to `simulation.py` and `results\results_summary.md`.
3. Verify Python path works (`python` or `C:\Users\varun\AppData\Local\Programs\Python\Python313\python.exe`). Below, replace `python` with `& "C:\Users\varun\AppData\Local\Programs\Python\Python313\python.exe"` if `python` is not on your active PATH.

---

## Part 1: Opening & Problem Statement (1.5 mins)
**[Spoken Script]**
> "Good morning/afternoon everyone. Our Experiential Learning project for Solid Waste Management is titled **'Behavioral Agent-Based Modeling of Source-Segregation Policies in an Indian Urban Ward.'**
>
> Under India's **Solid Waste Management Rules, 2016**, households are mandated to segregate waste at source into wet, dry, and domestic hazardous streams. Yet in most urban wards, compliance remains low—not only because of infrastructure gaps, but because segregation is a **daily behavioral decision** shaped by effort, awareness, habit, financial incentives, and what neighbors are doing.
>
> Since we cannot run 3-year randomized policy trials across a 5,000-household ward without hardware or field data, we built a **100% software, vectorized Agent-Based Model (ABM)** in Python following the **ODD protocol** (Overview, Design concepts, Details) to answer four research questions:
> 1. **RQ1 (Cost-Effectiveness):** Which single policy raises source segregation the most per rupee of municipal spend?
> 2. **RQ2 (Policy Interactions):** Do combined policies show synergy or diminishing returns?
> 3. **RQ3 (Tipping Points):** Is there a critical initial fraction of segregators where peer effects make segregation self-sustaining?
> 4. **RQ4 (Equity):** Are these policies fair across Low-, Middle-, and High-income groups?"

---

## Part 2: Model Architecture & Transparency (1.5 mins)
**[Point to `simulation.py` / ODD Diagram]**
**[Spoken Script]**
> "Let's briefly look at how the model is structured in `simulation.py`:
> - **Agents:** 5,000 household agents split into **40% Low, 40% Middle, and 20% High income**, with heterogeneous household size, waste generation, Beta-distributed awareness, effort sensitivity, conformity, habit strength, and income-differentiated cost sensitivity.
> - **Social Network:** Households sit on a **Watts-Strogatz small-world graph** ($k = 8$ neighbors, rewiring $p = 0.1$) capturing both street-level clusters and cross-ward social ties.
> - **Decision Rule:** Grounded in the **Theory of Planned Behavior** and logistic random utility, each month $t = 1 \dots 36$, household $i$ segregates with probability $\sigma(U_{i,t})$ combining baseline utility, awareness, neighbor conformity, habit, effort, and active policy incentives.
> - **Dynamics & Realism:** We explicitly model **habit formation and decay**, **campaign fatigue** (awareness impulse decays exponentially), **weak-enforcement fine fatigue** (fines lose deterrence if detection probability $p_{\text{det},0} = 0.12$ is below the credibility threshold $p_{\text{cred}} = 0.20$), and **bin contamination** among segregators.
> - **Scientific Honesty:** Because we use no external empirical dataset, **every numerical parameter is explicitly labeled as an `ASSUMPTION`** with a plausible range in our ODD document, logged to `params_used.json` on every run, and all behavioral weights $(b_0 = -2.3, b_2 = 8.0, b_3 = 3.0)$ were transparently calibrated for peer-driven threshold behavior and tested across alternative parameter sets."

---

## Part 3: Live Terminal Demo (2.5 mins)

### Step 1 — Run Automated Unit Tests (`pytest`)
**[Type & Run]**
```powershell
& "C:\Users\varun\AppData\Local\Programs\Python\Python313\python.exe" -m pytest simulation.py -v
```
**[Explain Output While/After Running]**
> "First, we run our four `pytest` unit tests. This verifies:
> 1. `test_sigmoid_bounds` — logistic probabilities stay strictly finite in $[0, 1]$ even at extreme utilities.
> 2. `test_network_degree` — the Watts-Strogatz graph has 5,000 nodes with exact mean degree $k = 8.0$.
> 3. `test_reproducibility` — fixed random seeds produce bit-for-bit identical DataFrames.
> 4. `test_baseline_below_single_policies` — every single policy outperforms Baseline on average.
> All 4 tests pass."

### Step 2 — Run a Live Single-Scenario Simulation (Vectorized Speed Demo)
**[Type & Run]**
```powershell
& "C:\Users\varun\AppData\Local\Programs\Python\Python313\python.exe" simulation.py --scenario "PAYT" --seed 42
```
**[Explain Output]**
> "Because all monthly updates—including neighbor fractions via SciPy sparse matrix multiplication—are fully vectorized in NumPy, simulating **5,000 households over 36 months** takes **under 1 second** (around ~0.5–0.6s). Here you can see the final months of the `PAYT` scenario reaching ~90% segregation, ~11–12% contamination, and per-income-group segregation rates, while automatically logging all parameters to `params_used.json`."

### Step 3 — Run Fast Calibration & Bistability Check (`calibrate.py --quick`)
*(Use `--quick` during live viva so it finishes in ~5 seconds; mention the full 30-seed run takes ~28 seconds.)*
**[Type & Run]**
```powershell
& "C:\Users\varun\AppData\Local\Programs\Python\Python313\python.exe" calibrate.py --quick
```
**[Explain Output]**
> "Next, `calibrate.py` checks Baseline calibration and tests **bistability** by starting the ward at `s0 = 5%` versus `s0 = 60%`. In the full 30-seed run, default Baseline (`s0 = 15%`) lands at **22.42%** segregation by Month 36 (with contamination falling from **29.10%** to **21.13%**), while `s0 = 5%` settles at **18.51%** and `s0 = 60%` settles at **63.24%**—a **44.7 percentage-point equilibrium gap**, confirming peer-driven bistability."

### Step 4 — Show Pre-Computed Full Experiment Suite (`experiments.py`, `robustness.py`, `analysis.py`)
*(Do NOT wait 3+ minutes running all 1,500+ Monte Carlo runs live unless asked; explain how they were executed and show the saved CSVs & run `analysis.py` if you want a live 5-second regeneration!)*
**[Optional Live Command — takes ~5s to regenerate all 8 plots & stats]**
```powershell
& "C:\Users\varun\AppData\Local\Programs\Python\Python313\python.exe" analysis.py
```
**[Explain]**
> "For our research results, `experiments.py` ran all 9 scenarios across **30 common random seeds** (using common random numbers so scenario comparisons aren't distorted by seed noise), `robustness.py` tested four alternative `(b0, b2, b3)` parameter sets, and `analysis.py` just regenerated all statistical tests (Kruskal-Wallis, Bonferroni-corrected Mann-Whitney U, 95% CIs, Cliff's delta), `results_summary.md`, and eight 300-dpi figures."

---

## Part 4: Results Walkthrough Using the 8 Figures (3.5 mins)

Walk through the figures in `results\figures\` in order:

1. **Fig 1 & Fig 2 (`fig1_segregation_trajectories.png`, `fig2_final_segregation.png`) — Overall Performance:**
   > "Across the 9 scenarios, Kruskal-Wallis shows highly significant separation ($H = 261.25, p = 7.09 \times 10^{-52}$ at Month 36), with **34 of 36 pairs** remaining significant after Bonferroni correction. `Door-to-door` achieves the highest single-policy segregation (**92.6%** at Month 36; contamination **7.5%**), while `Fine` alone lags at **43.3%** because weak enforcement ($p_{\text{det},0}=0.12$) erodes perceived fine credibility. `All combined` reaches **99.3%**."

2. **Fig 3 (`fig3_cost_effectiveness.png`) — Answering RQ1 (Bang per Rupee):**
   > "When we divide Month-36 percentage-point gain over Baseline by total 36-month municipal expenditure in Rs lakhs, **`PAYT` ranks #1 at 6.28 pp per Rs 1 lakh** (+67.86 pp on Rs 10.80 lakh), closely followed by **`Campaign` at 5.23 pp per Rs 1 lakh**. By contrast, `Door-to-door` (1.62 pp/lakh, Rs 43.2 lakh) and `Reward` (0.71 pp/lakh, Rs 92.5 lakh) achieve high adoption at much higher fiscal cost."

3. **Fig 5 (`fig5_synergy_bliss.png`) — Answering RQ2 (Bliss Synergy vs. Redundancy):**
   > "Using a naive additive ratio makes every combination look sub-additive simply because probabilities cannot exceed 100%. So we used **Bliss independence** as our primary metric, which accounts for remaining headroom $(1 - \text{baseline})$. On the 36-month average, **`Fine+Campaign` achieves genuine Bliss synergy of +1.88 pp (95% CI [+1.71, +2.07])**, because outreach builds early awareness while fines lock in compliance. However, by Month 36 (-1.13 pp) and across larger bundles like `PAYT+Reward` (-2.97 pp) and `All combined` (-0.67 pp), policies show **sub-additive redundancy** because single policies already approach 90%."

4. **Fig 4 (`fig4_tipping_point_scurve.png`) — Answering RQ3 (Tipping Point):**
   > "Sweeping initial segregators `s0` from 0% to 60% over both **36-month and 120-month horizons** reveals a **smooth S-curve rather than a sharp knife-edge jump**. At 120 months, adoption rises smoothly from **41.1% (`s0=0%`) to 66.6% (`s0=60%`)**, with the steepest 5% step being only **+3.41 pp** between `s0 = 25%` and `30%`. Heterogeneous household conformity and stochastic choice smooth out Granovetter's sharp threshold."

5. **Fig 6 (`fig6_equity_by_income.png`) — Answering RQ4 (Income Equity):**
   > "Non-monetary policies (`Baseline` +9.6 pp, `Door-to-door` +3.6 pp, `Campaign` +2.7 pp) and `Fine` (+8.2 pp) favor High-income households—and `Fine` charges Low-income homes slightly more per month (Rs 83.30 vs Rs 81.39) due to higher non-compliance. **Financial incentives reverse the participation gap**: under `PAYT` (91.6% Low vs 88.2% High) and `Reward` (90.5% Low vs 85.9% High), Low-income households adopt faster due to higher cost sensitivity. However, `PAYT` raises Low-income net monthly cost to **Rs 89.83**, whereas **`Reward` lowers it to Rs 11.31** and **`PAYT+Reward` to Rs 15.99**."

6. **Fig 7 & Fig 8 (`fig7_sensitivity_tornado.png`, `fig8_network_evolution.png`) — Sensitivity, Diffusion & Robustness:**
   > "In Figure 7, both OAT tornado analysis and global Latin Hypercube Sampling confirm that **peer conformity** ($\rho = +0.70$, 87.9 pp swing) and **effort sensitivity** ($\rho = -0.54$, 81.6 pp swing) outweigh nominal **fine amount** ($\rho = -0.01$, non-significant globally under weak detection). Figure 8 visualizes spatial-social diffusion across 200 sampled households from 12.5% (Month 0) to 92.0% (Month 36) under `Fine+Campaign`. Finally, `robustness.py` confirms our **scenario segregation ranking is 100% invariant ($\rho = 1.0000$)** and `PAYT` remains the **#1 most cost-effective policy** across all four `(b0, b2, b3)` parameter perturbations."

---

## Part 5: Closing Summary & Policy Recommendation (30 secs)
**[Spoken Script]**
> "To summarize: for a resource-constrained Indian urban municipality, **PAYT paired with targeted IEC awareness campaigns** offers the highest return per rupee spent, while **rewards or targeted fee waivers** are essential if equity for low-income households is a priority—and **enforcement fines fail unless detection probability is credible**. Thank you—we are happy to take questions."

---

## Part 6: Anticipated Viva Q&A (Cheat Sheet)

1. **Q: Where did your numbers come from? Did you use real city data?**  
   **A:** "No external dataset was used. Every parameter is explicitly labeled as an `ASSUMPTION` with a plausible range in our ODD document and logged to `params_used.json`. That is why we emphasized **comparative rankings, statistical CIs, and robustness across 4 parameter sets** rather than claiming exact point forecasts."
2. **Q: Why did `Fine` perform worse than `Campaign` or `PAYT`?**  
   **A:** "Because nominal detection probability ($p_{\text{det},0} = 0.12$) is below the credibility threshold ($p_{\text{cred}} = 0.20$), triggering **weak-enforcement fine fatigue** ($\phi_{\text{fine}} \to 0.25$), and expected monthly fine ($250 \times 0.12 \times \phi_{\text{fine}}$) is smaller than `PAYT`'s certain Rs 100/month surcharge."
3. **Q: Why is `All combined` cost-effectiveness so low (0.36 pp/lakh)?**  
   **A:** "Because `All combined` incurs the operating cost of all five levers simultaneously—including Rs 120,000/month for Door-to-door and Rs 80/clean-household for Rewards (Rs 216.1 lakh total over 36 months)—while only adding ~7–9 pp above `PAYT` or `Campaign` alone."
4. **Q: Why did you use Bliss independence instead of just `combined / sum(singles)`?**  
   **A:** "Because segregation is bounded at 100%. If two policies each gain +65 pp from a 22% baseline, their sum (+130 pp) exceeds 100%, forcing any simple ratio below 1.0. Bliss independence properly accounts for ceiling compression and revealed that `Fine+Campaign` actually exhibits **+1.88 pp genuine synergy** over the 36-month average."
5. **Q: How is the simulation so fast for 5,000 agents?**  
   **A:** "There are zero per-agent Python loops in the monthly step. Neighbor segregation fractions are computed via a single SciPy CSR sparse matrix-vector multiply `(adj_matrix @ s_prev) / degrees`, and all utility, sigmoid, habit, contamination, and cost updates run in vectorized NumPy arrays—taking ~0.56 seconds per 36-month run."
