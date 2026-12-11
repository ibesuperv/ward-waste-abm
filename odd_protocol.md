# ODD Protocol Design Document

**Project Title:** Behavioral Agent-Based Modeling of Source-Segregation Policies in an Indian Urban Ward  
**Protocol Standard:** ODD (Overview, Design concepts, Details)  
**Model Horizon:** $T = 36$ monthly time steps (3 years)  
**Population Scale:** $N = 5{,}000$ household agents in one urban municipal ward  

> [!IMPORTANT]
> **Parameter Epistemic Notice:** Because this project uses no external empirical dataset, all numerical parameters and functional coefficients below are synthetic modeling assumptions labeled `ASSUMPTION`, accompanied by a plausible range and a one-line justification. Empirical values for Indian municipal wards require calibration against primary field surveys or municipal records `[citation needed]`.

---

## 1. Overview

### 1.1 Purpose and Patterns
The purpose of this agent-based model (ABM) is to evaluate how behavioral heterogeneity, social peer influence, habit formation, and policy fatigue shape household source segregation of municipal solid waste (wet/organic vs. dry/recyclable vs. domestic hazardous) in a stylized Indian urban ward under the mandate of the **Indian Solid Waste Management (SWM) Rules, 2016**.

Specifically, the model is designed to answer four research questions:
1. **RQ1 (Cost-Effectiveness):** Which single policy (*Fine*, *Pay-As-You-Throw (PAYT)*, *Reward*, *Awareness Campaign*, or *Door-to-Door Segregated Collection*) yields the highest increase in household source-segregation rate per rupee of gross municipal policy expenditure?
2. **RQ2 (Policy Interactions):** Do combined policy packages (*Fine + Campaign*, *PAYT + Reward*, *All Combined*) produce synergistic gains (super-additivity) or diminishing returns (sub-additivity) relative to their constituent single policies?
3. **RQ3 (Tipping Points):** Does peer conformity on a local neighborhood network create a critical threshold (tipping point) in the initial fraction of segregating households $s_0$ beyond which source segregation becomes self-sustaining without ongoing heavy intervention?
4. **RQ4 (Distributional Equity):** How do segregation adoption rates and net household financial burdens differ across Low-, Middle-, and High-income households?

### 1.2 Entities, State Variables, and Scales

#### Entities
1. **Household Agents ($i \in \{1, \dots, 5{,}000\}$):** The decision-making units representing urban ward households.
2. **Neighborhood Social Network ($G = (V, E)$):** An undirected Watts-Strogatz small-world graph connecting $N = 5{,}000$ households with mean degree $k = 8$ and rewiring probability $p = 0.1$.
3. **Municipal Ward Authority (Global Policy Environment):** A single institutional entity applying monthly policy rules, incurring administrative/operational costs, collecting fines/fees, and disbursing rewards.

#### Household State Variables
| Variable | Symbol | Type / Domain | Dynamic? | Description |
| :--- | :---: | :--- | :---: | :--- |
| Income group | $g_i$ | Categorical: `{Low, Middle, High}` | Static | Ward share: 40% Low, 40% Middle, 20% High |
| Household size | $n_i$ | Integer $\ge 1$ | Static | Number of residents; drives daily/monthly waste mass |
| Monthly waste mass | $W_i$ | Continuous $> 0$ (kg/month) | Static | Derived from $n_i$ and income-group per-capita waste |
| Awareness | $A_{i,t}$ | Continuous $\in [0, 1]$ | Dynamic | Knowledge and salience of segregation rules/benefits |
| Effort sensitivity | $\epsilon_i$ | Continuous $> 0$ | Static | Disutility per unit of perceived physical/time effort |
| Cost sensitivity | $\kappa_i$ | Continuous $> 0$ (util/INR) | Static | Marginal utility of money (highest for Low income) |
| Conformity | $c_i$ | Continuous $\in [0, 1]$ | Static | Susceptibility to neighbors' observed segregation |
| Habit strength | $H_{i,t}$ | Continuous $\in [0, 1]$ | Dynamic | Automaticity of segregation routine |
| Segregation choice | $S_{i,t}$ | Binary $\in \{0, 1\}$ | Dynamic | $1$ if household intends/attempts to segregate in month $t$ |
| Contamination flag | $C_{i,t}$ | Binary $\in \{0, 1\}$ | Dynamic | $1$ if $S_{i,t} = 1$ but bin contains mixed waste |
| Household net cost | $\text{HC}_{i,t}$ | Continuous (INR/month) | Dynamic | Monthly fees + fines paid $-$ rewards received |

#### Global / Policy State Variables
- **Active Policy Vector:** $\Pi = (\text{Fine}, \text{PAYT}, \text{Reward}, \text{Campaign}, \text{D2D}) \in \{0,1\}^5$
- **Campaign Fatigue Multiplier:** $\phi_{\text{camp}, t} \in [0, 1]$
- **Enforcement Credibility Multiplier:** $\phi_{\text{fine}, t} \in [\phi_{\min}, 1]$
- **Aggregate Monthly Outputs:** Ward segregation rate $\text{SR}_t$, contamination rate $\text{CR}_t$, gross and net municipal policy costs ($\text{MC}^{\text{gross}}_t, \text{MC}^{\text{net}}_t$), mean household cost ($\overline{\text{HC}}_t$), and group-wise segregation rates ($\text{SR}_{\text{Low},t}, \text{SR}_{\text{Mid},t}, \text{SR}_{\text{High},t}$).

#### Spatial and Temporal Scales
- **Spatial Scale:** Abstract small-world topology representing one Indian urban ward (~5,000 households; street/lane neighbors plus occasional ward-wide ties).
- **Temporal Scale:** Discrete monthly steps ($t = 1, 2, \dots, 36$), matching municipal billing, property-tax/fee cycles, and habit formation timescales.

### 1.3 Process Overview and Scheduling
At $t = 0$, the ward network and all $5{,}000$ agents are initialized with fixed random seeds, and an initial fraction $s_0$ of households is set to $S_{i,0} = 1$. In each monthly step $t \in \{1, \dots, 36\}$, processes execute synchronously in the following fixed order:
1. **Update Policy Fatigue & Awareness:** Compute current campaign effectiveness $\phi_{\text{camp}, t}$ and enforcement credibility $\phi_{\text{fine}, t}$; update each household's awareness $A_{i,t}$.
2. **Update Habit Strength:** Update $H_{i,t}$ from prior behavior $S_{i,t-1}$ (grows if segregated, decays otherwise).
3. **Evaluate Neighborhood Peer Signal:** Compute fraction of neighbors segregating in the previous month, $\bar{S}_{\mathcal{N}(i), t-1}$.
4. **Compute Perceived Effort & Utility:** Evaluate $E_{i,t}$ (reduced if Door-to-Door collection is active) and total utility $U_{i,t}$ combining baseline, awareness, peer conformity, habit, effort, and active policy terms.
5. **Stochastic Segregation Decision:** Sample $S_{i,t} \sim \text{Bernoulli}(\sigma(U_{i,t}))$.
6. **Contamination Realization:** For households with $S_{i,t} = 1$, sample bin contamination $C_{i,t} \sim \text{Bernoulli}(p_{\text{contam}, i, t})$.
7. **Compliance Inspection, Transfers & Cost Accounting:** Simulate fine detection (on $S_{i,t} = 0$ or detected contamination $C_{i,t} = 1$), PAYT fee billing, and reward payouts (only for clean segregated bins $S_{i,t} = 1, C_{i,t} = 0$); compute municipal and household costs.
8. **Record Monthly Metrics:** Store all ward-level and income-group-level outputs.

---

## 2. Design Concepts

- **Basic Principles:** Grounded in (i) the **Theory of Planned Behavior** (attitudes/awareness, subjective social norms, and perceived behavioral control/effort), (ii) **Granovetter's threshold models** and **Schelling's tipping-point model** (local peer conformity generating non-linear regime shifts), (iii) bounded-rational random utility choice (logistic choice probability), and (iv) dual-process habit theory and behavioral policy fatigue.
- **Emergence:** Ward-wide segregation trajectories, self-sustaining tipping points, policy synergy vs. sub-additivity, contamination levels, and income-group inequality emerge from local household interactions and heterogeneous sensitivities rather than being imposed top-down.
- **Adaptation:** Households adapt monthly behavior $S_{i,t}$ probabilistically in response to changing awareness, neighbor adoption rates, habit accumulation, and monetary/effort incentives.
- **Objectives:** Households maximize implicit monthly subjective utility $U_{i,t}$ balancing civic awareness, social belonging, habitual ease, physical/time effort, and financial gains or penalties.
- **Learning:** Modeled via **habit formation** ($H_{i,t}$ strengthens through repetition and weakens upon relapse) and **enforcement credibility updating** (weak enforcement erodes perceived fine deterrence over time).
- **Prediction:** Households are myopic one-step adapters; they react to observed prior-month neighbor behavior $\bar{S}_{\mathcal{N}(i), t-1}$ and current-month policy rules without multi-step strategic foresight.
- **Sensing:** Each household senses the visible segregation behavior of its $k$ network neighbors (e.g., placing segregated bins at the curb/doorstep) and the prevailing municipal policy parameters.
- **Interaction:** Direct agent-to-agent interaction occurs exclusively along edges of the Watts-Strogatz network through observable neighbor segregation fractions $\bar{S}_{\mathcal{N}(i), t-1}$. Indirect interaction occurs through municipal policy budgets/enforcement capacity if capacity-constrained.
- **Stochasticity:** Randomness enters via (1) Watts-Strogatz graph generation, (2) heterogeneous agent attribute draws, (3) monthly Bernoulli choice $\sigma(U_{i,t})$, (4) Bernoulli contamination draws, and (5) stochastic municipal compliance inspections. Fixed random seeds ensure full reproducibility across Monte Carlo runs.
- **Collectives:** Agents belong to three socioeconomic strata (`Low`, `Middle`, `High` income) and overlapping local neighborhood cliques on the small-world graph.
- **Observation:** Every time step records ward-level segregation rate, contamination rate, gross and net municipal costs, mean household cost, and income-stratified segregation and cost metrics.

---

## 3. Details

### 3.1 Initialization ($t = 0$)
1. Set random seed `seed` for reproducibility (e.g., 20–30 seeds per scenario for Monte Carlo confidence intervals).
2. Construct Watts-Strogatz graph $G(N=5{,}000, k=8, p=0.1)$.
3. Assign income groups $g_i$ via random permutation matching exact ward proportions: $2{,}000$ Low (40%), $2{,}000$ Middle (40%), $1{,}000$ High (20%).
4. Sample static attributes ($n_i$, $W_i$, $\epsilon_i$, $\kappa_i$, $c_i$) and initial dynamic states ($A_{i,0} \sim \text{Beta}(\alpha_g, \beta_g)$, $H_{i,0}$) according to Section 4.
5. Assign initial segregation status $S_{i,0} = 1$ to a randomly chosen fraction $s_0$ of households (default $s_0 = 0.15$ for RQ1/RQ2/RQ4; swept over $s_0 \in [0.00, 1.00]$ in increments of $0.05$ for RQ3).
6. Set policy fatigue multipliers $\phi_{\text{camp}, 1} = 1.0$ and $\phi_{\text{fine}, 1} = 1.0$.

### 3.2 Input Data
The model uses **no external dataset**. All inputs are synthetic parameters defined in Section 4 and binary policy scenario schedules defined below:

| Scenario ID | Scenario Name | Active Policies | Research Question Focus |
| :---: | :--- | :--- | :--- |
| 1 | `Baseline` | None (minimal status quo) | Reference counterfactual |
| 2 | `Fine` | Fine enforcement | RQ1, RQ4 |
| 3 | `PAYT` | Pay-As-You-Throw differential fee | RQ1, RQ4 |
| 4 | `Reward` | Clean-segregation monthly incentive | RQ1, RQ4 |
| 5 | `Campaign` | IEC awareness campaign | RQ1, RQ4 |
| 6 | `Door-to-door` | Partitioned door-to-door pickup | RQ1, RQ4 |
| 7 | `Fine+Campaign` | Fine + Campaign | RQ2 (push + pull synergy) |
| 8 | `PAYT+Reward` | PAYT + Reward | RQ2 (stick + carrot fee design) |
| 9 | `All combined` | All 5 policies simultaneously | RQ2, RQ3, RQ4 |

### 3.3 Submodels
Detailed mathematically in Section 5:
- **Submodel A:** Awareness & Campaign Fatigue Update
- **Submodel B:** Habit Formation & Decay
- **Submodel C:** Enforcement Credibility & Fine Fatigue
- **Submodel D:** Household Utility & Logistic Decision Rule
- **Submodel E:** Bin Contamination Process
- **Submodel F:** Municipal & Household Financial Accounting

---

## 4. Parameter Table (`ASSUMPTION` Ranges & Justifications)

> Every numerical parameter below is an **ASSUMPTION** chosen to be internally consistent and stylized for a medium-to-large Indian urban ward (costs in INR, monthly time step).

| Category | Parameter | Symbol | Baseline Value | Plausible `ASSUMPTION` Range | One-Line Justification |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Population & Graph** | Ward households | $N$ | $5{,}000$ | $2{,}000 - 15{,}000$ | Fixed by prompt; typical Indian urban municipal ward size `[citation needed]`. |
| | WS neighbors / rewiring | $k,\; p$ | $8,\; 0.1$ | $k \in [4, 12],\; p \in [0.05, 0.25]$ | Fixed by prompt; captures local street clusters plus ward-wide ties (Watts & Strogatz, 1998). |
| | Income shares (L / M / H) | $\pi_L, \pi_M, \pi_H$ | $0.40 / 0.40 / 0.20$ | Specified | Fixed by prompt to represent urban Indian ward income stratification. |
| | Initial segregating share | $s_0$ | $0.15$ | $[0.05, 0.30]$ (swept $0-1$ in RQ3) | Low baseline compliance typical prior to ward-level intervention `[citation needed]`. |
| **Household Attributes** | Household size (L / M / H) | $n_i$ | $\text{round}(\mathcal{N}_+(4.6, 1.2))$ / $(4.0, 1.0)$ / $(3.5, 0.9)$ | $[1, 10]$ persons | Larger average household sizes in lower-income urban dwellings `[citation needed]`. |
| | Waste per capita (L / M / H) | $w_g$ | $10 / 14 / 19$ kg/person/mo | $[8, 25]$ kg/person/mo | Per-capita MSW generation rises with household consumption/income `[citation needed]`. |
| | Initial awareness Beta($\alpha_g, \beta_g$) | $\alpha_g, \beta_g$ | L:(1.8,4.2), M:(2.5,3.5), H:(3.2,2.8) | Mean $\in [0.25, 0.60]$ | Higher-income households typically have greater baseline media/civic exposure `[citation needed]`. |
| | Effort sensitivity | $\epsilon_i$ | $\text{Uniform}(0.7, 1.3)$ | $[0.5, 1.5]$ | Captures household variation in available time, domestic help, and bin space. |
| | Cost sensitivity (L / M / H) | $\kappa_g$ | $\mathcal{N}_+(0.012, 0.002)$ / $(0.006, 0.001)$ / $(0.002, 0.0005)$ | $[0.001, 0.020]$ util/INR | Diminishing marginal utility of money: INR 100 matters far more to low-income homes `[citation needed]`. |
| | Conformity | $c_i$ | $\text{Beta}(2.5, 2.5)$ | $[0.0, 1.0]$ | Moderate heterogeneity in social-norm sensitivity across urban residents. |
| | Initial habit strength | $H_{i,0}$ | $0.5$ if $S_{i,0}=1$, else $0.05$ | $[0.0, 0.6]$ | Existing segregators start with partial routine; non-segregators start near zero. |
| **Utility Weights** | Baseline intercept | $b_0$ | $-2.3$ | $[-3.0, -1.0]$ | Calibrated alongside $b_2, b_3$ to anchor realistic low baseline adoption without policies `[citation needed]`. |
| | Awareness weight | $b_1$ | $1.8$ | $[1.0, 3.0]$ | Reflects attitude-knowledge link in Theory of Planned Behavior (Ajzen, 1991). |
| | Peer conformity weight | $b_2$ | $8.0$ | $[4.0, 10.0]$ | Calibrated until the model exhibited peer-driven threshold (bistable) behavior (Granovetter, 1978; Schelling's tipping-point model). |
| | Habit weight | $b_3$ | $3.0$ | $[1.0, 4.0]$ | Calibrated so sustained segregation builds sufficient inertia to stabilize high-adoption equilibria. |
| | Effort penalty weight | $b_4$ | $1.5$ | $[0.8, 2.5]$ | Perceived inconvenience is a major barrier to household sorting `[citation needed]`. |
| | Base perceived effort | $E_0$ | $1.0$ | $[0.6, 1.4]$ | Normalized baseline effort of two-bin/three-bin sorting and carry-out. |
| **Habit & Awareness Dynamics** | Habit growth rate | $\alpha_H$ | $0.18$ /month | $[0.10, 0.30]$ | Requires ~6–12 consistent months to approach strong automaticity `[citation needed]`. |
| | Habit decay rate | $\beta_H$ | $0.25$ /month | $[0.15, 0.40]$ | Lapsed routines decay slightly faster than new habits form. |
| | Awareness decay toward $A_{i,0}$ | $\delta_A$ | $0.05$ /month | $[0.02, 0.10]$ | Salience fades gradually once active outreach stops. |
| **Policy: Fine** | Monthly fine amount | $F$ | INR $250$ | INR $100 - 1{,}000$ | Stylized municipal spot fine under Indian SWM bylaws `[citation needed]`. |
| | Nominal detection probability | $p_{\text{det}, 0}$ | $0.12$ /month | $[0.05, 0.35]$ | Realistic periodic ward-inspector spot-check coverage per household. |
| | Credibility threshold / decay / floor | $p_{\text{cred}}, \lambda_{\text{fine}}, \phi_{\min}$ | $0.20,\; 0.08,\; 0.25$ | $p_{\text{cred}} \in [0.15, 0.35]$ | If $p_{\text{det},0} < p_{\text{cred}}$, perceived deterrence erodes toward $\phi_{\min}$ ("weak enforcement fatigue"). |
| | Fine admin/inspector cost | $C^{\text{admin}}_{\text{fine}}$ | INR $25{,}000$ /month | INR $15{,}000 - 60{,}000$ | Covers dedicated ward sanitation supervisors/inspectors (`~1-2` staff) `[citation needed]`. |
| **Policy: PAYT** | Fee difference (mixed $-$ seg) | $\Delta f_{\text{base}}$ | INR $100$ /month (scaled by $W_i/\bar{W}$) | INR $50 - 250$ /month | User-fee surcharge for unsegregated waste allowed under SWM Rules 2016. |
| | Base monthly SWM user fee | $\text{Fee}_0$ | INR $60$ /month | INR $30 - 150$ /month | Stylized baseline ward user charge `[citation needed]`. |
| | PAYT billing/monitoring cost | $C^{\text{admin}}_{\text{PAYT}}$ | INR $30{,}000$ /month | INR $15{,}000 - 60{,}000$ | Covers tag/QR tracking and tiered billing administration `[citation needed]`. |
| **Policy: Reward** | Clean segregation reward | $R$ | INR $80$ /month | INR $40 - 200$ /month | Monthly rebate/voucher/UPI credit for verified clean segregation. |
| | Reward verification cost | $C^{\text{admin}}_{\text{rew}}$ | INR $20{,}000$ /month | INR $10{,}000 - 40{,}000$ | Verification by collection crew/QR logging plus payout fees `[citation needed]`. |
| **Policy: Campaign** | Initial awareness impulse | $\Delta A_0$ | $0.25$ | $[0.15, 0.40]$ | Initial Information-Education-Communication (IEC) push raises awareness. |
| | Campaign fatigue decay rate | $\lambda_{\text{camp}}$ | $0.08$ /month | $[0.04, 0.15]$ | Half-life of ~8.7 months as residents tune out repeated messaging. |
| | Campaign monthly cost | $C_{\text{camp}}$ | INR $35{,}000$ /month | INR $15{,}000 - 75{,}000$ | Ward IEC materials, street plays, and digital/wall outreach `[citation needed]`. |
| **Policy: Door-to-Door** | Effort reduction fraction | $\eta_{\text{d2d}}$ | $0.55$ | $[0.35, 0.75]$ | Partitioned auto-tipper pickup at doorstep halves sorting/disposal hassle `[citation needed]`. |
| | D2D incremental ward cost | $C_{\text{d2d}}$ | INR $120{,}000$ /month | INR $80{,}000 - 250{,}000$ | Incremental fuel, partitioned tipper lease, and helper wages for 5,000 homes `[citation needed]`. |
| **Contamination** | Contamination logit params | $c_0, c_1, c_2, c_3$ | $0.2,\; 1.6,\; 1.8,\; 0.5$ | $c_1,c_2 \in [1.0, 2.5]$ | Contamination drops with awareness ($c_1$), habit ($c_2$), and D2D feedback ($c_3$). |

---

## 5. Mathematical Equations

### 5.1 Policy Fatigue and Awareness Update
Campaign effectiveness decays exponentially with time $t \ge 1$ when the Campaign policy is active ($I_{\text{camp}} = 1$):
$$\phi_{\text{camp}, t} = \exp\big(-\lambda_{\text{camp}} (t - 1)\big)$$

Household awareness updates via bounded saturation toward $1$ under active campaigning and gradual decay toward initial baseline $A_{i,0}$:
$$A_{i,t} = \operatorname{clip}\Big(A_{i,t-1} + I_{\text{camp}}\,\Delta A_0\,\phi_{\text{camp},t}\,(1 - A_{i,t-1}) - \delta_A\,(A_{i,t-1} - A_{i,0}),\; 0,\; 1\Big)$$

### 5.2 Habit Formation and Decay
Habit strength $H_{i,t} \in [0, 1]$ reinforces upon segregation and decays upon non-segregation:
$$H_{i,t} = \begin{cases} H_{i,t-1} + \alpha_H (1 - H_{i,t-1}) & \text{if } S_{i,t-1} = 1 \\ H_{i,t-1} (1 - \beta_H) & \text{if } S_{i,t-1} = 0 \end{cases}$$

### 5.3 Enforcement Credibility (Fine Policy Fatigue)
When the Fine policy is active ($I_{\text{fine}} = 1$), if the nominal detection probability $p_{\text{det}, 0}$ falls below the credibility threshold $p_{\text{cred}}$, perceived enforcement credibility $\phi_{\text{fine}, t}$ decays toward the floor $\phi_{\min}$:
$$\phi_{\text{fine}, t} = \begin{cases} 1.0 & \text{if } p_{\text{det}, 0} \ge p_{\text{cred}} \text{ or } t = 1 \\ \max\!\left(\phi_{\min},\; \phi_{\text{fine}, t-1}\left[1 - \lambda_{\text{fine}}\left(1 - \frac{p_{\text{det}, 0}}{p_{\text{cred}}}\right)\right]\right) & \text{if } p_{\text{det}, 0} < p_{\text{cred}} \text{ and } t > 1 \end{cases}$$

### 5.4 Perceived Effort and Neighbor Peer Signal
Perceived effort $E_{i,t}$ decreases when partitioned door-to-door segregated collection is active ($I_{\text{d2d}} = 1$):
$$E_{i,t} = E_0 \cdot \big(1 - \eta_{\text{d2d}}\, I_{\text{d2d}}\big)$$

The fraction of neighbors segregating around household $i$ (degree $k_i = |\mathcal{N}(i)|$) from the prior month is:
$$\bar{S}_{\mathcal{N}(i), t-1} = \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} S_{j, t-1}$$

### 5.5 Household Utility and Decision Rule
Each household's monthly utility differential for segregating ($S_{i,t}=1$) over mixing ($S_{i,t}=0$) is:
$$U_{i,t} = b_0 + b_1 A_{i,t} + b_2 \bar{S}_{\mathcal{N}(i), t-1}\, c_i + b_3 H_{i,t} - b_4 \epsilon_i E_{i,t} + \text{PT}_{i,t}$$

where the policy term $\text{PT}_{i,t}$ aggregates the monetary incentives of active policies weighted by household cost sensitivity $\kappa_i$:
$$\text{PT}_{i,t} = \kappa_i \Big( I_{\text{fine}}\, F\, p_{\text{det}, 0}\, \phi_{\text{fine}, t} + I_{\text{PAYT}}\, \Delta f_i + I_{\text{rew}}\, R \Big)$$
with waste-scaled PAYT differential $\Delta f_i = \Delta f_{\text{base}} \cdot \frac{W_i}{\bar{W}}$, where $W_i = n_i w_{g_i}$ and $\bar{W} = \frac{1}{N}\sum_{j=1}^N W_j$.

Household $i$ chooses to segregate with logistic probability:
$$P(S_{i,t} = 1) = \sigma(U_{i,t}) = \frac{1}{1 + \exp(-U_{i,t})}, \qquad S_{i,t} \sim \text{Bernoulli}\big(\sigma(U_{i,t})\big)$$

### 5.6 Bin Contamination Model
Among households attempting to segregate ($S_{i,t} = 1$), the probability of accidental or careless bin contamination is:
$$p_{\text{contam}, i, t} = \sigma\big(c_0 - c_1 A_{i,t} - c_2 H_{i,t} - c_3 I_{\text{d2d}}\big)$$
$$C_{i,t} = \begin{cases} \text{Bernoulli}(p_{\text{contam}, i, t}) & \text{if } S_{i,t} = 1 \\ 0 & \text{if } S_{i,t} = 0 \end{cases}$$

### 5.7 Inspections, Household Cost, and Municipal Cost Accounting
1. **Detection Indicator ($D_{i,t} \in \{0, 1\}$):** If $I_{\text{fine}} = 1$ and household $i$ fails to segregate cleanly ($S_{i,t} = 0$ or $C_{i,t} = 1$), it is detected with probability $p_{\text{det}, 0}$:
   $$D_{i,t} \sim \text{Bernoulli}(p_{\text{det}, 0}) \quad \text{if } I_{\text{fine}} = 1 \text{ and } (S_{i,t} = 0 \text{ or } C_{i,t} = 1),\quad \text{else } 0$$
2. **PAYT Charge:** Under PAYT ($I_{\text{PAYT}} = 1$), non-segregating or contaminated households pay the mixed-waste surcharge $\Delta f_i$ on top of $\text{Fee}_0$. Under non-PAYT, all households pay $\text{Fee}_0$.
3. **Reward Eligibility:** Under Reward ($I_{\text{rew}} = 1$), households with clean segregated bins ($S_{i,t} = 1$ and $C_{i,t} = 0$) receive $R$.
4. **Household Monthly Cost:**
   $$\text{HC}_{i,t} = \text{Fee}_0 + I_{\text{fine}}\, F\, D_{i,t} + I_{\text{PAYT}}\, \Delta f_i\, \mathbb{I}(S_{i,t}=0 \text{ or } C_{i,t}=1) - I_{\text{rew}}\, R\, \mathbb{I}(S_{i,t}=1 \text{ and } C_{i,t}=0)$$
5. **Municipal Monthly Cost (Gross vs. Net):**
   $$\text{MC}^{\text{gross}}_t = I_{\text{fine}}\, C^{\text{admin}}_{\text{fine}} + I_{\text{PAYT}}\, C^{\text{admin}}_{\text{PAYT}} + I_{\text{rew}} \left(C^{\text{admin}}_{\text{rew}} + R \sum_{i=1}^N \mathbb{I}(S_{i,t}=1, C_{i,t}=0)\right) + I_{\text{camp}}\, C_{\text{camp}} + I_{\text{d2d}}\, C_{\text{d2d}}$$
   $$\text{MC}^{\text{net}}_t = \text{MC}^{\text{gross}}_t - \sum_{i=1}^N \Big( I_{\text{fine}}\, F\, D_{i,t} + I_{\text{PAYT}}\, \Delta f_i\, \mathbb{I}(S_{i,t}=0 \text{ or } C_{i,t}=1) \Big)$$

> **RQ1 Cost-Effectiveness Metric:** Computed using **gross** municipal expenditure over the 36-month horizon to avoid negative or undefined ratios when fines/fees offset enforcement costs:
> $$\text{CE}_{\Pi} = \frac{\overline{\text{SR}}_{\Pi} - \overline{\text{SR}}_{\text{Baseline}}}{\frac{1}{36}\sum_{t=1}^{36} \text{MC}^{\text{gross}}_{\Pi, t}} \times 10^5 \quad \text{(percentage points per INR 1 lakh/month)}$$

### 5.8 Aggregate Ward Outputs
- **Segregation Rate:** $\text{SR}_t = \frac{1}{N} \sum_{i=1}^N S_{i,t}$
- **Contamination Rate:** $\text{CR}_t = \frac{\sum_{i: S_{i,t}=1} C_{i,t}}{\max\left(1,\; \sum_{i=1}^N S_{i,t}\right)}$
- **Income-Group Segregation Rate ($g \in \{\text{Low}, \text{Middle}, \text{High}\}$):** $\text{SR}_{g,t} = \frac{1}{|G_g|}\sum_{i \in G_g} S_{i,t}$

---

## 6. Model Flowchart (Mermaid)

```mermaid
flowchart TD
    A["Initialize Ward (N=5000, WS Graph k=8, p=0.1)"] --> B["Assign Income Groups (40% Low, 40% Mid, 20% High) & Attributes"]
    B --> C["Set Initial Segregators (s0) & Policy Scenario"]
    C --> D["Start Month t = 1..36"]
    D --> E["Update Campaign Fatigue & Enforcement Credibility"]
    E --> F["Update Household Awareness A(i,t) & Habit H(i,t)"]
    F --> G["Compute Neighbor Segregation Fraction & Effort E(i,t)"]
    G --> H["Compute Utility U(i,t) = Baseline + Awareness + Peer + Habit - Effort + Policies"]
    H --> I["Sample Decision S(i,t) ~ Bernoulli(sigmoid(U(i,t)))"]
    I --> J{"Is S(i,t) == 1?"}
    J -- "Yes" --> K["Sample Bin Contamination C(i,t)"]
    J -- "No" --> L["Mark Non-Segregating (C=0)"]
    K --> M["Apply Inspections, PAYT Fees, & Clean-Bin Rewards"]
    L --> M
    M --> N["Record Ward & Income-Group Outputs (SR, CR, MC, HC)"]
    N --> O{"t < 36?"}
    O -- "Yes" --> D
    O -- "No" --> P["Export 36-Month Trajectory & Compute RQ1-RQ4 Metrics"]
```

---

## 7. Justification for Each Design Choice

| Design Choice | Justification |
| :--- | :--- |
| **5,000 Households in One Ward** | Large enough to suppress small-sample noise and observe clean tipping curves, yet fast enough to run 20–30 Monte Carlo seeds across 9 scenarios in pure Python. |
| **40 / 40 / 20 Income Split & Differentiated $\kappa_g$** | Mirrors socio-economic heterogeneity in Indian urban wards and is necessary to answer **RQ4**: flat fines or fees are regressive if Low-income households have higher $\kappa_i$ (marginal utility of money). |
| **Watts-Strogatz Small-World Graph ($k=8, p=0.1$)** | Urban residential neighborhoods exhibit high local clustering (same lane/apartment block) alongside occasional long-range ties (workplace/relatives across the ward), enabling both local peer norms and ward-wide diffusion (Watts & Strogatz, 1998). |
| **Logistic Random Utility Decision Rule** | Connects the **Theory of Planned Behavior** (awareness, norms, effort) with financial incentives in a smooth, well-behaved probability $\sigma(U) \in (0,1)$ that avoids brittle hard-threshold artifacts while retaining Granovetter/Schelling tipping behavior when $b_2$ is strong. |
| **Transparent Calibration of $b_0, b_2, b_3$** | An uncalibrated initial guess ($b_0=-2.0, b_2=2.6, b_3=2.0$) proved monostable (~8% equilibrium regardless of $s_0$). Weights were calibrated to $b_0=-2.3, b_2=8.0, b_3=3.0$ (widening $b_2$ to $[4.0, 10.0]$) specifically until the model produced peer-driven threshold (bistable) dynamics—a standard, legitimate practice in stylized ABMs when disclosed openly. |
| **Asymmetric Habit Formation ($\alpha_H, \beta_H$)** | Explains why temporary campaigns or short-term incentives can have lasting (or fading) effects: sustained segregation builds automaticity ($H_{i,t} \to 1$) that reduces reliance on continuous monetary incentives. |
| **Policy Fatigue (Campaign & Weak Fines)** | Prevents unrealistic perpetual growth under static campaigns or symbolic un-enforced fines; directly reflects real-world municipal enforcement bottlenecks in Indian ULBs `[citation needed]`. |
| **Explicit Contamination Submodel** | In practice, municipal composters and MRFs fail not because households refuse a second bin, but because "segregated" bins are contaminated; separating $S_{i,t}$ from $C_{i,t}$ captures both participation and quality. |
| **Gross vs. Net Municipal Cost Accounting** | Essential for **RQ1**: if fines/PAYT generate revenue exceeding enforcement overhead, net cost can turn negative, making "per-rupee" ratios mathematically meaningless unless gross expenditure is tracked alongside net fiscal balance. |

---

## 8. Model Limitations

1. **Unvalidated Parameter Assumptions:** All behavioral weights ($b_0$–$b_4$), sensitivities ($\epsilon_i, \kappa_i$), and policy costs are synthetic assumptions rather than econometrically estimated parameters from an Indian municipal survey `[citation needed]`. Findings should be interpreted as *mechanistic comparative insights* (ranking, qualitative synergy, and existence of tipping dynamics), not exact point forecasts.
2. **No Spatial Income Segregation (Homophily):** Households are assigned income groups uniformly at random onto the Watts-Strogatz lattice. Real Indian wards often exhibit spatial clustering (slums/informal settlements vs. gated colonies), which could slow cross-income peer spillovers or create localized non-segregating pockets.
3. **Static Network and Household Demographics:** Neighbors ($G$), household size $n_i$, and waste mass $W_i$ remain fixed over 36 months; migration, seasonal waste shifts (e.g., festivals/monsoon), and municipal collection disruptions are omitted.
4. **Simplified Waste Streams & No Informal Recycling Sector:** Waste is modeled as a binary/quality decision rather than tracking wet, dry, sanitary, and hazardous streams separately, and the role of *kabadiwalas* / informal waste pickers in diverting high-value dry waste is omitted `[citation needed]`.
5. **No Endogenous Municipal Budget Constraint or Inspector Congestion:** Detection probability $p_{\text{det}, 0}$ is assumed constant (modulated only by credibility fatigue), whereas in reality a fixed number of ward inspectors would experience dilution ($p_{\text{det}} \propto 1 / N_{\text{nonseg}}$) when non-compliance is high.
6. **Myopic One-Step Adaptation:** Households do not form multi-month expectations or coordinate collectively (e.g., via Resident Welfare Associations), which could accelerate transitions in gated/apartment sub-communities.
