# Quantitative Results Summary (Verified Against CSV Outputs)

## 1. Omnibus & Pairwise Statistical Tests (30 Common Seeds)
- **Kruskal-Wallis (36-month mean segregation):** $H = 263.65$, $p = 2.191e-52$
- **Kruskal-Wallis (Month-36 segregation):** $H = 261.25$, $p = 7.087e-52$
- **Pairwise Mann-Whitney U (Bonferroni-corrected $\alpha = 0.05 / 36$):** 34 of 36 pairs differ significantly at Month 36.

### Scenario Performance & 95% Confidence Intervals
| Scenario | 36m Mean Seg (95% CI) | Month-36 Seg (95% CI) | Month-36 Contam (95% CI) | Mean HH Cost (INR/mo) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline | 17.25% [16.89, 17.61] | 22.42% [21.80, 23.05] | 21.13% [20.67, 21.58] | 60.00 |
| Fine | 31.43% [30.79, 32.07] | 43.30% [42.24, 44.36] | 17.13% [16.76, 17.49] | 82.61 |
| PAYT | 75.13% [74.87, 75.40] | 90.28% [90.10, 90.46] | 11.89% [11.70, 12.08] | 96.22 |
| Reward | 70.80% [70.45, 71.14] | 88.38% [88.17, 88.58] | 12.20% [12.02, 12.37] | 12.64 |
| Campaign | 72.08% [71.82, 72.35] | 88.38% [88.21, 88.56] | 8.22% [8.06, 8.39] | 60.00 |
| Door-to-door | 79.65% [79.43, 79.86] | 92.58% [92.44, 92.72] | 7.47% [7.31, 7.62] | 60.00 |
| Fine+Campaign | 78.74% [78.54, 78.94] | 90.38% [90.20, 90.56] | 7.91% [7.74, 8.07] | 68.59 |
| PAYT+Reward | 88.49% [88.39, 88.60] | 95.57% [95.47, 95.67] | 11.04% [10.91, 11.18] | 23.70 |
| All combined | 97.60% [97.58, 97.62] | 99.31% [99.27, 99.35] | 4.35% [4.23, 4.47] | -4.35 |

## 2. Cost-Effectiveness (E2, Gain Over Baseline per INR 1 Lakh Spend)
| Scenario | M36 Gain (pp) | 36m Mean Gain (pp) | Total Spend (INR Lakh) | M36 Gain / INR 1L | 36m Mean Gain / INR 1L |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | +0.00 | +0.00 | 0.000 | — | — |
| Fine | +20.88 | +14.18 | 9.000 | 2.319 | 1.575 |
| PAYT | +67.86 | +57.88 | 10.800 | 6.283 | 5.360 |
| Reward | +65.95 | +53.54 | 92.454 | 0.713 | 0.579 |
| Campaign | +65.96 | +54.83 | 12.600 | 5.235 | 4.352 |
| Door-to-door | +70.16 | +62.40 | 43.200 | 1.624 | 1.444 |
| Fine+Campaign | +67.96 | +61.49 | 21.600 | 3.146 | 2.847 |
| PAYT+Reward | +73.15 | +71.24 | 127.025 | 0.576 | 0.561 |
| All combined | +76.89 | +80.35 | 216.092 | 0.356 | 0.372 |

## 3. Tipping-Point Sweep (E3: s0 = 0% to 60%)
- **36-month range:** 17.34% (at s0=0%) to 63.24% (at s0=60%).
- **120-month range:** 41.11% (at s0=0%) to 66.62% (at s0=60%).
- **Steepest 5% step (120m):** +3.41 pp between s0=25% and s0=30% (median step: +2.02 pp). Curve is a smooth S-curve without a sharp discontinuous jump.

## 4. Policy Synergy: Bliss Independence (Main) & Simple Ratio (Secondary)
| Combination | Metric | Actual Seg | Expected Bliss Seg | Bliss Synergy (pp, 95% CI) | Simple Ratio (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fine+Campaign | mean36 | 78.74% | 76.86% | +1.88 [+1.71, +2.07] | 0.891 [0.885, 0.897] |
| Fine+Campaign | m36 | 90.38% | 91.51% | -1.13 [-1.27, -0.97] | 0.783 [0.776, 0.790] |
| Fine+Campaign+Reward | mean36 | 89.88% | 91.83% | -1.95 [-2.09, -1.81] | 0.593 [0.589, 0.596] |
| Fine+Campaign+Reward | m36 | 95.78% | 98.73% | -2.95 [-3.05, -2.85] | 0.480 [0.477, 0.483] |
| PAYT+Reward | mean36 | 88.49% | 91.22% | -2.73 [-2.83, -2.62] | 0.639 [0.637, 0.642] |
| PAYT+Reward | m36 | 95.57% | 98.54% | -2.97 [-3.04, -2.90] | 0.547 [0.546, 0.548] |
| All combined | mean36 | 97.60% | 99.39% | -1.79 [-1.81, -1.77] | 0.331 [0.329, 0.332] |
| All combined | m36 | 99.31% | 99.98% | -0.67 [-0.71, -0.63] | 0.264 [0.263, 0.265] |

## 5. Equity by Income Group (E5)
| Scenario | M36 Low | M36 Mid | M36 High | M36 Gap (High-Low, pp) | Mean HH Cost Low (INR) | Mean HH Cost High (INR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | 18.87% | 22.94% | 28.48% | +9.61 | 60.00 | 60.00 |
| Fine | 40.20% | 43.86% | 48.37% | +8.18 | 83.30 | 81.39 |
| PAYT | 91.57% | 90.06% | 88.15% | -3.42 | 89.83 | 106.48 |
| Reward | 90.45% | 87.56% | 85.85% | -4.60 | 11.31 | 13.89 |
| Campaign | 87.20% | 88.79% | 89.92% | +2.71 | 60.00 | 60.00 |
| Door-to-door | 91.02% | 93.10% | 94.65% | +3.63 | 60.00 | 60.00 |
| Fine+Campaign | 89.99% | 90.45% | 91.02% | +1.03 | 68.60 | 68.46 |
| PAYT+Reward | 97.76% | 95.25% | 91.83% | -5.94 | 15.99 | 36.72 |
| All combined | 99.70% | 99.30% | 98.56% | -1.14 | -6.98 | 0.42 |

## 6. Parameter Robustness Across (b0, b2, b3) Sets
| Parameter Set | Spearman rho (Mean Seg Rank) | Spearman rho (M36 CE Rank) | Top Policy by M36 CE |
| :--- | :---: | :---: | :---: |
| (-2.3, 8.0, 3.0) [current] | 1.0000 | 1.0000 | PAYT |
| (-2.6, 10.0, 3.0) | 1.0000 | 1.0000 | PAYT |
| (-2.3, 6.0, 3.0) | 1.0000 | 0.7619 | PAYT |
| (-2.0, 8.0, 3.0) | 1.0000 | 0.9762 | PAYT |

## Five Plain-Language Findings
1. **PAYT and Awareness Campaigns deliver the most segregation per rupee spent (RQ1):** `PAYT` gains **6.28 pp** at Month 36 per INR 1 lakh of total municipal expenditure (+67.86 pp on INR 10.80 lakh), followed by `Campaign` (**5.23 pp/lakh**). `Door-to-door` reaches the highest single-policy rate (**92.6%**) but costs INR 43.2 lakh.
2. **Fine+Campaign shows transient Bliss synergy over 36 months, whereas larger bundles show redundancy (RQ2):** Measured against Bliss independence, `Fine+Campaign` exceeds expected combined segregation by **+1.88 pp** on the 36-month average (95% CI [+1.71, +2.07]), showing faster early ramp-up when fines reinforce outreach; by Month 36 (`-1.13 pp`) and across all larger bundles (`All combined` Month-36 Bliss difference **-0.67 pp**, simple ratio 0.264), policies exhibit sub-additive redundancy because individual levers already approach 90%.
3. **Peer influence produces a smooth S-curve rather than a sudden knife-edge jump (RQ3):** Raising initial segregators `s0` from 0% to 60% lifts 120-month Baseline adoption smoothly from 41.1% to 66.6%, with a maximum 5%-step increase of only **+3.41 pp** (between 25% and 30%), reflecting heterogeneous household thresholds and stochastic choice.
4. **Financial levers reverse the income segregation gap, but differ sharply in household burden (RQ4):** Under `Fine`, Low-income households segregate less (40.2% vs 48.4% High) while paying slightly more (INR 83.30 vs INR 81.39/mo). `PAYT` reverses the participation gap (91.6% Low vs 88.2% High) but raises Low-income costs to INR 89.83/mo, whereas `Reward` achieves high adoption (90.5% Low) while cutting Low-income monthly cost to INR 11.31.
5. **Behavioral conformity and effort dominate enforcement fine size:** In sensitivity analysis on `Fine`, `conformity_mean` produces a **87.9 pp** OAT swing and `conformity_mean` has the strongest global Spearman correlation ($\rho = +0.699$, $p = 3.22e-08$), whereas nominal `fine_amount` is weak globally when detection probability is below credibility.
