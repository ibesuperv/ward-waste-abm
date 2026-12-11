"""
Experiment suite (E1-E6) for the Ward Source-Segregation ABM.

Runs:
    E1: All 9 scenarios x 30 common random seeds, 36 months -> results/results.csv
    E2: Cost-effectiveness (extra pp gained per Rs 1 lakh spend) -> results/e2_cost_effectiveness.csv
    E3: Tipping point sweep (s0 = 0%..60% step 5%, 36m & 120m) -> results/e3_tipping_point.csv
    E4: Policy interaction synergy index with 95% bootstrap CI -> results/e4_synergy.csv
    E5: Equity analysis (segregation & household cost by income) -> results/e5_equity.csv
    E6: OAT tornado sensitivity (5 params x 3 levels) + LHS global -> results/e6_sensitivity_*.csv

Logs all experiment parameters to params_used.json and prints a concise summary.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import qmc, spearmanr

from simulation import PolicySpec, SCENARIO_REGISTRY, WardConfig, WardModel


COMMON_SEEDS: List[int] = list(range(100, 130))  # 30 common random seeds
OAT_SEEDS: List[int] = list(range(100, 115))     # 15 seeds for E6 OAT
LHS_SEEDS: List[int] = list(range(100, 105))     # 5 seeds per LHS point


def _run_one_task(task: Dict[str, Any]) -> pd.DataFrame:
    """Worker-safe single simulation execution."""
    cfg_dict = task["config_dict"]
    cfg = WardConfig(**{**cfg_dict, "params_log_path": ""})
    policy_dict = task.get("policy_dict")
    policy = PolicySpec(**policy_dict) if policy_dict is not None else None
    df = WardModel(
        config=cfg,
        scenario=task["scenario"],
        seed=task["seed"],
        policy=policy,
    ).run()
    for col, val in task.get("extra_cols", {}).items():
        df[col] = val
    return df


def _run_parallel(tasks: List[Dict[str, Any]], max_workers: int) -> pd.DataFrame:
    """Execute simulation tasks across worker processes and concatenate results."""
    if max_workers <= 1 or len(tasks) <= 2:
        frames = [_run_one_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            frames = list(pool.map(_run_one_task, tasks, chunksize=4))
    return pd.concat(frames, ignore_index=True)


def run_e1_scenarios(
    base_cfg: WardConfig, seeds: List[int], max_workers: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """E1: Run all 9 registry scenarios x 30 common seeds over 36 months."""
    cfg_dict = asdict(base_cfg)
    tasks = [
        {"config_dict": cfg_dict, "scenario": scen, "seed": seed}
        for scen in SCENARIO_REGISTRY
        for seed in seeds
    ]
    df_all = _run_parallel(tasks, max_workers)

    # Compute per-seed summaries, then aggregate across seeds
    per_seed_mean = (
        df_all.groupby(["scenario", "seed"], sort=False)
        .agg(
            seg_mean36=("seg_rate", "mean"),
            contam_mean36=("contamination", "mean"),
            mc_gross_total=("municipal_cost", "sum"),
            mc_gross_monthly=("municipal_cost", "mean"),
            mc_net_total=("municipal_cost_net", "sum"),
            hh_cost_mean36=("household_cost", "mean"),
        )
        .reset_index()
    )
    m36 = df_all[df_all["month"] == base_cfg.n_months][
        ["scenario", "seed", "seg_rate", "contamination"]
    ].rename(columns={"seg_rate": "seg_m36", "contamination": "contam_m36"})
    per_seed = per_seed_mean.merge(m36, on=["scenario", "seed"])

    summary = (
        per_seed.groupby("scenario", sort=False)
        .agg(
            seg_mean36=("seg_mean36", "mean"),
            seg_mean36_std=("seg_mean36", "std"),
            seg_m36=("seg_m36", "mean"),
            seg_m36_std=("seg_m36", "std"),
            contam_mean36=("contam_mean36", "mean"),
            contam_m36=("contam_m36", "mean"),
            mc_gross_total_inr=("mc_gross_total", "mean"),
            mc_gross_monthly_inr=("mc_gross_monthly", "mean"),
            mc_net_total_inr=("mc_net_total", "mean"),
            hh_cost_mean36_inr=("hh_cost_mean36", "mean"),
        )
        .reset_index()
    )
    return df_all, summary


def run_e2_cost_effectiveness(df_e1: pd.DataFrame, n_months: int) -> pd.DataFrame:
    """E2: Extra segregation percentage points gained per Rs 1 lakh spent."""
    per_seed_mean = (
        df_e1.groupby(["scenario", "seed"], sort=False)
        .agg(
            seg_mean36=("seg_rate", "mean"),
            mc_total=("municipal_cost", "sum"),
            mc_monthly=("municipal_cost", "mean"),
        )
        .reset_index()
    )
    m36 = df_e1[df_e1["month"] == n_months][["scenario", "seed", "seg_rate"]].rename(
        columns={"seg_rate": "seg_m36"}
    )
    per_seed = per_seed_mean.merge(m36, on=["scenario", "seed"])

    # Pair each seed against its own Baseline (Common Random Numbers)
    base = per_seed[per_seed["scenario"] == "Baseline"][
        ["seed", "seg_mean36", "seg_m36"]
    ].rename(columns={"seg_mean36": "base_mean36", "seg_m36": "base_m36"})
    merged = per_seed.merge(base, on="seed")
    merged["gain_mean36_pp"] = 100.0 * (merged["seg_mean36"] - merged["base_mean36"])
    merged["gain_m36_pp"] = 100.0 * (merged["seg_m36"] - merged["base_m36"])
    merged["spend_total_lakhs"] = merged["mc_total"] / 100_000.0
    merged["spend_monthly_lakhs"] = merged["mc_monthly"] / 100_000.0

    rows = []
    for scen, grp in merged.groupby("scenario", sort=False):
        tot_lakh = float(grp["spend_total_lakhs"].mean())
        mon_lakh = float(grp["spend_monthly_lakhs"].mean())
        g_mean = float(grp["gain_mean36_pp"].mean())
        g_m36 = float(grp["gain_m36_pp"].mean())
        rows.append({
            "scenario": scen,
            "seg_mean36": float(grp["seg_mean36"].mean()),
            "gain_mean36_pp": g_mean,
            "seg_m36": float(grp["seg_m36"].mean()),
            "gain_m36_pp": g_m36,
            "total_spend_lakhs": tot_lakh,
            "monthly_spend_lakhs": mon_lakh,
            "ce_mean36_pp_per_lakh_total": (
                g_mean / tot_lakh if tot_lakh > 0 else np.nan
            ),
            "ce_m36_pp_per_lakh_total": (
                g_m36 / tot_lakh if tot_lakh > 0 else np.nan
            ),
            "ce_mean36_pp_per_lakh_monthly": (
                g_mean / mon_lakh if mon_lakh > 0 else np.nan
            ),
            "ce_m36_pp_per_lakh_monthly": (
                g_m36 / mon_lakh if mon_lakh > 0 else np.nan
            ),
        })
    return pd.DataFrame(rows)


def run_e3_tipping_point(
    base_cfg: WardConfig, seeds: List[int], max_workers: int
) -> Tuple[pd.DataFrame, str]:
    """E3: Sweep s0 in 0%..60% (step 5%) across 36m and 120m horizons."""
    s0_grid = [round(0.05 * i, 2) for i in range(13)]
    base_dict = asdict(base_cfg)

    tasks_36 = [
        {
            "config_dict": {**base_dict, "s0": s0, "n_months": 36},
            "scenario": "Baseline",
            "seed": seed,
            "extra_cols": {"s0": s0, "horizon": 36},
        }
        for s0 in s0_grid
        for seed in seeds
    ]
    tasks_120 = [
        {
            "config_dict": {**base_dict, "s0": s0, "n_months": 120},
            "scenario": "Baseline",
            "seed": seed,
            "extra_cols": {"s0": s0, "horizon": 120},
        }
        for s0 in s0_grid
        for seed in seeds
    ]

    df36 = _run_parallel(tasks_36, max_workers)
    df120 = _run_parallel(tasks_120, max_workers)

    fin36 = (
        df36[df36["month"] == 36]
        .groupby("s0")["seg_rate"]
        .agg(final_seg_36m="mean", final_seg_36m_std="std")
        .reset_index()
    )
    fin120 = (
        df120[df120["month"] == 120]
        .groupby("s0")["seg_rate"]
        .agg(final_seg_120m="mean", final_seg_120m_std="std")
        .reset_index()
    )
    out = fin36.merge(fin120, on="s0").sort_values("s0").reset_index(drop=True)

    # Forward finite difference of 120-month outcome
    deltas = out["final_seg_120m"].diff()
    out["delta_120m_from_prev"] = deltas

    valid_deltas = deltas.dropna()
    max_idx = int(valid_deltas.idxmax())
    max_jump = float(out.loc[max_idx, "delta_120m_from_prev"])
    median_jump = float(valid_deltas.median())
    s0_prev = float(out.loc[max_idx - 1, "s0"])
    s0_curr = float(out.loc[max_idx, "s0"])

    # Distinguish genuine sharp jump from a smooth S-curve transition
    is_sharp = max_jump >= 0.15 or (median_jump > 0 and max_jump >= 2.5 * median_jump)
    if is_sharp:
        note = (
            f"Steepest 120m jump occurs between s0={s0_prev:.2f} and s0={s0_curr:.2f} "
            f"(+{max_jump * 100:.2f} pp vs median step +{median_jump * 100:.2f} pp)."
        )
    else:
        note = (
            f"Smooth S-curve transition with no sharp discontinuous jump "
            f"(largest 5% step is +{max_jump * 100:.2f} pp between s0={s0_prev:.2f} "
            f"and s0={s0_curr:.2f}, median step +{median_jump * 100:.2f} pp)."
        )
    out["is_steepest_step"] = out.index == max_idx
    return out, note


def _bootstrap_synergy(
    comb_gains: np.ndarray,
    sum_indiv_gains: np.ndarray,
    n_boot: int = 2000,
    boot_seed: int = 2026,
) -> Tuple[float, float, float, str]:
    """Compute ratio-of-means synergy index and bootstrap 95% CI over seeds."""
    rng = np.random.default_rng(boot_seed)
    n = len(comb_gains)
    point = float(np.mean(comb_gains) / np.mean(sum_indiv_gains))

    idx = rng.integers(0, n, size=(n_boot, n))
    boot_comb = np.mean(comb_gains[idx], axis=1)
    boot_sum = np.mean(sum_indiv_gains[idx], axis=1)
    boot_si = boot_comb / boot_sum

    ci_low, ci_high = np.percentile(boot_si, [2.5, 97.5])
    if ci_low > 1.0:
        verdict = "Synergy (95% CI > 1)"
    elif ci_high < 1.0:
        verdict = "Diminishing returns (95% CI < 1)"
    else:
        verdict = "Additive / Inconclusive (95% CI includes 1)"
    return point, float(ci_low), float(ci_high), verdict


def _bootstrap_bliss(
    base_seg: np.ndarray,
    actual_comb_seg: np.ndarray,
    single_gains_list: List[np.ndarray],
    n_boot: int = 2000,
    boot_seed: int = 2026,
) -> Tuple[float, float, float, float, float, str]:
    """
    Compute Bliss-independence expected segregation and actual-minus-expected (pp).

    expected = baseline + headroom * (1 - prod(1 - single_gain / headroom))
    where headroom = 1 - baseline.
    """
    headroom = np.maximum(1e-9, 1.0 - base_seg)
    prod_term = np.ones_like(base_seg)
    for g in single_gains_list:
        prod_term *= np.clip(1.0 - (g / headroom), 0.0, 1.0)
    expected_seg = base_seg + headroom * (1.0 - prod_term)
    bliss_diff_pp = 100.0 * (actual_comb_seg - expected_seg)

    rng = np.random.default_rng(boot_seed)
    n = len(bliss_diff_pp)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(bliss_diff_pp[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    if ci_low > 0.0:
        verdict = "Bliss synergy (95% CI > 0 pp)"
    elif ci_high < 0.0:
        verdict = "Bliss sub-additive (95% CI < 0 pp)"
    else:
        verdict = "Bliss-additive (95% CI includes 0 pp)"

    return (
        float(np.mean(expected_seg)),
        float(np.mean(actual_comb_seg)),
        float(np.mean(bliss_diff_pp)),
        float(ci_low),
        float(ci_high),
        verdict,
    )


def run_e4_synergy(
    df_e1: pd.DataFrame,
    base_cfg: WardConfig,
    seeds: List[int],
    max_workers: int,
) -> pd.DataFrame:
    """E4: Bliss-independence synergy (primary) and ratio index (secondary)."""
    # Run the explicit Fine+Campaign+Reward 3-way combination using the same 30 seeds
    cfg_dict = asdict(base_cfg)
    fcr_policy = asdict(PolicySpec(fine=1, campaign=1, reward=1))
    tasks_fcr = [
        {
            "config_dict": cfg_dict,
            "scenario": "Fine+Campaign+Reward",
            "seed": seed,
            "policy_dict": fcr_policy,
        }
        for seed in seeds
    ]
    df_fcr = _run_parallel(tasks_fcr, max_workers)
    df_all = pd.concat([df_e1, df_fcr], ignore_index=True)

    # Extract per-seed mean36 and m36 segregation rates
    mean36 = (
        df_all.groupby(["scenario", "seed"])["seg_rate"]
        .mean()
        .unstack("scenario")
    )
    m36 = (
        df_all[df_all["month"] == base_cfg.n_months]
        .set_index(["seed", "scenario"])["seg_rate"]
        .unstack("scenario")
    )

    bundles = [
        ("Fine+Campaign", ["Fine", "Campaign"]),
        ("Fine+Campaign+Reward", ["Fine", "Campaign", "Reward"]),
        ("PAYT+Reward", ["PAYT", "Reward"]),
        ("All combined", ["Fine", "PAYT", "Reward", "Campaign", "Door-to-door"]),
    ]

    rows = []
    for combo_name, parts in bundles:
        for metric_label, tbl in [("mean36", mean36), ("m36", m36)]:
            base_arr = tbl["Baseline"].to_numpy()
            comb_arr = tbl[combo_name].to_numpy()
            comb_gain = comb_arr - base_arr
            single_gains = [(tbl[p] - tbl["Baseline"]).to_numpy() for p in parts]
            indiv_sum = np.sum(single_gains, axis=0)

            si, ci_lo, ci_hi, verdict = _bootstrap_synergy(comb_gain, indiv_sum)
            exp_seg, act_seg, bliss_pp, b_lo, b_hi, b_verdict = _bootstrap_bliss(
                base_arr, comb_arr, single_gains
            )
            rows.append({
                "combination": combo_name,
                "components": "+".join(parts),
                "metric": metric_label,
                "actual_comb_seg": act_seg,
                "expected_bliss_seg": exp_seg,
                "bliss_synergy_pp": bliss_pp,
                "bliss_ci_95_low": b_lo,
                "bliss_ci_95_high": b_hi,
                "bliss_classification": b_verdict,
                "combined_gain_pp": float(np.mean(comb_gain) * 100.0),
                "sum_individual_gains_pp": float(np.mean(indiv_sum) * 100.0),
                "synergy_index": si,
                "ci_95_low": ci_lo,
                "ci_95_high": ci_hi,
                "classification": verdict,
            })
    return pd.DataFrame(rows)


def run_e5_equity(df_e1: pd.DataFrame, n_months: int) -> pd.DataFrame:
    """E5: Segregation and net household cost by income group per scenario."""
    per_seed_mean = (
        df_e1.groupby(["scenario", "seed"], sort=False)
        .agg(
            seg_low_mean36=("seg_rate_low", "mean"),
            seg_mid_mean36=("seg_rate_mid", "mean"),
            seg_high_mean36=("seg_rate_high", "mean"),
            hh_cost_low_mean36=("household_cost_low", "mean"),
            hh_cost_mid_mean36=("household_cost_mid", "mean"),
            hh_cost_high_mean36=("household_cost_high", "mean"),
        )
        .reset_index()
    )
    m36 = df_e1[df_e1["month"] == n_months][
        [
            "scenario",
            "seed",
            "seg_rate_low",
            "seg_rate_mid",
            "seg_rate_high",
            "household_cost_low",
            "household_cost_mid",
            "household_cost_high",
        ]
    ].rename(
        columns={
            "seg_rate_low": "seg_low_m36",
            "seg_rate_mid": "seg_mid_m36",
            "seg_rate_high": "seg_high_m36",
            "household_cost_low": "hh_cost_low_m36",
            "household_cost_mid": "hh_cost_mid_m36",
            "household_cost_high": "hh_cost_high_m36",
        }
    )
    merged = per_seed_mean.merge(m36, on=["scenario", "seed"])
    merged["seg_gap_high_minus_low_mean36"] = (
        merged["seg_high_mean36"] - merged["seg_low_mean36"]
    )
    merged["seg_gap_high_minus_low_m36"] = (
        merged["seg_high_m36"] - merged["seg_low_m36"]
    )
    merged["hh_cost_gap_low_minus_high_mean36"] = (
        merged["hh_cost_low_mean36"] - merged["hh_cost_high_mean36"]
    )

    summary = (
        merged.groupby("scenario", sort=False)
        .mean(numeric_only=True)
        .drop(columns=["seed"])
        .reset_index()
    )
    return summary


def run_e6_sensitivity(
    base_cfg: WardConfig, max_workers: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    E6: OAT tornado sensitivity (5 params x 3 levels) + LHS global analysis.

    Uses the 'Fine' scenario so all five parameters (conformity, effort
    sensitivity, detection probability, fine amount, rewiring p) are active.
    """
    base_dict = asdict(base_cfg)
    scen = "Fine"

    # 5 parameters x 3 levels (Low / Base / High)
    oat_specs = [
        ("conformity_mean", "Low (0.30)", {"conformity_alpha": 1.5, "conformity_beta": 3.5}),
        ("conformity_mean", "Base (0.50)", {"conformity_alpha": 2.5, "conformity_beta": 2.5}),
        ("conformity_mean", "High (0.70)", {"conformity_alpha": 3.5, "conformity_beta": 1.5}),
        ("effort_sensitivity", "Low (0.70)", {"effort_sens_low": 0.49, "effort_sens_high": 0.91}),
        ("effort_sensitivity", "Base (1.00)", {"effort_sens_low": 0.70, "effort_sens_high": 1.30}),
        ("effort_sensitivity", "High (1.30)", {"effort_sens_low": 0.91, "effort_sens_high": 1.69}),
        ("p_det_0", "Low (0.06)", {"p_det_0": 0.06}),
        ("p_det_0", "Base (0.12)", {"p_det_0": 0.12}),
        ("p_det_0", "High (0.24)", {"p_det_0": 0.24}),
        ("fine_amount", "Low (125)", {"fine_amount": 125.0}),
        ("fine_amount", "Base (250)", {"fine_amount": 250.0}),
        ("fine_amount", "High (500)", {"fine_amount": 500.0}),
        ("ws_p", "Low (0.02)", {"ws_p": 0.02}),
        ("ws_p", "Base (0.10)", {"ws_p": 0.10}),
        ("ws_p", "High (0.50)", {"ws_p": 0.50}),
    ]

    oat_tasks = [
        {
            "config_dict": {**base_dict, **overrides},
            "scenario": scen,
            "seed": seed,
            "extra_cols": {"parameter": pname, "level": level},
        }
        for pname, level, overrides in oat_specs
        for seed in OAT_SEEDS
    ]
    df_oat_raw = _run_parallel(oat_tasks, max_workers)

    oat_m36 = df_oat_raw[df_oat_raw["month"] == base_cfg.n_months]
    oat_mean = df_oat_raw.groupby(["parameter", "level", "seed"], sort=False)[
        "seg_rate"
    ].mean().reset_index()
    oat_m36_grp = oat_m36.groupby(["parameter", "level"], sort=False)[
        "seg_rate"
    ].agg(seg_m36="mean", seg_m36_std="std").reset_index()
    oat_mean_grp = oat_mean.groupby(["parameter", "level"], sort=False)[
        "seg_rate"
    ].agg(seg_mean36="mean").reset_index()
    oat_summary = oat_mean_grp.merge(oat_m36_grp, on=["parameter", "level"])

    # Compute tornado swing (High - Low or max - min) per parameter
    swings = (
        oat_summary.groupby("parameter", sort=False)["seg_m36"]
        .agg(lambda s: float(s.max() - s.min()))
        .rename("tornado_swing_m36")
        .reset_index()
    )
    oat_summary = oat_summary.merge(swings, on="parameter")

    # Global Latin Hypercube Sampling (LHS): 48 points x 5 seeds
    sampler = qmc.LatinHypercube(d=5, seed=42)
    unit_samples = sampler.random(n=48)
    bounds_lo = np.array([0.30, 0.70, 0.06, 125.0, 0.02])
    bounds_hi = np.array([0.70, 1.30, 0.24, 500.0, 0.50])
    scaled = qmc.scale(unit_samples, bounds_lo, bounds_hi)

    lhs_tasks = []
    for sample_id, row in enumerate(scaled):
        conf_mean, eff_mean, p_det, fine_amt, ws_p = map(float, row)
        # Parameterize Beta(a, b) with fixed concentration a+b=5.0 -> mean = a/5
        c_alpha = 5.0 * conf_mean
        c_beta = 5.0 * (1.0 - conf_mean)
        overrides = {
            "conformity_alpha": c_alpha,
            "conformity_beta": c_beta,
            "effort_sens_low": 0.7 * eff_mean,
            "effort_sens_high": 1.3 * eff_mean,
            "p_det_0": p_det,
            "fine_amount": fine_amt,
            "ws_p": ws_p,
        }
        for seed in LHS_SEEDS:
            lhs_tasks.append({
                "config_dict": {**base_dict, **overrides},
                "scenario": scen,
                "seed": seed,
                "extra_cols": {
                    "sample_id": sample_id,
                    "conformity_mean": conf_mean,
                    "effort_sens_mean": eff_mean,
                    "p_det_0": p_det,
                    "fine_amount": fine_amt,
                    "ws_p": ws_p,
                },
            })

    df_lhs_raw = _run_parallel(lhs_tasks, max_workers)
    lhs_agg = (
        df_lhs_raw[df_lhs_raw["month"] == base_cfg.n_months]
        .groupby("sample_id")
        .agg(
            conformity_mean=("conformity_mean", "first"),
            effort_sens_mean=("effort_sens_mean", "first"),
            p_det_0=("p_det_0", "first"),
            fine_amount=("fine_amount", "first"),
            ws_p=("ws_p", "first"),
            seg_m36=("seg_rate", "mean"),
        )
        .reset_index()
    )
    lhs_mean36 = (
        df_lhs_raw.groupby("sample_id")["seg_rate"].mean().rename("seg_mean36")
    )
    lhs_agg = lhs_agg.merge(lhs_mean36, on="sample_id")

    lhs_corr_rows = []
    for col in ["conformity_mean", "effort_sens_mean", "p_det_0", "fine_amount", "ws_p"]:
        rho_m36, p_m36 = spearmanr(lhs_agg[col], lhs_agg["seg_m36"])
        rho_mean, p_mean = spearmanr(lhs_agg[col], lhs_agg["seg_mean36"])
        lhs_corr_rows.append({
            "parameter": col,
            "spearman_rho_m36": float(rho_m36),
            "p_value_m36": float(p_m36),
            "spearman_rho_mean36": float(rho_mean),
            "p_value_mean36": float(p_mean),
        })
    df_lhs_corr = pd.DataFrame(lhs_corr_rows).sort_values(
        by="spearman_rho_m36", key=np.abs, ascending=False
    )
    return oat_summary, df_lhs_corr


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full E1-E6 ABM experiments.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2))),
        help="Number of worker processes for parallel runs.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory to write CSV outputs (default: results).",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = WardConfig()

    # Log experiment configuration to params_used.json
    params_payload = {
        "script": "experiments.py",
        "common_seeds": COMMON_SEEDS,
        "oat_seeds": OAT_SEEDS,
        "lhs_seeds": LHS_SEEDS,
        "scenarios": list(SCENARIO_REGISTRY.keys()),
        "base_config": asdict(base_cfg),
    }
    Path("params_used.json").write_text(
        json.dumps(params_payload, indent=2), encoding="utf-8"
    )

    print(f"Running E1-E6 with {args.workers} worker(s)...")

    # E1: All 9 scenarios x 30 seeds
    t1 = time.perf_counter()
    df_e1, e1_summary = run_e1_scenarios(base_cfg, COMMON_SEEDS, args.workers)
    df_e1.to_csv(results_dir / "results.csv", index=False)
    e1_summary.to_csv(results_dir / "e1_summary.csv", index=False)
    print(f"  [E1] Done in {time.perf_counter() - t1:.2f}s -> results/results.csv")

    # E2: Cost-effectiveness
    e2_df = run_e2_cost_effectiveness(df_e1, base_cfg.n_months)
    e2_df.to_csv(results_dir / "e2_cost_effectiveness.csv", index=False)
    print("  [E2] Done -> results/e2_cost_effectiveness.csv")

    # E3: Tipping point (36m & 120m)
    t3 = time.perf_counter()
    e3_df, e3_note = run_e3_tipping_point(base_cfg, COMMON_SEEDS, args.workers)
    e3_df.to_csv(results_dir / "e3_tipping_point.csv", index=False)
    print(f"  [E3] Done in {time.perf_counter() - t3:.2f}s -> results/e3_tipping_point.csv")

    # E4: Synergy index
    t4 = time.perf_counter()
    e4_df = run_e4_synergy(df_e1, base_cfg, COMMON_SEEDS, args.workers)
    e4_df.to_csv(results_dir / "e4_synergy.csv", index=False)
    print(f"  [E4] Done in {time.perf_counter() - t4:.2f}s -> results/e4_synergy.csv")

    # E5: Equity
    e5_df = run_e5_equity(df_e1, base_cfg.n_months)
    e5_df.to_csv(results_dir / "e5_equity.csv", index=False)
    print("  [E5] Done -> results/e5_equity.csv")

    # E6: OAT & LHS sensitivity
    t6 = time.perf_counter()
    e6_oat, e6_lhs = run_e6_sensitivity(base_cfg, args.workers)
    e6_oat.to_csv(results_dir / "e6_sensitivity_oat.csv", index=False)
    e6_lhs.to_csv(results_dir / "e6_sensitivity_lhs.csv", index=False)
    print(
        f"  [E6] Done in {time.perf_counter() - t6:.2f}s -> "
        "results/e6_sensitivity_oat.csv, results/e6_sensitivity_lhs.csv"
    )

    total_elapsed = time.perf_counter() - t_start

    # Print concise summary tables
    print("\n================ SUMMARY: E1 & E2 (Cost-Effectiveness) ================")
    print(
        e2_df[[
            "scenario",
            "seg_mean36",
            "gain_mean36_pp",
            "seg_m36",
            "gain_m36_pp",
            "total_spend_lakhs",
            "ce_m36_pp_per_lakh_total",
        ]].to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

    print("\n================ SUMMARY: E3 (Tipping Point) ==========================")
    print(e3_note)
    print(
        e3_df[[
            "s0",
            "final_seg_36m",
            "final_seg_120m",
            "delta_120m_from_prev",
            "is_steepest_step",
        ]].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n================ SUMMARY: E4 (Synergy Index) ==========================")
    print(
        e4_df[[
            "combination",
            "metric",
            "combined_gain_pp",
            "sum_individual_gains_pp",
            "synergy_index",
            "ci_95_low",
            "ci_95_high",
            "classification",
        ]].to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

    print("\n================ SUMMARY: E5 (Equity by Income Group) =================")
    print(
        e5_df[[
            "scenario",
            "seg_low_m36",
            "seg_mid_m36",
            "seg_high_m36",
            "seg_gap_high_minus_low_m36",
            "hh_cost_low_mean36",
            "hh_cost_high_mean36",
        ]].to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

    print("\n================ SUMMARY: E6 (LHS Global Rank Correlation) ============")
    print(e6_lhs.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nTotal runtime: {total_elapsed:.2f}s")


if __name__ == "__main__":
    main()
