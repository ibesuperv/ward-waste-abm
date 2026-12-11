"""
Structural robustness check across four (b0, b2, b3) behavioral parameter sets.

Re-runs E1 (all 9 scenarios x 30 common seeds, 36 months) for:
    1. (-2.3, 8.0, 3.0)  [current]
    2. (-2.6, 10.0, 3.0)
    3. (-2.3, 6.0, 3.0)
    4. (-2.0, 8.0, 3.0)

Computes scenario rankings by mean 36-month segregation and by Month-36 gain
per Rs 1 lakh spend, along with Spearman rank correlations against the current
parameter set. Saves results/robustness.csv and prints the summary table.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments import COMMON_SEEDS, run_e1_scenarios, run_e2_cost_effectiveness
from simulation import WardConfig


PARAM_SETS: List[Tuple[str, Tuple[float, float, float]]] = [
    ("(-2.3, 8.0, 3.0) [current]", (-2.3, 8.0, 3.0)),
    ("(-2.6, 10.0, 3.0)", (-2.6, 10.0, 3.0)),
    ("(-2.3, 6.0, 3.0)", (-2.3, 6.0, 3.0)),
    ("(-2.0, 8.0, 3.0)", (-2.0, 8.0, 3.0)),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness check across (b0, b2, b3).")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2))),
        help="Number of parallel worker processes.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Output directory (default: results).",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[pd.DataFrame] = []
    ref_seg_order: pd.Series | None = None
    ref_ce_order: pd.Series | None = None
    corr_summary_rows: List[Dict[str, object]] = []

    for label, (b0, b2, b3) in PARAM_SETS:
        t0 = time.perf_counter()
        cfg = WardConfig(b0=b0, b2=b2, b3=b3, params_log_path="")
        df_raw, _ = run_e1_scenarios(cfg, COMMON_SEEDS, args.workers)
        e2_df = run_e2_cost_effectiveness(df_raw, cfg.n_months)

        e2_df["param_set"] = label
        e2_df["b0"] = b0
        e2_df["b2"] = b2
        e2_df["b3"] = b3

        # Rank 1 = highest segregation / highest cost-effectiveness
        e2_df["rank_mean_seg"] = (
            e2_df["seg_mean36"].rank(ascending=False, method="min").astype(int)
        )
        e2_df["rank_ce_m36"] = (
            e2_df["ce_m36_pp_per_lakh_total"].rank(ascending=False, method="min")
        )

        seg_vals = e2_df.set_index("scenario")["seg_mean36"]
        ce_vals = e2_df.set_index("scenario")["ce_m36_pp_per_lakh_total"].dropna()

        if ref_seg_order is None:
            ref_seg_order = seg_vals
            ref_ce_order = ce_vals
            rho_seg, p_seg = 1.0, 0.0
            rho_ce, p_ce = 1.0, 0.0
        else:
            rho_seg, p_seg = spearmanr(
                ref_seg_order.loc[seg_vals.index], seg_vals
            )
            rho_ce, p_ce = spearmanr(
                ref_ce_order.loc[ce_vals.index], ce_vals
            )

        e2_df["spearman_rho_mean_seg"] = float(rho_seg)
        e2_df["spearman_p_mean_seg"] = float(p_seg)
        e2_df["spearman_rho_ce_m36"] = float(rho_ce)
        e2_df["spearman_p_ce_m36"] = float(p_ce)
        all_rows.append(e2_df)

        seg_rank_str = " > ".join(
            e2_df.sort_values("seg_mean36", ascending=False)["scenario"].tolist()
        )
        ce_rank_str = " > ".join(
            e2_df.dropna(subset=["ce_m36_pp_per_lakh_total"])
            .sort_values("ce_m36_pp_per_lakh_total", ascending=False)["scenario"]
            .tolist()
        )
        corr_summary_rows.append({
            "param_set": label,
            "spearman_rho_mean_seg": float(rho_seg),
            "spearman_p_mean_seg": float(p_seg),
            "spearman_rho_ce_m36": float(rho_ce),
            "spearman_p_ce_m36": float(p_ce),
            "order_by_mean_seg": seg_rank_str,
            "order_by_ce_m36": ce_rank_str,
        })
        print(f"  Completed {label} in {time.perf_counter() - t0:.2f}s")

    out_df = pd.concat(all_rows, ignore_index=True)
    out_df.to_csv(results_dir / "robustness.csv", index=False)

    corr_df = pd.DataFrame(corr_summary_rows)
    print("\n================ ROBUSTNESS SUMMARY ================")
    for _, r in corr_df.iterrows():
        print(f"\nParameter set: {r['param_set']}")
        print(
            f"  Spearman vs current: MeanSeg rho={r['spearman_rho_mean_seg']:.4f} "
            f"(p={r['spearman_p_mean_seg']:.4g}) | "
            f"CE_M36 rho={r['spearman_rho_ce_m36']:.4f} "
            f"(p={r['spearman_p_ce_m36']:.4g})"
        )
        print(f"  Rank (Mean Seg): {r['order_by_mean_seg']}")
        print(f"  Rank (M36 CE)  : {r['order_by_ce_m36']}")

    print(f"\nSaved results/robustness.csv | Total runtime: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
