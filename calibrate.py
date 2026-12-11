"""
Calibration and bistability diagnostic script for the Ward Source-Segregation ABM.

Runs the Baseline scenario across 30 seeds (or 5 seeds with --quick) to report:
1. Mean segregation rate at Months 1, 12, and 36 (default s0 = 0.15).
2. Mean contamination rate at Months 1, 12, and 36.
3. Bistability check comparing Month 36 equilibrium segregation from
   low initial adoption (s0 = 0.05) vs. high initial adoption (s0 = 0.60).

All run parameters are logged to params_used.json for reproducibility.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import pandas as pd

from simulation import WardConfig, WardModel


def run_baseline_sweep(
    s0: float,
    seeds: List[int],
    base_config: WardConfig,
) -> pd.DataFrame:
    """Run the Baseline scenario across multiple random seeds for a given s0."""
    frames: List[pd.DataFrame] = []
    cfg = WardConfig(**{**asdict(base_config), "s0": s0, "params_log_path": ""})
    for seed in seeds:
        df = WardModel(config=cfg, scenario="Baseline", seed=seed).run()
        df["s0"] = s0
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summarize_trajectory(df: pd.DataFrame) -> Dict[str, float]:
    """Extract mean and std segregation/contamination metrics at months 1, 12, 36."""
    summary: Dict[str, float] = {}
    for m in (1, 12, 36):
        sub = df[df["month"] == m]
        summary[f"seg_m{m}_mean"] = float(sub["seg_rate"].mean())
        summary[f"seg_m{m}_std"] = float(sub["seg_rate"].std(ddof=1))
        summary[f"contam_m{m}_mean"] = float(sub["contamination"].mean())
        summary[f"contam_m{m}_std"] = float(sub["contamination"].std(ddof=1))
    summary["contam_overall_mean"] = float(df["contamination"].mean())
    return summary


def log_calibration_params(
    base_config: WardConfig,
    seeds: List[int],
    s0_checks: List[float],
    quick: bool,
) -> None:
    """Write full calibration parameters to params_used.json."""
    payload = {
        "script": "calibrate.py",
        "scenario": "Baseline",
        "quick": quick,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "s0_checks": s0_checks,
        "config": asdict(base_config),
    }
    Path(base_config.params_log_path).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibration and bistability check for WardModel (Baseline)."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run with 5 seeds instead of 30 for fast testing.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=100,
        help="Starting integer seed (default: 100).",
    )
    args = parser.parse_args()

    n_seeds = 5 if args.quick else 30
    seeds = [args.base_seed + i for i in range(n_seeds)]
    base_config = WardConfig()

    t0 = time.perf_counter()
    log_calibration_params(
        base_config=base_config,
        seeds=seeds,
        s0_checks=[base_config.s0, 0.05, 0.60],
        quick=args.quick,
    )

    # 1. Standard Baseline run (default s0 = 0.15)
    df_default = run_baseline_sweep(s0=base_config.s0, seeds=seeds, base_config=base_config)
    s_default = summarize_trajectory(df_default)

    # 2. Bistability check: s0 = 0.05 vs s0 = 0.60
    df_low_init = run_baseline_sweep(s0=0.05, seeds=seeds, base_config=base_config)
    df_high_init = run_baseline_sweep(s0=0.60, seeds=seeds, base_config=base_config)
    s_low = summarize_trajectory(df_low_init)
    s_high = summarize_trajectory(df_high_init)

    elapsed = time.perf_counter() - t0
    eq_diff = abs(s_high["seg_m36_mean"] - s_low["seg_m36_mean"])
    bistable = eq_diff >= 0.05

    print(f"=== Calibration Check (Baseline, n_seeds={n_seeds}, elapsed={elapsed:.2f}s) ===")
    print(f"\n[Default Baseline: s0 = {base_config.s0:.2f}]")
    print(
        f"  Month  1 segregation : {s_default['seg_m1_mean']:.4f} "
        f"(std={s_default['seg_m1_std']:.4f})"
    )
    print(
        f"  Month 12 segregation : {s_default['seg_m12_mean']:.4f} "
        f"(std={s_default['seg_m12_std']:.4f})"
    )
    print(
        f"  Month 36 segregation : {s_default['seg_m36_mean']:.4f} "
        f"(std={s_default['seg_m36_std']:.4f})"
    )
    print(
        f"  Contamination rate   : M1={s_default['contam_m1_mean']:.4f}, "
        f"M12={s_default['contam_m12_mean']:.4f}, "
        f"M36={s_default['contam_m36_mean']:.4f}, "
        f"36m-avg={s_default['contam_overall_mean']:.4f}"
    )

    print("\n[Bistability Check: s0 = 0.05 vs s0 = 0.60]")
    print(
        f"  s0 = 0.05 -> M1={s_low['seg_m1_mean']:.4f}, "
        f"M12={s_low['seg_m12_mean']:.4f}, "
        f"M36 (equilibrium)={s_low['seg_m36_mean']:.4f} (std={s_low['seg_m36_std']:.4f})"
    )
    print(
        f"  s0 = 0.60 -> M1={s_high['seg_m1_mean']:.4f}, "
        f"M12={s_high['seg_m12_mean']:.4f}, "
        f"M36 (equilibrium)={s_high['seg_m36_mean']:.4f} (std={s_high['seg_m36_std']:.4f})"
    )
    print(f"  Equilibrium gap |SR36(0.60) - SR36(0.05)| = {eq_diff:.4f}")
    print(
        "  Verdict: "
        + (
            "BISTABLE (distinct low and high equilibria observed)."
            if bistable
            else "MONOSTABLE (trajectories converge toward a single equilibrium)."
        )
    )
    print(f"\nLogged parameters to {base_config.params_log_path}")


if __name__ == "__main__":
    main()
