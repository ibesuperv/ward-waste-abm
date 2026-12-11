"""
Behavioral Agent-Based Model of Source-Segregation Policies in an Indian Urban Ward.

Implements the ODD protocol specification with 5,000 household agents connected
via a Watts-Strogatz small-world network over a 36-month horizon. All monthly
decision, habit, awareness, contamination, and accounting steps are vectorized
with NumPy and SciPy sparse operations.

Note:
    All parameter defaults are synthetic ASSUMPTION values documented in the
    accompanying ODD protocol design document.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Dict, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit


# Income group integer codes for vectorized indexing
INCOME_LOW = 0
INCOME_MID = 1
INCOME_HIGH = 2


@dataclass
class PolicySpec:
    """Binary activation flags for each municipal policy lever."""

    fine: int = 0
    payt: int = 0
    reward: int = 0
    campaign: int = 0
    door_to_door: int = 0


# Scenario registry: scenario name -> PolicySpec
SCENARIO_REGISTRY: Dict[str, PolicySpec] = {
    "Baseline": PolicySpec(),
    "Fine": PolicySpec(fine=1),
    "PAYT": PolicySpec(payt=1),
    "Reward": PolicySpec(reward=1),
    "Campaign": PolicySpec(campaign=1),
    "Door-to-door": PolicySpec(door_to_door=1),
    "Fine+Campaign": PolicySpec(fine=1, campaign=1),
    "PAYT+Reward": PolicySpec(payt=1, reward=1),
    "All combined": PolicySpec(
        fine=1, payt=1, reward=1, campaign=1, door_to_door=1
    ),
}


@dataclass
class WardConfig:
    """
    Configuration dataclass holding all ODD model parameters.

    Every numerical default corresponds to the ASSUMPTION table in the ODD
    design document.
    """

    # Population & small-world network
    n_households: int = 5000
    ws_k: int = 8
    ws_p: float = 0.1
    income_shares: Tuple[float, float, float] = (0.40, 0.40, 0.20)
    s0: float = 0.15
    n_months: int = 36

    # Household sizes: Normal(mean, std) rounded & clipped to [1, 10]
    hh_size_mean: Tuple[float, float, float] = (4.6, 4.0, 3.5)
    hh_size_std: Tuple[float, float, float] = (1.2, 1.0, 0.9)

    # Monthly waste generation per capita (kg/person/month) by income group
    waste_per_capita: Tuple[float, float, float] = (10.0, 14.0, 19.0)

    # Initial awareness Beta(alpha, beta) by income group (Low, Mid, High)
    awareness_alpha: Tuple[float, float, float] = (1.8, 2.5, 3.2)
    awareness_beta: Tuple[float, float, float] = (4.2, 3.5, 2.8)

    # Effort sensitivity Uniform(low, high)
    effort_sens_low: float = 0.7
    effort_sens_high: float = 1.3

    # Cost sensitivity Normal_+(mean, std) by income group (util / INR)
    cost_sens_mean: Tuple[float, float, float] = (0.012, 0.006, 0.002)
    cost_sens_std: Tuple[float, float, float] = (0.002, 0.001, 0.0005)

    # Conformity Beta(alpha, beta)
    conformity_alpha: float = 2.5
    conformity_beta: float = 2.5

    # Initial habit strength
    habit_init_seg: float = 0.50
    habit_init_nonseg: float = 0.05

    # Utility function coefficients (calibrated for peer-driven threshold dynamics)
    b0: float = -2.3
    b1: float = 1.8
    b2: float = 8.0
    b3: float = 3.0
    b4: float = 1.5
    base_effort: float = 1.0

    # Habit & awareness dynamics
    alpha_H: float = 0.18
    beta_H: float = 0.25
    delta_A: float = 0.05

    # Policy: Fine
    fine_amount: float = 250.0
    p_det_0: float = 0.12
    p_cred: float = 0.20
    lambda_fine: float = 0.08
    phi_min: float = 0.25
    fine_admin_cost: float = 25000.0

    # Policy: PAYT
    payt_diff_base: float = 100.0
    base_user_fee: float = 60.0
    payt_admin_cost: float = 30000.0

    # Policy: Reward
    reward_amount: float = 80.0
    reward_admin_cost: float = 20000.0

    # Policy: Campaign
    delta_A_0: float = 0.25
    lambda_camp: float = 0.08
    campaign_cost: float = 35000.0

    # Policy: Door-to-door
    eta_d2d: float = 0.55
    d2d_cost: float = 120000.0

    # Contamination logit parameters
    c0: float = 0.2
    c1: float = 1.6
    c2: float = 1.8
    c3: float = 0.5

    # Reproducibility log path
    params_log_path: str = "params_used.json"


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid mapping R -> (0, 1)."""
    return expit(x)


class WardModel:
    """
    Agent-based model of household source segregation in an Indian urban ward.

    Attributes:
        config: WardConfig dataclass with all structural and behavioral parameters.
        scenario: Name of the active policy scenario from SCENARIO_REGISTRY.
        seed: Random seed controlling graph generation, initialization, and draws.
        policy: PolicySpec corresponding to `scenario`.
        rng: Seeded NumPy Generator instance.
        graph: NetworkX Watts-Strogatz small-world graph.
    """

    def __init__(
        self,
        config: WardConfig | None = None,
        scenario: str = "Baseline",
        seed: int = 42,
        policy: PolicySpec | None = None,
    ) -> None:
        if policy is None and scenario not in SCENARIO_REGISTRY:
            raise ValueError(
                f"Unknown scenario '{scenario}'. Valid options: {list(SCENARIO_REGISTRY.keys())}"
            )
        self.config = config if config is not None else WardConfig()
        self.scenario = scenario
        self.seed = int(seed)
        self.policy = policy if policy is not None else SCENARIO_REGISTRY[scenario]
        self.rng = np.random.default_rng(self.seed)

        self._build_network()
        self._initialize_agents()

    def _build_network(self) -> None:
        """Build the Watts-Strogatz graph and cache sparse adjacency + degrees."""
        cfg = self.config
        self.graph = nx.watts_strogatz_graph(
            n=cfg.n_households,
            k=cfg.ws_k,
            p=cfg.ws_p,
            seed=self.seed,
        )
        self.adj_matrix: sparse.csr_matrix = nx.to_scipy_sparse_array(
            self.graph, dtype=np.float64, format="csr"
        )
        self.degrees = np.asarray(self.adj_matrix.sum(axis=1)).ravel()
        # Guard against isolated nodes if extreme rewiring occurs
        self.degrees = np.maximum(self.degrees, 1.0)

    def _initialize_agents(self) -> None:
        """Initialize static and t=0 dynamic household state vectors."""
        cfg = self.config
        n = cfg.n_households

        # Exact income group proportions (40% Low, 40% Middle, 20% High by default)
        n_low = int(round(cfg.income_shares[0] * n))
        n_mid = int(round(cfg.income_shares[1] * n))
        n_high = n - n_low - n_mid
        income_ordered = np.concatenate([
            np.full(n_low, INCOME_LOW, dtype=np.int8),
            np.full(n_mid, INCOME_MID, dtype=np.int8),
            np.full(n_high, INCOME_HIGH, dtype=np.int8),
        ])
        self.income_group = self.rng.permutation(income_ordered)

        self.low_mask = self.income_group == INCOME_LOW
        self.mid_mask = self.income_group == INCOME_MID
        self.high_mask = self.income_group == INCOME_HIGH

        # Per-agent distribution parameters mapped via income group
        size_means = np.array(cfg.hh_size_mean)[self.income_group]
        size_stds = np.array(cfg.hh_size_std)[self.income_group]
        self.hh_size = np.clip(
            np.rint(self.rng.normal(size_means, size_stds)), 1, 10
        ).astype(np.int32)

        wpc = np.array(cfg.waste_per_capita)[self.income_group]
        self.waste_kg = self.hh_size * wpc
        self.delta_f = cfg.payt_diff_base * (self.waste_kg / np.mean(self.waste_kg))

        a_alphas = np.array(cfg.awareness_alpha)[self.income_group]
        a_betas = np.array(cfg.awareness_beta)[self.income_group]
        self.awareness_0 = self.rng.beta(a_alphas, a_betas)
        self.awareness = self.awareness_0.copy()

        self.effort_sensitivity = self.rng.uniform(
            cfg.effort_sens_low, cfg.effort_sens_high, size=n
        )

        k_means = np.array(cfg.cost_sens_mean)[self.income_group]
        k_stds = np.array(cfg.cost_sens_std)[self.income_group]
        self.cost_sensitivity = np.maximum(
            1e-4, self.rng.normal(k_means, k_stds)
        )

        self.conformity = self.rng.beta(
            cfg.conformity_alpha, cfg.conformity_beta, size=n
        )

        # Initial segregating fraction s0
        n_init_seg = int(round(cfg.s0 * n))
        self.segregates = np.zeros(n, dtype=np.int8)
        if n_init_seg > 0:
            init_idx = self.rng.choice(n, size=n_init_seg, replace=False)
            self.segregates[init_idx] = 1

        self.habit = np.where(
            self.segregates == 1, cfg.habit_init_seg, cfg.habit_init_nonseg
        )

    def _log_params(self) -> None:
        """Persist exact run configuration, scenario, and seed to JSON."""
        if not self.config.params_log_path:
            return
        payload = {
            "scenario": self.scenario,
            "seed": self.seed,
            "policy_flags": asdict(self.policy),
            "config": asdict(self.config),
        }
        log_path = Path(self.config.params_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def run(self) -> pd.DataFrame:
        """
        Execute the 36-month simulation and return monthly summary metrics.

        Returns:
            DataFrame with columns:
                month, scenario, seed, seg_rate, contamination,
                municipal_cost, municipal_cost_net, household_cost,
                seg_rate_low, seg_rate_mid, seg_rate_high.
        """
        self._log_params()

        cfg = self.config
        pol = self.policy
        n = cfg.n_households

        i_fine = pol.fine
        i_payt = pol.payt
        i_rew = pol.reward
        i_camp = pol.campaign
        i_d2d = pol.door_to_door

        # Static effort under active collection design (Equation 5.4)
        effort = cfg.base_effort * (1.0 - cfg.eta_d2d * i_d2d)

        phi_fine = 1.0
        records = []

        for t in range(1, cfg.n_months + 1):
            # 1. Campaign fatigue & awareness update (Section 5.1)
            phi_camp = float(np.exp(-cfg.lambda_camp * (t - 1)))
            self.awareness = np.clip(
                self.awareness
                + i_camp * cfg.delta_A_0 * phi_camp * (1.0 - self.awareness)
                - cfg.delta_A * (self.awareness - self.awareness_0),
                0.0,
                1.0,
            )

            # 2. Enforcement credibility / fine fatigue (Section 5.3)
            if t == 1 or cfg.p_det_0 >= cfg.p_cred:
                phi_fine = 1.0
            else:
                phi_fine = max(
                    cfg.phi_min,
                    phi_fine * (1.0 - cfg.lambda_fine * (1.0 - cfg.p_det_0 / cfg.p_cred)),
                )

            # 3. Habit formation / decay from prior month's choice (Section 5.2)
            s_prev = self.segregates
            self.habit = np.where(
                s_prev == 1,
                self.habit + cfg.alpha_H * (1.0 - self.habit),
                self.habit * (1.0 - cfg.beta_H),
            )

            # 4. Neighbor segregation fraction via sparse matrix multiply (Section 5.4)
            neighbor_frac = (self.adj_matrix @ s_prev) / self.degrees

            # 5. Household utility & logistic decision (Section 5.5)
            monetary_incentive = (
                i_fine * cfg.fine_amount * cfg.p_det_0 * phi_fine
                + i_payt * self.delta_f
                + i_rew * cfg.reward_amount
            )
            policy_term = self.cost_sensitivity * monetary_incentive
            utility = (
                cfg.b0
                + cfg.b1 * self.awareness
                + cfg.b2 * neighbor_frac * self.conformity
                + cfg.b3 * self.habit
                - cfg.b4 * self.effort_sensitivity * effort
                + policy_term
            )

            p_seg = sigmoid(utility)
            s_curr = (self.rng.random(n) < p_seg).astype(np.int8)
            self.segregates = s_curr

            # 6. Bin contamination among segregators (Section 5.6)
            p_contam = sigmoid(
                cfg.c0 - cfg.c1 * self.awareness - cfg.c2 * self.habit - cfg.c3 * i_d2d
            )
            c_curr = np.where(
                s_curr == 1,
                (self.rng.random(n) < p_contam).astype(np.int8),
                0,
            )

            # 7. Inspections, transfers, and financial accounting (Section 5.7)
            clean_seg = (s_curr == 1) & (c_curr == 0)
            non_clean = ~clean_seg

            if i_fine == 1:
                detected = (self.rng.random(n) < cfg.p_det_0) & non_clean
            else:
                detected = np.zeros(n, dtype=bool)

            household_costs = (
                cfg.base_user_fee
                + i_fine * cfg.fine_amount * detected
                + i_payt * self.delta_f * non_clean
                - i_rew * cfg.reward_amount * clean_seg
            )

            n_clean = int(np.sum(clean_seg))
            mc_gross = (
                i_fine * cfg.fine_admin_cost
                + i_payt * cfg.payt_admin_cost
                + i_rew * (cfg.reward_admin_cost + cfg.reward_amount * n_clean)
                + i_camp * cfg.campaign_cost
                + i_d2d * cfg.d2d_cost
            )
            fine_rev = i_fine * cfg.fine_amount * float(np.sum(detected))
            payt_rev = i_payt * float(np.sum(self.delta_f * non_clean))
            mc_net = mc_gross - fine_rev - payt_rev

            # 8. Aggregate monthly outputs (Section 5.8)
            n_seg = int(np.sum(s_curr))
            seg_rate = n_seg / n
            contamination = float(np.sum(c_curr)) / max(1, n_seg)

            records.append({
                "month": t,
                "scenario": self.scenario,
                "seed": self.seed,
                "seg_rate": seg_rate,
                "contamination": contamination,
                "municipal_cost": float(mc_gross),
                "municipal_cost_net": float(mc_net),
                "household_cost": float(np.mean(household_costs)),
                "household_cost_low": float(np.mean(household_costs[self.low_mask])),
                "household_cost_mid": float(np.mean(household_costs[self.mid_mask])),
                "household_cost_high": float(np.mean(household_costs[self.high_mask])),
                "seg_rate_low": float(np.mean(s_curr[self.low_mask])),
                "seg_rate_mid": float(np.mean(s_curr[self.mid_mask])),
                "seg_rate_high": float(np.mean(s_curr[self.high_mask])),
            })

        return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Unit tests (run with: pytest simulation.py)
# ---------------------------------------------------------------------------


def test_sigmoid_bounds() -> None:
    """Verify sigmoid output stays finite within [0, 1] and equals 0.5 at 0."""
    x = np.array([-1000.0, -50.0, -1.0, 0.0, 1.0, 50.0, 1000.0])
    y = sigmoid(x)
    assert np.all(np.isfinite(y))
    assert np.all((y >= 0.0) & (y <= 1.0))
    assert np.isclose(y[3], 0.5)
    assert y[0] < 1e-12
    assert y[-1] > 1.0 - 1e-12


def test_network_degree() -> None:
    """Verify Watts-Strogatz graph has 5,000 nodes and mean degree k=8."""
    model = WardModel(scenario="Baseline", seed=123)
    assert model.graph.number_of_nodes() == 5000
    degrees = [deg for _, deg in model.graph.degree()]
    assert np.isclose(np.mean(degrees), 8.0)
    assert min(degrees) >= 4


def test_reproducibility() -> None:
    """Verify identical seeds produce bit-for-bit identical simulation output."""
    df1 = WardModel(scenario="Fine", seed=99).run()
    df2 = WardModel(scenario="Fine", seed=99).run()
    df3 = WardModel(scenario="Fine", seed=100).run()
    pd.testing.assert_frame_equal(df1, df2)
    assert not df1["seg_rate"].equals(df3["seg_rate"])


def test_baseline_below_single_policies() -> None:
    """Verify mean segregation under Baseline is strictly below each single policy."""
    single_policies = ["Fine", "PAYT", "Reward", "Campaign", "Door-to-door"]
    seeds = [10, 11, 12, 13, 14]

    def mean_seg(scenario: str) -> float:
        vals = [
            WardModel(scenario=scenario, seed=s).run()["seg_rate"].mean()
            for s in seeds
        ]
        return float(np.mean(vals))

    baseline_mean = mean_seg("Baseline")
    for pol in single_policies:
        pol_mean = mean_seg(pol)
        assert baseline_mean < pol_mean, (
            f"Expected Baseline ({baseline_mean:.4f}) < {pol} ({pol_mean:.4f})"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Ward Source-Segregation ABM for a policy scenario."
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="Baseline",
        choices=list(SCENARIO_REGISTRY.keys()),
        help="Policy scenario name.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--s0",
        type=float,
        default=0.15,
        help="Initial fraction of segregating households.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    t0 = time.perf_counter()
    cfg = WardConfig(s0=args.s0)
    df = WardModel(config=cfg, scenario=args.scenario, seed=args.seed).run()
    elapsed = time.perf_counter() - t0
    print(f"Scenario={args.scenario} | Seed={args.seed} | Runtime={elapsed:.3f}s")
    print(df.tail(5).to_string(index=False))
