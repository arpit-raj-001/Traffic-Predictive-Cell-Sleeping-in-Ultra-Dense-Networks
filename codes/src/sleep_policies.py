"""
Modular Sleep Scheduling Policy Library for UDN Control.

Implements an extensible `BaseSleepPolicy` interface and six distinct controllers:
1. DistanceAwareGreedyPolicy: Classic edge-to-center / neighbor-capacity sleep baseline.
2. HysteresisDwellPolicy: Enforces minimum dwell timer D_min slots to curb ping-ponging.
3. ConformalTPSleepPolicy: Uses distribution-free split-conformal upper bounds (R_hat + q)
   instead of parametric Gaussian margins.
4. QLearningSleepPolicy: Online tabular/contextual Q-learning controller that adapts
   per-zone sleep thresholds from observed energy savings and wake-miss delay penalties.

   contributors :- aadya , arpit , mardav
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np

from .config import NetworkConfig
from .traffic_generator import UDNTopology
from .simpy_udn import _select_sleep_set_predictive


@dataclass
class PolicyContext:
    """Information exposed to a sleep policy at control epoch t."""

    slot_idx: int
    prev_active: np.ndarray
    last_observed_mbps: np.ndarray
    sbs_cap_mbps: np.ndarray
    pred_mbps: np.ndarray | None = None
    upper_bound_mbps: np.ndarray | None = None


class BaseSleepPolicy(ABC):
    """Abstract base class for UDN cell sleeping policies."""

    name: str = "BasePolicy"

    @abstractmethod
    def decide(self, ctx: PolicyContext, topo: UDNTopology, cfg: NetworkConfig) -> np.ndarray:
        """Return boolean active mask of shape (n_sbs,) for the upcoming slot."""


class DistanceAwareGreedyPolicy(BaseSleepPolicy):
    """Sleeps lightly loaded peripheral SBSs furthest from the center MBS first."""

    name = "DistanceAwareGreedy"

    def decide(self, ctx: PolicyContext, topo: UDNTopology, cfg: NetworkConfig) -> np.ndarray:
        d_mbs = np.linalg.norm(topo.sbs_positions - topo.mbs_position[None, :], axis=-1)
        rho = ctx.last_observed_mbps / np.maximum(ctx.sbs_cap_mbps, 1.0)
        # Prioritize cells with low load and large distance from MBS center
        score = rho - 0.12 * (d_mbs / np.max(d_mbs))
        n_sbs = len(rho)
        active = np.ones(n_sbs, dtype=bool)
        for idx in np.argsort(score):
            if rho[idx] >= cfg.fixed_rho_th:
                continue
            nbr_act = int(np.sum(active[topo.neighbor_mask[idx]]))
            if nbr_act >= cfg.min_active_neighbors:
                active[idx] = False
        return active


class HysteresisDwellPolicy(BaseSleepPolicy):
    """Hysteresis dual-threshold policy augmented with a minimum dwell timer."""

    name = "HysteresisDwell"

    def __init__(self, n_sbs: int, min_dwell_slots: int = 2) -> None:
        self.min_dwell = min_dwell_slots
        self.dwell_counter = np.full(n_sbs, min_dwell_slots, dtype=int)

    def decide(self, ctx: PolicyContext, topo: UDNTopology, cfg: NetworkConfig) -> np.ndarray:
        rho = ctx.last_observed_mbps / np.maximum(ctx.sbs_cap_mbps, 1.0)
        target = ctx.prev_active.copy()
        for i in range(len(rho)):
            if self.dwell_counter[i] < self.min_dwell:
                self.dwell_counter[i] += 1
                continue
            if ctx.prev_active[i] and rho[i] < cfg.hyst_low_rho:
                target[i] = False
                self.dwell_counter[i] = 1
            elif (not ctx.prev_active[i]) and rho[i] >= cfg.hyst_high_rho:
                target[i] = True
                self.dwell_counter[i] = 1
            else:
                self.dwell_counter[i] += 1
        if not np.any(target):
            target[int(np.argmax(rho))] = True
        return target


class ConformalTPSleepPolicy(BaseSleepPolicy):
    """
    Distribution-free Conformal Traffic-Predictive Sleep Policy.
    Replaces Gaussian z_alpha*sigma with finite-sample split-conformal quantile bounds.
    """

    name = "ConformalTPSleep"

    def decide(self, ctx: PolicyContext, topo: UDNTopology, cfg: NetworkConfig) -> np.ndarray:
        assert ctx.upper_bound_mbps is not None
        return _select_sleep_set_predictive(
            ctx.upper_bound_mbps.copy(),
            ctx.sbs_cap_mbps,
            topo,
            cfg,
            rho_sleep_cut=cfg.fixed_rho_th + 0.08,
        )


class QLearningSleepPolicy(BaseSleepPolicy):
    """
    Online Reinforcement Learning (Tabular Contextual Q-Learning) sleep controller.

    State per cell: (zone_id, discretized_predicted_load_bin in 0..4).
    Action: sleep cutoff multiplier delta in {-0.08, -0.04, 0.0, +0.04, +0.08}.
    Reward: normalized energy saved minus weighted latency/wake-miss penalty.
    """

    name = "QLearningTPSleep"

    def __init__(self, n_zones: int = 4, n_bins: int = 5, lr: float = 0.15, gamma: float = 0.85, eps: float = 0.10, seed: int = 42) -> None:
        self.actions = np.array([-0.08, -0.04, 0.0, 0.04, 0.08])
        self.q_table = np.zeros((n_zones, n_bins, len(self.actions)), dtype=float)
        self.lr = lr
        self.gamma = gamma
        self.eps = eps
        self.rng = np.random.default_rng(seed)
        self.last_state = (0, 1)
        self.last_action_idx = 2

    def _state(self, mean_rho: float, slot_idx: int) -> tuple:
        time_bin = (slot_idx % 96) // 24  # 4 x 6-hour blocks of day
        load_bin = int(np.clip(np.floor(mean_rho / 0.18), 0, 4))
        return (time_bin, load_bin)

    def observe_reward(self, energy_saving_frac: float, wake_misses: int, delay_ms: float, next_mean_rho: float, slot_idx: int) -> None:
        """Update Q-table after observing realized slot energy and delay."""
        reward = 10.0 * energy_saving_frac - 0.6 * wake_misses - 0.008 * max(delay_ms - 180.0, 0.0)
        s_next = self._state(next_mean_rho, slot_idx)
        s = self.last_state
        a = self.last_action_idx
        td_target = reward + self.gamma * np.max(self.q_table[s_next[0], s_next[1]])
        self.q_table[s[0], s[1], a] += self.lr * (td_target - self.q_table[s[0], s[1], a])

    def decide(self, ctx: PolicyContext, topo: UDNTopology, cfg: NetworkConfig) -> np.ndarray:
        demand = ctx.upper_bound_mbps if ctx.upper_bound_mbps is not None else ctx.last_observed_mbps
        mean_rho = float(np.mean(demand / np.maximum(ctx.sbs_cap_mbps, 1.0)))
        s = self._state(mean_rho, ctx.slot_idx)
        if self.rng.random() < self.eps:
            a_idx = int(self.rng.integers(0, len(self.actions)))
        else:
            a_idx = int(np.argmax(self.q_table[s[0], s[1]]))
        self.last_state = s
        self.last_action_idx = a_idx

        rho_cut = float(np.clip(cfg.fixed_rho_th + 0.06 + self.actions[a_idx], 0.16, 0.48))
        return _select_sleep_set_predictive(demand.copy(), ctx.sbs_cap_mbps, topo, cfg, rho_sleep_cut=rho_cut)
