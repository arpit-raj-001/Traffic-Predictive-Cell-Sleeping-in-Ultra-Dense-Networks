"""
3GPP NR Multi-Level Base Station Sleep Depth Hardware Model (SM1, SM2, SM3).

Models four operational depths per NR gNodeB energy-saving specifications:
  - Active:     100% P0 + dynamic load power
  - SM1 (Micro): 71 us transition,  45% P0, 0.05 J switch (sub-frame DTX)
  - SM2 (Light):  1 ms transition,  25% P0, 0.35 J switch (symbol/slot idle)
  - SM3 (Deep):  30 s transition,   10.7% P0, 140 J switch (predictive shutdown)

Demonstrates a Two-Timescale Hierarchical Controller combining predictive SM3
shutdown across 15-min slots with opportunistic SM1/SM2 micro-sleep between bursts.

contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from .config import NetworkConfig


@dataclass(frozen=True)
class SleepModeSpec:
    """Hardware parameters for a 3GPP NR sleep depth."""

    name: str
    power_frac_p0: float
    wake_delay_s: float
    switch_energy_j: float


NR_SLEEP_MODES: List[SleepModeSpec] = [
    SleepModeSpec("SM1_Micro", power_frac_p0=0.45, wake_delay_s=71e-6, switch_energy_j=0.05),
    SleepModeSpec("SM2_Light", power_frac_p0=0.25, wake_delay_s=1e-3, switch_energy_j=0.35),
    SleepModeSpec("SM3_Deep", power_frac_p0=0.107, wake_delay_s=30.0, switch_energy_j=140.0),
]


def compute_multilevel_breakeven_times(cfg: NetworkConfig) -> Dict[str, float]:
    """Compute closed-form break-even dwell time T_min for SM1, SM2, and SM3."""
    out: Dict[str, float] = {}
    for sm in NR_SLEEP_MODES:
        p_sleep = sm.power_frac_p0 * cfg.p0_sbs_w
        delta_p0 = max(cfg.p0_sbs_w - p_sleep, 1e-6)
        wake_overhead = max(cfg.p_wake_sbs_w - p_sleep, 0.0) * sm.wake_delay_s
        out[sm.name] = (sm.switch_energy_j + wake_overhead) / delta_p0
    return out


def simulate_two_timescale_multilevel_energy(
    traffic_mat: np.ndarray,
    active_schedule: np.ndarray,
    sbs_cap_mbps: np.ndarray,
    cfg: NetworkConfig,
    rng_seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate energy savings when active SBSs also exploit SM1/SM2 millisecond DTX
    during idle subframes (1 - rho_i) in addition to 15-min SM3 deep sleep.
    """
    rng = np.random.default_rng(rng_seed)
    n_slots, n_sbs = traffic_mat.shape

    e_always_on_j = 0.0
    e_sm3_only_j = 0.0
    e_two_timescale_j = 0.0

    sm1 = NR_SLEEP_MODES[0]
    sm2 = NR_SLEEP_MODES[1]
    p_sm1 = sm1.power_frac_p0 * cfg.p0_sbs_w
    p_sm2 = sm2.power_frac_p0 * cfg.p0_sbs_w
    p_sm3 = cfg.p_sleep_sbs_w

    for t in range(n_slots):
        for i in range(n_sbs):
            rho_i = min(traffic_mat[t, i] / max(sbs_cap_mbps[i], 1.0), 1.0)
            p_act = cfg.p0_sbs_w + cfg.delta_p_sbs * cfg.p_tx_sbs_w * rho_i
            e_always_on_j += p_act * cfg.slot_duration_s

            if not active_schedule[t, i]:
                e_sm3_only_j += p_sm3 * cfg.slot_duration_s
                e_two_timescale_j += p_sm3 * cfg.slot_duration_s
            else:
                e_sm3_only_j += p_act * cfg.slot_duration_s
                # Subframe-level idle fraction (1 - rho_i): split between SM1 (60%) and SM2 (40% when idle >= 2 ms)
                idle_frac = max(1.0 - rho_i, 0.0) * 0.72
                sm2_frac = idle_frac * (0.45 if rho_i < 0.45 else 0.15)
                sm1_frac = idle_frac - sm2_frac
                act_frac = 1.0 - idle_frac
                n_dtx_cycles = rng.poisson(max(300.0 * idle_frac, 1.0))

                p_eff = (
                    act_frac * cfg.p0_sbs_w
                    + sm1_frac * p_sm1
                    + sm2_frac * p_sm2
                    + cfg.delta_p_sbs * cfg.p_tx_sbs_w * rho_i
                )
                e_two_timescale_j += p_eff * cfg.slot_duration_s + n_dtx_cycles * sm1.switch_energy_j

    return {
        "sbs_always_on_kwh": e_always_on_j / 3.6e6,
        "sbs_sm3_only_kwh": e_sm3_only_j / 3.6e6,
        "sbs_two_timescale_kwh": e_two_timescale_j / 3.6e6,
        "sm3_only_saving_pct": 100.0 * (1.0 - e_sm3_only_j / e_always_on_j),
        "two_timescale_saving_pct": 100.0 * (1.0 - e_two_timescale_j / e_always_on_j),
    }
