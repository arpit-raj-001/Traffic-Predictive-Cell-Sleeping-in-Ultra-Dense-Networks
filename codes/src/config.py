"""
Configuration and physical system parameters for the Ultra-Dense Network (UDN)
traffic-predictive cell sleeping simulator.

References for physical models:
- EARTH BS Power Model: G. Auer et al., IEEE Wireless Commun., 2011.
- 3GPP UMa / UMi Pathloss: 3GPP TR 36.814 / TR 38.901.
- Traffic-Predictive BS Sleeping: Y. Zhu & S. Wang (IEEE ICC 2021),
  J. Lin et al. (IEEE TNSE, DOI: 10.1109/TNSE.2021.3109614).

  contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class NetworkConfig:
    """Complete parameter specification for a two-tier HetNet/UDN scenario."""

    name: str = "Set_A_Urban_Dense"
    seed: int = 42

    # Spatial layout
    area_side_m: float = 1000.0
    n_sbs: int = 16
    grid_jitter_m: float = 35.0
    mbs_pos: Tuple[float, float] = (500.0, 500.0)

    # Radio & Physical Layer (2.6 GHz / 3.5 GHz sub-6 GHz HetNet)
    freq_ghz: float = 3.5
    bw_sbs_hz: float = 20e6
    bw_mbs_hz: float = 20e6
    p_tx_sbs_dbm: float = 30.0     # 1 W small cell TX power
    p_tx_mbs_dbm: float = 46.0     # 40 W macro cell TX power
    noise_figure_db: float = 7.0
    thermal_noise_dbm_hz: float = -174.0
    sinr_threshold_db: float = -3.0
    shadow_sigma_db: float = 6.0

    # EARTH affine BS power model (Watts)
    # P(rho) = P0 + delta_p * P_tx * rho   (active)
    # P_sleep                              (sleep)
    # P_wake                               (wake-up transient)
    p0_sbs_w: float = 11.2         # Static circuit+baseband power of urban small BS
    delta_p_sbs: float = 4.0       # Load-dependent slope
    p_tx_sbs_w: float = 1.0        # 30 dBm = 1 W
    p_sleep_sbs_w: float = 1.2     # Deep sleep mode power (~10% P0)
    p_wake_sbs_w: float = 12.5     # Transient wake-up power
    e_switch_j: float = 140.0      # Switching energy overhead per sleep->active wake-up (J)

    p0_mbs_w: float = 130.0        # Macro BS static power (always on for umbrella coverage)
    delta_p_mbs: float = 4.7
    p_tx_mbs_w: float = 40.0       # 46 dBm = 40 W

    # Timing & Traffic / QoS parameters
    slot_duration_s: float = 900.0  # 15-minute control interval (96 slots/day)
    wakeup_delay_s: float = 30.0    # Finite wake-up latency tau_w (seconds)
    mean_flow_size_mb: float = 1.4  # Average file/session payload size (Megabits)
    traffic_scale: float = 1.0      # Global demand multiplier
    max_sbs_users_per_slot: int = 80
    delay_budget_s: float = 0.45    # Soft QoS delay target (450 ms)

    # Sleep scheduling policy parameters
    fixed_rho_th: float = 0.30      # Fixed-threshold load cutoff
    hyst_low_rho: float = 0.24      # Hysteresis lower sleep threshold
    hyst_high_rho: float = 0.38     # Hysteresis upper wake threshold
    pred_safety_z: float = 0.85     # Uncertainty margin z_alpha * sigma_pred
    min_active_neighbors: int = 1   # Coverage constraint: >= k active neighbor SBSs within R_cov
    coverage_neighbor_radius_m: float = 420.0
    mbs_offload_cap_mbps: float = 35.0  # Max macro offload headroom before overload


def get_urban_dense_config(seed: int = 42) -> NetworkConfig:
    """Parameter Set A: High-density urban hotspot UDN (16 SBSs in 1 km^2)."""
    return NetworkConfig(
        name="Set_A_Urban_Dense",
        seed=seed,
        area_side_m=1000.0,
        n_sbs=16,
        grid_jitter_m=35.0,
        mbs_pos=(500.0, 500.0),
        bw_sbs_hz=20e6,
        bw_mbs_hz=20e6,
        p0_sbs_w=11.2,
        p_sleep_sbs_w=1.2,
        e_switch_j=140.0,
        wakeup_delay_s=30.0,
        traffic_scale=1.0,
        coverage_neighbor_radius_m=420.0,
        mbs_offload_cap_mbps=28.0,
    )


def get_suburban_moderate_config(seed: int = 42) -> NetworkConfig:
    """Parameter Set B: Moderate-density suburban UDN (12 SBSs in 1.96 km^2, 15 MHz)."""
    return NetworkConfig(
        name="Set_B_Suburban_Moderate",
        seed=seed,
        area_side_m=1400.0,
        n_sbs=12,
        grid_jitter_m=55.0,
        mbs_pos=(700.0, 700.0),
        bw_sbs_hz=15e6,
        bw_mbs_hz=20e6,
        p0_sbs_w=12.8,
        p_sleep_sbs_w=1.5,
        e_switch_j=180.0,
        wakeup_delay_s=45.0,
        traffic_scale=0.82,
        coverage_neighbor_radius_m=620.0,
        mbs_offload_cap_mbps=24.0,
    )
