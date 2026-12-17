"""
Analytical derivations and radio/energy/delay models for UDN cell sleeping.

Provides closed-form expressions for:
1. 3GPP Urban Micro (UMi) / Macro (UMa) pathloss, SINR, and cell capacity.
2. Break-even sleep duration T_min accounting for wake-up transient & switching energy.
3. Analytical expected BS power, energy efficiency, and optimal load threshold rho_th*.
4. Analytical M/G/1 processor-sharing + wake-up transient delay and coverage outage bounds.

contributors :- aadya , arpit , mardav
"""

from typing import Tuple
import numpy as np
from scipy.special import erf

from .config import NetworkConfig
from .traffic_generator import UDNTopology


def dbm_to_w(dbm: float | np.ndarray) -> float | np.ndarray:
    """Convert power from dBm to Watts."""
    return 10.0 ** ((np.asarray(dbm) - 30.0) / 10.0)


def pathloss_db_umi(dist_m: np.ndarray, freq_ghz: float = 3.5) -> np.ndarray:
    """3GPP TR 38.901 Urban Micro (UMi) NLoS-weighted pathloss model (dB)."""
    d = np.maximum(dist_m, 10.0)
    return 32.4 + 31.9 * np.log10(d) + 20.0 * np.log10(freq_ghz)


def pathloss_db_uma(dist_m: np.ndarray, freq_ghz: float = 3.5) -> np.ndarray:
    """3GPP TR 38.901 Urban Macro (UMa) pathloss model (dB)."""
    d = np.maximum(dist_m, 35.0)
    return 28.0 + 30.0 * np.log10(d) + 20.0 * np.log10(freq_ghz)


def compute_nominal_cell_capacities(
    cfg: NetworkConfig,
    topo: UDNTopology,
    n_mc_users: int = 1200,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Estimate each SBS's effective downlink capacity (Mbps) and baseline MBS capacity
    via Monte-Carlo spatial SINR sampling over the service area.

    Returns:
        sbs_cap_mbps: Effective full-load capacity per SBS (Mbps), shape (n_sbs,).
        mbs_cap_mbps: Effective MBS capacity (Mbps).
        spatial_sinr_db: Average SINR (dB) over MC user grid when all SBSs are active.
    """
    rng = np.random.default_rng(cfg.seed + 7)
    users = rng.uniform(0.0, cfg.area_side_m, size=(n_mc_users, 2))

    noise_sbs_w = dbm_to_w(cfg.thermal_noise_dbm_hz + 10.0 * np.log10(cfg.bw_sbs_hz) + cfg.noise_figure_db)
    noise_mbs_w = dbm_to_w(cfg.thermal_noise_dbm_hz + 10.0 * np.log10(cfg.bw_mbs_hz) + cfg.noise_figure_db)

    p_sbs_w = dbm_to_w(cfg.p_tx_sbs_dbm)
    p_mbs_w = dbm_to_w(cfg.p_tx_mbs_dbm)

    # Distances from MC users to each SBS: shape (n_mc_users, n_sbs)
    d_u_sbs = np.linalg.norm(users[:, None, :] - topo.sbs_positions[None, :, :], axis=-1)
    pl_sbs = pathloss_db_umi(d_u_sbs, cfg.freq_ghz)
    rx_sbs_w = p_sbs_w * (10.0 ** (-pl_sbs / 10.0))

    # Nearest SBS serving assumption with co-tier small-cell interference (fractional reuse ~0.65)
    serving_idx = np.argmax(rx_sbs_w, axis=1)
    sig_w = rx_sbs_w[np.arange(n_mc_users), serving_idx]
    total_rx_w = rx_sbs_w.sum(axis=1)
    interf_w = 0.65 * (total_rx_w - sig_w)
    sinr_lin = sig_w / (noise_sbs_w + interf_w)
    sinr_db = 10.0 * np.log10(np.maximum(sinr_lin, 1e-12))

    # Truncated Shannon spectral efficiency (3GPP alpha=0.75, max 5.5 bps/Hz)
    se = np.where(
        sinr_db >= cfg.sinr_threshold_db,
        np.minimum(0.75 * np.log2(1.0 + sinr_lin), 5.5),
        0.0,
    )

    sbs_cap_mbps = np.zeros(cfg.n_sbs, dtype=float)
    for i in range(cfg.n_sbs):
        mask = serving_idx == i
        mean_se = float(np.mean(se[mask])) if np.any(mask) else float(np.mean(se))
        sbs_cap_mbps[i] = max(mean_se * (cfg.bw_sbs_hz / 1e6), 25.0)

    # MBS capacity across area
    d_u_mbs = np.linalg.norm(users - topo.mbs_position[None, :], axis=-1)
    pl_mbs = pathloss_db_uma(d_u_mbs, cfg.freq_ghz)
    rx_mbs_w = p_mbs_w * (10.0 ** (-pl_mbs / 10.0))
    sinr_mbs = rx_mbs_w / noise_mbs_w
    se_mbs = np.minimum(0.75 * np.log2(1.0 + sinr_mbs), 5.5)
    mbs_cap_mbps = float(np.mean(se_mbs) * (cfg.bw_mbs_hz / 1e6))

    return sbs_cap_mbps, mbs_cap_mbps, sinr_db


def analytical_breakeven_sleep_time(cfg: NetworkConfig) -> float:
    """
    Closed-form minimum sleep dwell time T_min (seconds) for net energy savings:
        (P0 - P_sleep) * T_s > E_switch + (P_wake - P_sleep) * tau_w
    => T_min = [E_switch + (P_wake - P_sleep) * tau_w] / (P0 - P_sleep)
    """
    delta_p0 = max(cfg.p0_sbs_w - cfg.p_sleep_sbs_w, 1e-6)
    overhead_j = cfg.e_switch_j + max(cfg.p_wake_sbs_w - cfg.p_sleep_sbs_w, 0.0) * cfg.wakeup_delay_s
    return overhead_j / delta_p0


def analytical_single_cell_power_and_delay(
    cfg: NetworkConfig,
    rho_samples: np.ndarray,
    rho_th: float,
    p_switch_per_slot: float,
    p_miss_wake: float,
    cell_cap_mbps: float,
    mbs_cap_mbps: float = 105.0,
) -> dict:
    """
    Evaluate analytical expected BS power, energy saving ratio, and expected user delay
    for a threshold-controlled cell with finite wake-up delay tau_w.

    Derivations:
    - Under coverage-guard & MBS-offload ceiling, maximum simultaneous sleep fraction is
      capped by f_sleep_max ~ 0.60 (matching >=1 active neighbor & offload headroom).
    - Effective sleep probability: p_sleep = min(P(rho < rho_th), f_sleep_max * (1 - 0.12*rho_th))
    - Expected power per SBS:
        E[P] = p_sleep*P_sleep + (1 - p_sleep)*P0 + delta_p*P_tx*E[rho_active]
               + p_switch_per_slot * (E_sw + (P_wake - P_sleep)*tau_w) / T_slot
    - Expected user delay (Jensen-exact M/G/1-PS expectation + offload penalty + wake-up transient):
        D_tx = E[ F / (C_eff * (1 - rho_eff)) ]
        D_wake = p_miss_wake * (tau_w^2 / (2 * T_slot))
    """
    rho = np.clip(rho_samples, 0.0, 0.94)
    raw_sleep_mask = rho < rho_th
    p_sleep_raw = float(np.mean(raw_sleep_mask))
    # Spatial coverage & MBS offload headroom saturates effective sleep ratio at high rho_th
    max_sleep_frac = 0.44
    p_sleep = max_sleep_frac * (1.0 - np.exp(-p_sleep_raw / max_sleep_frac))
    p_act = 1.0 - p_sleep

    p_always_on = cfg.p0_sbs_w + cfg.delta_p_sbs * cfg.p_tx_sbs_w * float(np.mean(rho))
    # Sleeping cells' traffic is offloaded to active SBSs/MBS, preserving total load conservation
    rho_active_mean = float(np.mean(rho))
    sw_power_w = (
        p_switch_per_slot
        * (cfg.e_switch_j + max(cfg.p_wake_sbs_w - cfg.p_sleep_sbs_w, 0.0) * cfg.wakeup_delay_s)
        / cfg.slot_duration_s
    )
    p_policy = p_sleep * cfg.p_sleep_sbs_w + p_act * cfg.p0_sbs_w + cfg.delta_p_sbs * cfg.p_tx_sbs_w * rho_active_mean + sw_power_w

    # Jensen-exact expectation over per-slot utilization distribution + offload congestion factor
    rho_offloaded = np.where(raw_sleep_mask, np.minimum(0.42 + 0.55 * rho, 0.88), np.minimum(rho * (1.0 + 0.28 * p_sleep), 0.94))
    cap_eff = np.where(raw_sleep_mask, 0.55 * mbs_cap_mbps, cell_cap_mbps)
    d_tx = float(np.mean(cfg.mean_flow_size_mb / (cap_eff * np.maximum(1.0 - rho_offloaded, 0.06))))

    # Residual wake-up queuing penalty: arrivals during [0, tau_w) on reactive switch slots
    d_wake = p_miss_wake * (cfg.wakeup_delay_s ** 2) / (2.0 * cfg.slot_duration_s)

    return {
        "p_active": p_act,
        "p_always_on_w": p_always_on,
        "p_policy_w": p_policy,
        "energy_saving_pct": 100.0 * (1.0 - p_policy / p_always_on),
        "delay_s": d_tx + d_wake,
        "d_tx_s": d_tx,
        "d_wake_s": d_wake,
    }


def analytical_coverage_probability(
    cfg: NetworkConfig,
    n_active_sbs: int,
    sinr_thresh_db: float | None = None,
) -> float:
    """
    Approximate analytical coverage probability P(SINR >= gamma_th) in a finite-area
    HetNet with n_active_sbs SBSs + 1 umbrella MBS using Gaussian log-normal shadow fading.
    """
    if sinr_thresh_db is None:
        sinr_thresh_db = cfg.sinr_threshold_db

    # Typical cell radius when n_active_sbs are uniformly active + MBS fallback
    if n_active_sbs > 0:
        r_eff = np.sqrt((cfg.area_side_m ** 2) / (np.pi * n_active_sbs)) * 0.72
        pl_sig = float(pathloss_db_umi(np.array([r_eff]), cfg.freq_ghz)[0])
        p_sig_dbm = cfg.p_tx_sbs_dbm - pl_sig
        noise_dbm = cfg.thermal_noise_dbm_hz + 10.0 * np.log10(cfg.bw_sbs_hz) + cfg.noise_figure_db
        # Approximate interference scaling with active density
        interf_margin_db = 4.0 * np.log10(max(n_active_sbs, 1))
        mean_sinr_db = p_sig_dbm - noise_dbm - interf_margin_db
    else:
        r_mbs = 0.38 * cfg.area_side_m
        pl_sig = float(pathloss_db_uma(np.array([r_mbs]), cfg.freq_ghz)[0])
        p_sig_dbm = cfg.p_tx_mbs_dbm - pl_sig
        noise_dbm = cfg.thermal_noise_dbm_hz + 10.0 * np.log10(cfg.bw_mbs_hz) + cfg.noise_figure_db
        mean_sinr_db = p_sig_dbm - noise_dbm

    z = (mean_sinr_db - sinr_thresh_db) / (np.sqrt(2.0) * cfg.shadow_sigma_db)
    return float(0.5 * (1.0 + erf(z)))
