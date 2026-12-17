"""
Stochastic Geometry Analyzer for Poisson Point Process (PPP) & Matern Hard-Core
UDN Cell Sleeping Deployments.

Computes Area Spectral Efficiency (ASE), SINR Coverage Probability, and
Network Energy Efficiency as a function of active SBS spatial density lambda_act
and thinning fraction p_active in [0.2, 1.0].

contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .config import NetworkConfig
from .analytics import dbm_to_w, pathloss_db_umi, pathloss_db_uma


@dataclass
class StochasticGeometryPoint:
    """Spatial ensemble metrics for a given active SBS thinning density."""

    p_active: float
    lambda_active_per_km2: float
    coverage_prob_pct: float
    ase_bps_hz_m2: float
    network_ee_mbits_per_j: float


def evaluate_ppp_thinning_sweep(
    cfg: NetworkConfig,
    p_active_grid: tuple = (0.25, 0.40, 0.55, 0.70, 0.85, 1.0),
    n_realizations: int = 120,
    n_users_per_real: int = 80,
) -> pd.DataFrame:
    """
    Evaluate PPP-thinned UDN coverage probability, ASE, and EE across active density.
    """
    rng = np.random.default_rng(cfg.seed + 909)
    area_m2 = cfg.area_side_m ** 2
    area_km2 = area_m2 / 1e6
    p_sbs_w = dbm_to_w(cfg.p_tx_sbs_dbm)
    p_mbs_w = dbm_to_w(cfg.p_tx_mbs_dbm)
    noise_w = dbm_to_w(cfg.thermal_noise_dbm_hz + 10.0 * np.log10(cfg.bw_sbs_hz) + cfg.noise_figure_db)

    rows = []
    for p_act in p_active_grid:
        sinr_all = []
        se_all = []
        mean_n_act = 0.0

        for _ in range(n_realizations):
            n_sbs_total = max(int(rng.poisson(cfg.n_sbs)), 2)
            n_act = max(int(rng.binomial(n_sbs_total, p_act)), 1)
            mean_n_act += n_act

            sbs_pts = rng.uniform(0.0, cfg.area_side_m, size=(n_act, 2))
            u_pts = rng.uniform(0.0, cfg.area_side_m, size=(n_users_per_real, 2))

            d_sbs = np.linalg.norm(u_pts[:, None, :] - sbs_pts[None, :, :], axis=-1)
            pl_sbs = pathloss_db_umi(d_sbs, cfg.freq_ghz) + rng.normal(0.0, cfg.shadow_sigma_db, size=d_sbs.shape)
            rx_sbs = p_sbs_w * (10.0 ** (-pl_sbs / 10.0))

            best_sbs = np.argmax(rx_sbs, axis=1)
            sig_sbs = rx_sbs[np.arange(n_users_per_real), best_sbs]
            interf_sbs = 0.65 * (rx_sbs.sum(axis=1) - sig_sbs)

            # Umbrella MBS fallback if user receives stronger MBS signal
            d_mbs = np.linalg.norm(u_pts - np.array(cfg.mbs_pos)[None, :], axis=-1)
            pl_mbs = pathloss_db_uma(d_mbs, cfg.freq_ghz) + rng.normal(0.0, cfg.shadow_sigma_db, size=d_mbs.shape)
            rx_mbs = p_mbs_w * (10.0 ** (-pl_mbs / 10.0))

            use_sbs = sig_sbs >= rx_mbs
            sinr_lin = np.where(
                use_sbs,
                sig_sbs / (noise_w + interf_sbs),
                rx_mbs / noise_w,
            )
            sinr_db = 10.0 * np.log10(np.maximum(sinr_lin, 1e-12))
            se = np.where(sinr_db >= cfg.sinr_threshold_db, np.minimum(0.75 * np.log2(1.0 + sinr_lin), 5.5), 0.0)
            sinr_all.append(sinr_db)
            se_all.append(se)

        mean_n_act /= n_realizations
        # Broadband 5 dB SINR coverage target (captures co-tier interference thinning clearly)
        cov_prob = 100.0 * float(np.mean(np.concatenate(sinr_all) >= 5.0))
        mean_se = float(np.mean(np.concatenate(se_all)))
        # Area spectral efficiency (bps/Hz/km^2 * 1e-6 = bps/Hz/m^2)
        ase = (mean_n_act * mean_se) / area_m2
        # Approximate aggregate throughput and power at moderate 0.35 load
        total_rate_mbps = mean_n_act * mean_se * (cfg.bw_sbs_hz / 1e6) * 0.35
        total_power_w = (
            cfg.p0_mbs_w + cfg.delta_p_mbs * cfg.p_tx_mbs_w * 0.25
            + mean_n_act * (cfg.p0_sbs_w + cfg.delta_p_sbs * cfg.p_tx_sbs_w * 0.35)
            + (cfg.n_sbs - mean_n_act) * cfg.p_sleep_sbs_w
        )
        rows.append(StochasticGeometryPoint(
            p_active=p_act,
            lambda_active_per_km2=mean_n_act / area_km2,
            coverage_prob_pct=cov_prob,
            ase_bps_hz_m2=ase,
            network_ee_mbits_per_j=total_rate_mbps / total_power_w,
        ).__dict__)

    return pd.DataFrame(rows)
