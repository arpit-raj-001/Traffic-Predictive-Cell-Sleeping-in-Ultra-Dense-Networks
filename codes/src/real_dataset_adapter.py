"""
Real-world cellular KPI trace adapter and synthetic-vs-real validation toolkit.

Supports ingesting external operator traffic datasets (e.g., Telecom Italia
Milan CDR grid CSVs or standard timestamped per-cell Mbps CSV tables),
cleaning missing intervals, aggregating grid cells to UDN SBS footprints, and
computing statistical similarity diagnostics (KS test, Wasserstein distance,
diurnal profile correlation) against synthetic UDN traces.

contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance


@dataclass
class DistributionAudit:
    """Quantitative similarity report between two traffic matrices."""

    ks_statistic: float
    ks_pvalue: float
    wasserstein_mbps: float
    mean_rel_diff_pct: float
    std_rel_diff_pct: float
    diurnal_pearson_r: float


def load_wide_traffic_csv(
    csv_path: str,
    timestamp_col: str = "timestamp",
    resample_rule: str = "15min",
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Load an external wide-format cellular traffic CSV (rows=time, cols=cells),
    handle missing values via linear time interpolation, and return aligned matrix.
    """
    df = pd.read_csv(csv_path)
    if timestamp_col in df.columns:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        df = df.sort_values(timestamp_col).set_index(timestamp_col)
        numeric_cols = [c for c in df.columns if c.startswith("sbs_") or pd.api.types.is_numeric_dtype(df[c])]
        sbs_cols = [c for c in numeric_cols if c not in ("slot_idx", "day", "hour", "is_weekend")]
        df_num = df[sbs_cols].resample(resample_rule).mean().interpolate(method="linear", limit_direction="both")
        mat = df_num.to_numpy(dtype=float)
        return df_num.reset_index(), np.clip(mat, 0.1, None)

    sbs_cols = [c for c in df.columns if c.startswith("sbs_")]
    mat = df[sbs_cols].interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)
    return df, np.clip(mat, 0.1, None)


def aggregate_cdr_grid_to_sbs(
    cdr_df: pd.DataFrame,
    sbs_positions: np.ndarray,
    grid_coords: np.ndarray,
    slot_col: str = "time_slot",
    cell_id_col: str = "square_id",
    volume_col: str = "internet_traffic",
    scale_to_mbps: float = 1.0,
) -> np.ndarray:
    """
    Map fine-grained urban CDR spatial grid squares (e.g. 235m x 235m Milan Grid)
    to nearest UDN SBS locations via Voronoi tessellation.
    """
    # Nearest SBS index for each grid square
    d_mat = np.linalg.norm(grid_coords[:, None, :] - sbs_positions[None, :, :], axis=-1)
    nearest_sbs = np.argmin(d_mat, axis=1)
    sq_to_sbs: Dict[int, int] = {int(i): int(nearest_sbs[i]) for i in range(len(grid_coords))}

    df = cdr_df.copy()
    df["sbs_idx"] = df[cell_id_col].map(sq_to_sbs)
    df = df.dropna(subset=["sbs_idx"])
    grouped = df.groupby([slot_col, "sbs_idx"])[volume_col].sum().unstack(fill_value=0.0)
    return grouped.to_numpy(dtype=float) * scale_to_mbps


def audit_traffic_distributions(
    traffic_ref: np.ndarray,
    traffic_cand: np.ndarray,
    slots_per_day: int = 96,
) -> DistributionAudit:
    """Compare empirical distribution and diurnal cycle fidelity between two traces."""
    r_flat = traffic_ref.ravel()
    c_flat = traffic_cand.ravel()
    ks_res = ks_2samp(r_flat, c_flat)
    w_dist = float(wasserstein_distance(r_flat, c_flat))

    mean_r, mean_c = float(np.mean(r_flat)), float(np.mean(c_flat))
    std_r, std_c = float(np.std(r_flat)), float(np.std(c_flat))

    # Diurnal profile (average across days and cells by time-of-day slot)
    n_days_r = traffic_ref.shape[0] // slots_per_day
    n_days_c = traffic_cand.shape[0] // slots_per_day
    prof_r = traffic_ref[: n_days_r * slots_per_day].reshape(n_days_r, slots_per_day, -1).mean(axis=(0, 2))
    prof_c = traffic_cand[: n_days_c * slots_per_day].reshape(n_days_c, slots_per_day, -1).mean(axis=(0, 2))
    diurnal_r = float(np.corrcoef(prof_r, prof_c)[0, 1])

    return DistributionAudit(
        ks_statistic=float(ks_res.statistic),
        ks_pvalue=float(ks_res.pvalue),
        wasserstein_mbps=w_dist,
        mean_rel_diff_pct=100.0 * abs(mean_c - mean_r) / max(mean_r, 1e-9),
        std_rel_diff_pct=100.0 * abs(std_c - std_r) / max(std_r, 1e-9),
        diurnal_pearson_r=diurnal_r,
    )
