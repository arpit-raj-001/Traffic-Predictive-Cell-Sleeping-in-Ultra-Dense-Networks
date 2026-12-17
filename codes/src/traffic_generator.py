"""
Spatio-temporal cellular traffic generator and UDN topology builder.

Models an urban/suburban ultra-dense network (UDN) with functional spatial zones
(commercial, residential, transit, mixed), spatial adjacency spillover, diurnal
and weekly periodicities, AR(1) temporal correlation, and bursty demand surges.

contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import os
import numpy as np
import pandas as pd

from .config import NetworkConfig


ZONE_TYPES = ("commercial", "residential", "transit", "mixed")


@dataclass
class UDNTopology:
    """Spatial layout, zone assignments, and adjacency matrix of the UDN."""

    sbs_positions: np.ndarray       # shape (n_sbs, 2) in meters
    mbs_position: np.ndarray        # shape (2,) in meters
    zones: List[str]                # length n_sbs
    dist_matrix_m: np.ndarray       # shape (n_sbs, n_sbs)
    adj_weights: np.ndarray         # row-normalized spatial graph weights (n_sbs, n_sbs)
    neighbor_mask: np.ndarray       # boolean adjacency within coverage_neighbor_radius_m


def build_udn_topology(cfg: NetworkConfig) -> UDNTopology:
    """Construct a perturbed-grid UDN topology with functional zones and spatial graph."""
    rng = np.random.default_rng(cfg.seed)

    # Choose grid dimensions close to square for cfg.n_sbs
    ncols = int(np.ceil(np.sqrt(cfg.n_sbs)))
    nrows = int(np.ceil(cfg.n_sbs / ncols))
    xs = np.linspace(0.14 * cfg.area_side_m, 0.86 * cfg.area_side_m, ncols)
    ys = np.linspace(0.14 * cfg.area_side_m, 0.86 * cfg.area_side_m, nrows)

    coords = []
    for r in range(nrows):
        for c in range(ncols):
            if len(coords) < cfg.n_sbs:
                jx = rng.uniform(-cfg.grid_jitter_m, cfg.grid_jitter_m)
                jy = rng.uniform(-cfg.grid_jitter_m, cfg.grid_jitter_m)
                px = float(np.clip(xs[c] + jx, 40.0, cfg.area_side_m - 40.0))
                py = float(np.clip(ys[r] + jy, 40.0, cfg.area_side_m - 40.0))
                coords.append((px, py))
    sbs_pos = np.array(coords, dtype=float)
    mbs_pos = np.array(cfg.mbs_pos, dtype=float)

    # Assign functional spatial zones by quadrant / distance to center to induce realistic clustering
    center = np.array([cfg.area_side_m / 2.0, cfg.area_side_m / 2.0])
    zones: List[str] = []
    for p in sbs_pos:
        dx, dy = p[0] - center[0], p[1] - center[1]
        if np.hypot(dx, dy) < 0.24 * cfg.area_side_m:
            zones.append("commercial")
        elif dx >= 0 and dy >= 0:
            zones.append("transit")
        elif dx < 0:
            zones.append("residential")
        else:
            zones.append("mixed")

    diff = sbs_pos[:, None, :] - sbs_pos[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)

    # Gaussian kernel spatial graph (excluding self-loops)
    length_scale = 0.28 * cfg.area_side_m
    raw_w = np.exp(-(dist_mat ** 2) / (2.0 * length_scale ** 2))
    np.fill_diagonal(raw_w, 0.0)
    row_sums = raw_w.sum(axis=1, keepdims=True)
    adj_weights = np.divide(raw_w, np.maximum(row_sums, 1e-12))

    neighbor_mask = (dist_mat > 0.0) & (dist_mat <= cfg.coverage_neighbor_radius_m)

    return UDNTopology(
        sbs_positions=sbs_pos,
        mbs_position=mbs_pos,
        zones=zones,
        dist_matrix_m=dist_mat,
        adj_weights=adj_weights,
        neighbor_mask=neighbor_mask,
    )


def _diurnal_curve(hour: np.ndarray, zone: str, is_weekend: np.ndarray) -> np.ndarray:
    """Normalized diurnal demand profile in [0.06, 1.0] for each functional zone."""
    base = 0.07
    if zone == "commercial":
        # Strong daytime office peak (10:00 - 17:30)
        day_peak = 0.85 * np.exp(-0.5 * ((hour - 13.5) / 2.9) ** 2)
        eve_tail = 0.22 * np.exp(-0.5 * ((hour - 18.5) / 1.8) ** 2)
        wknd_factor = np.where(is_weekend, 0.55, 1.0)
        val = base + wknd_factor * (day_peak + eve_tail)
    elif zone == "residential":
        # Morning wake + strong evening/night streaming peak (19:30 - 23:00)
        morn = 0.28 * np.exp(-0.5 * ((hour - 8.5) / 1.6) ** 2)
        eve = 0.88 * np.exp(-0.5 * ((hour - 21.0) / 2.4) ** 2)
        wknd_factor = np.where(is_weekend, 1.12, 1.0)
        val = base + wknd_factor * (morn + eve)
    elif zone == "transit":
        # Sharp morning & evening commute peaks (08:30 & 18:00)
        morn = 0.78 * np.exp(-0.5 * ((hour - 8.75) / 1.35) ** 2)
        mid = 0.26 * np.exp(-0.5 * ((hour - 13.5) / 2.2) ** 2)
        eve = 0.86 * np.exp(-0.5 * ((hour - 18.0) / 1.5) ** 2)
        wknd_factor = np.where(is_weekend, 0.72, 1.0)
        val = base + wknd_factor * (morn + mid + eve)
    else:  # mixed
        p1 = 0.52 * np.exp(-0.5 * ((hour - 12.5) / 3.0) ** 2)
        p2 = 0.62 * np.exp(-0.5 * ((hour - 20.0) / 2.7) ** 2)
        wknd_factor = np.where(is_weekend, 0.92, 1.0)
        val = base + wknd_factor * (p1 + p2)
    return np.clip(val, 0.05, 1.15)


def generate_traffic_dataset(
    cfg: NetworkConfig,
    topo: UDNTopology,
    n_days: int = 14,
    peak_cell_mbps: float = 42.0,
    burst_prob: float = 0.025,
    save_dir: str | None = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Generate a 14-day spatio-temporal cellular traffic dataset (Mbps) at 15-min slots.

    Returns:
        df: Tidy DataFrame with timestamp, slot_idx, day, hour, zone columns and sbs_0..sbs_{N-1}.
        traffic_mbps: Array of shape (n_slots, n_sbs) in Mbps.
    """
    rng = np.random.default_rng(cfg.seed + 101)
    slots_per_day = int(round(86400.0 / cfg.slot_duration_s))
    n_slots = n_days * slots_per_day

    slot_idx = np.arange(n_slots)
    day_idx = slot_idx // slots_per_day
    hour = (slot_idx % slots_per_day) * (cfg.slot_duration_s / 3600.0)
    is_weekend = (day_idx % 7) >= 5

    # Per-cell baseline scaling heterogeneity
    cell_scale = rng.uniform(0.75, 1.25, size=cfg.n_sbs) * cfg.traffic_scale
    expected = np.zeros((n_slots, cfg.n_sbs), dtype=float)
    for i, zone in enumerate(topo.zones):
        expected[:, i] = peak_cell_mbps * cell_scale[i] * _diurnal_curve(hour, zone, is_weekend)

    # Spatial-temporal correlated fluctuations (AR(1) + strong spatial wave spillover + burst surges)
    traffic = np.zeros_like(expected)
    ar_state = rng.normal(0.0, 0.08, size=cfg.n_sbs)
    phi_t = 0.62
    alpha_spatial = 0.45
    prev_burst = np.zeros(cfg.n_sbs)

    for t in range(n_slots):
        # Spatial spillover from neighbors' previous deviation and propagating demand waves
        spatial_drift = alpha_spatial * (topo.adj_weights @ ar_state)
        eps = rng.normal(0.0, 0.065, size=cfg.n_sbs)
        ar_state = np.clip(phi_t * ar_state + spatial_drift + eps, -0.45, 0.65)

        # Occasional localized flash-crowd / burst events that propagate spatially to adjacent cells
        burst = 0.45 * (topo.adj_weights @ prev_burst)
        burst_hits = rng.random(cfg.n_sbs) < burst_prob
        if np.any(burst_hits):
            burst[burst_hits] += rng.uniform(0.25, 0.50, size=np.sum(burst_hits)) * peak_cell_mbps
        prev_burst = burst.copy()

        val_t = expected[t] * (1.0 + ar_state) + burst
        traffic[t] = np.clip(val_t, 0.6, 1.65 * peak_cell_mbps * cfg.traffic_scale)

    # Build DataFrame
    start_ts = pd.Timestamp("2026-01-05 00:00:00")
    timestamps = [start_ts + pd.Timedelta(seconds=int(k * cfg.slot_duration_s)) for k in range(n_slots)]
    data: Dict[str, object] = {
        "slot_idx": slot_idx,
        "timestamp": timestamps,
        "day": day_idx,
        "hour": np.round(hour, 2),
        "is_weekend": is_weekend.astype(int),
    }
    for i in range(cfg.n_sbs):
        data[f"sbs_{i:02d}"] = np.round(traffic[:, i], 4)

    df = pd.DataFrame(data)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        df.to_csv(os.path.join(save_dir, f"{cfg.name}_traffic.csv"), index=False)
        topo_df = pd.DataFrame({
            "sbs_id": [f"sbs_{i:02d}" for i in range(cfg.n_sbs)],
            "x_m": np.round(topo.sbs_positions[:, 0], 2),
            "y_m": np.round(topo.sbs_positions[:, 1], 2),
            "zone": topo.zones,
        })
        topo_df.to_csv(os.path.join(save_dir, f"{cfg.name}_topology.csv"), index=False)

    return df, traffic
