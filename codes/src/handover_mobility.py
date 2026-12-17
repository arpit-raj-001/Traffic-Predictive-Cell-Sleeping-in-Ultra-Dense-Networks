"""
UE Mobility and RRC Handover Signaling Overhead Model for UDN Cell Sleeping.

Models mobile users traversing the urban grid (pedestrian 1.4 m/s and vehicular 10 m/s),
computing:
  - Forced sleep-induced handovers when an active cell transitions to SLEEP
  - Ping-pong handover counts (back-and-forth transitions within <= 2 slots)
  - RRC reconfiguration signaling latency (tau_HO = 45 ms per handover)
  - Signaling energy overhead (E_HO = 0.85 J per handover)

  contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
import numpy as np

from .config import NetworkConfig
from .traffic_generator import UDNTopology


@dataclass
class MobilityHandoverMetrics:
    """Handover and signaling KPIs under UE mobility."""

    total_handovers: int
    forced_sleep_handovers: int
    ping_pong_handovers: int
    ping_pong_ratio_pct: float
    signaling_energy_j: float
    mean_ho_delay_overhead_ms: float


def simulate_ue_mobility_handovers(
    active_schedule: np.ndarray,
    topo: UDNTopology,
    cfg: NetworkConfig,
    n_ues: int = 180,
    speed_mps: float = 3.5,
    ho_delay_s: float = 0.045,
    ho_energy_j: float = 0.85,
    seed: int = 42,
) -> MobilityHandoverMetrics:
    """Simulate random-waypoint UE trajectories and track RRC handovers over the schedule."""
    rng = np.random.default_rng(seed)
    n_slots, _ = active_schedule.shape

    pos = rng.uniform(0.0, cfg.area_side_m, size=(n_ues, 2))
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_ues)
    # Mix of pedestrian (60%) and urban vehicular (40%) speeds scaled around mean speed_mps
    speeds = rng.choice([0.4 * speed_mps, 1.8 * speed_mps], size=n_ues, p=[0.6, 0.4])

    prev_serving = np.full(n_ues, -1, dtype=int)
    prev_prev_serving = np.full(n_ues, -1, dtype=int)

    total_ho = 0
    forced_sleep_ho = 0
    ping_pong_ho = 0

    for t in range(n_slots):
        # Advance UE positions across slot duration (bounded reflection)
        step_dist = speeds * min(cfg.slot_duration_s * 0.15, 120.0)
        pos[:, 0] += step_dist * np.cos(angles)
        pos[:, 1] += step_dist * np.sin(angles)
        pos = np.clip(pos, 10.0, cfg.area_side_m - 10.0)
        # Random direction refresh with probability 0.25
        turn = rng.random(n_ues) < 0.25
        angles[turn] = rng.uniform(0.0, 2.0 * np.pi, size=int(np.sum(turn)))

        act_idxs = np.where(active_schedule[t])[0]
        # Nearest active SBS (or MBS=-1 if none)
        if len(act_idxs) == 0:
            curr_serving = np.full(n_ues, -1, dtype=int)
        else:
            d_mat = np.linalg.norm(pos[:, None, :] - topo.sbs_positions[act_idxs][None, :, :], axis=-1)
            nearest_local = np.argmin(d_mat, axis=1)
            curr_serving = act_idxs[nearest_local]

        if t > 0:
            changed = curr_serving != prev_serving
            total_ho += int(np.sum(changed))

            # Forced handover if previous serving SBS went to SLEEP in slot t
            was_sbs = prev_serving >= 0
            went_sleep = np.zeros(n_ues, dtype=bool)
            went_sleep[was_sbs] = ~active_schedule[t, prev_serving[was_sbs]]
            forced_sleep_ho += int(np.sum(changed & went_sleep))

            # Ping-pong: A -> B -> A within 2 slots
            if t >= 2:
                pp = changed & (curr_serving == prev_prev_serving)
                ping_pong_ho += int(np.sum(pp))

        prev_prev_serving = prev_serving.copy()
        prev_serving = curr_serving

    return MobilityHandoverMetrics(
        total_handovers=total_ho,
        forced_sleep_handovers=forced_sleep_ho,
        ping_pong_handovers=ping_pong_ho,
        ping_pong_ratio_pct=100.0 * ping_pong_ho / max(total_ho, 1),
        signaling_energy_j=total_ho * ho_energy_j,
        mean_ho_delay_overhead_ms=1000.0 * (total_ho * ho_delay_s) / max(n_slots * n_ues, 1),
    )
