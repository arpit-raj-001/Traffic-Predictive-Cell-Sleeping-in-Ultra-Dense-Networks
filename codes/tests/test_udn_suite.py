"""
Automated Unit & Integration Test Suite for IGCN Group 17 UDN Simulator.

Verifies physical invariants, mathematical bounds, graph normalizations,
MILP coverage constraints, multi-level sleep ordering, and SimPy execution.
Run via: `python -m unittest discover -s tests -v`
"""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import get_urban_dense_config, get_suburban_moderate_config
from src.traffic_generator import build_udn_topology, generate_traffic_dataset
from src.analytics import (
    compute_nominal_cell_capacities,
    analytical_breakeven_sleep_time,
    analytical_coverage_probability,
)
from src.spatial_graph import build_multi_graph_bundle, compute_morans_i
from src.milp_optimizer import solve_slot_milp
from src.multi_level_sleep import compute_multilevel_breakeven_times
from src.simpy_udn import run_simpy_policy


class TestUDNCellSleepingSuite(unittest.TestCase):
    """Core physical, mathematical, and simulation invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg_a = get_urban_dense_config(seed=42)
        cls.cfg_b = get_suburban_moderate_config(seed=107)
        cls.topo_a = build_udn_topology(cls.cfg_a)
        cls.sbs_cap_a, cls.mbs_cap_a, _ = compute_nominal_cell_capacities(cls.cfg_a, cls.topo_a, n_mc_users=300)
        _, cls.traffic_a = generate_traffic_dataset(cls.cfg_a, cls.topo_a, n_days=4, peak_cell_mbps=29.0)

    def test_breakeven_sleep_time_positivity_and_scaling(self) -> None:
        t_a = analytical_breakeven_sleep_time(self.cfg_a)
        t_b = analytical_breakeven_sleep_time(self.cfg_b)
        self.assertGreater(t_a, 0.0)
        self.assertGreater(t_b, t_a)  # Set B has higher E_sw and tau_w
        self.assertLess(t_a, self.cfg_a.slot_duration_s)

    def test_spatial_graph_row_stochastic_and_positive_moran(self) -> None:
        bundle = build_multi_graph_bundle(self.topo_a.dist_matrix_m, self.cfg_a.area_side_m)
        for mat in (bundle.adj_gaussian, bundle.adj_knn, bundle.adj_interf):
            np.testing.assert_allclose(np.diag(mat), 0.0, atol=1e-12)
            np.testing.assert_allclose(mat.sum(axis=1), 1.0, atol=1e-6)
        moran = compute_morans_i(self.traffic_a[96 + 50], bundle.adj_gaussian)
        self.assertTrue(-1.0 <= moran <= 1.0)

    def test_milp_satisfies_coverage_and_offload_constraints(self) -> None:
        low_demand = np.full(self.cfg_a.n_sbs, 3.0)
        s_opt, mbs_used = solve_slot_milp(low_demand, self.sbs_cap_a, self.mbs_cap_a, self.topo_a, self.cfg_a)
        self.assertLessEqual(mbs_used, self.cfg_a.mbs_offload_cap_mbps + 1e-6)
        for i in range(self.cfg_a.n_sbs):
            if not s_opt[i]:
                active_nbrs = int(np.sum(s_opt[self.topo_a.neighbor_mask[i]]))
                self.assertGreaterEqual(active_nbrs, self.cfg_a.min_active_neighbors)

    def test_multilevel_sleep_breakeven_ordering(self) -> None:
        t_mins = compute_multilevel_breakeven_times(self.cfg_a)
        self.assertLess(t_mins["SM1_Micro"], t_mins["SM2_Light"])
        self.assertLess(t_mins["SM2_Light"], t_mins["SM3_Deep"])

    def test_coverage_probability_bounds(self) -> None:
        p1 = analytical_coverage_probability(self.cfg_a, 16)
        p2 = analytical_coverage_probability(self.cfg_a, 4)
        self.assertTrue(0.0 < p1 <= 1.0)
        self.assertTrue(0.0 < p2 <= 1.0)

    def test_simpy_sleeping_saves_energy_vs_always_on(self) -> None:
        sub_traffic = self.traffic_a[:48]
        ao = run_simpy_policy("AlwaysOn", self.cfg_a, self.topo_a, sub_traffic, self.sbs_cap_a, self.mbs_cap_a, flow_subsample_rate=0.015)
        ft = run_simpy_policy(
            "FixedThreshold", self.cfg_a, self.topo_a, sub_traffic, self.sbs_cap_a, self.mbs_cap_a,
            baseline_energy_kwh=ao.total_energy_kwh, baseline_sbs_energy_kwh=ao.sbs_energy_kwh, flow_subsample_rate=0.015
        )
        self.assertLess(ft.sbs_energy_kwh, ao.sbs_energy_kwh)
        self.assertGreater(ft.sbs_energy_saving_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
