"""
Master runner for advanced algorithmic innovations & automated tests:
  - Multi-Graph Conformal Ensemble & Online RLS Predictor
  - Exact SciPy HiGHS MILP Optimal Benchmark
  - Reinforcement Learning (Q-Learning) & Conformal TP-Sleep Policies
  - 3GPP NR Two-Timescale Multi-Level Sleep (SM1 + SM2 + SM3)
  - UE Mobility & RRC Handover Signaling Audit
  - PPP Stochastic Geometry & Multi-Objective Pareto Frontier
  - Automated Unit & Integration Test Suite
"""

import os
import sys
import unittest

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
codes_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, codes_dir)

from src.ablation_experiments import run_all_innovations


def main() -> None:
    print("=== Running Advanced Algorithmic Innovations & Ablations ===")
    run_all_innovations(codes_dir)

    print("\n=== Running Automated Unit & Integration Test Suite ===")
    suite = unittest.defaultTestLoader.discover(os.path.join(codes_dir, "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
