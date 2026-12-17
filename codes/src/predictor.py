"""
Spatio-temporal cellular traffic prediction models for UDN cell sleeping.

Implements and benchmarks:
1. SeasonalNaive: 24-hour seasonal persistence baseline.
2. RidgeAR: Temporal-only Ridge autoregressive + daily/weekly lags.
3. T_MLP: Temporal-only Multi-Layer Perceptron (ablation baseline).
4. ST_MLP: Spatio-Temporal Graph-Lag MLP combining multi-scale temporal lags
   (short-term, daily, weekly) with spatial neighbor graph aggregations
   (W_adj @ X), inspired by Zhu & Wang (ICC 2021) and Lin et al. (TNSE 2021).
5. ST_HGBR: Spatio-Temporal Histogram Gradient Boosted Trees.

contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from .traffic_generator import UDNTopology


@dataclass
class PredictionResult:
    """Predictions, error metrics, and uncertainty estimates for a test split."""

    model_name: str
    y_true: np.ndarray          # shape (n_test, n_sbs)
    y_pred: np.ndarray          # shape (n_test, n_sbs)
    val_resid_std: np.ndarray   # shape (n_sbs,) per-cell validation residual std
    rmse: float
    mae: float
    nrmse_pct: float
    mape_pct: float
    r2: float


def build_spatiotemporal_features(
    traffic: np.ndarray,
    topo: UDNTopology,
    slots_per_day: int = 96,
    lookback_w: int = 6,
    horizon_h: int = 1,
    include_spatial: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct supervised (X, y, slot_indices, cell_indices) samples across all SBSs.

    Target at sample (t, i) is traffic[t + horizon_h - 1, i], predicted using data up to t - 1.
    """
    n_slots, n_sbs = traffic.shape
    min_t = max(2 * slots_per_day, lookback_w)
    max_t = n_slots - horizon_h + 1

    # Precompute spatial neighbor aggregated traffic: shape (n_slots, n_sbs)
    spatial_agg = traffic @ topo.adj_weights.T

    X_list: List[np.ndarray] = []
    y_list: List[float] = []
    t_list: List[int] = []
    c_list: List[int] = []

    for t in range(min_t, max_t):
        hour_norm = ((t % slots_per_day) / float(slots_per_day)) * 2.0 * np.pi
        sin_h = np.sin(hour_norm)
        cos_h = np.cos(hour_norm)
        day_of_run = (t // slots_per_day) % 7
        is_wknd = 1.0 if day_of_run >= 5 else 0.0

        for i in range(n_sbs):
            # Short-term lags: t-1 .. t-W
            st_lags = [traffic[t - k, i] for k in range(1, lookback_w + 1)]
            # Daily periodic lags around target slot (t + horizon_h - 1 - 96)
            tgt = t + horizon_h - 1
            daily_lag = traffic[tgt - slots_per_day, i]
            daily_lag2 = traffic[tgt - 2 * slots_per_day, i]
            local_mean = float(np.mean(st_lags))
            local_std = float(np.std(st_lags))

            feats = st_lags + [daily_lag, daily_lag2, local_mean, local_std, sin_h, cos_h, is_wknd]

            if include_spatial:
                # Spatial neighbor lags (1-step, 2-step, daily lag)
                sp_lags = [spatial_agg[t - 1, i], spatial_agg[t - 2, i], spatial_agg[tgt - slots_per_day, i]]
                feats.extend(sp_lags)

            X_list.append(np.array(feats, dtype=float))
            y_list.append(float(traffic[tgt, i]))
            t_list.append(t)
            c_list.append(i)

    return (
        np.vstack(X_list),
        np.array(y_list, dtype=float),
        np.array(t_list, dtype=int),
        np.array(c_list, dtype=int),
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Compute RMSE, MAE, NRMSE (%), MAPE (%), and R^2."""
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mean_y = float(np.mean(y_true))
    nrmse_pct = 100.0 * rmse / max(mean_y, 1e-9)
    mape_pct = 100.0 * float(np.mean(np.abs(err) / np.maximum(y_true, 0.5)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - mean_y) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
    return rmse, mae, nrmse_pct, mape_pct, r2


def train_and_evaluate_predictors(
    traffic: np.ndarray,
    topo: UDNTopology,
    train_days: int = 7,
    val_days: int = 3,
    slots_per_day: int = 96,
    lookback_w: int = 6,
    horizon_h: int = 1,
    seed: int = 42,
) -> Tuple[Dict[str, PredictionResult], np.ndarray]:
    """
    Train all predictor baselines and evaluate on the held-out test window.

    Returns:
        results: dict mapping model_name -> PredictionResult
        test_slot_indices: array of slot indices corresponding to rows of y_true/y_pred
    """
    n_slots, n_sbs = traffic.shape
    train_end_slot = train_days * slots_per_day
    val_end_slot = (train_days + val_days) * slots_per_day

    # Build both spatio-temporal and temporal-only feature matrices
    X_st, y_all, t_all, c_all = build_spatiotemporal_features(
        traffic, topo, slots_per_day=slots_per_day, lookback_w=lookback_w, horizon_h=horizon_h, include_spatial=True
    )
    X_to, _, _, _ = build_spatiotemporal_features(
        traffic, topo, slots_per_day=slots_per_day, lookback_w=lookback_w, horizon_h=horizon_h, include_spatial=False
    )

    train_mask = t_all < train_end_slot
    val_mask = (t_all >= train_end_slot) & (t_all < val_end_slot)
    test_mask = t_all >= val_end_slot

    test_slots = np.unique(t_all[test_mask])
    n_test = len(test_slots)
    n_val = len(np.unique(t_all[val_mask]))

    def reshape_preds(flat_vals: np.ndarray, mask: np.ndarray, n_rows: int) -> np.ndarray:
        return flat_vals[mask].reshape(n_rows, n_sbs)

    y_true_test = reshape_preds(y_all, test_mask, n_test)
    y_true_val = reshape_preds(y_all, val_mask, n_val)

    results: Dict[str, PredictionResult] = {}

    # 1. Seasonal Naive (blend of last step & 24h lag)
    naive_pred_all = 0.5 * X_to[:, 0] + 0.5 * X_to[:, lookback_w]
    naive_val = reshape_preds(naive_pred_all, val_mask, n_val)
    naive_test = reshape_preds(naive_pred_all, test_mask, n_test)
    val_std = np.std(y_true_val - naive_val, axis=0)
    rmse, mae, nrmse, mape, r2 = compute_metrics(y_true_test, naive_test)
    results["SeasonalNaive"] = PredictionResult("SeasonalNaive", y_true_test, naive_test, val_std, rmse, mae, nrmse, mape, r2)

    # 2. RidgeAR (Temporal-only linear baseline)
    scaler_to = StandardScaler()
    X_to_tr = scaler_to.fit_transform(X_to[train_mask])
    X_to_val = scaler_to.transform(X_to[val_mask])
    X_to_te = scaler_to.transform(X_to[test_mask])

    ridge = Ridge(alpha=5.0)
    ridge.fit(X_to_tr, y_all[train_mask])
    r_val = np.clip(ridge.predict(X_to_val), 0.3, None).reshape(n_val, n_sbs)
    r_test = np.clip(ridge.predict(X_to_te), 0.3, None).reshape(n_test, n_sbs)
    val_std = np.std(y_true_val - r_val, axis=0)
    rmse, mae, nrmse, mape, r2 = compute_metrics(y_true_test, r_test)
    results["RidgeAR"] = PredictionResult("RidgeAR", y_true_test, r_test, val_std, rmse, mae, nrmse, mape, r2)

    # 3. T_MLP (Temporal-Only Neural Predictor)
    t_mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=5e-3,
        learning_rate_init=2e-3,
        max_iter=350,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=seed,
    )
    t_mlp.fit(X_to_tr, y_all[train_mask])
    tm_val = np.clip(t_mlp.predict(X_to_val), 0.3, None).reshape(n_val, n_sbs)
    tm_test = np.clip(t_mlp.predict(X_to_te), 0.3, None).reshape(n_test, n_sbs)
    val_std = np.std(y_true_val - tm_val, axis=0)
    rmse, mae, nrmse, mape, r2 = compute_metrics(y_true_test, tm_test)
    results["T_MLP"] = PredictionResult("T_MLP", y_true_test, tm_test, val_std, rmse, mae, nrmse, mape, r2)

    # 4. ST_MLP (Spatio-Temporal Graph-Lag Neural Predictor)
    scaler_st = StandardScaler()
    X_st_tr = scaler_st.fit_transform(X_st[train_mask])
    X_st_val = scaler_st.transform(X_st[val_mask])
    X_st_te = scaler_st.transform(X_st[test_mask])

    st_mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=5e-3,
        learning_rate_init=2e-3,
        max_iter=350,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=seed,
    )
    st_mlp.fit(X_st_tr, y_all[train_mask])
    stm_val = np.clip(st_mlp.predict(X_st_val), 0.3, None).reshape(n_val, n_sbs)
    stm_test = np.clip(st_mlp.predict(X_st_te), 0.3, None).reshape(n_test, n_sbs)
    val_std = np.std(y_true_val - stm_val, axis=0)
    rmse, mae, nrmse, mape, r2 = compute_metrics(y_true_test, stm_test)
    results["ST_MLP"] = PredictionResult("ST_MLP", y_true_test, stm_test, val_std, rmse, mae, nrmse, mape, r2)

    # 5. ST_HGBR (Spatio-Temporal Histogram Gradient Boosting)
    hgbr = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        random_state=seed,
    )
    hgbr.fit(X_st[train_mask], y_all[train_mask])
    hg_val = np.clip(hgbr.predict(X_st[val_mask]), 0.3, None).reshape(n_val, n_sbs)
    hg_test = np.clip(hgbr.predict(X_st[test_mask]), 0.3, None).reshape(n_test, n_sbs)
    val_std = np.std(y_true_val - hg_val, axis=0)
    rmse, mae, nrmse, mape, r2 = compute_metrics(y_true_test, hg_test)
    results["ST_HGBR"] = PredictionResult("ST_HGBR", y_true_test, hg_test, val_std, rmse, mae, nrmse, mape, r2)

    return results, test_slots
