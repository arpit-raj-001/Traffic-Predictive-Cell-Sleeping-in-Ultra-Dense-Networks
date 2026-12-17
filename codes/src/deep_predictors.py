"""
Innovative Spatio-Temporal Predictors & Uncertainty Calibrators:
1. MultiGraphEnsemblePredictor: Multi-channel (short-term + daily + 2-day)
   multi-graph (Gaussian 1-hop, 2-hop, k-NN, interference) stacked MLP + HGBR ensemble
   inspired by Lin et al.'s MGCN-LSTM (IEEE TNSE 2021).
2. SplitConformalCalibrator: Distribution-free conformal prediction upper bound
   R_hat + q_{1-alpha} guaranteeing empirical coverage >= 1 - alpha even under
   skewed/heavy-tailed flash-crowd traffic bursts.
3. OnlineRLSDriftPredictor: Recursive Least Squares (forgetting factor lambda=0.985)
   continual learner adapting online to non-stationary regime shifts.

   
   
contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .spatial_graph import MultiGraphBundle, compute_multihop_graph_features
from .predictor import compute_metrics


@dataclass
class ConformalForecast:
    """Forecast matrix paired with distribution-free split-conformal safety quantiles."""

    y_true: np.ndarray              # shape (n_test, n_sbs)
    y_pred: np.ndarray              # shape (n_test, n_sbs)
    conformal_q: np.ndarray         # shape (n_sbs,) nonconformity quantile at 1-alpha
    upper_bound: np.ndarray         # shape (n_test, n_sbs) = y_pred + conformal_q
    empirical_coverage_pct: float
    rmse: float
    mae: float
    mape_pct: float
    r2: float


def build_multigraph_features(
    traffic: np.ndarray,
    bundle: MultiGraphBundle,
    slots_per_day: int = 96,
    lookback_w: int = 6,
    horizon_h: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build multi-channel temporal + 4-graph diffused features."""
    n_slots, n_sbs = traffic.shape
    min_t = max(2 * slots_per_day, lookback_w)
    max_t = n_slots - horizon_h + 1
    diffused = compute_multihop_graph_features(traffic, bundle)  # (n_slots, n_sbs, 4)

    x_list, y_list, t_list, c_list = [], [], [], []
    for t in range(min_t, max_t):
        ang = ((t % slots_per_day) / float(slots_per_day)) * 2.0 * np.pi
        sin_h, cos_h = np.sin(ang), np.cos(ang)
        is_wknd = 1.0 if ((t // slots_per_day) % 7) >= 5 else 0.0
        tgt = t + horizon_h - 1

        for i in range(n_sbs):
            st_lags = [traffic[t - k, i] for k in range(1, lookback_w + 1)]
            d1 = traffic[tgt - slots_per_day, i]
            d2 = traffic[tgt - 2 * slots_per_day, i]
            # Multi-graph 1-hop, 2-hop, k-NN, and interference signals at t-1 and daily lag
            mg_t1 = diffused[t - 1, i, :].tolist()
            mg_t2 = diffused[t - 2, i, :].tolist()
            mg_d1 = diffused[tgt - slots_per_day, i, :2].tolist()
            # Ramp slope feature capturing rising vs falling edge of diurnal curve
            slope_1 = traffic[t - 1, i] - traffic[t - 2, i]
            slope_4 = (traffic[t - 1, i] - traffic[t - 4, i]) / 3.0

            feats = st_lags + [d1, d2, slope_1, slope_4, sin_h, cos_h, is_wknd] + mg_t1 + mg_t2 + mg_d1
            x_list.append(np.array(feats, dtype=float))
            y_list.append(float(traffic[tgt, i]))
            t_list.append(t)
            c_list.append(i)

    return np.vstack(x_list), np.array(y_list), np.array(t_list), np.array(c_list)


def train_multigraph_conformal_predictor(
    traffic: np.ndarray,
    bundle: MultiGraphBundle,
    train_days: int = 7,
    val_days: int = 3,
    slots_per_day: int = 96,
    lookback_w: int = 6,
    horizon_h: int = 1,
    alpha_miscov: float = 0.12,
    seed: int = 42,
) -> Tuple[ConformalForecast, np.ndarray]:
    """
    Train a Multi-Graph Stacked Ensemble (MLP + HGBR) and calibrate asymmetric
    split-conformal upper prediction quantiles on the validation split.
    """
    n_sbs = traffic.shape[1]
    tr_end = train_days * slots_per_day
    va_end = (train_days + val_days) * slots_per_day

    x_all, y_all, t_all, _ = build_multigraph_features(
        traffic, bundle, slots_per_day=slots_per_day, lookback_w=lookback_w, horizon_h=horizon_h
    )
    tr_m = t_all < tr_end
    va_m = (t_all >= tr_end) & (t_all < va_end)
    te_m = t_all >= va_end

    n_val = len(np.unique(t_all[va_m]))
    test_slots = np.unique(t_all[te_m])
    n_test = len(test_slots)

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_all[tr_m])
    x_va = scaler.transform(x_all[va_m])
    x_te = scaler.transform(x_all[te_m])

    mlp = MLPRegressor(
        hidden_layer_sizes=(80, 40),
        activation="relu",
        alpha=5e-3,
        learning_rate_init=2e-3,
        max_iter=300,
        early_stopping=True,
        random_state=seed,
    )
    mlp.fit(x_tr, y_all[tr_m])

    hgbr = HistGradientBoostingRegressor(
        max_iter=160,
        learning_rate=0.055,
        max_leaf_nodes=31,
        min_samples_leaf=18,
        random_state=seed,
    )
    hgbr.fit(x_all[tr_m], y_all[tr_m])

    # Optimal blend weight found via validation MSE grid search
    p_va_mlp = np.clip(mlp.predict(x_va), 0.3, None)
    p_va_hg = np.clip(hgbr.predict(x_all[va_m]), 0.3, None)
    y_va = y_all[va_m]
    best_w, best_mse = 0.5, float("inf")
    for w in np.linspace(0.0, 1.0, 21):
        mse = float(np.mean((w * p_va_mlp + (1.0 - w) * p_va_hg - y_va) ** 2))
        if mse < best_mse:
            best_mse, best_w = mse, float(w)

    pred_va = (best_w * p_va_mlp + (1.0 - best_w) * p_va_hg).reshape(n_val, n_sbs)
    y_va_mat = y_va.reshape(n_val, n_sbs)

    p_te_mlp = np.clip(mlp.predict(x_te), 0.3, None)
    p_te_hg = np.clip(hgbr.predict(x_all[te_m]), 0.3, None)
    pred_te = (best_w * p_te_mlp + (1.0 - best_w) * p_te_hg).reshape(n_test, n_sbs)
    y_te_mat = y_all[te_m].reshape(n_test, n_sbs)

    # Split-conformal one-sided upper nonconformity scores s_i = y_val - y_pred_val
    # Finite-sample corrected quantile at level ceil((n_val + 1)*(1 - alpha)) / n_val
    scores = y_va_mat - pred_va
    q_level = min(np.ceil((n_val + 1) * (1.0 - alpha_miscov)) / n_val, 1.0)
    conformal_q = np.quantile(scores, q_level, axis=0)
    conformal_q = np.maximum(conformal_q, 0.25)

    upper = pred_te + conformal_q[None, :]
    emp_cov = 100.0 * float(np.mean(y_te_mat <= upper))
    rmse, mae, _, mape, r2 = compute_metrics(y_te_mat, pred_te)

    return ConformalForecast(
        y_true=y_te_mat,
        y_pred=pred_te,
        conformal_q=conformal_q,
        upper_bound=upper,
        empirical_coverage_pct=emp_cov,
        rmse=rmse,
        mae=mae,
        mape_pct=mape,
        r2=r2,
    ), test_slots


def run_online_rls_predictor(
    traffic: np.ndarray,
    bundle: MultiGraphBundle,
    start_slot: int,
    slots_per_day: int = 96,
    forgetting_lambda: float = 0.985,
) -> Tuple[np.ndarray, float]:
    """
    Online Recursive Least Squares (RLS) adaptive predictor updating weights
    per slot without batch retraining (handles non-stationary traffic drift).
    """
    n_slots, n_sbs = traffic.shape
    diffused = compute_multihop_graph_features(traffic, bundle)
    n_feats = 6  # [bias, t-1, t-2, daily_lag, 1-hop_spatial, ramp]

    theta = np.zeros((n_sbs, n_feats), dtype=float)
    theta[:, 1] = 0.6
    theta[:, 3] = 0.4
    cov_mats = [np.eye(n_feats) * 25.0 for _ in range(n_sbs)]

    preds = np.zeros((n_slots - start_slot, n_sbs), dtype=float)
    for idx, t in enumerate(range(start_slot, n_slots)):
        for i in range(n_sbs):
            x_ti = np.array([
                1.0,
                traffic[t - 1, i],
                traffic[t - 2, i],
                traffic[t - slots_per_day, i],
                diffused[t - 1, i, 0],
                traffic[t - 1, i] - traffic[t - 2, i],
            ])
            y_hat = float(np.clip(theta[i] @ x_ti, 0.5, None))
            preds[idx, i] = y_hat

            # RLS update using revealed true traffic[t, i]
            y_true = traffic[t, i]
            err = y_true - y_hat
            p_mat = cov_mats[i]
            px = p_mat @ x_ti
            denom = forgetting_lambda + float(x_ti @ px)
            gain = px / max(denom, 1e-9)
            theta[i] += gain * err
            cov_mats[i] = (p_mat - np.outer(gain, px)) / forgetting_lambda

    _, mae, _, mape, r2 = compute_metrics(traffic[start_slot:], preds)
    return preds, mape
