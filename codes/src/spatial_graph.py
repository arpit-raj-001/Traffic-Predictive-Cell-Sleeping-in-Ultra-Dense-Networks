"""
Advanced spatial graph construction and multi-hop graph signal filtering for UDNs.

Implements:
1. Gaussian-kernel, k-Nearest-Neighbor (k-NN), and interference-coupled adjacency matrices.
2. Symmetric normalized Graph Laplacian L_sym = I - D^{-1/2} A D^{-1/2}.
3. ChebNet-style multi-hop spatial diffusion features (X, L X, L^2 X) capturing
   1-hop and 2-hop traffic wave propagation across adjacent urban small cells.
4. Spatial autocorrelation diagnostic (Moran's I) quantifying clustering strength.

contributors :- aadya , arpit , mardav
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class MultiGraphBundle:
    """Collection of spatial graphs and Laplacians for multi-graph convolution."""

    adj_gaussian: np.ndarray    # Row-normalized distance-decay adjacency
    adj_knn: np.ndarray         # Row-normalized k-NN topology adjacency
    adj_interf: np.ndarray      # Interference-weighted coupling graph (d^{-3.19})
    laplacian_sym: np.ndarray   # Normalized symmetric Laplacian L_sym


def build_multi_graph_bundle(
    dist_matrix_m: np.ndarray,
    area_side_m: float,
    k_neighbors: int = 4,
    pathloss_exp: float = 3.19,
) -> MultiGraphBundle:
    """Construct three complementary spatial graphs (distance, k-NN, interference)."""
    n = dist_matrix_m.shape[0]
    ell = 0.28 * area_side_m

    # 1. Gaussian distance kernel
    w_gauss = np.exp(-(dist_matrix_m ** 2) / (2.0 * ell ** 2))
    np.fill_diagonal(w_gauss, 0.0)
    adj_gaussian = w_gauss / np.maximum(w_gauss.sum(axis=1, keepdims=True), 1e-12)

    # 2. Symmetric k-NN adjacency
    w_knn = np.zeros((n, n), dtype=float)
    for i in range(n):
        order = np.argsort(dist_matrix_m[i])
        nbrs = [j for j in order if j != i][:k_neighbors]
        w_knn[i, nbrs] = 1.0
    w_knn = 0.5 * (w_knn + w_knn.T)
    adj_knn = w_knn / np.maximum(w_knn.sum(axis=1, keepdims=True), 1e-12)

    # 3. Pathloss-coupled interference adjacency
    d_safe = np.maximum(dist_matrix_m, 15.0)
    w_int = d_safe ** (-pathloss_exp)
    np.fill_diagonal(w_int, 0.0)
    adj_interf = w_int / np.maximum(w_int.sum(axis=1, keepdims=True), 1e-12)

    # Symmetric normalized Laplacian on Gaussian graph
    deg = np.sum(w_gauss, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    laplacian_sym = np.eye(n) - d_inv_sqrt @ w_gauss @ d_inv_sqrt

    return MultiGraphBundle(
        adj_gaussian=adj_gaussian,
        adj_knn=adj_knn,
        adj_interf=adj_interf,
        laplacian_sym=laplacian_sym,
    )


def compute_multihop_graph_features(
    traffic: np.ndarray,
    bundle: MultiGraphBundle,
) -> np.ndarray:
    """
    Compute 1-hop, 2-hop, k-NN, and interference-graph diffused signals.

    Args:
        traffic: Array of shape (n_slots, n_sbs).

    Returns:
        diffused: Array of shape (n_slots, n_sbs, 4) containing
                  [1-hop Gaussian, 2-hop Gaussian, k-NN mean, interference-coupled].
    """
    hop1 = traffic @ bundle.adj_gaussian.T
    hop2 = hop1 @ bundle.adj_gaussian.T
    knn_sig = traffic @ bundle.adj_knn.T
    int_sig = traffic @ bundle.adj_interf.T
    return np.stack([hop1, hop2, knn_sig, int_sig], axis=-1)


def compute_morans_i(values: np.ndarray, weights: np.ndarray) -> float:
    """
    Compute global Moran's I spatial autocorrelation index for a cross-section
    of cell traffic values in [-1, +1]. Values > 0 indicate positive spatial clustering.
    """
    n = len(values)
    z = values - np.mean(values)
    denom = float(np.sum(z ** 2))
    s0 = float(np.sum(weights))
    if denom < 1e-12 or s0 < 1e-12:
        return 0.0
    num = float(z @ weights @ z)
    return (n / s0) * (num / denom)
