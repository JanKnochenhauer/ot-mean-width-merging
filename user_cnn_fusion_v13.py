#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
user_cnn_fusion_v13.py  --  Geometric predictors of heterogeneous model merging
================================================================================

Preregistered 2x2 benchmark (Centering x Sequential REPAIR) for Gaussian mean-width
expansion and tidal stripping as predictors of OTFusion-style merge quality.

Author: Jan Knochenhauer (independent). Preregistration: preregistration_osf_paper1.md.

Locked primary test: centered Delta w on conv3, raw merge (no REPAIR), Drop_Host,
controlling for width_diff and uncentered OT cost on conv3.
"""

import copy
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T
from scipy.special import logsumexp
from scipy.stats import rankdata

# ==============================================================================
# 0. PREREGISTRATION, OUTPUT PATH & HARDWARE SETUP
# ==============================================================================
PRIMARY_TEST = ("cent", "conv3", "no_repair", "drop_vs_host")
SUBSAMPLE_K = 32
SUBSAMPLE_REPEATS = 20

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUTPUT_DIR = BASE_DIR / "results_v13"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True

torch.manual_seed(42)
np.random.seed(42)


def safe_nanmean(values: list[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def sanitize_for_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    return obj


# ==============================================================================
# 1. ARCHITECTURE: bias-free 3-block CNN
# ==============================================================================
class WidthScalableCNN(nn.Module):
    """
    3-block CNN for CIFAR-10 (32x32 -> 16x16 -> 8x8 -> GAP) without bias terms.
    Allows exact linear channel-transport projections and multiplicative REPAIR
    without bias correction terms.
    """
    def __init__(self, width_mult: float = 1.0, num_classes: int = 10):
        super().__init__()
        self.width_mult = width_mult
        c1 = max(8, int(round(32 * width_mult)))
        c2 = max(16, int(round(64 * width_mult)))
        c3 = max(32, int(round(128 * width_mult)))

        self.conv1 = nn.Conv2d(3, c1, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(c3, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))   # [B, c1, 16, 16]
        x = self.pool(F.relu(self.conv2(x)))   # [B, c2,  8,  8]
        x = F.relu(self.conv3(x))              # [B, c3,  8,  8]
        x = x.mean(dim=(2, 3))                 # Global Average Pooling -> [B, c3]
        return self.fc(x)

    @torch.no_grad()
    def extract_layer_activations(
        self,
        x: torch.Tensor,
        center: bool = False,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        r"""
        Per-layer extraction of (V_norm, active_mask):
        - center=False: L2-normalised activations in the positive orthant R^N_{\ge 0}
        - center=True : per-channel centered activations (v_c - mean(v_c)) before L2 normalisation,
                        to remove the shared cap centroid of the positive orthant.
        """
        acts = {}
        h1 = self.pool(F.relu(self.conv1(x)))
        acts["conv1"] = self._normalize_channels(h1.mean(dim=(2, 3)), center=center)

        h2 = self.pool(F.relu(self.conv2(h1)))
        acts["conv2"] = self._normalize_channels(h2.mean(dim=(2, 3)), center=center)

        h3 = F.relu(self.conv3(h2))
        acts["conv3"] = self._normalize_channels(h3.mean(dim=(2, 3)), center=center)
        return acts

    @staticmethod
    def _normalize_channels(
        mat_b_c: torch.Tensor,
        center: bool = False,
        eps: float = 1e-8,
    ) -> tuple[np.ndarray, np.ndarray]:
        v = mat_b_c.T.cpu().numpy().astype(np.float64)  # [C, N]
        if center:
            v = v - np.mean(v, axis=1, keepdims=True)
        norms = np.linalg.norm(v, axis=1)
        active_mask = norms > eps
        v_norm = np.zeros_like(v)
        v_norm[active_mask] = v[active_mask] / norms[active_mask, None]
        return v_norm, active_mask


def get_active_points(layer_act: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """
    Return only active (non-dead / non-constant) channels.
    If there are 0 active channels, an empty array of shape (0, N) is returned.
    """
    v_norm, active_mask = layer_act
    return v_norm[active_mask]


# ==============================================================================
# 2. HILBERT-SPACE GEOMETRY & LOG-SINKHORN ON ACTIVE CHANNELS ONLY
# ==============================================================================
def estimate_mean_width(points: np.ndarray, directions: np.ndarray) -> float:
    """
    Estimate the Gaussian mean width of the convex hull conv(points).
    Returns 0.0 if the point set is empty.
    """
    if points.shape[0] == 0:
        return 0.0
    support_vals = directions @ points.T
    return float(np.mean(np.max(support_vals, axis=1)))


def _solve_log_sinkhorn(
    v_a: np.ndarray,
    v_b: np.ndarray,
    reg: float = 0.05,
    max_iter: int = 1000,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """
    Internal log-domain Sinkhorn solver on two non-empty point sets.
    Returns the coupling matrix T [n_a, n_b] (total mass 1) and the OT cost.
    """
    n_a, n_b = v_a.shape[0], v_b.shape[0]
    cost = np.clip(2.0 - 2.0 * (v_a @ v_b.T), 0.0, None)

    log_mu = np.full(n_a, -np.log(n_a))
    log_nu = np.full(n_b, -np.log(n_b))
    log_K = -cost / reg

    f = np.zeros(n_a)
    g = np.zeros(n_b)

    for it in range(max_iter):
        f = log_mu - logsumexp(log_K + g[None, :], axis=1)
        g = log_nu - logsumexp(log_K + f[:, None], axis=0)
        if it % 25 == 0:
            log_plan = f[:, None] + log_K + g[None, :]
            err_a = np.max(np.abs(np.exp(logsumexp(log_plan, axis=1)) - np.exp(log_mu)))
            err_b = np.max(np.abs(np.exp(logsumexp(log_plan, axis=0)) - np.exp(log_nu)))
            if max(err_a, err_b) < tol:
                break

    log_plan = f[:, None] + log_K + g[None, :]
    plan = np.exp(log_plan)
    plan /= plan.sum(axis=1, keepdims=True) * n_a

    ot_cost = float(np.sum(plan * cost))
    return plan, ot_cost


def log_sinkhorn_active_only(
    v_a_full: np.ndarray,
    v_b_full: np.ndarray,
    active_a: np.ndarray,
    active_b: np.ndarray,
    reg: float = 0.05,
    max_iter: int = 1000,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """
    Compute the Sinkhorn transport plan between active channels only
    (v_a_full[active_a] and v_b_full[active_b]) and embed the row-normalised
    weight matrix P [C_A, C_B] back into the full channel layout.
    If a layer is completely dead, dead host rows stay consistently at 0.0.
    """
    c_a, c_b = v_a_full.shape[0], v_b_full.shape[0]
    idx_act_a = np.where(active_a)[0]
    idx_act_b = np.where(active_b)[0]

    P_full = np.zeros((c_a, c_b), dtype=np.float64)
    if len(idx_act_a) == 0 or len(idx_act_b) == 0:
        if len(idx_act_a) > 0:
            P_full[idx_act_a, :] = 1.0 / c_b
        return P_full, float("nan")

    plan_act, ot_cost = _solve_log_sinkhorn(
        v_a_full[idx_act_a],
        v_b_full[idx_act_b],
        reg=reg,
        max_iter=max_iter,
        tol=tol,
    )
    p_act_rows = plan_act * len(idx_act_a)

    P_full[np.ix_(idx_act_a, idx_act_b)] = p_act_rows
    return P_full, ot_cost


def compute_conv3_subsampled_control(
    act_a_uncent: tuple[np.ndarray, np.ndarray],
    act_b_uncent: tuple[np.ndarray, np.ndarray],
    act_a_cent: tuple[np.ndarray, np.ndarray],
    act_b_cent: tuple[np.ndarray, np.ndarray],
    directions: np.ndarray,
    k_target: int = SUBSAMPLE_K,
    n_repeats: int = SUBSAMPLE_REPEATS,
    seed: int = 2026,
) -> tuple[float, float]:
    """
    Capacity-controlled metric check on conv3:
    Sample original channel indices only from the intersection
    `mask_uncent & mask_cent`, so that Δw_3 (centered) and OT_3 (uncentered)
    are guaranteed to be computed on exactly the same k channels.
    """
    va_u_full, mask_a_u = act_a_uncent
    vb_u_full, mask_b_u = act_b_uncent
    va_c_full, mask_a_c = act_a_cent
    vb_c_full, mask_b_c = act_b_cent

    common_a = np.where(mask_a_u & mask_a_c)[0]
    common_b = np.where(mask_b_u & mask_b_c)[0]
    k = min(k_target, len(common_a), len(common_b))
    if k == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    mw_vals, ot_vals = [], []

    for _ in range(n_repeats):
        idx_a = rng.choice(common_a, size=k, replace=False)
        idx_b = rng.choice(common_b, size=k, replace=False)

        sub_a_c = va_c_full[idx_a]
        sub_b_c = vb_c_full[idx_b]
        sub_u_c = np.vstack([sub_a_c, sub_b_c])

        wa = estimate_mean_width(sub_a_c, directions)
        wb = estimate_mean_width(sub_b_c, directions)
        wu = estimate_mean_width(sub_u_c, directions)
        mw_vals.append(wu - 0.5 * (wa + wb))

        _, ot_sub = _solve_log_sinkhorn(va_u_full[idx_a], vb_u_full[idx_b])
        ot_vals.append(ot_sub)

    return safe_nanmean(mw_vals), safe_nanmean(ot_vals)


def compute_tidal_stripping_rate(
    v_host: np.ndarray,
    v_sat: np.ndarray,
    directions: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """
    Support-function protrusion of the satellite (v_sat) beyond the host hull (v_host),
    with global scale normalisation and empty-set protection (NaN if the host has 0 channels).
    """
    if v_sat.shape[0] == 0:
        return 0.0
    if v_host.shape[0] == 0:
        return float("nan")

    h_host = np.max(directions @ v_host.T, axis=1)
    h_sat = np.max(directions @ v_sat.T, axis=1)
    excess = np.maximum(0.0, h_sat - h_host)
    return float(np.mean(excess) / (np.mean(np.abs(h_host)) + eps))


# ==============================================================================
# 3. STANDARD MERGING (unchanged since v9) & SEQUENTIAL REPAIR
# ==============================================================================
@torch.no_grad()
def soft_ot_merge_cnns(
    model_a: WidthScalableCNN,
    model_b: WidthScalableCNN,
    p_matrices: dict[str, np.ndarray],
    alpha: float = 0.5,
) -> WidthScalableCNN:
    """
    Merge model_a (host, width C_A) and model_b (satellite, width C_B)
    with unchanged 50/50 blending (identical merge procedure to v9).
    """
    merged = WidthScalableCNN(width_mult=model_a.width_mult).to(DEVICE)

    P = {
        layer: torch.tensor(p_matrices[layer], dtype=torch.float32, device=DEVICE)
        for layer in ["conv1", "conv2", "conv3"]
    }

    def align_and_blend_conv(
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        p_out: torch.Tensor,
        p_in: torch.Tensor | None,
    ) -> torch.Tensor:
        w_b_perm = torch.einsum("oi,ijkl->ojkl", p_out, w_b)
        if p_in is not None:
            w_b_perm = torch.einsum("ojkl,mj->omkl", w_b_perm, p_in)
        return (1.0 - alpha) * w_a + alpha * w_b_perm

    merged.conv1.weight.copy_(align_and_blend_conv(model_a.conv1.weight, model_b.conv1.weight, P["conv1"], None))
    merged.conv2.weight.copy_(align_and_blend_conv(model_a.conv2.weight, model_b.conv2.weight, P["conv2"], P["conv1"]))
    merged.conv3.weight.copy_(align_and_blend_conv(model_a.conv3.weight, model_b.conv3.weight, P["conv3"], P["conv2"]))

    w_fc_b_aligned = model_b.fc.weight @ P["conv3"].T
    merged.fc.weight.copy_((1.0 - alpha) * model_a.fc.weight + alpha * w_fc_b_aligned)

    return merged


@torch.no_grad()
def apply_repair_rescaling(
    merged_in: WidthScalableCNN,
    model_a: WidthScalableCNN,
    model_b: WidthScalableCNN,
    p_matrices: dict[str, np.ndarray],
    cal_batch: torch.Tensor,
    alpha: float = 0.5,
    eps: float = 1e-6,
) -> tuple[WidthScalableCNN, dict[str, float]]:
    """
    1. Measure once, before rescaling, on the raw merge (`merged_in`) and the host (`model_a`),
       with the same metric (pre-GAP standard deviation > eps), which host-alive channels
       died only as a result of merging:
       newly_dead = (merge_dead & host_alive).float().mean().
    2. Then, layer by layer (conv1 -> conv2 -> conv3), multiplicatively rescale all currently
       alive channels in that layer to the transport-interpolated target standard deviation.
    """
    merged = copy.deepcopy(merged_in).to(DEVICE)
    merged.eval()
    model_a.eval()
    model_b.eval()

    def get_pre_gap_stds(model: WidthScalableCNN) -> dict[str, torch.Tensor]:
        h1 = model.pool(F.relu(model.conv1(cal_batch)))
        h2 = model.pool(F.relu(model.conv2(h1)))
        h3 = F.relu(model.conv3(h2))
        return {
            "conv1": h1.std(dim=(0, 2, 3)),
            "conv2": h2.std(dim=(0, 2, 3)),
            "conv3": h3.std(dim=(0, 2, 3)),
        }

    std_a = get_pre_gap_stds(model_a)
    std_b = get_pre_gap_stds(model_b)
    std_raw_merge = get_pre_gap_stds(merged_in)

    newly_dead_rates: dict[str, float] = {}
    for layer_name in ["conv1", "conv2", "conv3"]:
        host_alive = std_a[layer_name] > eps
        merge_dead = std_raw_merge[layer_name] <= eps
        newly_dead_rates[layer_name] = float((merge_dead & host_alive).float().mean().item())

    newly_dead_rates["mean"] = safe_nanmean([
        newly_dead_rates["conv1"],
        newly_dead_rates["conv2"],
        newly_dead_rates["conv3"],
    ])

    for layer_name in ["conv1", "conv2", "conv3"]:
        p_mat = torch.tensor(p_matrices[layer_name], dtype=torch.float32, device=DEVICE)
        target_std = (1.0 - alpha) * std_a[layer_name] + alpha * (p_mat @ std_b[layer_name])

        cur_std = get_pre_gap_stds(merged)[layer_name]
        alive_mask = cur_std > eps

        scale = torch.ones_like(cur_std)
        scale[alive_mask] = (target_std[alive_mask] / cur_std[alive_mask]).clamp(0.1, 10.0)

        conv_layer = getattr(merged, layer_name)
        conv_layer.weight.mul_(scale[:, None, None, None])

    return merged, newly_dead_rates


# ==============================================================================
# 4. STATISTICS: MANTEL PERMUTATION & MULTIPLE-TESTING CORRECTION (BH / HOLM)
# ==============================================================================
def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x_c = x - np.mean(x)
    y_c = y - np.mean(y)
    denom = np.sqrt(np.sum(x_c ** 2) * np.sum(y_c ** 2)) + 1e-15
    return float(np.sum(x_c * y_c) / denom)


def partial_spearman_stat(x: np.ndarray, y: np.ndarray, covariates: list[np.ndarray]) -> float:
    """
    Exact partial Spearman correlation as the Pearson correlation of OLS rank residuals.
    Expects exclusively finite values.
    """
    rx = rankdata(x)
    ry = rankdata(y)
    if not covariates:
        return _pearson_corr(rx, ry)

    Z = np.column_stack([np.ones_like(rx)] + [rankdata(c) for c in covariates])
    res_x = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    res_y = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return _pearson_corr(res_x, res_y)


def mantel_permutation_test(
    x_vec: np.ndarray,
    y_vec: np.ndarray,
    pair_indices: list[tuple[int, int]],
    n_models: int,
    cov_vecs: list[np.ndarray] | None = None,
    n_perm: int = 10000,
    min_valid_pairs: int = 4,
    seed: int = 999,
) -> tuple[float, float]:
    """
    Network / Mantel permutation test over the M model nodes, with NaN protection:
    - Filter pairs with a fixed mask `isfinite(x) & isfinite(y) & all(isfinite(cov))`.
    - Return (nan, nan) if fewer than `min_valid_pairs` valid pairs remain.
    - Permute the model nodes of y and evaluate only permutations in which
      y remains fully finite on the evaluated pairs.
    """
    cov_vecs = cov_vecs or []
    x_arr = np.asarray(x_vec, dtype=np.float64)
    y_arr = np.asarray(y_vec, dtype=np.float64)
    cov_arrs = [np.asarray(c, dtype=np.float64) for c in cov_vecs]

    valid_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    for c_arr in cov_arrs:
        valid_mask &= np.isfinite(c_arr)

    min_needed = max(min_valid_pairs, len(cov_arrs) + 3)
    if int(np.sum(valid_mask)) < min_needed:
        return float("nan"), float("nan")

    x_valid = x_arr[valid_mask]
    y_valid = y_arr[valid_mask]
    cov_valid = [c_arr[valid_mask] for c_arr in cov_arrs]

    obs_rho = partial_spearman_stat(x_valid, y_valid, cov_valid)
    if not np.isfinite(obs_rho):
        return float("nan"), float("nan")

    y_tri = np.full((n_models, n_models), np.nan, dtype=np.float64)
    for k, (u, v) in enumerate(pair_indices):
        a, b = (u, v) if u < v else (v, u)
        y_tri[a, b] = y_arr[k]

    valid_pair_indices = [pair_indices[k] for k in np.where(valid_mask)[0]]
    tri_u = np.array([u for u, _ in valid_pair_indices], dtype=np.int64)
    tri_v = np.array([v for _, v in valid_pair_indices], dtype=np.int64)

    rng = np.random.default_rng(seed)
    exceed_count = 0
    valid_perms = 0

    for _ in range(n_perm):
        perm = rng.permutation(n_models)
        pu = perm[tri_u]
        pv = perm[tri_v]
        p_min = np.minimum(pu, pv)
        p_max = np.maximum(pu, pv)
        y_perm_sub = y_tri[p_min, p_max]

        if not np.all(np.isfinite(y_perm_sub)):
            continue

        perm_rho = partial_spearman_stat(x_valid, y_perm_sub, cov_valid)
        if not np.isfinite(perm_rho):
            continue

        valid_perms += 1
        if abs(perm_rho) >= abs(obs_rho):
            exceed_count += 1

    if valid_perms == 0:
        return float(obs_rho), float("nan")

    p_val = (exceed_count + 1) / (valid_perms + 1)
    return float(obs_rho), float(p_val)


def adjust_pvalues_bh_holm(p_values: list[float]) -> tuple[list[float], list[float]]:
    """
    Compute Benjamini-Hochberg (FDR) and Holm-Bonferroni (FWER) adjusted p-values
    for a family of exploratory hypothesis tests (NaNs ignored cleanly).
    """
    n_total = len(p_values)
    if n_total == 0:
        return [], []

    p_arr = np.asarray(p_values, dtype=np.float64)
    p_bh = np.full(n_total, np.nan, dtype=np.float64)
    p_holm = np.full(n_total, np.nan, dtype=np.float64)

    finite_idx = np.where(np.isfinite(p_arr))[0]
    m = len(finite_idx)
    if m == 0:
        return p_bh.tolist(), p_holm.tolist()

    p_fin = p_arr[finite_idx]
    order = np.argsort(p_fin)
    ranked_p = p_fin[order]

    # Benjamini-Hochberg (step-up)
    bh_ranked = ranked_p * m / np.arange(1, m + 1)
    bh_ranked = np.minimum.accumulate(bh_ranked[::-1])[::-1]
    bh_ranked = np.clip(bh_ranked, 0.0, 1.0)
    bh_fin = np.empty(m, dtype=np.float64)
    bh_fin[order] = bh_ranked
    p_bh[finite_idx] = bh_fin

    # Holm-Bonferroni (step-down)
    holm_ranked = ranked_p * np.arange(m, 0, -1)
    holm_ranked = np.maximum.accumulate(holm_ranked)
    holm_ranked = np.clip(holm_ranked, 0.0, 1.0)
    holm_fin = np.empty(m, dtype=np.float64)
    holm_fin[order] = holm_ranked
    p_holm[finite_idx] = holm_fin

    return p_bh.tolist(), p_holm.tolist()


# ==============================================================================
# 5. DATA SETUP & TRAINING
# ==============================================================================
def get_cifar10_loaders(cal_size: int = 512, batch_size: int = 128):
    transform_train = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    transform_eval = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    full_train_aug = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    full_train_clean = torchvision.datasets.CIFAR10(root="./data", train=True, download=False, transform=transform_eval)
    test_set = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_eval)

    # Disjoint splits: 0..44999 training, 45000..45511 calibration (no data leakage)
    train_sub = Subset(full_train_aug, range(0, 45000))
    cal_sub = Subset(full_train_clean, range(45000, 45000 + cal_size))

    use_cuda = DEVICE.type == "cuda"
    train_loader = DataLoader(
        train_sub,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8 if use_cuda else 2,
        pin_memory=use_cuda,
        persistent_workers=use_cuda,
    )
    cal_batch = next(iter(DataLoader(cal_sub, batch_size=cal_size, shuffle=False)))[0].to(DEVICE)
    test_loader = DataLoader(
        test_set,
        batch_size=512,
        shuffle=False,
        num_workers=4 if use_cuda else 2,
        pin_memory=use_cuda,
    )

    return train_loader, cal_batch, test_loader


def train_model(width_mult: float, seed: int, train_loader: DataLoader, epochs: int = 18) -> WidthScalableCNN:
    torch.manual_seed(seed)
    model = WidthScalableCNN(width_mult=width_mult).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = DEVICE.type == "cuda"

    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, test_loader: DataLoader) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in test_loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        preds = model(x).argmax(dim=1)
        correct += int((preds == y).sum())
        total += y.size(0)
    return 100.0 * correct / total


# ==============================================================================
# 6. ACTIVE-CHANNEL OT, UNIFIED MERGING & LAYER-WISE 2x2 EVALUATION
# ==============================================================================
def compute_all_pair_merges(
    models: list[WidthScalableCNN],
    accs: list[float],
    acts_uncentered: list[dict[str, tuple[np.ndarray, np.ndarray]]],
    acts_centered: list[dict[str, tuple[np.ndarray, np.ndarray]]],
    configs: list[tuple[float, int]],
    cal_batch: torch.Tensor,
    test_loader: DataLoader,
    directions: np.ndarray,
) -> tuple[list[tuple[int, int]], dict[str, np.ndarray], list[dict]]:
    n_models = len(models)
    n_pairs = n_models * (n_models - 1) // 2
    pair_indices = []
    pair_records = []

    layers = ["conv1", "conv2", "conv3"]
    arrays = {
        "ot_cost": [],
        "width_diff": [],
        "drop_host_raw": [],
        "drop_host_rep": [],
        "drop_mean_raw": [],
        "drop_mean_rep": [],
        "newly_dead_rate": [],
        "mw_uncent": [],
        "td_uncent": [],
        "mw_cent": [],
        "td_cent": [],
        "mw_cent_conv3_sub": [],
        "ot_conv3_sub": [],
    }
    for l in layers:
        arrays[f"ot_{l}"] = []
        arrays[f"mw_uncent_{l}"] = []
        arrays[f"td_uncent_{l}"] = []
        arrays[f"mw_cent_{l}"] = []
        arrays[f"td_cent_{l}"] = []

    print(f"\n>>> Computing {n_pairs} pair merges (active-channel OT, subsampling control & 2x2 geometry) ...")
    for i in range(n_models):
        for j in range(i + 1, n_models):
            pair_indices.append((i, j))
            idx_a, idx_b = (i, j) if configs[i][0] >= configs[j][0] else (j, i)

            layer_ots = {}
            layer_mw_u, layer_td_u = {}, {}
            layer_mw_c, layer_td_c = {}, {}
            cached_p_matrices = {}

            for layer in layers:
                v_a_full, mask_a = acts_uncentered[idx_a][layer]
                v_b_full, mask_b = acts_uncentered[idx_b][layer]

                # Solve the OT plan on active channels only
                p_mat, ot_c = log_sinkhorn_active_only(v_a_full, v_b_full, mask_a, mask_b)
                cached_p_matrices[layer] = p_mat
                layer_ots[layer] = ot_c

                # Uncentered convex-hull geometry
                va_u = get_active_points(acts_uncentered[idx_a][layer])
                vb_u = get_active_points(acts_uncentered[idx_b][layer])
                vu_u = np.vstack([va_u, vb_u])
                wa_u = estimate_mean_width(va_u, directions)
                wb_u = estimate_mean_width(vb_u, directions)
                wu_u = estimate_mean_width(vu_u, directions)
                layer_mw_u[layer] = wu_u - 0.5 * (wa_u + wb_u)
                layer_td_u[layer] = compute_tidal_stripping_rate(va_u, vb_u, directions)

                # Centered convex-hull geometry
                va_c = get_active_points(acts_centered[idx_a][layer])
                vb_c = get_active_points(acts_centered[idx_b][layer])
                vu_c = np.vstack([va_c, vb_c])
                wa_c = estimate_mean_width(va_c, directions)
                wb_c = estimate_mean_width(vb_c, directions)
                wu_c = estimate_mean_width(vu_c, directions)
                layer_mw_c[layer] = wu_c - 0.5 * (wa_c + wb_c)
                layer_td_c[layer] = compute_tidal_stripping_rate(va_c, vb_c, directions)

            # Capacity-controlled subsampling check on conv3 over the intersection of the masks
            mw_c_sub, ot_c_sub = compute_conv3_subsampled_control(
                acts_uncentered[idx_a]["conv3"],
                acts_uncentered[idx_b]["conv3"],
                acts_centered[idx_a]["conv3"],
                acts_centered[idx_b]["conv3"],
                directions,
                k_target=SUBSAMPLE_K,
                n_repeats=SUBSAMPLE_REPEATS,
                seed=2026 + i * 100 + j,
            )

            merged_raw = soft_ot_merge_cnns(models[idx_a], models[idx_b], cached_p_matrices, alpha=0.5)
            acc_raw = evaluate_accuracy(merged_raw, test_loader)

            merged_rep, newly_dead = apply_repair_rescaling(
                merged_raw, models[idx_a], models[idx_b], cached_p_matrices, cal_batch, alpha=0.5
            )
            acc_rep = evaluate_accuracy(merged_rep, test_loader)

            mean_ot = safe_nanmean([layer_ots[l] for l in layers])
            mw_u = safe_nanmean([layer_mw_u[l] for l in layers])
            td_u = safe_nanmean([layer_td_u[l] for l in layers])
            mw_c = safe_nanmean([layer_mw_c[l] for l in layers])
            td_c = safe_nanmean([layer_td_c[l] for l in layers])
            w_diff = float(abs(configs[idx_a][0] - configs[idx_b][0]))

            d_host_raw = float(accs[idx_a] - acc_raw)
            d_host_rep = float(accs[idx_a] - acc_rep)
            d_mean_raw = float(0.5 * (accs[idx_a] + accs[idx_b]) - acc_raw)
            d_mean_rep = float(0.5 * (accs[idx_a] + accs[idx_b]) - acc_rep)

            arrays["ot_cost"].append(mean_ot)
            arrays["width_diff"].append(w_diff)
            arrays["drop_host_raw"].append(d_host_raw)
            arrays["drop_host_rep"].append(d_host_rep)
            arrays["drop_mean_raw"].append(d_mean_raw)
            arrays["drop_mean_rep"].append(d_mean_rep)
            arrays["newly_dead_rate"].append(newly_dead["mean"])
            arrays["mw_uncent"].append(mw_u)
            arrays["td_uncent"].append(td_u)
            arrays["mw_cent"].append(mw_c)
            arrays["td_cent"].append(td_c)
            arrays["mw_cent_conv3_sub"].append(mw_c_sub)
            arrays["ot_conv3_sub"].append(ot_c_sub)

            for l in layers:
                arrays[f"ot_{l}"].append(layer_ots[l])
                arrays[f"mw_uncent_{l}"].append(layer_mw_u[l])
                arrays[f"td_uncent_{l}"].append(layer_td_u[l])
                arrays[f"mw_cent_{l}"].append(layer_mw_c[l])
                arrays[f"td_cent_{l}"].append(layer_td_c[l])

            pair_records.append({
                "pair_i": i,
                "pair_j": j,
                "host_idx": idx_a,
                "sat_idx": idx_b,
                "host_width": configs[idx_a][0],
                "sat_width": configs[idx_b][0],
                "width_diff": w_diff,
                "host_seed": configs[idx_a][1],
                "sat_seed": configs[idx_b][1],
                "host_acc": round(accs[idx_a], 4),
                "sat_acc": round(accs[idx_b], 4),
                "merged_acc_raw": round(acc_raw, 4),
                "merged_acc_repair": round(acc_rep, 4),
                "newly_dead_rate_mean": round(newly_dead["mean"], 6),
                "newly_dead_rate_conv1": round(newly_dead["conv1"], 6),
                "newly_dead_rate_conv2": round(newly_dead["conv2"], 6),
                "newly_dead_rate_conv3": round(newly_dead["conv3"], 6),
                "ot_cost": round(mean_ot, 6),
                "ot_conv1": round(layer_ots["conv1"], 6),
                "ot_conv2": round(layer_ots["conv2"], 6),
                "ot_conv3": round(layer_ots["conv3"], 6),
                "ot_conv3_subsampled": round(ot_c_sub, 6),
                "delta_mw_uncentered": round(mw_u, 6),
                "delta_mw_uncentered_conv1": round(layer_mw_u["conv1"], 6),
                "delta_mw_uncentered_conv2": round(layer_mw_u["conv2"], 6),
                "delta_mw_uncentered_conv3": round(layer_mw_u["conv3"], 6),
                "tidal_uncentered": round(td_u, 6),
                "tidal_uncentered_conv1": round(layer_td_u["conv1"], 6),
                "tidal_uncentered_conv2": round(layer_td_u["conv2"], 6),
                "tidal_uncentered_conv3": round(layer_td_u["conv3"], 6),
                "delta_mw_centered": round(mw_c, 6),
                "delta_mw_centered_conv1": round(layer_mw_c["conv1"], 6),
                "delta_mw_centered_conv2": round(layer_mw_c["conv2"], 6),
                "delta_mw_centered_conv3": round(layer_mw_c["conv3"], 6),
                "delta_mw_centered_conv3_subsampled": round(mw_c_sub, 6),
                "tidal_centered": round(td_c, 6),
                "tidal_centered_conv1": round(layer_td_c["conv1"], 6),
                "tidal_centered_conv2": round(layer_td_c["conv2"], 6),
                "tidal_centered_conv3": round(layer_td_c["conv3"], 6),
                "drop_vs_host_raw": round(d_host_raw, 4),
                "drop_vs_host_repair": round(d_host_rep, 4),
                "drop_vs_mean_raw": round(d_mean_raw, 4),
                "drop_vs_mean_repair": round(d_mean_rep, 4),
            })

    np_arrays = {k: np.array(v, dtype=np.float64) for k, v in arrays.items()}
    return pair_indices, np_arrays, pair_records

def run_2x2_benchmark():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with open(__file__, "rb") as f_self:
            script_sha256 = hashlib.sha256(f_self.read()).hexdigest()
    except OSError:
        script_sha256 = "unavailable"

    cal_size = 512
    train_loader, cal_batch, test_loader = get_cifar10_loaders(cal_size=cal_size)

    configs = [
        (0.50, 11), (0.50, 12), (0.50, 13),
        (0.75, 21), (0.75, 22), (0.75, 23),
        (1.00, 31), (1.00, 32), (1.00, 33),
        (1.50, 41), (1.50, 42), (1.50, 43),
    ]
    n_models = len(configs)
    models, accs = [], []
    acts_uncentered, acts_centered = [], []
    model_summaries = []

    print(f"PREREGISTERED PRIMARY TEST: {PRIMARY_TEST} | Script-SHA256: {script_sha256[:16]}...")
    print(f"Training {n_models} heterogeneous models once on CIFAR-10 ({DEVICE})...")
    for w_mult, seed in configs:
        m = train_model(w_mult, seed, train_loader, epochs=18)
        acc = evaluate_accuracy(m, test_loader)
        a_uncent = m.extract_layer_activations(cal_batch, center=False)
        a_cent = m.extract_layer_activations(cal_batch, center=True)

        dead_stats = {k: f"{int((~mask).sum())}/{len(mask)}" for k, (_, mask) in a_uncent.items()}
        models.append(m)
        accs.append(acc)
        acts_uncentered.append(a_uncent)
        acts_centered.append(a_cent)
        model_summaries.append({
            "width_mult": w_mult,
            "seed": seed,
            "test_acc": round(acc, 4),
            "dead_channels": dead_stats,
        })
        print(f"  Model (width={w_mult:.2f}x, seed={seed}): test acc = {acc:.2f}% | dead channels = {dead_stats}")

    rng = np.random.default_rng(12345)
    directions = rng.standard_normal((2000, cal_size))

    pair_indices, np_arrays, pair_records = compute_all_pair_merges(
        models, accs, acts_uncentered, acts_centered, configs, cal_batch, test_loader, directions
    )

    wd_arr = np_arrays["width_diff"]
    ot_mean_arr = np_arrays["ot_cost"]
    dm_arr = np_arrays["newly_dead_rate"]

    # ==========================================================================
    # A. CONFIRMATORY PRIMARY TEST (no multiple-testing correction required)
    # ==========================================================================
    assert PRIMARY_TEST == ("cent", "conv3", "no_repair", "drop_vs_host")

    rho_primary, p_primary = mantel_permutation_test(
        np_arrays["mw_cent_conv3"],
        np_arrays["drop_host_raw"],
        pair_indices,
        n_models,
        cov_vecs=[wd_arr, np_arrays["ot_conv3"]],
    )

    primary_result = {
        "spec": list(PRIMARY_TEST),
        "description": "conv3, centered activations, no REPAIR, partial Spearman(delta_mw, drop_vs_host | width_diff, ot_conv3)",
        "rho": round(rho_primary, 6) if np.isfinite(rho_primary) else float("nan"),
        "p_mantel_unadjusted": round(p_primary, 6) if np.isfinite(p_primary) else float("nan"),
    }

    # ==========================================================================
    # B. EXPLORATORY ANALYSES (incl. BH-FDR & Holm-Bonferroni correction)
    # ==========================================================================
    exploratory_specs = [
        # 2x2 cells (3-layer mean)
        ("2x2_uncent_no_repair_mean", np_arrays["mw_uncent"], np_arrays["drop_host_raw"], [wd_arr, ot_mean_arr]),
        ("2x2_uncent_with_repair_mean", np_arrays["mw_uncent"], np_arrays["drop_host_rep"], [wd_arr, ot_mean_arr]),
        ("2x2_cent_no_repair_mean", np_arrays["mw_cent"], np_arrays["drop_host_raw"], [wd_arr, ot_mean_arr]),
        ("2x2_cent_with_repair_mean", np_arrays["mw_cent"], np_arrays["drop_host_rep"], [wd_arr, ot_mean_arr]),
        # 2x2 cells on conv3 (counterparts of the primary test)
        ("2x2_uncent_no_repair_conv3", np_arrays["mw_uncent_conv3"], np_arrays["drop_host_raw"], [wd_arr, np_arrays["ot_conv3"]]),
        ("2x2_uncent_with_repair_conv3", np_arrays["mw_uncent_conv3"], np_arrays["drop_host_rep"], [wd_arr, np_arrays["ot_conv3"]]),
        ("2x2_cent_with_repair_conv3", np_arrays["mw_cent_conv3"], np_arrays["drop_host_rep"], [wd_arr, np_arrays["ot_conv3"]]),
        # Layer gradient (centered, no REPAIR)
        ("layer_cent_no_repair_conv1", np_arrays["mw_cent_conv1"], np_arrays["drop_host_raw"], [wd_arr, np_arrays["ot_conv1"]]),
        ("layer_cent_no_repair_conv2", np_arrays["mw_cent_conv2"], np_arrays["drop_host_raw"], [wd_arr, np_arrays["ot_conv2"]]),
        # Subsampling control on conv3 (k=32 channels, 20 repeats)
        ("control_conv3_subsampled_k32", np_arrays["mw_cent_conv3_sub"], np_arrays["drop_host_raw"], [wd_arr, np_arrays["ot_conv3_sub"]]),
        # Newly-dead merge rate (irreversible ReLU deactivation)
        ("mechanism_newly_dead_cent_mean", np_arrays["mw_cent"], dm_arr, [wd_arr, ot_mean_arr]),
        ("mechanism_newly_dead_cent_conv3", np_arrays["mw_cent_conv3"], dm_arr, [wd_arr, np_arrays["ot_conv3"]]),
        # Tidal-stripping rate (centered, no REPAIR)
        ("tidal_cent_no_repair_mean", np_arrays["td_cent"], np_arrays["drop_host_raw"], [wd_arr, ot_mean_arr]),
        ("tidal_cent_no_repair_conv3", np_arrays["td_cent_conv3"], np_arrays["drop_host_raw"], [wd_arr, np_arrays["ot_conv3"]]),
        # Parent-mean as alternative target
        ("alt_target_parent_mean_cent_conv3", np_arrays["mw_cent_conv3"], np_arrays["drop_mean_raw"], [wd_arr, np_arrays["ot_conv3"]]),
    ]

    raw_rhos, raw_pvals = [], []
    for _, x_v, y_v, covs in exploratory_specs:
        r_val, p_val = mantel_permutation_test(x_v, y_v, pair_indices, n_models, cov_vecs=covs)
        raw_rhos.append(r_val)
        raw_pvals.append(p_val)

    p_bh_list, p_holm_list = adjust_pvalues_bh_holm(raw_pvals)

    exploratory_results = {}
    for (name, _, _, _), r_val, p_raw, p_bh, p_holm in zip(
        exploratory_specs, raw_rhos, raw_pvals, p_bh_list, p_holm_list
    ):
        exploratory_results[name] = {
            "rho": round(r_val, 6) if np.isfinite(r_val) else float("nan"),
            "p_mantel_raw": round(p_raw, 6) if np.isfinite(p_raw) else float("nan"),
            "p_bh_fdr": round(p_bh, 6) if np.isfinite(p_bh) else float("nan"),
            "p_holm": round(p_holm, 6) if np.isfinite(p_holm) else float("nan"),
        }

    # Baselines (raw correlations for orientation)
    r_ot_raw, p_ot_raw = mantel_permutation_test(ot_mean_arr, np_arrays["drop_host_raw"], pair_indices, n_models)
    r_ot3_raw, p_ot3_raw = mantel_permutation_test(np_arrays["ot_conv3"], np_arrays["drop_host_raw"], pair_indices, n_models)
    r_col, p_col = mantel_permutation_test(np_arrays["mw_cent"], np_arrays["td_cent"], pair_indices, n_models)

    # ==========================================================================
    # CONSOLE OUTPUT (strictly split into PRIMARY vs. EXPLORATORY)
    # ==========================================================================
    print("\n" + "#" * 94)
    print("1. CONFIRMATORY PRIMARY TEST (preregistered, no multiple-testing correction)")
    print("#" * 94)
    print(f"  Specification : {PRIMARY_TEST}")
    print(f"  Result        : rho = {rho_primary:+.4f} | p_mantel = {p_primary:.4f}")
    print(f"  [Baseline]    : OT_conv3 (raw) rho = {r_ot3_raw:+.4f} (p={p_ot3_raw:.4f}) | OT_mean (raw) rho = {r_ot_raw:+.4f} (p={p_ot_raw:.4f})")

    print("\n" + "#" * 94)
    print("2. EXPLORATORY ANALYSES (incl. Benjamini-Hochberg FDR & Holm-Bonferroni)")
    print("#" * 94)
    print(f"{'Test name':<38} | {'rho':>8} | {'p_raw':>8} | {'p_BH':>8} | {'p_Holm':>8}")
    print("-" * 94)
    for name, vals in exploratory_results.items():
        print(
            f"{name:<38} | {vals['rho']:+8.4f} | {vals['p_mantel_raw']:8.4f} | "
            f"{vals['p_bh_fdr']:8.4f} | {vals['p_holm']:8.4f}"
        )
    print("-" * 94)
    print(f"  Collinearity Δw_cent vs. tidal_cent   : rho = {r_col:+.4f} (p_mantel = {p_col:.4f})")
    print(
        f"  Mean host drop without REPAIR = {safe_nanmean(np_arrays['drop_host_raw']):.2f}% | "
        f"with REPAIR = {safe_nanmean(np_arrays['drop_host_rep']):.2f}% | "
        f"newly-dead = {safe_nanmean(dm_arr) * 100:.1f}%"
    )
    print("#" * 94)

    json_path = OUTPUT_DIR / "benchmark_2x2_v13_results.json"
    csv_path = OUTPUT_DIR / "benchmark_2x2_v13_results.csv"

    export_payload = sanitize_for_json({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": script_sha256,
        "device": str(DEVICE),
        "models": model_summaries,
        "primary": primary_result,
        "exploratory": exploratory_results,
        "baselines": {
            "ot_mean_vs_host_drop_raw": {"rho": round(r_ot_raw, 6) if np.isfinite(r_ot_raw) else None, "p_mantel": round(p_ot_raw, 6) if np.isfinite(p_ot_raw) else None},
            "ot_conv3_vs_host_drop_raw": {"rho": round(r_ot3_raw, 6) if np.isfinite(r_ot3_raw) else None, "p_mantel": round(p_ot3_raw, 6) if np.isfinite(p_ot3_raw) else None},
            "collinearity_mw_vs_tidal_centered": {"rho": round(r_col, 6) if np.isfinite(r_col) else None, "p_mantel": round(p_col, 6) if np.isfinite(p_col) else None},
        },
        "pair_results": pair_records,
    })

    with open(json_path, "w", encoding="utf-8") as f_json:
        json.dump(export_payload, f_json, indent=2, allow_nan=False)

    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(pair_records[0].keys()))
        writer.writeheader()
        writer.writerows(pair_records)

    print(f"\n[Export] Results saved to '{json_path}' and '{csv_path}'.")


if __name__ == "__main__":
    run_2x2_benchmark()
