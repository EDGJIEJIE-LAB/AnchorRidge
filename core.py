"""
Core implementation of AnchorRidgeForecaster:
Zero-Backprop, Closed-Form, Interpretable Time-Series Forecasting.

Mathematical formulation:
    y_hat = A_Y(x) + W_struct(x - A_X(x))

with strict validation-only routing (subject to a parsimony tolerance `parsimony_tol`
that favors simpler structures unless a richer tier delivers a meaningful validation gain):
  Tier 0 (0-1 param)  : Naive anchors {'last' (Repeat), 'mean', 'seasonal', convex blends}
  Tier 1 (<=2.5K)     : Folded Kronecker Ridge (A ⊗ I_w), solved via exact Gram contraction
  Tier 2 (L x H)      : Full Anchor-Centered Ridge via single-eigh ridge path sweep
  Tier 3 (STAR, O(C)) : Global cross-channel mean + local volatility context Ridge (if C > 1)
  Tier 4 (Hier-EB)    : Hierarchical Empirical-Bayes per-channel shrinkage Ridge:
                            W_c = W_shared + (G_c + lam_c * d_c * I)^{-1} (B_c - G_c W_shared)
                        with flat-window variance protection (no 1/eps explosion on sparse series).
"""

import math
import os
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


DEFAULT_LAMBDAS: Tuple[float, ...] = (
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    1e2,
    1e3,
    1e4,
    float("inf"),
)


def _check_finite(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Input '{name}' contains NaN or Inf values. Please impute/clean before fitting or predicting.")


def detect_period_acf(train_series: np.ndarray, min_p: int = 2, max_p: int = 200) -> int:
    """
    Deterministic dominant-period detector using channel-averaged FFT autocorrelation
    strictly on the training split. Returns 1 if no clear periodic peak (>= 0.25) exists.
    """
    T, C = train_series.shape
    max_lag = min(max_p, T // 4)
    if max_lag <= min_p:
        return 1
    step_c = max(1, C // 32)
    sub = train_series[:, ::step_c].astype(np.float64)
    sub = sub - sub.mean(axis=0, keepdims=True)
    nfft = 1 << (2 * T - 1).bit_length()
    F = np.fft.rfft(sub, n=nfft, axis=0)
    acf = np.fft.irfft(F * np.conj(F), n=nfft, axis=0)[: max_lag + 1]
    denom = np.maximum(acf[0:1, :], 1e-12)
    acf_norm = (acf / denom).mean(axis=1)

    best_lag = 1
    best_val = 0.25
    for lag in range(min_p + 1, max_lag):
        if acf_norm[lag] > acf_norm[lag - 1] and acf_norm[lag] >= acf_norm[lag + 1]:
            if acf_norm[lag] > best_val:
                best_val = acf_norm[lag]
                best_lag = lag
    return int(best_lag)


def compute_anchor_torch(
    x: torch.Tensor, pred_len: int, anchor: str, period: int = 24, alpha: float = 0.5
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute paired input-side and output-side zero/one-parameter anchors.

    Args:
        x: [N, L] float tensor
        pred_len: forecast horizon H
        anchor: one of {'last', 'mean', 'seasonal', 'blend_last_mean', 'blend_last_seasonal'}
        period: seasonal cycle length w
        alpha: blend weight in [0, 1] placed on 'last' for blended anchors

    Returns:
        (ax: [N, L], ay: [N, H])
    """
    N, L = x.shape
    H = pred_len
    if anchor == "last":
        last = x[:, -1:]
        return last.expand(N, L), last.expand(N, H)
    if anchor == "mean":
        mean = x.mean(dim=1, keepdim=True)
        return mean.expand(N, L), mean.expand(N, H)
    if anchor == "blend_last_mean":
        val = alpha * x[:, -1:] + (1.0 - alpha) * x.mean(dim=1, keepdim=True)
        return val.expand(N, L), val.expand(N, H)
    if anchor in ("seasonal", "blend_last_seasonal"):
        w = max(1, min(int(period), L))
        last_cycle = x[:, L - w :]
        reps_y = (H + w - 1) // w
        ay_s = last_cycle.repeat(1, reps_y)[:, :H]
        reps_x = (L + w - 1) // w
        ax_s_full = last_cycle.repeat(1, reps_x)
        ax_s = ax_s_full[:, ax_s_full.shape[1] - L :]
        if anchor == "seasonal":
            return ax_s, ay_s
        last = x[:, -1:]
        return alpha * last + (1.0 - alpha) * ax_s, alpha * last + (1.0 - alpha) * ay_s
    raise ValueError(f"Unknown anchor: {anchor}")


def solve_ridge_path(G: np.ndarray, B: np.ndarray, lambdas) -> Dict[float, np.ndarray]:
    """
    Exact closed-form Ridge solution W(lam) = (G + lam * mean_diag * I)^{-1} B
    for all candidate lambdas via a single symmetric eigendecomposition of G.
    """
    d_mean = float(np.mean(np.diag(G)))
    if d_mean <= 1e-15:
        return {lam: np.zeros_like(B) for lam in lambdas}
    eigvals, Q = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, 0.0)
    QtB = Q.T @ B
    sols = {}
    for lam in lambdas:
        if math.isinf(lam):
            sols[lam] = np.zeros_like(B)
        else:
            inv_d = 1.0 / (eigvals + lam * d_mean)
            sols[lam] = Q @ (inv_d[:, None] * QtB)
    return sols


def contract_gram_folded(G_full: np.ndarray, B_full: np.ndarray, fold_w: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Kronecker phase-diagonal contraction:
        (G_folded)_{i,j} = sum_{r=0}^{w-1} (G_full)_{i*w+r, j*w+r}
        (B_folded)_{i,k} = sum_{r=0}^{w-1} (B_full)_{i*w+r, k*w+r}
    Yields exact Folded Ridge Gram stats from a single full-matrix pass in <0.1 ms.
    """
    L = G_full.shape[0]
    H = B_full.shape[1]
    if L % fold_w != 0 or H % fold_w != 0:
        raise ValueError(f"fold_w={fold_w} must divide both L={L} and H={H}")
    n = L // fold_w
    m = H // fold_w
    G_f = np.einsum("irjr->ij", G_full.reshape(n, fold_w, n, fold_w))
    B_f = np.einsum("irkr->ik", B_full.reshape(n, fold_w, m, fold_w))
    return G_f, B_f


def _val_mse_from_gram(
    W: Optional[np.ndarray], G_v: np.ndarray, B_v: np.ndarray, S_v: float, n_rows_v: int, pred_len: int
) -> float:
    denom = float(n_rows_v * pred_len)
    if W is None or W.size == 0:
        return S_v / denom
    val = (S_v - 2.0 * float(np.sum(W * B_v)) + float(np.sum(W * (G_v @ W)))) / denom
    return max(0.0, val)


def _candidate_fold_ws(seq_len: int, pred_len: int, base_period: int, max_params: int = 2500) -> List[int]:
    g = math.gcd(seq_len, pred_len)
    cands = set()
    for w in (2, 4, 6, 8, 12, 16, 24, 48, 96, 144, base_period):
        if w >= 2 and g % w == 0:
            if (seq_len // w) * (pred_len // w) <= max_params:
                cands.add(w)
    return sorted(cands)


def _safe_window_scale(xb: torch.Tensor, flat_tol: float = 1e-2) -> torch.Tensor:
    """
    Safe RevIN-style local standard deviation for xb: [B, L, C].
    Prevents 1/eps residual explosion on flat, sparse, or intermittent constant windows:
    whenever local std < flat_tol (in standardized units), falls back to scale = 1.0.
    """
    raw_std = xb.std(dim=1, keepdim=True, unbiased=False)
    return torch.where(raw_std < flat_tol, torch.ones_like(raw_std), raw_std)


def _extract_star_features(xb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    O(C) cross-channel context features (inspired by SOFTS STAR):
    own last-centered series + downsampled global channel mean + rolling local volatility.
    Args:
        xb: [B, L, C]
    Returns:
        feat: [B*C, L + L_ds + L_vol], last: [B*C, 1]
    """
    B, L, C = xb.shape
    x_flat = xb.permute(0, 2, 1).reshape(B * C, L)
    last = x_flat[:, -1:]
    dx = x_flat - last

    ds_g = 4 if L % 4 == 0 else (2 if L % 2 == 0 else 1)
    g_mean = xb.mean(dim=2, keepdim=True)
    g_c = (g_mean - g_mean[:, -1:, :]).expand(B, L, C).permute(0, 2, 1).reshape(B * C, L)
    g_ds = g_c.reshape(B * C, L // ds_g, ds_g).mean(dim=2)

    ds_v = 8 if L % 8 == 0 else (4 if L % 4 == 0 else (2 if L % 2 == 0 else 1))
    if L > 1:
        abs_diff = torch.abs(dx[:, 1:] - dx[:, :-1])
        abs_diff = torch.cat([abs_diff, abs_diff[:, -1:]], dim=1)
    else:
        abs_diff = torch.zeros_like(dx)
    vol = abs_diff.reshape(B * C, L // ds_v, ds_v).mean(dim=2)
    vol = vol - vol.mean(dim=1, keepdim=True)  # zero-mean relative volatility profile (no spurious drift intercept)

    feat = torch.cat([dx, g_ds, vol], dim=1)
    return feat, last


class AnchorRidgeForecaster:
    """
    Zero-backprop, closed-form, interpretable time-series forecaster with validation-only routing.

    Modes:
      - "light" : Strict parameter budget (<= max_light_params, default 2,500).
                  Routes among 0/1-param Naive Anchors & Folded Kronecker Ridge (A ⊗ I_w).
      - "auto"  : Best overall accuracy with Occam's-razor parsimony (`parsimony_tol`).
                  Evaluates tiers in increasing complexity:
                    Naive Anchors -> Folded Ridge -> Full Ridge -> STAR Context -> Hierarchical Per-Channel
                  and upgrades tier only if validation MSE improves by >= `parsimony_tol`.
      - "full"  : Anchor-Centered Full Linear Ridge (with lambda=inf shrinking cleanly to Naive Anchor).
      - "hier"  : Hierarchical Empirical-Bayes Per-Channel Shrinkage Ridge.
      - "star"  : Global STAR Cross-Channel Context Ridge.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        mode: str = "auto",
        period: Union[int, str] = "auto",
        max_light_params: int = 2500,
        max_hier_channels: int = 64,
        min_hier_val_windows: int = 1000,
        parsimony_tol: float = 0.005,
        flat_std_tol: float = 1e-2,
        train_stride: Optional[int] = None,
        lambdas: Tuple[float, ...] = DEFAULT_LAMBDAS,
        use_gpu: bool = True,
    ):
        if mode not in ("auto", "light", "full", "hier", "star"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.mode = mode
        self.period_cfg = period
        self.max_light_params = int(max_light_params)
        self.max_hier_channels = int(max_hier_channels)
        self.min_hier_val_windows = int(min_hier_val_windows)
        self.parsimony_tol = float(parsimony_tol)
        self.flat_std_tol = float(flat_std_tol)
        self.train_stride = train_stride
        self.lambdas = tuple(lambdas)
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

        # Fitted state
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_std: Optional[np.ndarray] = None
        self.channels: int = 0
        self.eff_period: int = 1
        self.selected: Dict = {}
        self.tier_val_mses: Dict[str, float] = {}
        self.W: Optional[np.ndarray] = None
        self.fit_seconds: float = 0.0

    @staticmethod
    def _ensure_2d(arr: np.ndarray, name: str = "data") -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32)
        _check_finite(arr, name)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D array [T, C] for '{name}', got shape {arr.shape}")
        return arr

    def _apply_scale(self, arr: np.ndarray) -> np.ndarray:
        if self.scaler_mean is None:
            return arr.astype(np.float32, copy=False)
        return ((arr - self.scaler_mean) / self.scaler_std).astype(np.float32)

    def _choose_stride(self, n_win: int, C: int) -> int:
        if self.train_stride is not None:
            return max(1, int(self.train_stride))
        total_rows = n_win * C
        if total_rows <= 400_000:
            return 1
        if total_rows <= 1_500_000:
            return 2
        return 4

    @torch.no_grad()
    def _accumulate_all_anchors(self, arr: np.ndarray, anchor_cands, stride: int):
        arr_t = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)
        T, C = arr_t.shape
        L, H = self.seq_len, self.pred_len
        n_win = T - L - H + 1
        indices = torch.arange(0, n_win, stride, device=self.device, dtype=torch.long)
        offsets = torch.arange(L + H, device=self.device, dtype=torch.long)[None, :]
        win_bs = max(1, 32768 // C)

        stats = {
            (anc, alp): {
                "G": torch.zeros((L, L), device=self.device, dtype=torch.float64),
                "B": torch.zeros((L, H), device=self.device, dtype=torch.float64),
                "S": 0.0,
                "n": 0,
            }
            for anc, alp in anchor_cands
        }
        for s in range(0, len(indices), win_bs):
            idx = indices[s : s + win_bs]
            win = arr_t[idx[:, None] + offsets].permute(0, 2, 1).reshape(-1, L + H)
            xb, yb = win[:, :L], win[:, L:]
            nb = xb.shape[0]
            for anc, alp in anchor_cands:
                ax, ay = compute_anchor_torch(xb, H, anc, self.eff_period, alp)
                dx, dy = xb - ax, yb - ay
                st = stats[(anc, alp)]
                st["G"] += (dx.T @ dx).to(torch.float64)
                st["B"] += (dx.T @ dy).to(torch.float64)
                st["S"] += float(torch.sum(dy.to(torch.float64) ** 2).item())
                st["n"] += nb

        return {
            k: {"G": st["G"].cpu().numpy(), "B": st["B"].cpu().numpy(), "S": st["S"], "n": st["n"]}
            for k, st in stats.items()
        }

    @torch.no_grad()
    def _eval_zero_anchors(self, val_arr: np.ndarray) -> Dict:
        anchor_zero_cands = [("last", 1.0), ("mean", 0.0)]
        if self.eff_period > 1:
            anchor_zero_cands.append(("seasonal", 0.0))
            for alpha in (0.25, 0.5, 0.75):
                anchor_zero_cands.append(("blend_last_seasonal", alpha))
        for alpha in (0.25, 0.5, 0.75):
            anchor_zero_cands.append(("blend_last_mean", alpha))

        zero_S = {k: 0.0 for k in anchor_zero_cands}
        zero_n = 0
        va_t = torch.from_numpy(val_arr).to(device=self.device, dtype=torch.float32)
        L, H = self.seq_len, self.pred_len
        n_va = va_t.shape[0] - L - H + 1
        off = torch.arange(L + H, device=self.device, dtype=torch.long)[None, :]
        bs = max(1, 32768 // self.channels)
        for s in range(0, n_va, bs):
            end = min(n_va, s + bs)
            idx = torch.arange(s, end, device=self.device, dtype=torch.long)
            win = va_t[idx[:, None] + off].permute(0, 2, 1).reshape(-1, L + H)
            xb, yb = win[:, :L], win[:, L:]
            zero_n += xb.shape[0]
            for anc, alp in anchor_zero_cands:
                _, ay = compute_anchor_torch(xb, H, anc, self.eff_period, alp)
                dy = (yb - ay).to(torch.float64)
                zero_S[(anc, alp)] += float(torch.sum(dy * dy).item())

        best = {"val_mse": float("inf")}
        for anc, alp in anchor_zero_cands:
            vmse = zero_S[(anc, alp)] / float(zero_n * H)
            if vmse < best["val_mse"]:
                best = {
                    "val_mse": vmse,
                    "anchor": anc,
                    "structure": "zero",
                    "period": self.eff_period,
                    "alpha": alp,
                    "fold_w": 1,
                    "lam": float("inf"),
                    "W": None,
                }
        return best

    @torch.no_grad()
    def _fit_star_candidate(self, train_arr: np.ndarray, val_arr: np.ndarray, stride: int) -> Dict:
        L, H = self.seq_len, self.pred_len
        C = train_arr.shape[1]

        def build(arr, st):
            arr_t = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)
            n_win = arr_t.shape[0] - L - H + 1
            indices = torch.arange(0, n_win, st, device=self.device, dtype=torch.long)
            offsets = torch.arange(L + H, device=self.device, dtype=torch.long)[None, :]
            win_bs = max(1, 16384 // C)
            G = B = None
            S_y = 0.0
            n_rows = 0
            for s in range(0, len(indices), win_bs):
                idx = indices[s : s + win_bs]
                win = arr_t[idx[:, None] + offsets]
                xb = win[:, :L, :]
                yb = win[:, L:, :].permute(0, 2, 1).reshape(-1, H)
                feat, last = _extract_star_features(xb)
                dy = yb - last
                if G is None:
                    D = feat.shape[1]
                    G = torch.zeros((D, D), device=self.device, dtype=torch.float64)
                    B = torch.zeros((D, H), device=self.device, dtype=torch.float64)
                G += (feat.T @ feat).to(torch.float64)
                B += (feat.T @ dy).to(torch.float64)
                S_y += float(torch.sum(dy.to(torch.float64) ** 2).item())
                n_rows += feat.shape[0]
            return G.cpu().numpy(), B.cpu().numpy(), S_y, n_rows

        G_tr, B_tr, _, _ = build(train_arr, stride)
        G_va, B_va, S_va, n_va = build(val_arr, 1)
        sols = solve_ridge_path(G_tr, B_tr, self.lambdas)
        best_lam = min(self.lambdas, key=lambda l: _val_mse_from_gram(sols[l], G_va, B_va, S_va, n_va, H))
        best_vmse = _val_mse_from_gram(sols[best_lam], G_va, B_va, S_va, n_va, H)
        struct = "zero" if math.isinf(best_lam) else "star"
        return {
            "val_mse": best_vmse,
            "anchor": "last",
            "structure": struct,
            "period": self.eff_period,
            "alpha": 1.0,
            "fold_w": 1,
            "lam": best_lam,
            "W": None if struct == "zero" else sols[best_lam].astype(np.float32),
        }

    @torch.no_grad()
    def _fit_hier_candidate(self, train_arr: np.ndarray, val_arr: np.ndarray, stride: int) -> Dict:
        """
        Hierarchical Empirical-Bayes Per-Channel Shrinkage Ridge:
            W_c = W_shared + (G_c + lam_c * d_c * I)^{-1} (B_c - G_c W_shared)
        Uses `_safe_window_scale` so flat/zero windows never cause 1/eps explosion.
        """
        L, H = self.seq_len, self.pred_len
        C = train_arr.shape[1]
        D = L + 1
        tr_t = torch.from_numpy(train_arr).to(device=self.device, dtype=torch.float32)
        va_t = torch.from_numpy(val_arr).to(device=self.device, dtype=torch.float32)
        off = torch.arange(L + H, device=self.device, dtype=torch.long)[None, :]

        n_tr = tr_t.shape[0] - L - H + 1
        idx_tr = torch.arange(0, n_tr, stride, device=self.device, dtype=torch.long)
        G_tr = torch.zeros((C, D, D), device=self.device, dtype=torch.float64)
        B_tr = torch.zeros((C, D, H), device=self.device, dtype=torch.float64)
        bs = max(1, 8192 // C)
        for s in range(0, len(idx_tr), bs):
            w = tr_t[idx_tr[s : s + bs, None] + off]
            xb, yb = w[:, :L, :], w[:, L:, :]
            last = xb[:, -1:, :]
            scale = _safe_window_scale(xb, self.flat_std_tol)
            xn = (xb - last) / scale
            yn = (yb - last) / scale
            ones = torch.ones((xb.shape[0], 1, C), device=self.device, dtype=torch.float32)
            feat = torch.cat([xn, ones], dim=1).permute(2, 0, 1)  # [C, b, D]
            yt = yn.permute(2, 0, 1)  # [C, b, H]
            G_tr += torch.bmm(feat.transpose(1, 2), feat).to(torch.float64)
            B_tr += torch.bmm(feat.transpose(1, 2), yt).to(torch.float64)

        G_tr_np = G_tr.cpu().numpy()
        B_tr_np = B_tr.cpu().numpy()
        sols_sh = solve_ridge_path(G_tr_np.sum(axis=0), B_tr_np.sum(axis=0), self.lambdas)

        n_va = va_t.shape[0] - L - H + 1
        idx_va = torch.arange(0, n_va, 1, device=self.device, dtype=torch.long)
        val_chunks = []
        total_va_elems = 0
        for s in range(0, len(idx_va), bs):
            w = va_t[idx_va[s : s + bs, None] + off]
            xb, yb = w[:, :L, :], w[:, L:, :]
            last = xb[:, -1:, :]
            scale = _safe_window_scale(xb, self.flat_std_tol)
            xn = (xb - last) / scale
            ones = torch.ones((xb.shape[0], 1, C), device=self.device, dtype=torch.float32)
            feat = torch.cat([xn, ones], dim=1)  # [b, D, C]
            val_chunks.append((feat, last, scale, yb))
            total_va_elems += yb.numel()

        best_sh_err = float("inf")
        W_sh_best = None
        for lam, W in sols_sh.items():
            Wt = torch.from_numpy(W.astype(np.float32)).to(self.device)
            err = 0.0
            for feat, last, scale, yb in val_chunks:
                pred = last + torch.einsum("bdc,dh->bhc", feat, Wt) * scale
                err += float(torch.sum((pred - yb).to(torch.float64) ** 2).item())
            if err < best_sh_err:
                best_sh_err = err
                W_sh_best = W

        W_hier = np.zeros((C, D, H), dtype=np.float32)
        total_hier_err = 0.0
        for c in range(C):
            Gc = G_tr_np[c]
            Bc_res = B_tr_np[c] - Gc @ W_sh_best
            sols_c = solve_ridge_path(Gc, Bc_res, self.lambdas)
            best_c_err = float("inf")
            best_Wc = W_sh_best
            for lam, dW in sols_c.items():
                Wc = (W_sh_best + dW).astype(np.float32)
                Wt = torch.from_numpy(Wc).to(self.device)
                err = 0.0
                for feat, last, scale, yb in val_chunks:
                    pred_c = last[:, :, c] + (feat[:, :, c] @ Wt) * scale[:, :, c]
                    err += float(torch.sum((pred_c - yb[:, :, c]).to(torch.float64) ** 2).item())
                if err < best_c_err:
                    best_c_err = err
                    best_Wc = Wc
            W_hier[c] = best_Wc
            total_hier_err += best_c_err

        return {
            "val_mse": total_hier_err / float(total_va_elems),
            "anchor": "revin_last",
            "structure": "hier",
            "period": self.eff_period,
            "alpha": 1.0,
            "fold_w": 1,
            "lam": -1.0,
            "W": W_hier,
        }

    def _should_upgrade(self, cand_vmse: float, best_vmse: float) -> bool:
        """Occam's-razor tier upgrade rule: require relative improvement >= parsimony_tol."""
        if math.isinf(best_vmse):
            return True
        return cand_vmse < best_vmse * (1.0 - self.parsimony_tol)

    def fit(self, train_data: np.ndarray, val_data: np.ndarray, auto_scale: bool = True) -> "AnchorRidgeForecaster":
        """
        Fit closed-form AnchorRidge strictly using train_data for weights and val_data for routing.
        For exact TSLib alignment, val_data should include the last `seq_len` steps of train_data
        as its leading lookback context (or use `fit_from_series`).
        """
        t0 = time.perf_counter()
        tr_raw = self._ensure_2d(train_data, "train_data")
        va_raw = self._ensure_2d(val_data, "val_data")
        if tr_raw.shape[1] != va_raw.shape[1]:
            raise ValueError(f"Channel mismatch: train C={tr_raw.shape[1]} vs val C={va_raw.shape[1]}")
        self.channels = tr_raw.shape[1]

        if auto_scale:
            self.scaler_mean = tr_raw.mean(axis=0, keepdims=True).astype(np.float64)
            std = tr_raw.std(axis=0, keepdims=True).astype(np.float64)
            self.scaler_std = np.where(std < 1e-8, 1.0, std)
            tr = self._apply_scale(tr_raw)
            va = self._apply_scale(va_raw)
        else:
            self.scaler_mean = None
            self.scaler_std = None
            tr, va = tr_raw, va_raw

        n_tr_win = tr.shape[0] - self.seq_len - self.pred_len + 1
        n_va_win = va.shape[0] - self.seq_len - self.pred_len + 1
        if n_tr_win <= 0 or n_va_win <= 0:
            raise ValueError(
                f"Split too short for seq_len={self.seq_len}, pred_len={self.pred_len}: "
                f"train_T={tr.shape[0]}, val_T={va.shape[0]}"
            )

        if self.period_cfg == "auto":
            self.eff_period = detect_period_acf(tr)
        else:
            self.eff_period = max(1, int(self.period_cfg))

        stride = self._choose_stride(n_tr_win, self.channels)
        self.tier_val_mses = {}

        if self.mode == "hier":
            best = self._fit_hier_candidate(tr, va, stride)
            self.tier_val_mses["hier"] = best["val_mse"]
        elif self.mode == "star":
            best = self._fit_star_candidate(tr, va, stride)
            self.tier_val_mses["star"] = best["val_mse"]
        else:
            # Tier 0: 0/1-param Naive Anchors
            best_zero = self._eval_zero_anchors(va)
            self.tier_val_mses["zero"] = best_zero["val_mse"]
            best = best_zero

            # Single-pass Gram accumulation for Folded & Full Ridge
            anchor_ridge_cands = [("last", 1.0), ("mean", 0.0)]
            if self.eff_period > 1:
                anchor_ridge_cands.append(("seasonal", 0.0))

            tr_stats = self._accumulate_all_anchors(tr, anchor_ridge_cands, stride)
            va_stats = self._accumulate_all_anchors(va, anchor_ridge_cands, 1)

            # Tier 1: Folded Kronecker Ridge (<= max_light_params)
            if self.mode in ("light", "auto"):
                fold_ws = _candidate_fold_ws(self.seq_len, self.pred_len, self.eff_period, self.max_light_params)
                best_fold = {"val_mse": float("inf")}
                for anc, alp in anchor_ridge_cands:
                    st_tr, st_va = tr_stats[(anc, alp)], va_stats[(anc, alp)]
                    for fw in fold_ws:
                        G_tr, B_tr = contract_gram_folded(st_tr["G"], st_tr["B"], fw)
                        G_va, B_va = contract_gram_folded(st_va["G"], st_va["B"], fw)
                        sols = solve_ridge_path(G_tr, B_tr, self.lambdas)
                        for lam, W in sols.items():
                            if math.isinf(lam):
                                continue
                            vmse = _val_mse_from_gram(W, G_va, B_va, st_va["S"], st_va["n"], self.pred_len)
                            if vmse < best_fold["val_mse"]:
                                best_fold = {
                                    "val_mse": vmse,
                                    "anchor": anc,
                                    "structure": "folded",
                                    "period": self.eff_period,
                                    "alpha": alp,
                                    "fold_w": fw,
                                    "lam": lam,
                                    "W": W.astype(np.float32),
                                }
                if not math.isinf(best_fold["val_mse"]):
                    self.tier_val_mses["folded"] = best_fold["val_mse"]
                    if self._should_upgrade(best_fold["val_mse"], best["val_mse"]):
                        best = best_fold

            # Tier 2: Full Anchor-Centered Ridge
            if self.mode in ("full", "auto"):
                best_full = {"val_mse": float("inf")}
                for anc, alp in anchor_ridge_cands:
                    st_tr, st_va = tr_stats[(anc, alp)], va_stats[(anc, alp)]
                    sols = solve_ridge_path(st_tr["G"], st_tr["B"], self.lambdas)
                    for lam, W in sols.items():
                        if math.isinf(lam):
                            continue
                        vmse = _val_mse_from_gram(W, st_va["G"], st_va["B"], st_va["S"], st_va["n"], self.pred_len)
                        if vmse < best_full["val_mse"]:
                            best_full = {
                                "val_mse": vmse,
                                "anchor": anc,
                                "structure": "full",
                                "period": self.eff_period,
                                "alpha": alp,
                                "fold_w": 1,
                                "lam": lam,
                                "W": W.astype(np.float32),
                            }
                if not math.isinf(best_full["val_mse"]):
                    self.tier_val_mses["full"] = best_full["val_mse"]
                    if self._should_upgrade(best_full["val_mse"], best["val_mse"]):
                        best = best_full

            # Tier 3 & Tier 4: Cross-channel STAR & Hierarchical Per-Channel Shrinkage
            if self.mode == "auto" and self.channels > 1:
                cand_star = self._fit_star_candidate(tr, va, stride)
                self.tier_val_mses["star"] = cand_star["val_mse"]
                if cand_star["structure"] != "zero" and self._should_upgrade(cand_star["val_mse"], best["val_mse"]):
                    best = cand_star

                if self.channels <= self.max_hier_channels and n_va_win >= self.min_hier_val_windows:
                    cand_hier = self._fit_hier_candidate(tr, va, stride)
                    self.tier_val_mses["hier"] = cand_hier["val_mse"]
                    if self._should_upgrade(cand_hier["val_mse"], best["val_mse"]):
                        best = cand_hier

        self.W = best.pop("W")
        self.selected = best
        self.fit_seconds = time.perf_counter() - t0
        return self

    def fit_from_series(
        self, full_series: np.ndarray, train_ratio: float = 0.7, val_ratio: float = 0.1, auto_scale: bool = True
    ) -> np.ndarray:
        """Standard TSLib-style chronological 7:1:2 split with exact `seq_len` lookback overlap."""
        arr = self._ensure_2d(full_series, "full_series")
        n = len(arr)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_split = arr[:n_train]
        val_split = arr[n_train - self.seq_len : n_train + n_val]
        test_split = arr[n_train + n_val - self.seq_len :]
        self.fit(train_split, val_split, auto_scale=auto_scale)
        return test_split

    @torch.no_grad()
    def predict(self, x_windows: np.ndarray, return_original_scale: bool = True) -> np.ndarray:
        """
        Predict future windows.
        Args:
            x_windows: [B, seq_len, C] (or [seq_len, C] / [seq_len] for a single sample)
            return_original_scale: if True and auto_scale=True was used, returns predictions in original units.
        """
        if not self.selected:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        x = np.asarray(x_windows, dtype=np.float32)
        _check_finite(x, "x_windows")

        squeeze_batch = False
        squeeze_channel = False
        if x.ndim == 1:
            x = x[None, :, None]
            squeeze_batch = True
            squeeze_channel = True
        elif x.ndim == 2:
            x = x[None, :, :]
            squeeze_batch = True
        elif x.ndim != 3:
            raise ValueError(f"Expected 1D/2D/3D x_windows, got shape {x.shape}")

        if x.shape[1] != self.seq_len or x.shape[2] != self.channels:
            raise ValueError(
                f"Expected x_windows shape [B, {self.seq_len}, {self.channels}], got {tuple(x.shape)}"
            )

        if self.scaler_mean is not None:
            x_in = ((x - self.scaler_mean[None, :, :]) / self.scaler_std[None, :, :]).astype(np.float32)
        else:
            x_in = x

        xb = torch.from_numpy(x_in).to(device=self.device, dtype=torch.float32)
        pred = self._forward_scaled_tensor(xb)
        out = pred.cpu().numpy()

        if return_original_scale and self.scaler_mean is not None:
            out = out * self.scaler_std[None, :, :] + self.scaler_mean[None, :, :]
        if squeeze_batch:
            out = out[0]
        if squeeze_channel:
            out = out[:, 0]
        return out

    def _forward_scaled_tensor(self, xb: torch.Tensor) -> torch.Tensor:
        """Core PyTorch forward pass on scaled tensor [B, L, C] -> [B, H, C]."""
        B, L, C = xb.shape
        H = self.pred_len
        struct = self.selected["structure"]
        anc = self.selected["anchor"]
        alp = self.selected["alpha"]

        if struct == "hier":
            last = xb[:, -1:, :]
            scale = _safe_window_scale(xb, self.flat_std_tol)
            xn = (xb - last) / scale
            ones = torch.ones((B, 1, C), device=xb.device, dtype=xb.dtype)
            feat = torch.cat([xn, ones], dim=1)  # [B, L+1, C]
            Wt = torch.from_numpy(self.W).to(device=xb.device, dtype=xb.dtype)
            return last + torch.einsum("bdc,cdh->bhc", feat, Wt) * scale

        if struct == "star":
            feat, last = _extract_star_features(xb)
            Wt = torch.from_numpy(self.W).to(device=xb.device, dtype=xb.dtype)
            pred_flat = last + feat @ Wt
            return pred_flat.reshape(B, C, H).permute(0, 2, 1)

        x_flat = xb.permute(0, 2, 1).reshape(B * C, L)
        ax, ay = compute_anchor_torch(x_flat, H, anc, self.eff_period, alp)
        if struct == "zero":
            y_flat = ay
        elif struct == "full":
            Wt = torch.from_numpy(self.W).to(device=xb.device, dtype=xb.dtype)
            y_flat = ay + (x_flat - ax) @ Wt
        elif struct == "folded":
            fw = self.selected["fold_w"]
            n, m = L // fw, H // fw
            Wt = torch.from_numpy(self.W).to(device=xb.device, dtype=xb.dtype)
            dx = (x_flat - ax).reshape(B * C, n, fw)
            dy = torch.einsum("knw,nm->kmw", dx, Wt).reshape(B * C, H)
            y_flat = ay + dy
        else:
            raise ValueError(f"Unknown structure: {struct}")
        return y_flat.reshape(B, C, H).permute(0, 2, 1)

    @torch.no_grad()
    def evaluate(self, test_data: np.ndarray, scaled_space: bool = True) -> Dict[str, float]:
        """
        Exact drop_last=False sliding-window evaluation on test_data [T_test, C].
        Also reports Repeat (Last-Value) and SeasonalNaive MSE/MAE on the exact same windows.
        """
        te_raw = self._ensure_2d(test_data, "test_data")
        te = self._apply_scale(te_raw) if (scaled_space and self.scaler_mean is not None) else te_raw
        T, C = te.shape
        L, H = self.seq_len, self.pred_len
        n_win = T - L - H + 1
        if n_win <= 0:
            raise ValueError(f"test_data too short: T={T}, need >= {L + H}")

        bs = max(1, 16384 // C)
        offsets = np.arange(L + H, dtype=np.int64)[None, :]
        sq = ab = sq_rep = ab_rep = sq_seas = ab_seas = 0.0
        tot = 0
        w = max(1, min(self.eff_period, L))

        for s in range(0, n_win, bs):
            end = min(n_win, s + bs)
            idx = np.arange(s, end, dtype=np.int64)
            win = te[idx[:, None] + offsets]
            xb_in = te_raw[idx[:, None] + np.arange(L, dtype=np.int64)[None, :]]
            yb = win[:, L:, :].astype(np.float64)

            pred = self.predict(xb_in, return_original_scale=not scaled_space).astype(np.float64)
            diff = pred - yb
            sq += float(np.sum(diff * diff))
            ab += float(np.sum(np.abs(diff)))

            xb_eval = win[:, :L, :].astype(np.float64)
            rep = np.broadcast_to(xb_eval[:, -1:, :], yb.shape)
            d_r = rep - yb
            sq_rep += float(np.sum(d_r * d_r))
            ab_rep += float(np.sum(np.abs(d_r)))

            last_cyc = xb_eval[:, L - w :, :]
            seas = np.tile(last_cyc, (1, (H + w - 1) // w, 1))[:, :H, :]
            d_s = seas - yb
            sq_seas += float(np.sum(d_s * d_s))
            ab_seas += float(np.sum(np.abs(d_s)))

            tot += diff.size

        return {
            "mse": sq / tot,
            "mae": ab / tot,
            "rmse": math.sqrt(sq / tot),
            "repeat_mse": sq_rep / tot,
            "repeat_mae": ab_rep / tot,
            "seasonal_mse": sq_seas / tot,
            "seasonal_mae": ab_seas / tot,
            "n_test_windows": n_win,
        }

    def benchmark_cpu_latency_ms(self, repeats: int = 30) -> float:
        """Measure single-sample pure-CPU inference latency (ms/sample)."""
        orig_device = self.device
        self.device = torch.device("cpu")
        try:
            x_dummy = np.random.randn(1, self.seq_len, self.channels).astype(np.float32)
            for _ in range(3):
                _ = self.predict(x_dummy, return_original_scale=False)
            t0 = time.perf_counter()
            for _ in range(repeats):
                _ = self.predict(x_dummy, return_original_scale=False)
            t1 = time.perf_counter()
            return (t1 - t0) * 1000.0 / repeats
        finally:
            self.device = orig_device

    def count_parameters(self) -> int:
        extra = 1 if self.selected.get("anchor", "").startswith("blend_") else 0
        return (0 if self.W is None else int(self.W.size)) + extra

    def summary(self) -> str:
        s = self.selected
        return (
            f"AnchorRidgeForecaster(L={self.seq_len}, H={self.pred_len}, C={self.channels}, mode={self.mode})\n"
            f"  Selected   : anchor={s.get('anchor')}, structure={s.get('structure')}, "
            f"fold_w={s.get('fold_w')}, period={self.eff_period}, lam={s.get('lam')}\n"
            f"  Parameters : {self.count_parameters():,}\n"
            f"  Val MSE    : {s.get('val_mse', float('nan')):.5f}\n"
            f"  Fit Time   : {self.fit_seconds:.2f}s on {self.device}"
        )

    def save(self, filepath: str) -> None:
        parent = os.path.dirname(os.path.abspath(filepath))
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(
            {
                "version": "0.1.0",
                "seq_len": self.seq_len,
                "pred_len": self.pred_len,
                "mode": self.mode,
                "parsimony_tol": self.parsimony_tol,
                "flat_std_tol": self.flat_std_tol,
                "channels": self.channels,
                "eff_period": self.eff_period,
                "scaler_mean": self.scaler_mean,
                "scaler_std": self.scaler_std,
                "selected": self.selected,
                "tier_val_mses": self.tier_val_mses,
                "W": self.W,
            },
            filepath,
        )

    @classmethod
    def load(cls, filepath: str, use_gpu: bool = True) -> "AnchorRidgeForecaster":
        ckpt = torch.load(filepath, map_location="cpu", weights_only=False)
        obj = cls(
            ckpt["seq_len"],
            ckpt["pred_len"],
            mode=ckpt["mode"],
            parsimony_tol=ckpt.get("parsimony_tol", 0.003),
            flat_std_tol=ckpt.get("flat_std_tol", 1e-2),
            use_gpu=use_gpu,
        )
        obj.channels = ckpt["channels"]
        obj.eff_period = ckpt["eff_period"]
        obj.scaler_mean = ckpt["scaler_mean"]
        obj.scaler_std = ckpt["scaler_std"]
        obj.selected = ckpt["selected"]
        obj.tier_val_mses = ckpt.get("tier_val_mses", {})
        obj.W = ckpt["W"]
        return obj


class TSLibAnchorRidge(nn.Module):
    """
    Drop-in PyTorch nn.Module wrapper for Time-Series-Library (TSLib) compatibility.
    Wrap a fitted `AnchorRidgeForecaster` to run standard TSLib `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)`.
    """

    def __init__(self, forecaster: AnchorRidgeForecaster):
        super().__init__()
        self.forecaster = forecaster
        self.pred_len = forecaster.pred_len
        if forecaster.W is not None:
            self.register_buffer("weight_buf", torch.from_numpy(forecaster.W.copy()))
        else:
            self.register_buffer("weight_buf", torch.zeros(0))

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.forecaster._forward_scaled_tensor(x_enc)[:, -self.pred_len :, :]
