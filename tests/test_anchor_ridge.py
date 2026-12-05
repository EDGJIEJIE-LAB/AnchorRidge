"""Comprehensive unit tests for AnchorRidgeForecaster and mathematical identities."""

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from anchor_ridge import (
    AnchorRidgeForecaster,
    TSLibAnchorRidge,
    contract_gram_folded,
    detect_period_acf,
    solve_ridge_path,
)


class TestAnchorRidge(unittest.TestCase):
    def test_gram_contraction_identity(self):
        """Verify contract_gram_folded matches direct folded matrix multiplication to machine precision."""
        rng = np.random.default_rng(0)
        N, L, H, w = 64, 48, 24, 6
        X = rng.normal(size=(N, L))
        Y = rng.normal(size=(N, H))

        G_full = X.T @ X
        B_full = X.T @ Y
        G_f_contract, B_f_contract = contract_gram_folded(G_full, B_full, w)

        n, m = L // w, H // w
        X2 = np.transpose(X.reshape(N, n, w), (0, 2, 1)).reshape(N * w, n)
        Y2 = np.transpose(Y.reshape(N, m, w), (0, 2, 1)).reshape(N * w, m)
        G_f_direct = X2.T @ X2
        B_f_direct = X2.T @ Y2

        np.testing.assert_allclose(G_f_contract, G_f_direct, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(B_f_contract, B_f_direct, rtol=1e-11, atol=1e-11)

    def test_ridge_path_exactness(self):
        """Verify eigendecomposition ridge path matches np.linalg.solve for every lambda."""
        rng = np.random.default_rng(1)
        A = rng.normal(size=(80, 20))
        Y = rng.normal(size=(80, 10))
        G = A.T @ A
        B = A.T @ Y
        d_mean = float(np.mean(np.diag(G)))
        lambdas = [1e-4, 1e-2, 1.0, 100.0, float("inf")]
        sols = solve_ridge_path(G, B, lambdas)
        for lam in lambdas:
            if np.isinf(lam):
                np.testing.assert_array_equal(sols[lam], np.zeros_like(B))
            else:
                expected = np.linalg.solve(G + lam * d_mean * np.eye(20), B)
                np.testing.assert_allclose(sols[lam], expected, rtol=1e-10, atol=1e-10)

    def test_random_walk_shrinks_to_zero_params(self):
        """On a large pure random walk, Occam's-razor routing should select 0-param Repeat (last/zero)."""
        rng = np.random.default_rng(42)
        T, C = 8000, 8
        rw = np.cumsum(rng.normal(0, 1.0, size=(T, C)), axis=0).astype(np.float32)

        model = AnchorRidgeForecaster(seq_len=48, pred_len=12, mode="auto", period="auto", use_gpu=False)
        test_split = model.fit_from_series(rw, train_ratio=0.7, val_ratio=0.15, auto_scale=True)
        ev = model.evaluate(test_split, scaled_space=True)

        self.assertEqual(model.selected["structure"], "zero")
        self.assertEqual(model.count_parameters(), 0)
        self.assertLessEqual(ev["mse"], ev["repeat_mse"] * 1.01)

    def test_flat_and_sparse_channels_do_not_explode(self):
        """Verify flat/constant/intermittent windows never cause 1/eps explosion in hier mode."""
        rng = np.random.default_rng(7)
        T, C = 800, 4
        data = np.zeros((T, C), dtype=np.float32)
        # Channel 0: completely constant
        data[:, 0] = 5.0
        # Channel 1: 95% zeros with sudden unit spikes (sparse/intermittent)
        data[::20, 1] = 3.0
        # Channel 2 & 3: smooth sinusoids + noise
        t = np.arange(T, dtype=np.float32)
        data[:, 2] = np.sin(2 * np.pi * t / 12.0) + 0.05 * rng.normal(size=T)
        data[:, 3] = np.cos(2 * np.pi * t / 12.0) + 0.05 * rng.normal(size=T)

        for mode in ("hier", "auto", "light"):
            model = AnchorRidgeForecaster(seq_len=36, pred_len=12, mode=mode, period=12, use_gpu=False)
            test_split = model.fit_from_series(data, train_ratio=0.7, val_ratio=0.15, auto_scale=True)
            ev = model.evaluate(test_split, scaled_space=True)
            self.assertTrue(np.isfinite(ev["mse"]), f"Non-finite MSE in mode={mode}")
            self.assertLess(ev["mse"], 5.0, f"Residual exploded in mode={mode}: MSE={ev['mse']}")

    def test_periodic_detection_and_folded_accuracy(self):
        """Verify FFT period detector finds exact period and Folded Ridge nails periodic signal."""
        T = 1000
        t = np.arange(T, dtype=np.float32)
        sig = (np.sin(2 * np.pi * t / 24.0) + 0.5 * np.cos(4 * np.pi * t / 24.0) + 0.002 * t)[:, None]
        self.assertEqual(detect_period_acf(sig[:700]), 24)

        model = AnchorRidgeForecaster(seq_len=96, pred_len=24, mode="light", period="auto", use_gpu=False)
        test_split = model.fit_from_series(sig, train_ratio=0.7, val_ratio=0.15, auto_scale=True)
        ev = model.evaluate(test_split, scaled_space=True)
        self.assertLess(ev["mse"], 1e-4)
        self.assertLessEqual(model.count_parameters(), 2500)

    def test_save_load_and_tslib_wrapper_exactness(self):
        """Verify save/load roundtrip and TSLibAnchorRidge nn.Module produce bit-identical predictions."""
        rng = np.random.default_rng(123)
        t = np.arange(600, dtype=np.float32)
        x = np.stack([np.sin(2 * np.pi * t / 12.0), np.cos(2 * np.pi * t / 12.0) * 2.0 + 10.0], axis=1)
        x += 0.1 * rng.normal(size=x.shape).astype(np.float32)

        model = AnchorRidgeForecaster(seq_len=48, pred_len=12, mode="auto", period=12, use_gpu=False)
        test_split = model.fit_from_series(x, train_ratio=0.7, val_ratio=0.15, auto_scale=True)

        xb = test_split[:48]  # single sample [L, C]
        y1 = model.predict(xb, return_original_scale=True)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "anchor_ridge.pt")
            model.save(ckpt)
            loaded = AnchorRidgeForecaster.load(ckpt, use_gpu=False)
            y2 = loaded.predict(xb, return_original_scale=True)
            np.testing.assert_allclose(y1, y2, rtol=1e-6, atol=1e-6)

            # TSLib nn.Module compatibility (operates in scaled space)
            wrapper = TSLibAnchorRidge(loaded)
            xb_scaled = loaded._apply_scale(xb)[None, :, :]
            y_wrap = wrapper(torch.from_numpy(xb_scaled)).numpy()[0]
            y_scaled = loaded.predict(xb, return_original_scale=False)
            np.testing.assert_allclose(y_wrap, y_scaled, rtol=1e-6, atol=1e-6)

    def test_nan_rejection(self):
        """Verify NaN inputs raise a clear ValueError rather than silently corrupting Gram matrices."""
        arr = np.ones((200, 2), dtype=np.float32)
        arr[50, 0] = np.nan
        model = AnchorRidgeForecaster(seq_len=24, pred_len=6, use_gpu=False)
        with self.assertRaises(ValueError):
            model.fit_from_series(arr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
