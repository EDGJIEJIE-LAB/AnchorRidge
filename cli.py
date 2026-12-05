"""Command-line interface for running AnchorRidgeForecaster on any multivariate CSV."""

import argparse
import numpy as np
import pandas as pd

from .core import AnchorRidgeForecaster


def main():
    parser = argparse.ArgumentParser(description="Run AnchorRidgeForecaster on any multivariate CSV dataset")
    parser.add_argument("--csv", type=str, required=True, help="Path to CSV (col 0 = timestamp, cols 1.. = numeric)")
    parser.add_argument("--seq_len", type=int, default=336)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "light", "full", "hier", "star"])
    parser.add_argument("--period", type=str, default="auto", help="Integer period w or 'auto'")
    parser.add_argument("--parsimony_tol", type=float, default=0.005)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--no_time_col", action="store_true", help="Set if CSV has NO leading timestamp column")
    parser.add_argument("--cpu", action="store_true", help="Force pure CPU execution")
    parser.add_argument("--save_path", type=str, default="", help="Optional path to save fitted .pt model")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    data_df = df if args.no_time_col else df.iloc[:, 1:]
    values = data_df.values.astype(np.float32)
    period = "auto" if args.period == "auto" else int(args.period)

    model = AnchorRidgeForecaster(
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        mode=args.mode,
        period=period,
        parsimony_tol=args.parsimony_tol,
        use_gpu=not args.cpu,
    )
    test_split = model.fit_from_series(values, train_ratio=args.train_ratio, val_ratio=args.val_ratio, auto_scale=True)
    print(model.summary())
    m_scaled = model.evaluate(test_split, scaled_space=True)
    m_orig = model.evaluate(test_split, scaled_space=False)
    lat_ms = model.benchmark_cpu_latency_ms()
    print(
        f"  Test (Standardized) : MSE={m_scaled['mse']:.4f}, MAE={m_scaled['mae']:.4f} "
        f"| Repeat={m_scaled['repeat_mse']:.4f}/{m_scaled['repeat_mae']:.4f} "
        f"| Seasonal={m_scaled['seasonal_mse']:.4f}/{m_scaled['seasonal_mae']:.4f} "
        f"(n_win={m_scaled['n_test_windows']})"
    )
    print(
        f"  Test (Original Unit): MSE={m_orig['mse']:.4f}, MAE={m_orig['mae']:.4f}, "
        f"RMSE={m_orig['rmse']:.4f} | CPU Latency={lat_ms:.3f} ms/sample"
    )
    if args.save_path:
        model.save(args.save_path)
        print(f"  Saved model to: {args.save_path}")


if __name__ == "__main__":
    main()
