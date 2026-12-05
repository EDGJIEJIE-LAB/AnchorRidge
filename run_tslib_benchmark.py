"""
Reproducible 8-dataset TSLib benchmark runner for AnchorRidge.
Strictly mirrors Time-Series-Library (TSLib) official chronological splits:
  - ETT-hour (ETTh1, ETTh2): 12/4/4 months
  - ETT-minute (ETTm1, ETTm2): 12/4/4 months (x4 steps)
  - Custom (Exchange, Weather, Electricity, Traffic): 70% / 10% / 20%
  - StandardScaler fitted ONLY on train split
  - Exact drop_last=False sliding-window test evaluation
  - Strict validation-only routing (zero test-set peeking)
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from anchor_ridge import AnchorRidgeForecaster


DATASET_REGISTRY = {
    "ETTh1": {"path": "ETT-small/ETTh1.csv", "kind": "ett_h", "period": 24, "train_stride": 1},
    "ETTh2": {"path": "ETT-small/ETTh2.csv", "kind": "ett_h", "period": 24, "train_stride": 1},
    "ETTm1": {"path": "ETT-small/ETTm1.csv", "kind": "ett_m", "period": 96, "train_stride": 4},
    "ETTm2": {"path": "ETT-small/ETTm2.csv", "kind": "ett_m", "period": 96, "train_stride": 4},
    "Exchange": {"path": "exchange_rate/exchange_rate.csv", "kind": "custom", "period": 1, "train_stride": 1},
    "Weather": {"path": "weather/weather.csv", "kind": "custom", "period": 144, "train_stride": 4},
    "Electricity": {"path": "electricity/electricity.csv", "kind": "custom", "period": 24, "train_stride": 2},
    "Traffic": {"path": "traffic/traffic.csv", "kind": "custom", "period": 24, "train_stride": 4},
}


def maybe_download(dataset_dir: str, datasets):
    from huggingface_hub import hf_hub_download

    os.makedirs(dataset_dir, exist_ok=True)
    for ds in datasets:
        rel = DATASET_REGISTRY[ds]["path"]
        dst = os.path.join(dataset_dir, rel)
        if not os.path.exists(dst):
            print(f"Downloading {rel} from thuml/Time-Series-Library ...", flush=True)
            hf_hub_download("thuml/Time-Series-Library", rel, repo_type="dataset", local_dir=dataset_dir)


def load_tslib_raw_splits(dataset_dir: str, name: str, seq_len: int):
    info = DATASET_REGISTRY[name]
    fp = os.path.join(dataset_dir, info["path"])
    if not os.path.exists(fp):
        raise FileNotFoundError(f"Missing CSV: {fp}. Pass --download to fetch from HuggingFace.")

    df_raw = pd.read_csv(fp)
    values = df_raw[df_raw.columns[1:]].values.astype(np.float32)

    kind = info["kind"]
    if kind == "ett_h":
        b1 = [0, 12 * 30 * 24 - seq_len, 12 * 30 * 24 + 4 * 30 * 24 - seq_len]
        b2 = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
    elif kind == "ett_m":
        b1 = [0, 12 * 30 * 24 * 4 - seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - seq_len]
        b2 = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
    else:
        n_total = len(values)
        n_train = int(n_total * 0.7)
        n_test = int(n_total * 0.2)
        n_vali = n_total - n_train - n_test
        b1 = [0, n_train - seq_len, n_total - n_test - seq_len]
        b2 = [n_train, n_train + n_vali, n_total]

    return values[b1[0] : b2[0]], values[b1[1] : b2[1]], values[b1[2] : b2[2]]


def main():
    parser = argparse.ArgumentParser(description="Reproduce AnchorRidge results on 8 standard TSLib benchmarks")
    parser.add_argument("--dataset_dir", type=str, default=os.path.join(REPO_ROOT, "dataset"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Exchange", "Weather", "Electricity", "Traffic"],
    )
    parser.add_argument("--seq_len", type=int, default=720)
    parser.add_argument("--pred_lens", nargs="+", type=int, default=[96, 192, 336, 720])
    parser.add_argument("--modes", nargs="+", default=["light", "auto"])
    parser.add_argument("--parsimony_tol", type=float, default=0.005)
    parser.add_argument("--download", action="store_true", help="Auto-download missing CSVs from HuggingFace")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--out_json", type=str, default=os.path.join(REPO_ROOT, "results", "benchmark_L720.json"))
    args = parser.parse_args()

    if args.download:
        maybe_download(args.dataset_dir, args.datasets)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    summary = {"seq_len": args.seq_len, "pred_lens": args.pred_lens, "parsimony_tol": args.parsimony_tol, "datasets": {}}

    for ds in args.datasets:
        info = DATASET_REGISTRY[ds]
        tr, va, te = load_tslib_raw_splits(args.dataset_dir, ds, args.seq_len)
        ds_entry = {"C": int(tr.shape[1]), "period": info["period"], "modes": {}}
        print(f"\n=== {ds} (C={tr.shape[1]}, L={args.seq_len}) ===", flush=True)

        for mode in args.modes:
            rows = []
            for H in args.pred_lens:
                m = AnchorRidgeForecaster(
                    seq_len=args.seq_len,
                    pred_len=H,
                    mode=mode,
                    period=info["period"],
                    parsimony_tol=args.parsimony_tol,
                    train_stride=info["train_stride"],
                    use_gpu=not args.cpu,
                )
                m.fit(tr, va, auto_scale=True)
                ev = m.evaluate(te, scaled_space=True)
                lat_ms = m.benchmark_cpu_latency_ms(repeats=15)
                row = {
                    "H": H,
                    "mse": round(ev["mse"], 5),
                    "mae": round(ev["mae"], 5),
                    "repeat_mse": round(ev["repeat_mse"], 5),
                    "seasonal_mse": round(ev["seasonal_mse"], 5),
                    "params": m.count_parameters(),
                    "selected": f"{m.selected['anchor']}/{m.selected['structure']}(w={m.selected['fold_w']})",
                    "fit_s": round(m.fit_seconds, 2),
                    "cpu_lat_ms": round(lat_ms, 3),
                }
                rows.append(row)
                print(
                    f"  [{mode:5s}] H={H:3d} | MSE={row['mse']:.4f} MAE={row['mae']:.4f} | "
                    f"params={row['params']:>8,d} | {row['selected']:26s} | fit={row['fit_s']:5.2f}s | cpu={row['cpu_lat_ms']:.3f}ms",
                    flush=True,
                )
            avg_mse = float(np.mean([r["mse"] for r in rows]))
            avg_mae = float(np.mean([r["mae"] for r in rows]))
            avg_params = int(round(float(np.mean([r["params"] for r in rows]))))
            avg_lat = float(np.mean([r["cpu_lat_ms"] for r in rows]))
            ds_entry["modes"][mode] = {
                "avg_mse": round(avg_mse, 4),
                "avg_mae": round(avg_mae, 4),
                "avg_params": avg_params,
                "avg_cpu_lat_ms": round(avg_lat, 3),
                "horizons": rows,
            }
            print(
                f"  --> {ds} [{mode:5s}] 4-H AVG: MSE={avg_mse:.4f}, MAE={avg_mae:.4f}, "
                f"avg_params={avg_params:,d}, avg_cpu={avg_lat:.3f}ms",
                flush=True,
            )

        summary["datasets"][ds] = ds_entry

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved verified benchmark results to: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
