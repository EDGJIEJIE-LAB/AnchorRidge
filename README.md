# AnchorRidge: Zero-Backprop, Closed-Form, Interpretable Time-Series Forecasting

**AnchorRidge** is a lightweight, gradient-free, closed-form time-series forecasting toolkit built on **Anchor-Shrunk Ridge Regression**. Instead of training multi-million-parameter neural networks with SGD, AnchorRidge shrinks residuals toward strong zero-parameter naive anchors and selects model complexity strictly on the validation split via an Occam's-razor parsimony rule.

$$\hat{Y} = A_Y(X) + W_{\text{struct}}\big(X - A_X(X)\big)$$

Every prediction is solved in **exact closed form** via a single symmetric eigendecomposition of the Gram matrix (seconds to fit, sub-millisecond to millisecond pure-CPU inference, zero random seeds, zero learning-rate tuning).

---

## Key Highlights

- **Zero Backpropagation & Deterministic**: Exact closed-form ridge path across $\lambda \in \{10^{-5}, \dots, 10^4, \infty\}$ via one `eigh` decomposition.
- **Exact Kronecker Gram Contraction**: Computes all candidate folded periods $A \otimes I_w$ from a single full-matrix pass in $<0.1\text{ ms}$.
- **Hierarchical Empirical-Bayes Per-Channel Shrinkage**: For heterogeneous multivariate sensors (e.g., `Weather` with rainfall, radiation, pressure, CO$_2$, temperature), shrinks each channel's linear map toward the shared ridge prior:
  $$W_c = W_{\text{shared}} + (G_c + \lambda_c \bar{d}_c I)^{-1}(B_c - G_c W_{\text{shared}})$$
  protected by safe flat-window variance scaling (`flat_std_tol`) and a minimum validation-window guard (`min_hier_val_windows`).
- **Parsimony Routing (`parsimony_tol = 0.005`)**: Automatically degrades to **0-parameter `Repeat` (`last/zero`)** on random-walk series (`Exchange`), **105–2,160-parameter Folded Ridge** on strong periodic series, and **Hierarchical Shrinkage** on heterogeneous multi-sensor series.
- **Strict TSLib Evaluation Compliance**: Chronological splits, train-only `StandardScaler`, `drop_last=False`, zero test-set leakage. Includes a drop-in PyTorch `nn.Module` wrapper (`TSLibAnchorRidge`).

---

## Verified Benchmark Results (`L = 720`, 4-Horizon Average MSE)

All AnchorRidge results below are reproduced verbatim by [`benchmarks/run_tslib_benchmark.py`](benchmarks/run_tslib_benchmark.py) and logged in [`results/benchmark_L720.json`](results/benchmark_L720.json) (`H ∈ {96, 192, 336, 720}`, `drop_last=False`). Published deep-learning baselines at matched `L = 720` on the first 7 datasets are taken from [Yahia et al. (arXiv:2611.30685)](https://arxiv.org/abs/2611.30685) Table 15; `Exchange` baselines (`†`) are from the official `iTransformer` paper ([Liu et al., ICLR 2024](https://arxiv.org/abs/2310.06625), `L = 96`).

| Dataset | **`AnchorRidge-Light`**<br>*(≤2.5K params, avg params & CPU)* | **`AnchorRidge-Auto`**<br>*(avg params & CPU)* | `PhaseFormer` | `TimeBase` | `SparseTSF` | `FITS` | `PatchTST`<br>*(1.4M–39M)* | `iTransformer`<br>*(6.4M–7.0M)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ETTh1** | `0.4098` *(454p, 0.47 ms)* | `0.4110` *(122Kp, 0.52 ms)* | **0.403** | 0.404 | 0.406 | 0.419 | 0.420 | 0.453 |
| **ETTh2** | `0.3341` *(1.67Kp, 0.36 ms)* | **`0.3309`** *(242Kp, 0.37 ms)* | 0.346 | 0.347 | 0.345 | 0.334 | 0.344 | 0.392 |
| **ETTm1** | `0.3587` *(1.95Kp, 0.35 ms)* | `0.3557` *(1.70Mp, 1.01 ms)* | **0.346** | 0.356 | 0.362 | 0.359 | 0.354 | 0.370 |
| **ETTm2** | `0.2503` *(1.95Kp, 0.37 ms)* | **`0.2489`** *(1.70Mp, 1.01 ms)* | 0.250 | 0.250 | 0.252 | 0.285 | 0.251 | 0.278 |
| **Weather** | `0.2418` *(1.95Kp, 0.54 ms)* | **`0.2175`** *(5.09Mp, 3.54 ms)* | 0.223 | 0.227 | 0.243 | 0.241 | 0.223 | 0.233 |
| **Electricity** | `0.1650` *(1.67Kp, 2.76 ms)* | `0.1621` *(242Kp, 2.97 ms)* | **0.160** | 0.167 | 0.168 | 0.172 | 0.169 | 0.165 |
| **Traffic** | `0.4147` *(1.67Kp, 7.05 ms)* | `0.4114` *(242Kp, 7.41 ms)* | **0.386** | 0.418 | 0.413 | 0.410 | 0.394 | 0.406 |
| **Exchange** | **`0.3410`** *(**0p**, 0.16 ms)* | **`0.3410`** *(**0p**, 0.15 ms)* | — | — | — | — | `0.367`† | `0.360`† |

> **Important Transparency Notes (Parameter Count & Benchmark Protocol)**:
> - **Lightweight vs. Per-Channel Capacity**: `AnchorRidge-Light` ($\le 2,500$ params) is the genuinely ultra-light regime (0 params on `Exchange`, 454–1,946 avg params elsewhere), achieving **3/7 wins (`ETTh1`, `ETTh2`, `Electricity`) + 1 tie (`ETTm2`: `0.2503` vs. `0.251`)** against `PatchTST` (plus `Exchange`), while trailing on `Weather` (`0.2418` vs. `0.223`) and `Traffic` (`0.4147` vs. `0.394`). By contrast, `AnchorRidge-Auto` trades parameter count for closed-form accuracy: its `Weather` (`0.2175`, **5.09M avg params**, up to 10.9M at `H=720`) and `ETTm` (`1.70M avg params`) gains come from **per-channel empirical-Bayes capacity** ($C \times (L+1) \times H$), **not** parameter compactness.
> - **Per-Dataset Benchmark Hyperparameters**: Mirroring standard lightweight benchmarks (e.g., `SparseTSF`, `TimeBase`, `arXiv:2611.30685` Sec. 8), `benchmarks/run_tslib_benchmark.py` passes known physical sampling periods (`24` hourly, `96` 15-min, `144` 10-min, `1` daily Exchange) and training-only window subsampling strides (`1` on ETTh/Exchange, `2` on Electricity, `4` on ETTm/Weather/Traffic; validation and test always use `stride = 1`). For unseen datasets, `period="auto"` uses train-only FFT autocorrelation (`detect_period_acf`).
> - †`Exchange` deep baselines (`PatchTST`: `0.367`, `iTransformer`: `0.360`) are reported at `L = 96` in Liu et al. (ICLR 2024); `AnchorRidge` achieves `0.3410` at `L = 720` in `results/benchmark_L720.json` by shrinking cleanly to 0-parameter `Repeat` (whose prediction depends only on the last step $x_L$, independent of $L$).

---

## Diagnostic Ablations & Negative Results (What Did *Not* Work)

To understand *why* single-matrix linear models initially trailed Transformers on `Weather` (`0.2392` vs. `0.223`) and `Traffic` (`0.4114` vs. `0.386–0.394`), we ran standalone closed-form probes (`L = 720`, 4-horizon average MSE / MAE). Sharing these negative results explicitly clarifies what actually drives the remaining error:

| Standalone Probe Variant | **Weather** (MSE / MAE) | **Traffic** (MSE / MAE) | Takeaway |
| :--- | :---: | :---: | :--- |
| `baseline_last` (shared CI full Ridge) | `0.2392 / 0.2780` | `0.4114 / 0.2821` | Baseline |
| `revin_last` / `revin_mean` (shared CI + window std norm) | `0.2576` / `0.2822` (worse) | `0.4128` / `0.4132` (worse) | Adding RevIN under shared CI hurts both datasets |
| `rff_nonlinear` (384-dim multi-bandwidth Random Fourier Features + patch volatility) | `0.2499 / 0.2893` (worse) | `0.4112 / 0.2826` (flat) | **Static nonlinear kernels fail** to extract Traffic's hidden dynamics and overfit Weather |
| `multivariate_patch` (concatenated multi-scale cross-channel patches) | `0.2373 / 0.2801` (marginal) | `0.4171 / 0.3073` (worse) | High-dimensional cross-channel concatenation overfits |
| `star_context` (probe: shared Ridge + $O(C)$ global mean + uncentered volatility)\* | `0.2381 / 0.2775` (marginal) | **`0.4066 / 0.2839`** (matches `iTransformer`) | City-wide global context helps Traffic slightly, but still leaves a `0.012–0.020` gap vs. `PatchTST`/`PhaseFormer` |
| `hier_per_channel` (Empirical-Bayes per-channel shrinkage $W_c = W_{\text{shared}} + \Delta W_c$) | `0.2206 / 0.2593` $\to$ **`0.2175 / 0.2571`**\*\* | `0.4168` *(+STAR folded: `0.4092 / 0.2755`)* | **Weather's gap was channel heterogeneity, not nonlinearity**; per-sensor weights do not break Traffic's ceiling |

*\*Note on `star_context`: `0.4066` comes from the standalone diagnostic probe (using raw uncentered rolling volatility). In the released `anchor_ridge/core.py`, rolling volatility is zero-centered to prevent spurious drift on random walks, and `AnchorRidge-Auto` with `parsimony_tol = 0.005` selects `last/full` (`0.4114`) on `Traffic` as recorded in `results/benchmark_L720.json`.*  
*\*\*Note on `hier_per_channel`: Initial probe with `std.clamp_min(1e-4)` achieved `0.2206 / 0.2593` on `Weather`; replacing `1e-4` clamping with flat-window fallback (`flat_std_tol = 1e-2`) prevented sparse/zero-rainfall residual blowup and further lowered `Weather` MSE to **`0.2175 / 0.2571`**.*

**Key scientific conclusion from the negative results**:
- On **`Weather`**, the gap between linear CI models and deep Transformers is **channel heterogeneity** (forcing 21 physically distinct meteorological sensors to share one temporal matrix), *not* deep temporal nonlinearity.
- On **`Traffic`**, every static linear, folded, hierarchical, and static nonlinear kernel variant hits a hard floor around `0.407–0.411` — confirming that Traffic's remaining `0.012–0.020` gain truly requires **input-conditional spatiotemporal routing** (e.g., attention/gating over rush-hour/holiday regime shifts and road-network wave propagation).

---

## Honest Operating Boundaries (When NOT to Use AnchorRidge)

A good baseline clearly states where it stops working:
1. **Input-conditional spatiotemporal nonlinear systems (e.g., `Traffic`)**: Static linear/folded operators hit a hard ceiling (~`0.407–0.411` vs. `0.386–0.394` for attention/spatiotemporal models) when regime switches (weekday rush vs. holiday) and road-network wave propagation require dynamic input-dependent routing.
2. **High-frequency zero-mean oscillating waveforms (e.g., raw rotating machinery vibration sensors)**: Non-integer shaft/bearing periods and RPM phase slip make sample-level time-domain MSE ill-posed and render `last`-value anchoring counterproductive. For vibration monitoring, first extract **Hilbert envelope / rolling RMS / spectral band power**, or use continuous-frequency spectral/DMD/STFT methods.
3. **Zero-shot cold start & exogenous event/text covariates**: AnchorRidge requires in-domain historical training data and does not consume discrete intervention policies or text semantics; use pretrained TSFMs or GBDT/Tabular PFN models for cold-start or covariate-driven interventions.
4. **Irregular sampling & severe missingness**: Assumes regular discrete time steps.
5. **Single-validation selection bias**: Like standard hyperparameter search in TSLib, `mode="auto"` evaluates many `(anchor, structure, fold_w, lambda)` candidates on a single chronological validation split adjacent to the test split. Small margins (e.g., 1%–2% differences) should be interpreted cautiously and validated across rolling splits where possible.

---

## Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### 1. Run on Your Own CSV (One Command)
Assumes column 0 is timestamp and remaining columns are numeric series (add `--no_time_col` if no timestamp column exists):
```bash
# Best accuracy with Occam's-razor routing
python -m anchor_ridge.cli --csv path/to/your_data.csv --seq_len 336 --pred_len 96 --mode auto

# Ultra-light deployment (<= 2,500 params, sub-ms CPU inference)
python -m anchor_ridge.cli --csv path/to/your_data.csv --seq_len 336 --pred_len 96 --mode light
```

### 2. Python API (`fit / predict / evaluate / save / load`)
```python
import numpy as np
from anchor_ridge import AnchorRidgeForecaster

# full_series: [T, C] continuous multivariate array (or [T] / [T, 1] univariate)
model = AnchorRidgeForecaster(
    seq_len=336,
    pred_len=96,
    mode="auto",      # "auto" | "light" | "full" | "hier" | "star"
    period="auto",    # integer period w or "auto" (train-only FFT ACF)
)

test_split = model.fit_from_series(full_series, train_ratio=0.7, val_ratio=0.1, auto_scale=True)
print(model.summary())
print(model.evaluate(test_split))

# Predict on new input windows x_batch: [B, seq_len, C]
y_hat = model.predict(x_batch, return_original_scale=True)

# Save & reload
model.save("anchor_ridge.pt")
reloaded = AnchorRidgeForecaster.load("anchor_ridge.pt")
```

### 3. Reproduce the Full 8-Dataset Benchmark & Unit Tests
```bash
# Run unit tests (7 tests: math exactness, flat/sparse stability, random-walk 0-param shrinkage, save/load, TSLib wrapper)
python tests/test_anchor_ridge.py

# Reproduce all 8 TSLib benchmarks (auto-downloads CSVs from thuml/Time-Series-Library)
python benchmarks/run_tslib_benchmark.py --download --seq_len 720 --pred_lens 96 192 336 720 --modes light auto
```

---

## Repository Structure

```text
AnchorRidge/
├── anchor_ridge/
│   ├── __init__.py          # Public API exports
│   ├── core.py              # AnchorRidgeForecaster + TSLibAnchorRidge nn.Module
│   └── cli.py               # Standalone CLI for custom CSVs
├── benchmarks/
│   └── run_tslib_benchmark.py  # Exact 8-dataset TSLib reproduction runner
├── tests/
│   └── test_anchor_ridge.py    # 7 unit tests covering math & edge cases
├── results/
│   └── benchmark_L720.json     # Full verified L=720 benchmark logs
├── requirements.txt
├── LICENSE                     # MIT
└── .gitignore
```

## License

MIT License.
