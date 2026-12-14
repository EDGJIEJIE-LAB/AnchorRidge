# AnchorRidge S2

A single-file NumPy model for direct multi-step time series forecasting. S2 learns one matrix of lag weights shared across channels. It forecasts all horizons in one matrix multiplication, without a period setting or future covariates.

## Quick start

Copy [anchor_s2.py](anchor_s2.py) into your project, or run the example from the repository root. NumPy is the only runtime dependency.

```bash
python -m pip install -r requirements.txt
```

```python
import numpy as np
from anchor_s2 import AnchorRidgeS2

# Three hourly series with a daily cycle
rng = np.random.default_rng(12)
t = np.arange(3000)[:, None]
y = np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.2, (3000, 3))

model = AnchorRidgeS2(lookback=192, horizon=24)
model.fit(y[:1800], y[1800:2400])
window = y[2400 - 192:2400]
forecast = model.predict(window)
assert forecast.shape == (1, 24, 3)
print("Selected ridge penalty", model.report["ridge"])
print("First forecast MAE", np.abs(forecast[0] - y[2400:2424]).mean())

model.save("s2.npz")
restored = AnchorRidgeS2.load("s2.npz")
np.testing.assert_allclose(restored.predict(window), forecast)
```

## Data and interface

Use finite, regularly spaced observations. Keep the same channels in the same order throughout. Let `L` be the lookback, `H` the forecast horizon, `C` the channel count and `B` the batch size.

| Operation | Input | Result |
| --- | --- | --- |
| `AnchorRidgeS2(L, H)` | Integers `L >= 2`, `H >= 1` | Unfitted model |
| `fit(train, validation)` | Adjacent chronological segments shaped `[T, C]` or `[T]`. At least `L + H` training points and `H` validation points | Fitted model |
| `predict(windows)` | `[B, L, C]`, `[L, C]` or univariate `[L]` | `[B, H, C]` in original units |
| `save(path)` and `AnchorRidgeS2.load(path)` | Local checkpoint | Weights, dimensions and diagnostics |

`model.report` contains the selected `ridge`, coefficient count `parameters`, validation errors `val_mse` and `repeat_val`, number of forecast origins `val_origins` and the full validation `path`. A ridge value of `None` means the forecast repeats the last observation.

## How it works

For each channel, S2 predicts a displacement from the last observation. Using a length-`L` window `x` and zero-based indices, the forecast is

```text
forecast[h] = x[-1] + sum((x[i] - x[-1]) * W[i, h] for i in range(L - 1))
```

All eligible training windows contribute at stride one. Training standard deviations balance channel contributions. Standard deviations below `1e-8` are replaced by one. An FFT and a sliding recurrence compute the pooled Gram matrix without storing every window. One eigendecomposition solves the ridge path.

Validation compares persistence and ten penalties from `1e4` to `1e-5` in descending powers of ten. The strongest penalty with validation MSE at most `1.005 * best_mse + 1e-12` wins. Validation targets stay inside the validation segment. Coefficients are estimated on training data only.

The dense model stores `(L - 1) * H` float64 coefficients regardless of channel count. Persistence stores no coefficients. Shared weights can be restrictive when channels have very different dynamics. At prediction time each channel uses only its own history.

## Public benchmark

The project evaluated eight public datasets with a 720-step lookback and horizons of 96, 192, 336 and 720. Each row averages the four horizons. The final row weights all 32 tasks equally. Lower is better.

| Dataset | S2 MSE | S2 MAE | Persistence MSE | Auto MSE |
| --- | ---: | ---: | ---: | ---: |
| ETTh1 | 0.420121 | 0.438361 | 1.321075 | 0.411025 |
| ETTh2 | 0.331954 | 0.379268 | 0.539282 | 0.330932 |
| ETTm1 | 0.355948 | 0.378645 | 1.270996 | 0.355715 |
| ETTm2 | 0.247976 | 0.310655 | 0.385019 | 0.248945 |
| Electricity | 0.162112 | 0.255547 | 1.612155 | 0.162055 |
| Exchange | 0.341002 | 0.389823 | 0.341002 | 0.341002 |
| Traffic | 0.410492 | 0.279431 | 2.764912 | 0.411430 |
| Weather | 0.240590 | 0.280264 | 0.352487 | 0.217482 |
| **Overall** | **0.313774** | **0.338999** | **1.073366** | **0.309823** |

S2 beat persistence on 28 tasks and matched it on all four Exchange horizons. S2's mean MSE was 1.28% higher than that of the original
The ETT splits used 360/120/120 days. Other datasets used approximately 70%/10%/20% in chronological order. At every eligible test origin, the fitted model used only the preceding 720 observations. Errors were normalized by training standard deviations before averaging over origins, leads and channels. These are archived project results. This release contains the model and self-contained tests only.

## Tests

```bash
python -m unittest -v test_s2
```

The tests check the FFT statistics against explicit windows, the ridge path, persistence, prediction shapes, channel invariance and checkpoint round trips.

## License

[MIT](LICENSE)
