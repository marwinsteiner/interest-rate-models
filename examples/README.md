# Examples

One executed notebook per model, all built on the same live Treasury curve
(pulled from Yahoo Finance via `yfinance`, with an offline snapshot
fallback) and following the same structure — market data, curve fit,
simulated paths, terminal distribution, pricing — so figures are directly
comparable across models.

Convention used throughout: `import interest_rate_models as irm`.

| Notebook | Model | Highlights |
|----------|-------|------------|
| [vasicek.ipynb](vasicek.ipynb) | Vasicek (1977) | least-squares curve calibration, exact OU sampling, analytic normal terminal law |
| [cir.ipynb](cir.ipynb) | Cox-Ingersoll-Ross (1985) | Feller condition, noncentral chi-square sampling, skewed non-negative terminal law |
| [ho_lee.ipynb](ho_lee.ipynb) | Ho-Lee (1986) | exact curve fit, no mean reversion (ever-widening fan) |
| [hull_white.ipynb](hull_white.ipynb) | Hull-White (1990) | exact curve fit with mean reversion, cap prices across strikes |
| [g2pp.ipynb](g2pp.ipynb) | G2++ | two correlated factors, factor decomposition of a path |
| [hjm.ipynb](hjm.ipynb) | Heath-Jarrow-Morton (1992) | drift-condition martingale check, MC vs Hull-White closed form |
| [lmm.ipynb](lmm.ipynb) | LIBOR Market Model (1997) | Black caplets vs MC, Rebonato swaption vs MC |

Run them yourself with:

```bash
uv sync --group examples
uv run jupyter lab examples/
```
