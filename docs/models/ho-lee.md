# Ho-Lee

## Overview

Ho-Lee (1986) is the simplest no-arbitrage short-rate model: a Brownian motion with a time-dependent drift chosen so the model reproduces the observed discount curve exactly. There is no mean reversion, so rate volatility is flat across maturities. The model is Gaussian: bonds, bond options, and caps/floors are closed-form and simulation is exact.

## Dynamics

Under the risk-neutral measure,

$$dr(t) = \theta(t)\,dt + \sigma\, dW(t)$$

Fitting the market curve $P^M(0, T)$ with instantaneous forwards $f^M(0, t) = -\partial_T \ln P^M(0, t)\big|_{T=t}$ pins the drift:

$$\theta(t) = \frac{\partial f^M(0, t)}{\partial t} + \sigma^2 t$$

which integrates to the explicit solution used for exact simulation:

$$r(t) = f^M(0, t) + \frac{\sigma^2 t^2}{2} + \sigma W(t)$$

## Bond pricing

$$P(t, T) = \frac{P^M(0, T)}{P^M(0, t)}\, \exp\!\left((T - t)\, f^M(0, t) - \frac{\sigma^2}{2}\, t\,(T - t)^2 - (T - t)\, r(t)\right)$$

At $t = 0$ this reduces to $P^M(0, T)$: the input curve is reproduced exactly.

## Bond options

A European call with expiry $T$ and strike $K$ on a bond maturing at $S$:

$$\mathrm{ZBC}(0, T, S, K) = P(0, S)\,\Phi(h) - K P(0, T)\,\Phi(h - \sigma_p)$$

$$\sigma_p = \sigma\,(S - T)\sqrt{T}, \qquad
h = \frac{1}{\sigma_p}\ln\frac{P(0, S)}{P(0, T)\, K} + \frac{\sigma_p}{2}$$

Caplets and floorlets are priced by the model-independent replication as puts and calls on zero-coupon bonds: a caplet with rate $K$ over $[T, S]$, $\tau = S - T$, equals $(1 + K\tau)$ puts with strike $1/(1 + K\tau)$.

## Parameters

| Parameter | Meaning | Constraint |
|-----------|---------|------------|
| `curve` | market discount curve, fitted exactly | — |
| $\sigma$ | absolute (normal) volatility | $\sigma > 0$ |

## Usage

```python
from interest_rate_models import get_model

model = get_model("ho-lee", curve=curve, sigma=0.01)
model.bond_price(0.0, 5.0)                 # == curve.discount(5.0)
model.bond_option(1.0, 3.0, strike=0.93)
model.cap_price(strike=0.035, maturity=3.0, tenor=0.5)
times, paths = model.simulate(T=3.0, n_steps=300, n_paths=10_000, seed=42)
```

## References

- Ho, T., Lee, S.-B. (1986). "Term structure movements and pricing interest rate contingent claims", *Journal of Finance*, 41(5), 1011-1029.
- Brigo, D., Mercurio, F. (2006). *Interest Rate Models — Theory and Practice*, 2nd ed., Springer, ch. 3.
