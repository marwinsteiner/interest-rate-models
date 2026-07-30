# Hull-White

## Overview

The Hull-White (1990) one-factor model — extended Vasicek — adds mean reversion to Ho-Lee while keeping the exact fit to the observed discount curve. It is the workhorse no-arbitrage short-rate model: Gaussian, with closed-form bonds, bond options, and caps/floors, and exact simulation via an Ornstein-Uhlenbeck factor plus a deterministic shift.

## Dynamics

Under the risk-neutral measure,

$$dr(t) = \left(\theta(t) - a\, r(t)\right)dt + \sigma\, dW(t)$$

Fitting the market curve pins the drift:

$$\theta(t) = \frac{\partial f^M(0, t)}{\partial t} + a\, f^M(0, t) + \frac{\sigma^2}{2a}\left(1 - e^{-2at}\right)$$

Equivalently, the short rate decomposes as $r(t) = x(t) + \alpha(t)$ with a zero-mean OU factor and deterministic shift

$$dx(t) = -a\, x(t)\, dt + \sigma\, dW(t), \qquad
\alpha(t) = f^M(0, t) + \frac{\sigma^2}{2a^2}\left(1 - e^{-at}\right)^2$$

which is the form used for exact simulation.

## Bond pricing

With $B(t, T) = \frac{1}{a}\left(1 - e^{-a(T-t)}\right)$:

$$P(t, T) = A(t, T)\, e^{-B(t, T)\, r(t)}$$

$$\ln A(t, T) = \ln\frac{P^M(0, T)}{P^M(0, t)} + B(t, T)\, f^M(0, t) - \frac{\sigma^2}{4a}\left(1 - e^{-2at}\right) B(t, T)^2$$

At $t = 0$ the input curve is reproduced exactly.

## Bond options

$$\mathrm{ZBC}(0, T, S, K) = P(0, S)\,\Phi(h) - K P(0, T)\,\Phi(h - \sigma_p)$$

$$\sigma_p = \frac{\sigma}{a}\left(1 - e^{-a(S-T)}\right)\sqrt{\frac{1 - e^{-2aT}}{2a}}, \qquad
h = \frac{1}{\sigma_p}\ln\frac{P(0, S)}{P(0, T)\, K} + \frac{\sigma_p}{2}$$

As $a \to 0$, $\sigma_p \to \sigma\,(S-T)\sqrt{T}$ and Ho-Lee is recovered. Caplets and floorlets price by the bond-put replication; a caplet with rate $K$ over $[T, S]$, $\tau = S - T$, equals $(1 + K\tau)$ puts with strike $1/(1 + K\tau)$.

## Parameters

| Parameter | Meaning | Constraint |
|-----------|---------|------------|
| `curve` | market discount curve, fitted exactly | — |
| $a$ | speed of mean reversion | $a > 0$ |
| $\sigma$ | absolute (normal) volatility | $\sigma > 0$ |

## Usage

```python
from interest_rate_models import get_model

model = get_model("hull-white", curve=curve, a=0.1, sigma=0.01)
model.bond_price(0.0, 5.0)                 # == curve.discount(5.0)
model.bond_option(1.0, 5.0, strike=0.85)
model.cap_price(strike=0.035, maturity=3.0, tenor=0.5)
times, paths = model.simulate(T=3.0, n_steps=300, n_paths=10_000, seed=42)
```

## References

- Hull, J., White, A. (1990). "Pricing interest-rate-derivative securities", *Review of Financial Studies*, 3(4), 573-592.
- Brigo, D., Mercurio, F. (2006). *Interest Rate Models — Theory and Practice*, 2nd ed., Springer, ch. 3.
