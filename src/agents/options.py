"""Black–Scholes price, delta and gamma of a European call without dividends."""

from math import erfc, exp, isfinite, log, pi, sqrt
from typing import NamedTuple


class CallQuote(NamedTuple):
    price: float
    delta: float
    gamma: float


def _normal_cdf(x: float) -> float:
    return 0.5 * erfc(-x / sqrt(2.0))


def price_call(
    spot: float,
    strike: float,
    time_years: float,
    rate: float,
    volatility: float,
) -> CallQuote:
    """Return the European call price, delta and gamma per share using time to expiry
    in years, a continuously compounded annual rate and annualized volatility
    (both in decimals), with delta=0.5 and gamma=0 at the payoff kink.
    """
    if not all(isfinite(x) for x in (spot, strike, time_years, rate, volatility)):
        raise ValueError("All inputs must be finite")
    if spot <= 0 or strike <= 0:
        raise ValueError("Spot and strike must be positive")
    if time_years < 0 or volatility < 0:
        raise ValueError("Time to expiry and volatility must be non-negative")

    discounted_strike = strike * exp(-rate * time_years)
    if time_years == 0 or volatility == 0:
        intrinsic = spot - discounted_strike
        if intrinsic > 0:
            return CallQuote(intrinsic, 1.0, 0.0)
        if intrinsic < 0:
            return CallQuote(0.0, 0.0, 0.0)
        return CallQuote(0.0, 0.5, 0.0)

    vol_sqrt_t = volatility * sqrt(time_years)
    d1 = (log(spot / strike) + rate * time_years) / vol_sqrt_t + 0.5 * vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    delta = _normal_cdf(d1)
    price = spot * delta - discounted_strike * _normal_cdf(d2)
    normal_density = exp(-0.5 * d1 * d1) / sqrt(2.0 * pi)
    gamma = normal_density / (spot * vol_sqrt_t)

    return CallQuote(price, delta, gamma)