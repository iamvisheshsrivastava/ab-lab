 
from __future__ import annotations
import math
import numpy as np
from scipy import stats
from scipy.optimize import brentq
from .simulate import simulate_binomial

def _check_common(alpha: float, power: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")

def _z_alpha(alpha: float, two_sided: bool) -> float:
    return stats.norm.ppf(1 - alpha/2) if two_sided else stats.norm.ppf(1 - alpha)

def sample_size_proportions(
    p1: float,
    mde: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    relative: bool = True,
) -> int:
    """
    Per-group sample size for two-proportion z-test.
    mde: relative (e.g., 0.02 => +2% over p1) if relative=True, else absolute delta.
    """
    if abs(mde) < 1e-12:
        raise ValueError("Minimum detectable effect must be non-zero")
    _check_common(alpha, power)
    if not 0 < p1 < 1:
        raise ValueError("Baseline p1 must be in (0, 1)")
    if relative:
        p2 = p1 * (1 + mde)
    else:
        p2 = p1 + mde
    p2 = min(max(p2, 1e-12), 1 - 1e-12)
    z1 = _z_alpha(alpha, two_sided)
    z2 = stats.norm.ppf(power)
    q1, q2 = 1 - p1, 1 - p2
    se = math.sqrt(p1*q1 + p2*q2)
    if abs(p2 - p1) < 1e-12:
        raise ValueError("Minimum detectable effect must be non-zero")
    n = ((z1 + z2) * se / (p2 - p1))**2
    return int(math.ceil(n))

def mde_proportions(
    p1: float,
    n_per_group: int,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    relative: bool = True,
) -> float:
    """
    Solve the two-proportion normal approximation for the detectable change.
    Raises ValueError if the target cannot be reached by a valid treatment rate.
    """
    _check_common(alpha, power)
    if not 0 < p1 < 1:
        raise ValueError("Baseline p1 must be in (0, 1)")
    if n_per_group <= 0:
        raise ValueError("n_per_group must be positive")
    z1 = _z_alpha(alpha, two_sided)
    z2 = stats.norm.ppf(power)
    z = z1 + z2

    def residual(delta: float) -> float:
        p2 = p1 + delta
        return delta - z * math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_group)

    # Keep the treatment probability in [0, 1] throughout the solve.
    lower, upper = (0.0, 1 - p1) if z >= 0 else (-p1, 0.0)
    if residual(lower) > 0 or residual(upper) < 0:
        raise ValueError("Target power is not achievable at this sample size")
    delta = brentq(residual, lower, upper, xtol=np.finfo(float).tiny)
    return float(delta / p1 if relative else delta)

def sample_size_means(
    sigma: float,
    mde: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> int:
    """
    Per-group n for t-test on means (using normal approx).
    """
    if abs(mde) < 1e-12:
        raise ValueError("Minimum detectable effect must be non-zero")
    _check_common(alpha, power)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    z1 = _z_alpha(alpha, two_sided)
    z2 = stats.norm.ppf(power)
    n = 2 * (sigma * (z1 + z2) / mde) ** 2
    return int(math.ceil(n))

def power_simulation_binomial(
    p_control: float,
    lift: float,
    n_per_group: int,
    *,
    nsims: int = 2000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> float:
    """
    Monte-Carlo power for two-proportion z-test.
    """
    rng = np.random.default_rng(seed)
    rejs = 0
    for i in range(nsims):
        a, b = simulate_binomial(
            n_per_group, p_control, lift, relative=True, seed=rng.integers(1e9)
        )
        x1, x2 = a.sum(), b.sum()
        from .tests import ztest_proportions
        res = ztest_proportions(x1, len(a), x2, len(b))
        if res["pvalue"] < alpha:
            rejs += 1
    return rejs / nsims
