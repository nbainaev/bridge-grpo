"""Metrics of section 5.4 of the preprint."""

from __future__ import annotations


def gap_closed(J: float, J_base: float, J_star: float) -> float:
    """eta = (J - J(P)) / (J_N* - J(P)): share of the gap to the discrete optimum that is closed."""
    if J_star == J_base:
        raise ValueError("the reference gap J_N* - J(P) is zero: eta is undefined")
    return (J - J_base) / (J_star - J_base)


def standard_error(values) -> float:
    """Standard error of the mean of a 1-D tensor; stub, ported with the evaluation code."""
    raise NotImplementedError("port from notebooks/Bridge_GRPO_AM_comparison.ipynb")


def quadrant_tv(p_hat, q_hat) -> float:
    """Mean over starts of 1/2 * sum_j |p_j(x) - q_j*(x)| over the four quadrants; stub."""
    raise NotImplementedError("port from notebooks/Bridge_GRPO_AM_comparison.ipynb")


def evaluate_policy(*args, **kwargs) -> dict:
    """J, SE(J), KL, mean reward, quadrant probabilities on common test starts; stub."""
    raise NotImplementedError("port from notebooks/Bridge_GRPO_AM_comparison.ipynb")


def normalized_trapezoid_auc(x, y):
    import numpy as np

    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    if len(x)<2 or x[-1] <= x[0]: raise ValueError("AUC needs at least two increasing x values")
    return float(np.trapezoid(y,x)/(x[-1]-x[0]))

def mean_ci_from_summary(mean, low, high):
    """Return archived interval endpoints without recomputing or pooling them."""
    return float(mean), float(low), float(high)
