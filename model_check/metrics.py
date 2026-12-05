"""Accuracy measures for the revenue model.

All functions take plain lists or arrays of numbers, so they are easy to test.
"""

import numpy as np


def r2_score(actual, predicted):
    """R-squared: 1.0 = perfect, 0.0 = no better than always guessing the average."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) != len(predicted) or len(actual) < 2:
        raise ValueError("need two equal-length lists with at least 2 values")
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    if ss_tot == 0:
        raise ValueError("actual values are all the same; R-squared is undefined")
    return float(1 - ss_res / ss_tot)


def pct_errors(actual, predicted):
    """How far off each prediction is, as a fraction of the real value.

    Example: actual = 100, predicted = 150  ->  0.5 (50% too high)
             actual = 100, predicted = 70   ->  0.3 (30% too low)
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) != len(predicted) or len(actual) == 0:
        raise ValueError("need two equal-length, non-empty lists")
    if np.any(actual <= 0):
        raise ValueError("actual values must be positive")
    return np.abs(predicted / actual - 1)


def median_pct_error(actual, predicted):
    """The 'typical' percentage miss: half the films are off by less than this."""
    return float(np.median(pct_errors(actual, predicted)))


def share_within(actual, predicted, tolerance):
    """Fraction of films whose prediction is within `tolerance` (e.g. 0.5 = 50%)."""
    return float(np.mean(pct_errors(actual, predicted) <= tolerance))


def slate_error(actual, predicted, slate_size, trials=500, seed=0):
    """Median error on TOTAL revenue for random slates of `slate_size` films.

    Each trial picks `slate_size` random films, adds up their predicted
    revenue and their real revenue, and compares the two totals.
    Overshoots on some films cancel out undershoots on others,
    so bigger slates usually have smaller errors.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if slate_size < 1 or slate_size > len(actual):
        raise ValueError(f"slate_size must be between 1 and {len(actual)}")
    if trials < 1:
        raise ValueError("trials must be at least 1")

    rng = np.random.default_rng(seed)  # fixed seed -> same answer every run
    errors = []
    for _ in range(trials):
        picks = rng.choice(len(actual), size=slate_size, replace=False)
        errors.append(abs(predicted[picks].sum() / actual[picks].sum() - 1))
    return float(np.median(errors))
