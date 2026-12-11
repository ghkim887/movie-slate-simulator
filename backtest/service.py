"""Bootstrap real 1980-2016 films that match a strategy and measure slate risk by size.

This view never touches the model, so it is an independent check on the simulator.
"""

import numpy as np
import pandas as pd

from core.db import connect

SMALL_POOL = 30


def strategy_pool(genres, min_budget, max_budget, path=None):
    """Films with ANY of the genres (all films if none given) and min_budget <= budget < max_budget."""
    sql = "SELECT DISTINCT m.movie_id, m.title, m.budget, m.revenue FROM movies m"
    params = []
    if genres:
        sql += f" JOIN movie_genres g ON g.movie_id = m.movie_id AND g.genre IN ({', '.join('?' * len(genres))})"
        params.extend(genres)
    sql += " WHERE m.budget >= ? AND m.budget < ? ORDER BY m.movie_id"  # fixed order: picks are by row position
    params.extend([min_budget, max_budget])
    with connect(path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def run_backtest(pool, sizes, trials, breakeven, seed=0):
    rng = np.random.default_rng(seed)
    budget, revenue = pool.budget.to_numpy(), pool.revenue.to_numpy()
    results = []
    for k in sizes:
        picks = rng.integers(0, len(pool), size=(trials, k))  # with replacement
        multiple = revenue[picks].sum(axis=1) / budget[picks].sum(axis=1)
        p10, p50, p90 = np.percentile(multiple, [10, 50, 90])
        results.append({
            "k": k,
            "p_below_breakeven": round(float(np.mean(multiple < breakeven)), 4),
            "median_multiple": round(float(p50), 3),
            "p10_multiple": round(float(p10), 3),
            "p90_multiple": round(float(p90), 3),
        })
    return results
