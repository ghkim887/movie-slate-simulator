"""Film Forecast service: simulate one film's revenue, save the result, read the history (owner: Alex)."""

import json
from datetime import datetime, timezone

import numpy as np

from core.db import connect
from core.model import sample_log_revenue

HIT_THRESHOLD = 100_000_000  # "a $100M+ gross"


def forecast(film, breakeven, n_sims=10_000, seed=0):
    """Revenue range, multiple range and risk numbers for one FilmInput.

    Keep n_sims=10_000 and seed=0: Slate Simulation uses the same draws for a one-film slate,
    so the two pages agree.
    """
    revenue = 10 ** sample_log_revenue([film], n_sims, seed=seed)[:, 0]
    multiple = revenue / film.budget
    r10, r50, r90 = np.percentile(revenue, [10, 50, 90])
    m10, m50, m90 = np.percentile(multiple, [10, 50, 90])
    return {
        "revenue": {"p10": int(round(r10)), "median": int(round(r50)), "p90": int(round(r90))},
        "multiple": {"p10": round(float(m10), 3), "median": round(float(m50), 3), "p90": round(float(m90), 3)},
        "p_over_100m": round(float(np.mean(revenue >= HIT_THRESHOLD)), 4),
        "p_below_breakeven": round(float(np.mean(multiple < breakeven)), 4),
        "breakeven": breakeven,
    }


def save_forecast(film, result, path=None):
    """Store one forecast in the `forecasts` table and return its id."""
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO forecasts (created_at, title, input_json, revenue_p10, revenue_median, revenue_p90,"
            " p_over_100m, p_below_breakeven, breakeven) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), film.title, film.model_dump_json(),
             result["revenue"]["p10"], result["revenue"]["median"], result["revenue"]["p90"],
             result["p_over_100m"], result["p_below_breakeven"], result["breakeven"]),
        )
        return cur.lastrowid


def history(limit, path=None):
    """The most recent `limit` forecasts, newest first, with the film input parsed back into `input`."""
    with connect(path) as conn:
        rows = conn.execute("SELECT * FROM forecasts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        item["input"] = json.loads(item.pop("input_json"))
        items.append(item)
    return items
