"""Simulate a slate of films many times and summarize total revenue / total budget.

No correction factor here: drawing residuals around each prediction already brings
totals up to the right level (multiplying by Model Check's factor would count it twice).
"""

import json
from datetime import datetime, timezone

import numpy as np

from core.db import connect
from core.model import sample_log_revenue

MAX_FILMS = 30
HIST_BINS = 40


def simulate(films, n_sims, breakeven, include_shock=True, seed=0):
    log_rev = sample_log_revenue(films, n_sims, seed=seed, include_shock=include_shock)  # (n_sims, n_films)
    total_revenue = (10 ** log_rev).sum(axis=1)
    total_budget = float(sum(f.budget for f in films))
    multiple = total_revenue / total_budget

    lo, hi = np.percentile(multiple, [1, 99])  # histogram over the central 98% so a few huge hits don't flatten it
    counts, edges = np.histogram(multiple, bins=HIST_BINS, range=(lo, hi))
    p10, p50, p90 = np.percentile(multiple, [10, 50, 90])
    return {
        "n_films": len(films),
        "total_budget": total_budget,
        "multiple": {"p10": round(float(p10), 3), "median": round(float(p50), 3),
                     "p90": round(float(p90), 3), "mean": round(float(multiple.mean()), 3)},
        "p_below_breakeven": round(float(np.mean(multiple < breakeven)), 4),
        "p_below_1x": round(float(np.mean(multiple < 1.0)), 4),
        "histogram": {"edges": [round(float(e), 4) for e in edges], "counts": counts.tolist()},
        "breakeven": breakeven, "include_shock": include_shock, "n_sims": n_sims,
    }


def save_slate(name, breakeven, films, path=None):
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO slates (name, created_at, breakeven, films_json) VALUES (?, ?, ?, ?)",
            (name, datetime.now(timezone.utc).isoformat(timespec="seconds"), breakeven,
             json.dumps([f.model_dump() for f in films])),
        )
        return cur.lastrowid


def list_slates(path=None):
    with connect(path) as conn:
        rows = conn.execute("SELECT id, name, created_at, breakeven, films_json FROM slates ORDER BY id DESC").fetchall()
    return [{"id": r["id"], "name": r["name"], "created_at": r["created_at"], "breakeven": r["breakeven"],
             "n_films": len(json.loads(r["films_json"]))} for r in rows]


def get_slate(slate_id, path=None):
    with connect(path) as conn:
        r = conn.execute("SELECT * FROM slates WHERE id = ?", (slate_id,)).fetchone()
    if r is None:
        return None
    return {"id": r["id"], "name": r["name"], "created_at": r["created_at"], "breakeven": r["breakeven"],
            "films": json.loads(r["films_json"])}
