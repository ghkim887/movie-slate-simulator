"""API endpoints for the Model Check page (owner: Thanatorn Onraksa)."""

import logging

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from model_check import metrics
from model_check.db import load_predictions

log = logging.getLogger("api.model_check")
router = APIRouter(prefix="/model-check", tags=["model check"])

NOT_BUILT = "No predictions stored yet. Run: python -m model_check.build data/raw/tmdb_5000_movies.csv"


def _get_predictions(year=None):
    try:
        return load_predictions(year=year)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail=NOT_BUILT)


@router.get("/summary")
def summary():
    """Headline accuracy numbers for the model vs. the budget-only baseline."""
    df = _get_predictions()
    log.info("summary requested (%d films)", len(df))
    actual = df.actual_revenue
    return {
        "films": len(df),
        "years": [int(df.year.min()), int(df.year.max())],
        "model": {
            "r2_log": metrics.r2_score(np.log10(actual), np.log10(df.predicted_revenue)),
            "median_pct_error": metrics.median_pct_error(actual, df.predicted_revenue),
            "share_within_50pct": metrics.share_within(actual, df.predicted_revenue, 0.5),
        },
        "baseline": {
            "r2_log": metrics.r2_score(np.log10(actual), np.log10(df.baseline_revenue)),
            "median_pct_error": metrics.median_pct_error(actual, df.baseline_revenue),
            "share_within_50pct": metrics.share_within(actual, df.baseline_revenue, 0.5),
        },
    }


@router.get("/predictions")
def predictions(year: int | None = Query(None, ge=2011, le=2016)):
    """Every test film with its real and predicted revenue (for the scatter chart)."""
    df = _get_predictions(year)
    log.info("predictions requested year=%s (%d films)", year, len(df))
    return df.to_dict(orient="records")


@router.get("/slate-error")
def slate_error(sizes: str = "1,5,10,20", trials: int = Query(500, ge=50, le=5000)):
    """Median error on total revenue for random slates of each size.

    `sizes` is a comma-separated list, e.g. "1,5,10,20".
    """
    try:
        size_list = [int(s) for s in sizes.split(",")]
    except ValueError:
        raise HTTPException(status_code=400, detail="sizes must be whole numbers separated by commas, e.g. 1,5,10")
    if not size_list or len(size_list) > 10 or any(s < 1 or s > 50 for s in size_list):
        raise HTTPException(status_code=400, detail="give 1 to 10 slate sizes, each between 1 and 50")

    df = _get_predictions()
    log.info("slate error requested sizes=%s trials=%d", size_list, trials)
    return [
        {
            "slate_size": s,
            "median_pct_error": metrics.slate_error(df.actual_revenue, df.predicted_revenue, s, trials=trials),
        }
        for s in sorted(set(size_list))
    ]
