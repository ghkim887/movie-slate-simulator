"""API endpoints for the Model Check page (owner: Thanatorn Onraksa)."""

import logging

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response

from api.cache import cache, make_key
from model_check import metrics
from model_check.db import load_evaluation, load_predictions

log = logging.getLogger("api.model_check")
router = APIRouter(prefix="/model-check", tags=["model check"])

NOT_BUILT = "Model Check results not built yet. Run: python -m model_check.build data/raw/tmdb_5000_movies.csv"

# Which stored column each predictor uses. Single-film metrics use RAW predictions (fair
# comparison); slate totals use the corrected ones (so totals aren't ~30% too low).
RAW = {"model": "raw_predicted_revenue", "baseline": "raw_baseline_revenue", "no_info": "noinfo_revenue"}
CORRECTED = {"model": "predicted_revenue", "budget_only": "baseline_revenue", "no_info": "noinfo_revenue"}


def _predictions(year=None):
    try:
        return load_predictions(year=year)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail=NOT_BUILT)


def _evaluation(name):
    try:
        return load_evaluation()[name]
    except (FileNotFoundError, KeyError):
        raise HTTPException(status_code=503, detail=NOT_BUILT)


def _single_film_metrics(actual, predicted):
    return {
        "r2_log": metrics.r2_score(np.log10(actual), np.log10(predicted)),
        "median_pct_error": metrics.median_pct_error(actual, predicted),
        "share_within_50pct": metrics.share_within(actual, predicted, 0.5),
    }


@router.get("/summary")
def summary():
    """Single-film accuracy: full model vs. budget-only vs. no information, on raw predictions."""
    df = _predictions()
    log.info("summary requested (%d films)", len(df))
    result = {"films": len(df), "years": [int(df.year.min()), int(df.year.max())]}
    for name, column in RAW.items():
        result[name] = _single_film_metrics(df.actual_revenue, df[column])
    return result


@router.get("/predictions")
def predictions(year: int | None = Query(None, ge=2011, le=2016)):
    """Every test film with its real and predicted revenue (for the scatter chart)."""
    df = _predictions(year)
    log.info("predictions requested year=%s (%d films)", year, len(df))
    return df.to_dict(orient="records")


@router.get("/slate-error")
def slate_error(response: Response, sizes: str = "1,5,10,20", trials: int = Query(500, ge=50, le=5000)):
    """Median error on TOTAL revenue for random slates of each size, for each predictor.

    `sizes` is a comma-separated list, e.g. "1,5,10,20". Cached for 10 minutes per (sizes, trials).
    """
    try:
        size_list = sorted({int(s) for s in sizes.split(",")})
    except ValueError:
        raise HTTPException(status_code=400, detail="sizes must be whole numbers separated by commas, e.g. 1,5,10")
    if not size_list or len(size_list) > 10 or any(s < 1 or s > 50 for s in size_list):
        raise HTTPException(status_code=400, detail="give 1 to 10 slate sizes, each between 1 and 50")

    key = make_key("model_check.slate_error", {"sizes": size_list, "trials": trials})
    result = cache.get(key)
    response.headers["X-Cache"] = "HIT" if result is not None else "MISS"
    log.info("slate error requested sizes=%s trials=%d cache=%s", size_list, trials, response.headers["X-Cache"])
    if result is None:
        df = _predictions()
        result = [
            {"slate_size": s,
             **{name: metrics.slate_error(df.actual_revenue, df[col], s, trials=trials) for name, col in CORRECTED.items()}}
            for s in size_list
        ]
        cache.set(key, result)
    return result


@router.get("/risk-ranking")
def risk_ranking():
    """Do slates the model rates riskier actually fail more often? (AUC, safest vs riskiest quarter)"""
    log.info("risk ranking requested")
    return _evaluation("risk_ranking")


@router.get("/coverage")
def coverage():
    """How often the real slate result lands inside the model's 80% range."""
    log.info("coverage requested")
    return _evaluation("coverage")


@router.get("/year-effects")
def year_effects():
    """Actual / predicted revenue by release year (market-wide swings)."""
    log.info("year effects requested")
    return _evaluation("year_effects")
