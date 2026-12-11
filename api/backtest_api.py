"""Strategy Backtest endpoint."""

import logging

from fastapi import APIRouter, HTTPException, Query, Response

from api.cache import cache, make_key
from backtest import service
from core.features import GENRES
from core.schemas import BREAKEVEN_DEFAULT, BREAKEVEN_MAX, BREAKEVEN_MIN

log = logging.getLogger("api.backtest")
router = APIRouter(prefix="/backtest", tags=["strategy backtest"])


def parse_sizes(sizes):
    try:
        size_list = sorted({int(s) for s in sizes.split(",")})
    except ValueError:
        raise HTTPException(status_code=400, detail="sizes must be whole numbers separated by commas, e.g. 1,5,20")
    if not 1 <= len(size_list) <= 6 or any(s < 1 or s > 50 for s in size_list):
        raise HTTPException(status_code=400, detail="give 1 to 6 slate sizes, each between 1 and 50")
    return size_list


@router.get("")
def backtest(
    response: Response,
    genres: list[str] = Query(default=[], description="Repeat to choose several; empty = all genres"),
    min_budget: float = Query(0, ge=0),
    max_budget: float = Query(1e9, gt=0),
    sizes: str = "1,5,20",
    trials: int = Query(4000, ge=500, le=20_000),
    breakeven: float = Query(BREAKEVEN_DEFAULT, ge=BREAKEVEN_MIN, le=BREAKEVEN_MAX),
    seed: int = Query(0, ge=0),
):
    unknown = [g for g in genres if g not in GENRES]
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown genre(s): {unknown}")
    if min_budget >= max_budget:
        raise HTTPException(status_code=400, detail="min_budget must be below max_budget")
    size_list = parse_sizes(sizes)

    params = {"genres": sorted(genres), "min_budget": min_budget, "max_budget": max_budget,
              "sizes": size_list, "trials": trials, "breakeven": breakeven, "seed": seed}
    key = make_key("backtest", params)
    result = cache.get(key)
    response.headers["X-Cache"] = "HIT" if result is not None else "MISS"
    if result is None:
        pool = service.strategy_pool(genres, min_budget, max_budget)
        if pool.empty:
            raise HTTPException(status_code=400, detail="No films match this strategy. Widen the genres or budget band.")
        warning = None
        if len(pool) < service.SMALL_POOL:
            warning = f"Only {len(pool)} films match, so these numbers are rough."
        result = {"pool_size": len(pool), "breakeven": breakeven,
                  "results": service.run_backtest(pool, size_list, trials, breakeven, seed), "warning": warning}
        cache.set(key, result)
    log.info("backtest genres=%s budget=[%.0f, %.0f) pool=%d (cache %s)", genres, min_budget, max_budget,
             result["pool_size"], response.headers["X-Cache"])
    return result
