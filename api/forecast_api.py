"""API endpoints for the Film Forecast page (owner: Alex)."""

import logging

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from core.schemas import BREAKEVEN_DEFAULT, BREAKEVEN_MAX, BREAKEVEN_MIN, FilmInput
from forecast import service

log = logging.getLogger("api.forecast")
router = APIRouter(prefix="/forecast", tags=["film forecast"])


class ForecastRequest(FilmInput):
    breakeven: float = Field(BREAKEVEN_DEFAULT, ge=BREAKEVEN_MIN, le=BREAKEVEN_MAX,
                             description="Revenue ÷ budget the film must reach to count as earning its budget back")


class RevenueRange(BaseModel):
    p10: int
    median: int
    p90: int


class MultipleRange(BaseModel):
    p10: float
    median: float
    p90: float


class ForecastResponse(BaseModel):
    forecast_id: int
    revenue: RevenueRange
    multiple: MultipleRange
    p_over_100m: float
    p_below_breakeven: float
    breakeven: float


class HistoryItem(BaseModel):
    id: int
    created_at: str
    title: str | None
    input: FilmInput
    revenue_p10: float
    revenue_median: float
    revenue_p90: float
    p_over_100m: float
    p_below_breakeven: float
    breakeven: float


@router.post("", response_model=ForecastResponse)
def make_forecast(req: ForecastRequest):
    """Forecast one film's revenue range and break-even risk, and save it to the history."""
    film = FilmInput(**req.model_dump(exclude={"breakeven"}))
    result = service.forecast(film, req.breakeven)
    forecast_id = service.save_forecast(film, result)
    log.info("forecast %d: budget=%.0f genres=%s month=%d breakeven=%.1f -> median=%d p_below=%.4f",
             forecast_id, film.budget, film.genres, film.release_month, req.breakeven,
             result["revenue"]["median"], result["p_below_breakeven"])
    return {"forecast_id": forecast_id, **result}


@router.get("/history", response_model=list[HistoryItem])
def forecast_history(limit: int = Query(20, ge=1, le=100)):
    """The most recent saved forecasts, newest first."""
    items = service.history(limit)
    log.info("history requested limit=%d (%d rows)", limit, len(items))
    return items
