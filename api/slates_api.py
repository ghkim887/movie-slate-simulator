"""Slate Simulation endpoints."""

import logging

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from api.cache import cache, make_key
from core.model import MODEL_VERSION
from core.schemas import BREAKEVEN_DEFAULT, BREAKEVEN_MAX, BREAKEVEN_MIN, FilmInput
from slates import service

log = logging.getLogger("api.slates")
router = APIRouter(prefix="/slates", tags=["slate simulation"])


class SimulateRequest(BaseModel):
    films: list[FilmInput] = Field(..., min_length=1, max_length=service.MAX_FILMS)
    n_sims: int = Field(10_000, ge=1_000, le=50_000)
    breakeven: float = Field(BREAKEVEN_DEFAULT, ge=BREAKEVEN_MIN, le=BREAKEVEN_MAX)
    include_shock: bool = True
    seed: int = Field(0, ge=0)


class SaveSlateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    breakeven: float = Field(BREAKEVEN_DEFAULT, ge=BREAKEVEN_MIN, le=BREAKEVEN_MAX)
    films: list[FilmInput] = Field(..., min_length=1, max_length=service.MAX_FILMS)


class MultipleSummary(BaseModel):
    p10: float
    median: float
    p90: float
    mean: float


class Histogram(BaseModel):
    edges: list[float]
    counts: list[int]


class SimulateResponse(BaseModel):
    n_films: int
    total_budget: float
    multiple: MultipleSummary
    p_below_breakeven: float = Field(ge=0, le=1)
    p_below_1x: float = Field(ge=0, le=1)
    histogram: Histogram
    breakeven: float
    include_shock: bool
    n_sims: int


class SlateId(BaseModel):
    id: int


class SlateSummary(BaseModel):
    id: int
    name: str
    created_at: str
    breakeven: float
    n_films: int


class SlateDetail(BaseModel):
    id: int
    name: str
    created_at: str
    breakeven: float
    films: list[FilmInput]


@router.post("/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest, response: Response):
    """Simulate a slate. Repeated identical requests are served from the cache (X-Cache header)."""
    key = make_key("slates.simulate", {**req.model_dump(), "model": MODEL_VERSION})
    result = cache.get(key)
    response.headers["X-Cache"] = "HIT" if result is not None else "MISS"
    if result is None:
        result = service.simulate(req.films, req.n_sims, req.breakeven, req.include_shock, req.seed)
        cache.set(key, result)
    log.info("simulate %d films (cache %s) -> median=%.2fx p_below=%.2f", len(req.films),
             response.headers["X-Cache"], result["multiple"]["median"], result["p_below_breakeven"])
    return result


@router.post("", response_model=SlateId)
def save_slate(req: SaveSlateRequest):
    slate_id = service.save_slate(req.name, req.breakeven, req.films)
    log.info("saved slate %d (%s, %d films)", slate_id, req.name, len(req.films))
    return {"id": slate_id}


@router.get("", response_model=list[SlateSummary])
def list_slates():
    return service.list_slates()


@router.get("/{slate_id}", response_model=SlateDetail)
def get_slate(slate_id: int):
    slate = service.get_slate(slate_id)
    if slate is None:
        raise HTTPException(status_code=404, detail=f"No saved slate with id {slate_id}")
    return slate
