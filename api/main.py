"""FastAPI server. Each feature adds its own router here.

Start it from the repo root:
    uvicorn api.main:app --reload
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.backtest_api import router as backtest_router
from api.forecast_api import router as forecast_router
from api.model_check_api import router as model_check_router
from api.slates_api import router as slates_router
from core.features import GENRES
from core.model import MODEL_VERSION, load_artifacts
from core.schemas import (BREAKEVEN_DEFAULT, BREAKEVEN_MAX, BREAKEVEN_MIN, BUDGET_MAX, BUDGET_MIN,
                          RUNTIME_MAX, RUNTIME_MIN)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

NOT_BUILT = "The model or database has not been built yet. Run: python -m core.build data/raw/tmdb_5000_movies.csv"

app = FastAPI(title="Movie Slate Simulator API", version="1.0")
app.include_router(forecast_router)
app.include_router(slates_router)
app.include_router(backtest_router)
app.include_router(model_check_router)


@app.exception_handler(FileNotFoundError)
def not_built(request: Request, exc: FileNotFoundError):
    log.warning("%s %s -> 503 (missing %s)", request.method, request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": NOT_BUILT})


@app.get("/health")
def health():
    try:
        load_artifacts()
        ready = True
    except FileNotFoundError:
        ready = False
    return {"status": "ok", "model_ready": ready, "model_version": MODEL_VERSION}


@app.get("/options")
def options():
    """Everything the pages need to build their input widgets."""
    return {
        "genres": GENRES,
        "budget": {"min": BUDGET_MIN, "max": BUDGET_MAX},
        "runtime": {"min": RUNTIME_MIN, "max": RUNTIME_MAX},
        "breakeven": {"default": BREAKEVEN_DEFAULT, "min": BREAKEVEN_MIN, "max": BREAKEVEN_MAX},
        "model_version": MODEL_VERSION,
    }
