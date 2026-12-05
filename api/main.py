"""FastAPI server. Each teammate's feature adds its own router here.

Start it from the repo root:
    uvicorn api.main:app --reload
"""

import logging

from fastapi import FastAPI

from api.model_check_api import router as model_check_router

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Movie Slate Simulator API")
app.include_router(model_check_router)


@app.get("/health")
def health():
    return {"status": "ok"}
