"""Shared test setup: a small model trained on synthetic films, and a fresh SQLite file per test."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.cache import cache
from api.main import app
from core import model as core_model
from core.features import film_features
from core.model import make_model, save_artifacts
from core.uncertainty import fit_uncertainty

HORROR = {"title": "Test Horror", "budget": 5e6, "genres": ["Horror", "Thriller"], "release_month": 10, "runtime": 95}
DRAMA = {"title": "Test Drama", "budget": 25e6, "genres": ["Drama"], "release_month": 9, "runtime": 120}


def synthetic_films(n, rng):
    genres = ["Horror", "Drama", "Comedy", "Action", "Thriller"]
    return [{"budget": float(10 ** rng.uniform(6, 8.4)), "genres": list(rng.choice(genres, rng.integers(1, 3), replace=False)),
             "release_month": int(rng.integers(1, 13)), "runtime": float(rng.integers(80, 150))} for _ in range(n)]


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """Train the real model class on 300 synthetic films (fast) and save artifacts to a temp folder."""
    rng = np.random.default_rng(0)
    X = film_features(synthetic_films(300, rng))
    y = 0.8 + 0.9 * X.log_budget + 0.4 * X["genre_Horror"] - 0.2 * X["genre_Drama"] + rng.normal(0, 0.4, len(X))
    years = rng.integers(1980, 2011, len(X))
    model = make_model().fit(X, y)
    unc = fit_uncertainty(make_model(), X, y.to_numpy(), years, X.log_budget.to_numpy())
    directory = str(tmp_path_factory.mktemp("models"))
    save_artifacts(model, unc, {"model_version": "test"}, directory)
    return directory


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch, model_dir):
    monkeypatch.setenv("MODELS_DIR", model_dir)
    monkeypatch.setenv("MOVIES_DB", str(tmp_path / "test.db"))
    core_model.clear_cache()
    cache.clear()
    yield
    core_model.clear_cache()
    cache.clear()


@pytest.fixture
def client():
    return TestClient(app)
