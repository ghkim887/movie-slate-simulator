"""Tests for the Film Forecast feature (owner: Alex).

The model here is the synthetic one from conftest.py, so these test properties, not the real numbers.
Run from the repo root:  pytest
"""

import numpy as np
import pytest

from core.model import sample_log_revenue
from core.schemas import FilmInput
from forecast import service
from tests.conftest import DRAMA, HORROR

# ---------- service ----------


def test_ranges_ordered_and_probabilities_valid():
    result = service.forecast(FilmInput(**HORROR), 2.5)
    rev, mult = result["revenue"], result["multiple"]
    assert rev["p10"] <= rev["median"] <= rev["p90"]
    assert mult["p10"] <= mult["median"] <= mult["p90"]
    assert 0 <= result["p_over_100m"] <= 1
    assert 0 <= result["p_below_breakeven"] <= 1
    assert result["breakeven"] == 2.5
    assert isinstance(rev["median"], int)


def test_multiple_is_revenue_over_budget():
    film = FilmInput(**HORROR)
    result = service.forecast(film, 2.5)
    assert result["multiple"]["median"] == pytest.approx(result["revenue"]["median"] / film.budget, abs=1e-3)


def test_higher_breakeven_means_more_risk():
    film = FilmInput(**DRAMA)
    low = service.forecast(film, 1.5)["p_below_breakeven"]
    high = service.forecast(film, 4.0)["p_below_breakeven"]
    assert high > low


def test_median_matches_core_sampling():
    film = FilmInput(**HORROR)
    expected = np.median(10 ** sample_log_revenue([film], 10_000, seed=0)[:, 0])
    assert service.forecast(film, 2.5)["revenue"]["median"] == round(expected)


def test_same_seed_same_answer():
    film = FilmInput(**HORROR)
    assert service.forecast(film, 2.5, seed=3) == service.forecast(film, 2.5, seed=3)


def test_save_and_read_back():
    film = FilmInput(**HORROR)
    result = service.forecast(film, 2.5)
    forecast_id = service.save_forecast(film, result)
    [row] = service.history(5)
    assert row["id"] == forecast_id
    assert row["title"] == HORROR["title"]
    assert row["input"]["genres"] == HORROR["genres"]
    assert "input_json" not in row
    assert row["revenue_median"] == result["revenue"]["median"]
    assert row["p_below_breakeven"] == result["p_below_breakeven"]

# ---------- API ----------


def test_post_forecast(client):
    resp = client.post("/forecast", json={**HORROR, "breakeven": 2.5})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"forecast_id", "revenue", "multiple", "p_over_100m", "p_below_breakeven", "breakeven"}
    assert set(body["revenue"]) == {"p10", "median", "p90"}
    assert body["forecast_id"] == 1


def test_breakeven_defaults_to_2_5(client):
    assert client.post("/forecast", json=HORROR).json()["breakeven"] == 2.5


@pytest.mark.parametrize("bad", [
    {"release_month": 13},
    {"genres": ["Western Noir"]},
    {"breakeven": 9},
    {"genres": []},
    {"budget": 100},
])
def test_invalid_input_is_422_and_not_saved(client, bad):
    resp = client.post("/forecast", json={**HORROR, **bad})
    assert resp.status_code == 422
    assert client.get("/forecast/history").json() == []


def test_history_newest_first_and_limit(client):
    for title in ("first", "second", "third"):
        client.post("/forecast", json={**HORROR, "title": title})
    rows = client.get("/forecast/history").json()
    assert [r["title"] for r in rows] == ["third", "second", "first"]
    assert [r["title"] for r in client.get("/forecast/history", params={"limit": 2}).json()] == ["third", "second"]
    assert set(rows[0]) == {"id", "created_at", "title", "input", "revenue_p10", "revenue_median", "revenue_p90",
                            "p_over_100m", "p_below_breakeven", "breakeven"}


@pytest.mark.parametrize("limit", [0, 101])
def test_history_limit_bounds(client, limit):
    assert client.get("/forecast/history", params={"limit": limit}).status_code == 422


def test_untitled_film_saves_null_title(client):
    film = {k: v for k, v in DRAMA.items() if k != "title"}
    assert client.post("/forecast", json=film).status_code == 200
    assert client.get("/forecast/history").json()[0]["title"] is None
