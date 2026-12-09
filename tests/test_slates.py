"""Tests for the Slate Simulation feature."""

import numpy as np
import pytest

from core.model import sample_log_revenue
from core.schemas import FilmInput
from slates import service
from tests.conftest import DRAMA, HORROR


def test_same_seed_same_result():
    films = [FilmInput(**HORROR), FilmInput(**DRAMA)]
    assert service.simulate(films, 2000, 2.5, seed=1) == service.simulate(films, 2000, 2.5, seed=1)


def test_pooling_identical_films_narrows_the_range():
    one = service.simulate([FilmInput(**HORROR)], 10_000, 2.5, include_shock=False)["multiple"]
    ten = service.simulate([FilmInput(**HORROR)] * 10, 10_000, 2.5, include_shock=False)["multiple"]
    assert ten["p90"] / ten["p10"] < one["p90"] / one["p10"]


def test_one_film_slate_matches_core_sampling(client):
    slate = client.post("/slates/simulate", json={"films": [HORROR]}).json()
    film = FilmInput(**HORROR)
    multiple = 10 ** sample_log_revenue([film], 10_000, seed=0)[:, 0] / film.budget
    assert slate["multiple"]["median"] == pytest.approx(np.median(multiple), rel=0.01)


def test_slate_size_limits(client):
    assert client.post("/slates/simulate", json={"films": [HORROR] * 31}).status_code == 422
    assert client.post("/slates/simulate", json={"films": []}).status_code == 422
    assert client.post("/slates/simulate", json={"films": [HORROR], "n_sims": 10}).status_code == 422


def test_repeat_request_is_served_from_cache(client):
    body = {"films": [HORROR, DRAMA], "n_sims": 2000}
    first = client.post("/slates/simulate", json=body)
    second = client.post("/slates/simulate", json=body)
    other = client.post("/slates/simulate", json={**body, "breakeven": 3.0})
    assert first.headers["X-Cache"] == "MISS" and second.headers["X-Cache"] == "HIT"
    assert other.headers["X-Cache"] == "MISS"
    assert first.json() == second.json()


def test_save_list_and_load_slate(client):
    slate_id = client.post("/slates", json={"name": "Horror pair", "films": [HORROR, HORROR]}).json()["id"]
    assert client.get("/slates").json()[0]["n_films"] == 2
    loaded = client.get(f"/slates/{slate_id}").json()
    assert loaded["name"] == "Horror pair" and loaded["films"][0]["genres"] == ["Horror", "Thriller"]
    assert client.get("/slates/999").status_code == 404
