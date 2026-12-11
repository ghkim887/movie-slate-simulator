"""Tests for the Strategy Backtest feature, on a 6-film database we can check by hand."""

import pandas as pd
import pytest

from backtest import service
from core.db import connect, replace_movies

FILMS = [  # id, budget, revenue, genres
    (1, 5e6, 50e6, ["Horror"]),               # 10x
    (2, 8e6, 4e6, ["Horror"]),                # 0.5x
    (3, 20e6, 30e6, ["Horror", "Thriller"]),  # 1.5x
    (4, 15e6, 60e6, ["Drama"]),               # 4x
    (5, 150e6, 300e6, ["Action"]),            # 2x
    (6, 30e6, 90e6, ["Comedy"]),              # 3x
]


@pytest.fixture(autouse=True)
def six_films():
    attrs = pd.DataFrame([{
        "id": i, "title": f"Film {i}", "year": 2000, "month": 6, "budget": b, "revenue": r, "multiple": r / b,
        "runtime": 100, "english": 1, "major_studio": 0, "is_sequel": 0, "based_on_book": 0, "genre_list": g,
    } for i, b, r, g in reversed(FILMS)])  # inserted out of id order, so the pool's ORDER BY is what sorts it
    with connect() as conn:
        replace_movies(conn, attrs)


@pytest.mark.parametrize("genres, lo, hi, expected", [
    (["Horror"], 0, 10e6, {1, 2}),
    (["Horror", "Drama"], 0, 50e6, {1, 2, 3, 4}),
    ([], 100e6, 1e9, {5}),
])
def test_pool_filters(genres, lo, hi, expected):
    assert set(service.strategy_pool(genres, lo, hi).movie_id) == expected


def test_pool_is_sorted_by_movie_id_with_two_genres():
    pool = service.strategy_pool(["Thriller", "Horror"], 0, 1e9)  # film 3 has both genres and appears once
    assert pool.movie_id.tolist() == [1, 2, 3]


def test_same_seed_same_result():
    pool = service.strategy_pool([], 0, 1e9)
    assert service.run_backtest(pool, [1, 5], 1000, 2.5, seed=2) == service.run_backtest(pool, [1, 5], 1000, 2.5, seed=2)


def test_single_film_pool_by_hand():
    pool = service.strategy_pool(["Action"], 0, 1e9)  # one film earning exactly 2x
    assert service.run_backtest(pool, [1, 5], 500, 2.5)[0]["p_below_breakeven"] == 1.0
    assert service.run_backtest(pool, [5], 500, 1.5)[0]["p_below_breakeven"] == 0.0


def test_api_errors_and_warning(client):
    assert client.get("/backtest", params={"genres": ["Western"]}).status_code == 400   # empty pool
    assert client.get("/backtest", params={"genres": ["Nope"]}).status_code == 422
    assert client.get("/backtest", params={"sizes": "abc"}).status_code == 400
    assert client.get("/backtest", params={"min_budget": 5e7, "max_budget": 1e7}).status_code == 400
    body = client.get("/backtest", params={"genres": ["Horror"], "sizes": "1,5"}).json()
    assert body["pool_size"] == 3 and "rough" in body["warning"]


def test_repeat_request_is_served_from_cache(client):
    params = {"genres": ["Horror"], "sizes": "1,5"}
    assert client.get("/backtest", params=params).headers["X-Cache"] == "MISS"
    assert client.get("/backtest", params=params).headers["X-Cache"] == "HIT"
