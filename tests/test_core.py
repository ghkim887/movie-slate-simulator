"""Tests for the shared core: cleaning, features, input validation, sampling."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from core.data import clean_movies
from core.features import FEATURE_COLUMNS, film_features, movie_attributes, movie_features
from core.model import sample_log_revenue
from core.schemas import FilmInput
from tests.conftest import HORROR


def tmdb_row(**overrides):
    row = {"id": 1, "title": "A", "budget": 5e6, "revenue": 20e6, "status": "Released", "release_date": "2005-10-14",
           "runtime": 95.0, "genres": '[{"id": 27, "name": "Horror"}, {"id": 53, "name": "Thriller"}]',
           "keywords": '[{"id": 1, "name": "sequel"}]', "production_companies": '[{"name": "Lionsgate"}]',
           "original_language": "en"}
    row.update(overrides)
    return row


def test_one_film_gives_all_37_columns_in_order():
    X = film_features([FilmInput(**HORROR)])
    assert list(X.columns) == FEATURE_COLUMNS and len(FEATURE_COLUMNS) == 37
    assert X.loc[0, "genre_Horror"] == 1 and X.loc[0, "month_10"] == 1 and X.loc[0, "genre_Drama"] == 0


def test_training_rows_and_user_input_produce_identical_features():
    attrs = movie_attributes(clean_movies(pd.DataFrame([tmdb_row()])))
    from_data = movie_features(attrs).iloc[0]
    from_input = film_features([{**HORROR, "is_sequel": True, "major_studio": True}]).iloc[0]
    pd.testing.assert_series_equal(from_data, from_input, check_names=False)


def test_cleaning_keeps_only_usable_films():
    raw = pd.DataFrame([tmdb_row(id=1), tmdb_row(id=2, budget=0), tmdb_row(id=3, release_date="1975-05-01"),
                        tmdb_row(id=4, status="Rumored"), tmdb_row(id=5, revenue=0)])
    assert clean_movies(raw).id.tolist() == [1]


def test_cleaned_films_are_in_id_order_whatever_the_file_order():
    raw = pd.DataFrame([tmdb_row(id=i, title=f"Film {i}") for i in [42, 7, 19, 3]])
    assert clean_movies(raw).id.tolist() == [3, 7, 19, 42]
    assert clean_movies(raw.iloc[::-1]).equals(clean_movies(raw))


def test_unknown_genre_and_bad_budget_rejected():
    with pytest.raises(ValidationError):
        FilmInput(**{**HORROR, "genres": ["Sci-fi"]})
    with pytest.raises(ValidationError):
        FilmInput(**{**HORROR, "budget": 500})


def test_same_seed_same_draws():
    films = [FilmInput(**HORROR)]
    assert np.array_equal(sample_log_revenue(films, 500, seed=3), sample_log_revenue(films, 500, seed=3))


def test_films_are_independent_without_the_common_shock():
    draws = sample_log_revenue([FilmInput(**HORROR)] * 2, 20_000, seed=0, include_shock=False)
    assert abs(np.corrcoef(draws[:, 0], draws[:, 1])[0, 1]) < 0.05
