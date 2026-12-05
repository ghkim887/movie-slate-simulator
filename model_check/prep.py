"""Load the TMDB movie file, clean it, and turn each film into model inputs.

The cleaning rules and features follow experiments/prototype_slate_validation.py,
so the numbers here line up with the team's prototype.
"""

import json

import numpy as np
import pandas as pd

MAJOR_STUDIOS = [
    "Warner Bros.", "Universal Pictures", "Paramount Pictures",
    "Twentieth Century Fox Film Corporation", "Columbia Pictures",
    "Walt Disney Pictures", "New Line Cinema", "Metro-Goldwyn-Mayer (MGM)",
    "DreamWorks SKG", "Lionsgate",
]

REQUIRED_COLUMNS = [
    "title", "budget", "revenue", "status", "release_date", "runtime",
    "genres", "keywords", "production_companies", "original_language",
]


def _names(json_text):
    """Turn TMDB's JSON text like '[{"name": "Drama"}]' into ['Drama']."""
    if not isinstance(json_text, str) or json_text == "":
        return []
    return [item["name"] for item in json.loads(json_text)]


def load_movies(path):
    """Read the raw movie file (.csv or .parquet)."""
    if str(path).endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Movie file is missing columns: {missing}")
    return df


def clean_movies(df):
    """Keep released films from 1980 on with a real budget and revenue.

    In TMDB, a budget or revenue of 0 means "unknown", not "earned nothing",
    so those films are removed.
    """
    df = df[(df.budget >= 1_000_000) & (df.revenue >= 10_000) & (df.status == "Released")].copy()
    df["date"] = pd.to_datetime(df.release_date, errors="coerce")
    df = df.dropna(subset=["date", "runtime"])
    df["year"] = df.date.dt.year.astype(int)
    df["month"] = df.date.dt.month.astype(int)
    df = df[df.year >= 1980].reset_index(drop=True)
    return df


def add_features(df):
    """Add the model input columns. Returns (df, list_of_feature_names)."""
    df = df.copy()
    genres = df.genres.map(_names)
    keywords = df.keywords.map(_names)
    companies = df.production_companies.map(_names)

    df["log_budget"] = np.log10(df.budget)
    df["log_revenue"] = np.log10(df.revenue)
    df["is_english"] = (df.original_language == "en").astype(int)
    df["is_sequel"] = keywords.map(lambda ks: int("sequel" in ks))
    df["based_on_book"] = keywords.map(
        lambda ks: int("based on novel" in ks or "based on comic book" in ks))
    df["major_studio"] = companies.map(lambda cs: int(any(m in cs for m in MAJOR_STUDIOS)))

    features = ["log_budget", "runtime", "is_english", "major_studio", "is_sequel", "based_on_book"]

    # One yes/no column per genre, e.g. genre_Horror = 1 if the film is a horror film.
    all_genres = sorted({g for gs in genres for g in gs})
    for g in all_genres:
        df["genre_" + g] = genres.map(lambda gs, g=g: int(g in gs))
        features.append("genre_" + g)

    # One yes/no column per release month (summer and holiday releases earn more).
    for m in range(1, 13):
        df[f"month_{m}"] = (df.month == m).astype(int)
        features.append(f"month_{m}")

    return df, features
