"""Load the raw TMDB movie file and keep only the films the project can use."""

import json

import pandas as pd

REQUIRED_COLUMNS = [
    "id", "title", "budget", "revenue", "status", "release_date", "runtime",
    "genres", "keywords", "production_companies", "original_language",
]
FIRST_YEAR = 1980
MIN_BUDGET = 1_000_000   # smaller values are usually unit errors (e.g. budget = 7)
MIN_REVENUE = 10_000     # 0 means "unknown" in TMDB, not "earned nothing"


def names(json_text):
    """Turn TMDB's JSON text like '[{"name": "Drama"}]' into ['Drama']."""
    if not isinstance(json_text, str) or json_text == "":
        return []
    return [item["name"] for item in json.loads(json_text)]


def load_movies(path):
    """Read the raw movie file (.csv or .parquet) and check the columns we need."""
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Movie file is missing columns: {missing}")
    return df


def clean_movies(df):
    """Keep released films from 1980 on with a real budget, revenue, date and runtime."""
    df = df[(df.status == "Released") & (df.budget >= MIN_BUDGET) & (df.revenue >= MIN_REVENUE)].copy()
    df["date"] = pd.to_datetime(df.release_date, errors="coerce")
    df = df.dropna(subset=["date", "runtime"])
    df["year"] = df.date.dt.year.astype(int)
    df["month"] = df.date.dt.month.astype(int)
    df = df[df.year >= FIRST_YEAR].drop_duplicates(subset="id")
    # Sort by TMDB id so results don't depend on the row order of the downloaded file.
    return df.sort_values("id", kind="stable").reset_index(drop=True)
