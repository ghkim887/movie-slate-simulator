"""Turn films into the 37 model columns. Training data and user input go through the same function."""

import numpy as np
import pandas as pd

from core.data import names

# Fixed lists: a single user-entered film must produce exactly the same columns as the training data.
GENRES = [
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family",
    "Fantasy", "Foreign", "History", "Horror", "Music", "Mystery", "Romance", "Science Fiction",
    "Thriller", "War", "Western",
]
MAJOR_STUDIOS = [
    "Warner Bros.", "Universal Pictures", "Paramount Pictures",
    "Twentieth Century Fox Film Corporation", "Columbia Pictures",
    "Walt Disney Pictures", "New Line Cinema", "Metro-Goldwyn-Mayer (MGM)",
    "DreamWorks SKG", "Lionsgate",
]
FEATURE_COLUMNS = (
    ["log_budget", "runtime", "is_english", "major_studio", "is_sequel", "based_on_book"]
    + [f"genre_{g}" for g in GENRES]
    + [f"month_{m}" for m in range(1, 13)]
)


def _feature_row(budget, runtime, english, major_studio, is_sequel, based_on_book, genres, month):
    row: dict[str, float] = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    row.update(
        log_budget=float(np.log10(budget)), runtime=float(runtime), is_english=int(english),
        major_studio=int(major_studio), is_sequel=int(is_sequel), based_on_book=int(based_on_book),
    )
    for g in genres:
        if g in GENRES:
            row[f"genre_{g}"] = 1
    row[f"month_{int(month)}"] = 1
    return row


def movie_attributes(df):
    """Add readable attributes to a cleaned TMDB frame (used for SQLite and for features)."""
    df = df.copy()
    keywords = df.keywords.map(names)
    companies = df.production_companies.map(names)
    df["genre_list"] = df.genres.map(lambda s: [g for g in names(s) if g in GENRES])
    df["english"] = (df.original_language == "en").astype(int)
    df["major_studio"] = companies.map(lambda cs: int(any(m in cs for m in MAJOR_STUDIOS)))
    df["is_sequel"] = keywords.map(lambda ks: int("sequel" in ks))
    df["based_on_book"] = keywords.map(lambda ks: int("based on novel" in ks or "based on comic book" in ks))
    df["log_budget"] = np.log10(df.budget)
    df["log_revenue"] = np.log10(df.revenue)
    df["multiple"] = df.revenue / df.budget
    return df


def movie_features(attrs):
    """Model columns for a frame returned by movie_attributes()."""
    rows = [
        _feature_row(r.budget, r.runtime, r.english, r.major_studio, r.is_sequel, r.based_on_book,
                     r.genre_list, r.month)
        for r in attrs.itertuples()
    ]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS, index=attrs.index)


def film_features(films):
    """Model columns for user films (FilmInput objects or plain dicts with the same fields)."""
    rows = []
    for f in films:
        f = f.model_dump() if hasattr(f, "model_dump") else dict(f)
        rows.append(_feature_row(f["budget"], f["runtime"], f.get("english", True), f.get("major_studio", False),
                                 f.get("is_sequel", False), f.get("based_on_book", False),
                                 f["genres"], f["release_month"]))
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)
