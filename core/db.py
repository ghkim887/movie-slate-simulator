"""SQLite location, connection helper, and table definitions shared by all features."""

import os
import sqlite3
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS movies (
    movie_id INTEGER PRIMARY KEY, title TEXT NOT NULL, year INTEGER, month INTEGER,
    budget REAL, revenue REAL, multiple REAL, runtime REAL,
    english INTEGER, major_studio INTEGER, is_sequel INTEGER, based_on_book INTEGER
);
CREATE TABLE IF NOT EXISTS movie_genres (
    movie_id INTEGER REFERENCES movies(movie_id), genre TEXT,
    PRIMARY KEY (movie_id, genre)
);
CREATE INDEX IF NOT EXISTS idx_movie_genres_genre ON movie_genres(genre);
CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, title TEXT, input_json TEXT,
    revenue_p10 REAL, revenue_median REAL, revenue_p90 REAL,
    p_over_100m REAL, p_below_breakeven REAL, breakeven REAL
);
CREATE TABLE IF NOT EXISTS slates (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, created_at TEXT,
    breakeven REAL, films_json TEXT
);
"""


def db_path():
    """Database location. Tests set MOVIES_DB to use a temporary file instead."""
    return os.environ.get("MOVIES_DB", os.path.join("data", "movies.db"))


@contextmanager
def connect(path=None):
    """Open the database, create missing tables, commit on success, always close."""
    path = path or db_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def replace_movies(conn, attrs):
    """Replace the movies and movie_genres tables with a frame from core.features.movie_attributes()."""
    conn.execute("DELETE FROM movie_genres")
    conn.execute("DELETE FROM movies")
    conn.executemany(
        "INSERT INTO movies VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(int(r.id), r.title, int(r.year), int(r.month), float(r.budget), float(r.revenue), float(r.multiple),
          float(r.runtime), int(r.english), int(r.major_studio), int(r.is_sequel), int(r.based_on_book))
         for r in attrs.itertuples()],
    )
    conn.executemany(
        "INSERT INTO movie_genres VALUES (?, ?)",
        [(int(r.id), g) for r in attrs.itertuples() for g in r.genre_list],
    )
