"""Save and read the model's test-set predictions in SQLite."""

import os
import sqlite3

import pandas as pd

TABLE = "model_check_predictions"
COLUMNS = ["title", "year", "budget", "actual_revenue", "predicted_revenue", "baseline_revenue"]


def db_path():
    """Database location. Tests set MOVIES_DB to use a temporary file instead."""
    return os.environ.get("MOVIES_DB", os.path.join("data", "movies.db"))


def save_predictions(df, path=None):
    """Replace the predictions table with the rows in `df`."""
    path = path or db_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with sqlite3.connect(path) as conn:
        df[COLUMNS].to_sql(TABLE, conn, if_exists="replace", index=False)


def load_predictions(year=None, path=None):
    """Read stored predictions, optionally for one release year only.

    Raises FileNotFoundError if the build step has not been run yet.
    """
    path = path or db_path()
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with sqlite3.connect(path) as conn:
        found = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)
        ).fetchone()
        if found is None:
            raise FileNotFoundError(f"{path} has no {TABLE} table")
        sql = f"SELECT {', '.join(COLUMNS)} FROM {TABLE}"
        params = ()
        if year is not None:
            sql += " WHERE year = ?"  # "?" keeps user input out of the SQL text
            params = (year,)
        return pd.read_sql_query(sql + " ORDER BY year, title", conn, params=params)
