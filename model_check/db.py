"""Save and read Model Check's results in SQLite (the same data/movies.db the whole app uses)."""

import json
import os
import sqlite3

import pandas as pd

from core.db import db_path

TABLE = "model_check_predictions"
EVAL_TABLE = "model_check_evaluation"
COLUMNS = ["title", "year", "budget", "actual_revenue",
           "raw_predicted_revenue", "predicted_revenue",      # model: raw / with correction factor
           "raw_baseline_revenue", "baseline_revenue",        # budget-only: raw / with correction factor
           "noinfo_revenue"]                                  # every film = training-average revenue


def _table_exists(conn, name):
    return conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def save_predictions(df, path=None):
    """Replace the predictions table with the rows in `df`."""
    path = path or db_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with sqlite3.connect(path) as conn:
        df[COLUMNS].to_sql(TABLE, conn, if_exists="replace", index=False)


def load_predictions(year=None, path=None):
    """Read stored predictions, optionally for one release year only.

    Raises FileNotFoundError if the build step has not been run yet (the API turns that into a 503).
    """
    path = path or db_path()
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with sqlite3.connect(path) as conn:
        if not _table_exists(conn, TABLE):
            raise FileNotFoundError(f"{path} has no {TABLE} table")
        sql = f"SELECT {', '.join(COLUMNS)} FROM {TABLE}"
        params = ()
        if year is not None:
            sql += " WHERE year = ?"  # "?" keeps user input out of the SQL text
            params = (year,)
        return pd.read_sql_query(sql + " ORDER BY year, title", conn, params=params)


def save_evaluation(results, path=None):
    """Store each result (risk_ranking, coverage, ...) as one row: name + JSON value."""
    path = path or db_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(f"CREATE TABLE IF NOT EXISTS {EVAL_TABLE} (name TEXT PRIMARY KEY, value_json TEXT)")
        conn.execute(f"DELETE FROM {EVAL_TABLE}")
        conn.executemany(f"INSERT INTO {EVAL_TABLE} VALUES (?, ?)",
                         [(name, json.dumps(value)) for name, value in results.items()])


def load_evaluation(path=None):
    """Return {name: value}. Raises FileNotFoundError if nothing has been built yet."""
    path = path or db_path()
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with sqlite3.connect(path) as conn:
        if not _table_exists(conn, EVAL_TABLE):
            raise FileNotFoundError(f"{path} has no {EVAL_TABLE} table")
        rows = conn.execute(f"SELECT name, value_json FROM {EVAL_TABLE}").fetchall()
    return {name: json.loads(value) for name, value in rows}
