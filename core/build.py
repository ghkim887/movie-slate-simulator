"""Build everything the app needs from the raw TMDB file.

Run from the repo root:
    python -m core.build data/raw/tmdb_5000_movies.csv

1. clean the films and store them in SQLite (movies, movie_genres)
2. train the revenue model on 1980-2010 films
3. measure its honest errors (uncertainty) and save both to models/
"""

import logging
import sys
from datetime import datetime, timezone

import numpy as np

from core.data import clean_movies, load_movies
from core.db import connect, replace_movies
from core.features import FEATURE_COLUMNS, movie_attributes, movie_features
from core.model import MODEL_VERSION, TRAIN_LAST_YEAR, make_model, save_artifacts
from core.uncertainty import fit_uncertainty

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("core.build")


def build(raw_path, db=None, models=None):
    raw = load_movies(raw_path)
    attrs = movie_attributes(clean_movies(raw))
    X = movie_features(attrs)
    train = attrs.year <= TRAIN_LAST_YEAR
    log.info("raw rows: %d | cleaned films: %d | train (<=%d): %d | test: %d",
             len(raw), len(attrs), TRAIN_LAST_YEAR, int(train.sum()), int((~train).sum()))

    with connect(db) as conn:
        replace_movies(conn, attrs)
    log.info("stored %d films in SQLite", len(attrs))

    model = make_model().fit(X[train], attrs.log_revenue[train])
    unc = fit_uncertainty(make_model(), X[train], attrs.log_revenue[train].to_numpy(),
                          attrs.year[train].to_numpy(), attrs.log_budget[train].to_numpy())
    info = {
        "model_version": MODEL_VERSION, "trained_years": f"1980-{TRAIN_LAST_YEAR}",
        "train_films": int(train.sum()), "test_films": int((~train).sum()),
        "features": FEATURE_COLUMNS, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_artifacts(model, unc, info, models)
    edges = ", ".join(f"${10 ** e / 1e6:.0f}M" for e in unc["band_edges_log10"])
    sds = ", ".join(f"{len(p)} films sd={np.std(p):.2f}" for p in unc["pools"])
    log.info("uncertainty: common shock sd=%.3f | band edges %s | pools: %s", unc["shock_sd"], edges, sds)
    return attrs


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m core.build data/raw/tmdb_5000_movies.csv")
        sys.exit(1)
    build(sys.argv[1])
