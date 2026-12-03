"""Train on 1980-2010 films, predict 2011-2016 films, store results in SQLite.

Run from the repo root:
    python -m model_check.build data/raw/tmdb_5000_movies.csv

Why split by year? It copies real life: an investor only has past films to
learn from and has to predict future ones. Testing on films the model never
saw (and that came later) gives an honest accuracy number.
"""

import logging
import sys

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

from model_check.db import db_path, save_predictions
from model_check.prep import add_features, clean_movies, load_movies

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("model_check.build")

TRAIN_LAST_YEAR = 2010
TEST_FIRST_YEAR = 2011


def _total_ratio_factor(model, X, y_log):
    """(total real revenue) / (total predicted revenue) on films the model didn't train on."""
    held_out = cross_val_predict(clone(model), X, y_log, cv=KFold(5, shuffle=True, random_state=0))
    return float(np.sum(10 ** y_log) / np.sum(10 ** held_out))


def build(raw_path, out_path=None):
    df, features = add_features(clean_movies(load_movies(raw_path)))
    train = df[df.year <= TRAIN_LAST_YEAR]
    test = df[df.year >= TEST_FIRST_YEAR].copy()
    log.info("train films (1980-%d): %d | test films (%d+): %d",
             TRAIN_LAST_YEAR, len(train), TEST_FIRST_YEAR, len(test))

    # Main model: the same settings as the team prototype.
    model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0)
    model.fit(train[features], train.log_revenue)

    # Baseline: predict revenue from budget alone. If the main model can't
    # beat this, the extra features aren't helping.
    baseline = LinearRegression().fit(train[["log_budget"]], train.log_revenue)

    # Correction factor. The models predict log10(revenue), and 10 ** that
    # gives a "typical" film's revenue. Totals are pulled up by a few huge
    # hits, so raw predictions add up about 30% too low. We measure that gap
    # on the TRAINING films only (5-fold cross-validation, so each film is
    # predicted by a model that didn't see it) and scale predictions up by it.
    model_factor = _total_ratio_factor(model, train[features], train.log_revenue)
    baseline_factor = _total_ratio_factor(baseline, train[["log_budget"]], train.log_revenue)
    log.info("correction factors: model x%.2f, baseline x%.2f", model_factor, baseline_factor)

    test["actual_revenue"] = test.revenue.astype(float)
    test["predicted_revenue"] = 10 ** model.predict(test[features]) * model_factor
    test["baseline_revenue"] = 10 ** baseline.predict(test[["log_budget"]]) * baseline_factor
    test["budget"] = test.budget.astype(float)

    save_predictions(test, out_path)
    log.info("saved %d predictions to %s", len(test), out_path or db_path())
    return test


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m model_check.build data/raw/tmdb_5000_movies.csv")
        sys.exit(1)
    build(sys.argv[1])
