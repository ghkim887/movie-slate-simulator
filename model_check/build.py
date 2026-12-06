"""Evaluate the app's shared revenue model on 2011-2016 films and store the results in SQLite.

Run from the repo root, after core.build:
    python -m core.build data/raw/tmdb_5000_movies.csv
    python -m model_check.build data/raw/tmdb_5000_movies.csv

Why split by year? It copies real life: an investor only has past films to
learn from and has to predict future ones. Testing on films the model never
saw (and that came later) gives an honest accuracy number.
"""

import logging
import sys

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

from core.data import clean_movies, load_movies
from core.features import movie_attributes, movie_features
from core.model import TEST_FIRST_YEAR, TRAIN_LAST_YEAR, load_artifacts, make_model
from core.uncertainty import fit_uncertainty
from model_check.db import db_path, save_evaluation, save_predictions
from model_check.evaluation import slate_evaluation, year_effects

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("model_check.build")


def _total_ratio_factor(model, X, y_log):
    """(total real revenue) / (total predicted revenue) on films the model didn't train on.

    A log-scale model predicts a "typical" film, but totals are pulled up by a few
    huge hits, so raw predictions add up too low. This factor fixes slate totals.
    """
    held_out = cross_val_predict(clone(model), X, y_log, cv=KFold(5, shuffle=True, random_state=0))
    return float(np.sum(10 ** y_log) / np.sum(10 ** held_out))


def build(raw_path, out_path=None):
    attrs = movie_attributes(clean_movies(load_movies(raw_path)))
    X = movie_features(attrs)
    train = attrs.year <= TRAIN_LAST_YEAR
    test_mask = attrs.year >= TEST_FIRST_YEAR
    test = attrs[test_mask].reset_index(drop=True)
    X_test = X[test_mask].reset_index(drop=True)
    log.info("train films (1980-%d): %d | test films (%d+): %d",
             TRAIN_LAST_YEAR, int(train.sum()), TEST_FIRST_YEAR, len(test))

    # The exact model the app serves (trained by core.build), not a new one.
    model, unc = load_artifacts()
    raw_log = model.predict(X_test)

    # Budget-only baseline: if the full model can't beat this, the extra features aren't helping.
    budget_train = attrs.loc[train, ["log_budget"]]
    baseline = LinearRegression().fit(budget_train, attrs.log_revenue[train])
    base_log = baseline.predict(test[["log_budget"]])

    # Correction factors, measured on training films only. Used only for slate totals.
    model_factor = _total_ratio_factor(make_model(), X[train], attrs.log_revenue[train])
    base_factor = _total_ratio_factor(LinearRegression(), budget_train, attrs.log_revenue[train])
    log.info("correction factors: model x%.2f, budget-only x%.2f", model_factor, base_factor)

    test["actual_revenue"] = test.revenue.astype(float)
    test["budget"] = test.budget.astype(float)
    test["raw_predicted_revenue"] = 10 ** raw_log
    test["predicted_revenue"] = 10 ** raw_log * model_factor
    test["raw_baseline_revenue"] = 10 ** base_log
    test["baseline_revenue"] = 10 ** base_log * base_factor
    test["noinfo_revenue"] = float(attrs.revenue[train].mean())   # "no information": every film = average
    save_predictions(test, out_path)

    # The budget-only model gets its own error pools, built the same way as the shared model's.
    budget_unc = fit_uncertainty(LinearRegression(), budget_train, attrs.log_revenue[train].to_numpy(),
                                 attrs.year[train].to_numpy(), attrs.log_budget[train].to_numpy())

    models = {"model": (model.predict, unc, X_test),
              "budget_only": (baseline.predict, budget_unc, test[["log_budget"]])}
    evaluation = slate_evaluation(test, models)
    results = {
        "correction_factors": {"model": round(model_factor, 3), "budget_only": round(base_factor, 3)},
        "year_effects": year_effects(test.year, test.log_revenue, raw_log),
        **evaluation,
    }
    save_evaluation(results, out_path)
    at20 = evaluation["risk_ranking"][-1]
    log.info("risk ranking at %d films: AUC model %.3f vs budget-only %.3f",
             at20["slate_size"], at20["model"]["auc"], at20["budget_only"]["auc"])
    log.info("saved %d predictions and the evaluation to %s", len(test), out_path or db_path())
    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m model_check.build data/raw/tmdb_5000_movies.csv")
        sys.exit(1)
    build(sys.argv[1])
