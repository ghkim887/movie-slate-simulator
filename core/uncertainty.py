"""How wrong is the model, and in what shape? Built from honest (out-of-fold) errors.

Each film's log revenue is simulated as
    prediction + common shock (shared by every film in a simulation) + film residual
- common shock: the market-wide part of the error (some years every film beats the model)
- film residual: drawn from real past errors of films in the same budget band
  (small films are much less predictable than big ones)
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

N_BANDS = 4


def out_of_fold_predictions(model, X, y, folds=5, seed=0):
    """Predict every row with a model that did not see that row."""
    X, y = X.reset_index(drop=True), np.asarray(y)
    pred = np.zeros(len(y))
    for train_idx, test_idx in KFold(folds, shuffle=True, random_state=seed).split(X):
        m = clone(model).fit(X.iloc[train_idx], y[train_idx])
        pred[test_idx] = m.predict(X.iloc[test_idx])
    return pred


def band_of(log_budget, edges):
    """Budget band 0..3 for each log10(budget)."""
    return np.digitize(np.asarray(log_budget, dtype=float), np.asarray(edges, dtype=float))


def fit_uncertainty(model, X, y, years, log_budget, folds=5, seed=0):
    residuals = np.asarray(y) - out_of_fold_predictions(model, X, y, folds, seed)
    years = pd.Series(np.asarray(years))
    year_mean = pd.Series(residuals).groupby(years).mean()
    films_per_year = years.value_counts().reindex(year_mean.index)
    film_part = residuals - years.map(year_mean).to_numpy()

    # Year averages are noisy with ~60 films a year; remove that noise before calling it a shock.
    noise_var = float(np.mean(film_part.var() / films_per_year.to_numpy()))
    shock_sd = float(np.sqrt(max(year_mean.var() - noise_var, 0.0)))

    edges = np.quantile(np.asarray(log_budget, dtype=float), np.linspace(0, 1, N_BANDS + 1)[1:-1])
    bands = band_of(log_budget, edges)
    pools = [film_part[bands == b].round(5).tolist() for b in range(N_BANDS)]
    return {
        "shock_sd": shock_sd,
        "band_edges_log10": [float(e) for e in edges],
        "pools": pools,
        "oof_residual_sd": float(residuals.std()),
    }
