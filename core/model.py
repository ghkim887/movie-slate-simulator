"""The shared revenue model: train, save, load, predict, and simulate revenue."""

import json
import os

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from core.features import film_features
from core.uncertainty import band_of

MODEL_VERSION = "hgb-v1"
TRAIN_LAST_YEAR = 2010   # the model learns from 1980-2010 ...
TEST_FIRST_YEAR = 2011   # ... so 2011-2016 stays an honest test set
MODEL_FILE, UNCERTAINTY_FILE = "revenue_model.joblib", "uncertainty.json"

_loaded = {}


def models_dir():
    return os.environ.get("MODELS_DIR", "models")


def make_model():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0)


def save_artifacts(model, uncertainty, info, directory=None):
    directory = directory or models_dir()
    os.makedirs(directory, exist_ok=True)
    joblib.dump(model, os.path.join(directory, MODEL_FILE))
    with open(os.path.join(directory, UNCERTAINTY_FILE), "w", encoding="utf-8") as f:
        json.dump({**info, **uncertainty}, f)
    _loaded.clear()


def load_artifacts(directory=None):
    """(model, uncertainty dict). Raises FileNotFoundError if core.build has not been run."""
    directory = directory or models_dir()
    if directory not in _loaded:
        model_path = os.path.join(directory, MODEL_FILE)
        unc_path = os.path.join(directory, UNCERTAINTY_FILE)
        for p in (model_path, unc_path):
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        with open(unc_path, encoding="utf-8") as f:
            unc = json.load(f)
        unc["pools"] = [np.asarray(p, dtype=float) for p in unc["pools"]]
        _loaded[directory] = (joblib.load(model_path), unc)
    return _loaded[directory]


def clear_cache():
    _loaded.clear()


def draw_log_revenue(model, unc, X, n_sims, rng, include_shock=True):
    """Simulated log10(revenue), shape (n_sims, n_films), for a feature frame X."""
    mu = model.predict(X)
    bands = band_of(X["log_budget"].to_numpy(), unc["band_edges_log10"])
    draws = np.column_stack([rng.choice(unc["pools"][b], n_sims) for b in bands])
    if include_shock:
        draws = draws + rng.normal(0.0, unc["shock_sd"], size=(n_sims, 1))  # one shock per simulation, shared
    return mu[None, :] + draws


def predict_log(films):
    model, _ = load_artifacts()
    return model.predict(film_features(films))


def sample_log_revenue(films, n_sims, seed=0, include_shock=True):
    model, unc = load_artifacts()
    rng = np.random.default_rng(seed)
    return draw_log_revenue(model, unc, film_features(films), n_sims, rng, include_shock)
