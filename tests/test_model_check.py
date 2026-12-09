"""Tests for the Model Check feature (owner: Thanatorn Onraksa).

Run from the repo root:  pytest
The shared conftest points MOVIES_DB at a fresh temporary file for every test.
"""

import numpy as np
import pandas as pd
import pytest

from model_check import metrics
from model_check.db import save_evaluation, save_predictions
from model_check.evaluation import quartile_fail_rates, slate_evaluation, year_effects

# ---------- metrics: small examples you can check by hand ----------

def test_pct_errors_by_hand():
    # 150 vs 100 is 50% too high; 70 vs 100 is 30% too low
    assert list(metrics.pct_errors([100, 100], [150, 70])) == pytest.approx([0.5, 0.3])


def test_median_and_share_within():
    actual = [100, 100, 100]
    predicted = [110, 150, 300]          # errors: 10%, 50%, 200%
    assert metrics.median_pct_error(actual, predicted) == pytest.approx(0.5)
    assert metrics.share_within(actual, predicted, 0.5) == pytest.approx(2 / 3)


def test_r2_perfect_and_average_guess():
    assert metrics.r2_score([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert metrics.r2_score([1, 2, 3], [2, 2, 2]) == pytest.approx(0.0)


def test_slate_errors_cancel_out():
    # Half the films are predicted 2x too high, half 2x too low. One film alone is always off
    # by 50% or 100%, but a slate of all ten mixes them and is off by much less.
    actual = [100] * 10
    predicted = [200] * 5 + [50] * 5
    assert metrics.slate_error(actual, predicted, 1) >= 0.5
    assert metrics.slate_error(actual, predicted, 10) == pytest.approx(0.25)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        metrics.pct_errors([100, 0], [100, 100])        # revenue can't be 0
    with pytest.raises(ValueError):
        metrics.pct_errors([100], [100, 200])           # lengths differ
    with pytest.raises(ValueError):
        metrics.slate_error([100, 200], [100, 200], 3)  # slate bigger than data


# ---------- evaluation helpers ----------

def test_quartile_fail_rates_by_hand():
    # Lowest risk (0.1) didn't fail -> safest quarter 0.0; highest risk (0.4) failed -> riskiest 1.0
    assert quartile_fail_rates([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1]) == (0.0, 1.0)
    # Order of the input doesn't matter, only the risk values
    assert quartile_fail_rates([0.4, 0.1, 0.3, 0.2], [1, 0, 1, 0]) == (0.0, 1.0)


def test_year_effects_by_hand():
    # 2012 films earned 10**0.1 = 1.259x what was predicted, 2013 exactly as predicted
    rows = year_effects([2012, 2012, 2013], [8.1, 7.1, 7.0], [8.0, 7.0, 7.0])
    assert rows == [{"year": 2012, "actual_over_predicted": 1.259}, {"year": 2013, "actual_over_predicted": 1.0}]


def _tiny_test_set(n=80, seed=1):
    rng = np.random.default_rng(seed)
    budget = 10 ** rng.uniform(6.5, 8, n)
    return pd.DataFrame({
        "budget": budget, "log_budget": np.log10(budget),
        "revenue": budget * 10 ** rng.normal(0.4, 0.4, n),
        "genre_list": [[g] for g in rng.choice(["Drama", "Horror", "Comedy"], n)],
    })


def test_slate_evaluation_shape_and_determinism():
    test = _tiny_test_set()
    unc = {"band_edges_log10": list(np.quantile(test.log_budget, [0.25, 0.5, 0.75])),
           "pools": [np.random.default_rng(0).normal(0, 0.4, 50)] * 4, "shock_sd": 0.03}
    perfect = lambda X: X["log_budget"].to_numpy() + 0.4   # noqa: E731  (predicts the true average)
    models = {"model": (perfect, unc, test), "budget_only": (perfect, unc, test)}
    a = slate_evaluation(test, models, sizes=(1, 5), n_slates=200, n_sims=200)
    b = slate_evaluation(test, models, sizes=(1, 5), n_slates=200, n_sims=200)
    assert a == b                                            # same seed -> same numbers
    assert [r["slate_size"] for r in a["risk_ranking"]] == [1, 5]
    for row in a["coverage"]:
        assert 0 <= row["coverage_80"] <= 1 and 0 <= row["actual_fail_rate"] <= 1


# ---------- API: a small fake database ----------

FAKE = pd.DataFrame({
    "title": [f"Film {i}" for i in range(6)],
    "year": [2011, 2011, 2012, 2012, 2013, 2013],
    "budget": [10e6] * 6,
    "actual_revenue": [100e6, 50e6, 80e6, 20e6, 60e6, 40e6],
    "raw_predicted_revenue": [90e6, 60e6, 70e6, 30e6, 65e6, 35e6],
    "predicted_revenue": [900e6] * 6,          # corrected: deliberately very different from raw
    "raw_baseline_revenue": [50e6] * 6,
    "baseline_revenue": [75e6] * 6,
    "noinfo_revenue": [58e6] * 6,
})
EVALUATION = {
    "correction_factors": {"model": 1.4, "budget_only": 1.6},
    "risk_ranking": [{"slate_size": 1, "actual_fail_rate": 0.5,
                      "model": {"auc": 0.6, "predicted_fail_rate": 0.55, "safest_quarter_fail": 0.3,
                                "riskiest_quarter_fail": 0.6},
                      "budget_only": {"auc": 0.5, "predicted_fail_rate": 0.55, "safest_quarter_fail": 0.5,
                                      "riskiest_quarter_fail": 0.5}}],
    "coverage": [{"slate_size": 1, "coverage_80": 0.8, "median_abs_error": 0.5, "predicted_fail_rate": 0.55,
                  "actual_fail_rate": 0.5}],
    "year_effects": [{"year": 2012, "actual_over_predicted": 1.33}],
}


@pytest.fixture
def built():
    save_predictions(FAKE)
    save_evaluation(EVALUATION)


def test_summary_uses_raw_predictions(client, built):
    body = client.get("/model-check/summary").json()
    assert body["films"] == 6 and body["years"] == [2011, 2013]
    expected = metrics.median_pct_error(FAKE.actual_revenue, FAKE.raw_predicted_revenue)
    assert body["model"]["median_pct_error"] == pytest.approx(expected)   # raw, not the 900M corrected column
    assert set(body) == {"films", "years", "model", "baseline", "no_info"}


def test_predictions_filter_by_year(client, built):
    rows = client.get("/model-check/predictions", params={"year": 2012}).json()
    assert [r["title"] for r in rows] == ["Film 2", "Film 3"]


def test_slate_error_has_all_predictors_and_caches(client, built):
    first = client.get("/model-check/slate-error", params={"sizes": "1,3", "trials": 100})
    assert [r["slate_size"] for r in first.json()] == [1, 3]
    assert set(first.json()[0]) == {"slate_size", "model", "budget_only", "no_info"}
    assert first.headers["X-Cache"] == "MISS"
    second = client.get("/model-check/slate-error", params={"sizes": "3,1", "trials": 100})   # same request, reordered
    assert second.headers["X-Cache"] == "HIT"


@pytest.mark.parametrize("path,key", [("/model-check/risk-ranking", "risk_ranking"),
                                      ("/model-check/coverage", "coverage"),
                                      ("/model-check/year-effects", "year_effects")])
def test_stored_results_come_back(client, built, path, key):
    assert client.get(path).json() == EVALUATION[key]


def test_bad_requests_rejected(client, built):
    assert client.get("/model-check/predictions", params={"year": 1999}).status_code == 422
    assert client.get("/model-check/slate-error", params={"sizes": "abc"}).status_code == 400
    assert client.get("/model-check/slate-error", params={"sizes": "0,100"}).status_code == 400


@pytest.mark.parametrize("path", ["/model-check/summary", "/model-check/slate-error",
                                  "/model-check/risk-ranking", "/model-check/coverage", "/model-check/year-effects"])
def test_nothing_built_gives_503(client, path):
    resp = client.get(path)
    assert resp.status_code == 503
    assert "model_check.build" in resp.json()["detail"]
