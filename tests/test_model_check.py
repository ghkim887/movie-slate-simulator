"""Tests for the Model Check feature (owner: Thanatorn Onraksa).

Run from the repo root:  pytest
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from model_check import metrics
from model_check.db import save_predictions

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
    # Half the films are predicted 2x too high, half 2x too low (0.5x).
    # One film alone is always off by 50% or 100%, but a slate of all
    # films mixes them and is off by much less.
    actual = [100] * 10
    predicted = [200] * 5 + [50] * 5
    assert metrics.slate_error(actual, predicted, 1) >= 0.5
    assert metrics.slate_error(actual, predicted, 10) == pytest.approx(0.25)


def test_slate_error_same_seed_same_answer():
    actual, predicted = [100, 200, 300, 400], [120, 150, 330, 500]
    assert metrics.slate_error(actual, predicted, 2, seed=7) == metrics.slate_error(actual, predicted, 2, seed=7)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        metrics.pct_errors([100, 0], [100, 100])      # revenue can't be 0
    with pytest.raises(ValueError):
        metrics.pct_errors([100], [100, 200])         # lengths differ
    with pytest.raises(ValueError):
        metrics.slate_error([100, 200], [100, 200], 3)  # slate bigger than data


# ---------- API: uses a small fake database ----------

@pytest.fixture
def client(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    monkeypatch.setenv("MOVIES_DB", str(db))
    fake = pd.DataFrame({
        "title": [f"Film {i}" for i in range(6)],
        "year": [2011, 2011, 2012, 2012, 2013, 2013],
        "budget": [10e6] * 6,
        "actual_revenue": [100e6, 50e6, 80e6, 20e6, 60e6, 40e6],
        "predicted_revenue": [90e6, 60e6, 70e6, 30e6, 65e6, 35e6],
        "baseline_revenue": [50e6] * 6,
    })
    save_predictions(fake)
    return TestClient(app)


def test_summary(client):
    body = client.get("/model-check/summary").json()
    assert body["films"] == 6
    assert body["years"] == [2011, 2013]
    assert body["model"]["median_pct_error"] < body["baseline"]["median_pct_error"]


def test_predictions_filter_by_year(client):
    rows = client.get("/model-check/predictions", params={"year": 2012}).json()
    assert [r["title"] for r in rows] == ["Film 2", "Film 3"]


def test_slate_error_endpoint(client):
    rows = client.get("/model-check/slate-error", params={"sizes": "1,3", "trials": 100}).json()
    assert [r["slate_size"] for r in rows] == [1, 3]


def test_bad_requests_rejected(client):
    assert client.get("/model-check/predictions", params={"year": 1999}).status_code == 422
    assert client.get("/model-check/slate-error", params={"sizes": "abc"}).status_code == 400
    assert client.get("/model-check/slate-error", params={"sizes": "0,100"}).status_code == 400


def test_missing_database_gives_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MOVIES_DB", str(tmp_path / "nothing_here.db"))
    resp = TestClient(app).get("/model-check/summary")
    assert resp.status_code == 503
    assert "model_check.build" in resp.json()["detail"]
