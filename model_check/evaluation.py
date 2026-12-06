"""Does the model's risk rating hold up on real slates of films it never saw?

For each slate size we build many slates out of 2011-2016 test films, simulate each
slate the same way the Slate Builder does, and compare the simulated risk of missing
the break-even multiple with what actually happened.

The random draws happen in one fixed order from one seeded generator, so the results
are the same on every run.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from core.uncertainty import band_of

TOP_GENRES = ["Action", "Comedy", "Drama", "Thriller", "Horror", "Adventure", "Romance", "Crime", "Family",
              "Science Fiction"]   # keep this order: changing it changes the random slates


def quartile_fail_rates(predicted_risk, failed):
    """Actual fail rate of the 25% of slates rated safest and the 25% rated riskiest.

    Example: risk [0.1, 0.2, 0.3, 0.4] with failed [0, 0, 1, 1]
    -> safest quarter is the 0.1 slate (did not fail) -> 0.0
    -> riskiest quarter is the 0.4 slate (failed)      -> 1.0
    """
    order = np.argsort(np.asarray(predicted_risk), kind="stable")
    failed = np.asarray(failed)[order]
    q = max(len(failed) // 4, 1)
    return float(failed[:q].mean()), float(failed[-q:].mean())


def _film_draws(predict, unc, X, log_budget, n_sims, rng):
    """Simulated revenue in dollars for every test film: shape (n_films, n_sims)."""
    mu = predict(X)
    bands = band_of(log_budget, unc["band_edges_log10"])
    pools = [np.asarray(p) for p in unc["pools"]]
    residuals = np.vstack([rng.choice(pools[b], n_sims) for b in bands])
    return 10 ** (mu[:, None] + residuals)


def _make_slates(test, bands, k, n_slates, rng):
    """Half random slates, half 'strategy' slates (one genre within one budget band)."""
    slates = []
    while len(slates) < n_slates:
        if rng.random() < 0.5:
            slates.append(rng.choice(len(test), k, replace=False))
            continue
        genre, b = rng.choice(TOP_GENRES), rng.integers(0, 4)
        pool = np.flatnonzero(test.genre_list.map(lambda gs: genre in gs).to_numpy() & (bands == b))
        if len(pool) >= k:
            slates.append(rng.choice(pool, k, replace=False))
    return slates


def slate_evaluation(test, models, sizes=(1, 5, 10, 20), n_slates=1500, n_sims=2000, breakeven=2.5, seed=0):
    """Risk-ranking and coverage results for each slate size.

    test   -- test films (needs revenue, budget, log_budget, genre_list), index 0..n-1
    models -- {"model": (predict, uncertainty, X), "budget_only": (...)}; the first one
              is the shared model, whose budget bands define the strategy slates
    """
    rng = np.random.default_rng(seed)
    log_budget = test.log_budget.to_numpy()
    revenue, budget = test.revenue.to_numpy(float), test.budget.to_numpy(float)

    # 1-2. Film draws, then market-wide shocks, once per model; reused by every slate.
    draws = {name: _film_draws(predict, unc, X, log_budget, n_sims, rng)
             for name, (predict, unc, X) in models.items()}
    shocks = {name: 10 ** rng.normal(0, unc["shock_sd"], n_sims) for name, (_, unc, _) in models.items()}

    # 3. Budget band of each test film, using the shared model's band edges.
    first_unc = next(iter(models.values()))[1]
    bands = band_of(log_budget, first_unc["band_edges_log10"])

    # 4. Build all the slates.
    slates_by_size = {k: _make_slates(test, bands, k, n_slates, rng) for k in sizes}

    risk_ranking, coverage = [], []
    for k in sizes:
        actual, failed = [], []
        risk = {name: [] for name in models}
        lo_hi_med = []
        for s in slates_by_size[k]:
            # 5. What really happened vs. what each model simulated.
            slate_budget = budget[s].sum()
            actual_multiple = revenue[s].sum() / slate_budget
            actual.append(actual_multiple)
            failed.append(actual_multiple < breakeven)
            for name in models:
                sims = draws[name][s].sum(axis=0) * shocks[name] / slate_budget
                risk[name].append(np.mean(sims < breakeven))
                if name == "model":
                    lo, hi = np.percentile(sims, [10, 90])
                    lo_hi_med.append((lo, hi, np.median(sims)))

        actual, failed = np.array(actual), np.array(failed)

        # 6. Risk ranking: do slates the model rates riskier actually fail more?
        row = {"slate_size": k, "actual_fail_rate": round(float(failed.mean()), 3)}
        for name in models:
            safest, riskiest = quartile_fail_rates(risk[name], failed)
            row[name] = {
                "auc": round(float(roc_auc_score(failed, risk[name])), 3),
                "predicted_fail_rate": round(float(np.mean(risk[name])), 3),
                "safest_quarter_fail": round(safest, 3),
                "riskiest_quarter_fail": round(riskiest, 3),
            }
        risk_ranking.append(row)

        # 7. Coverage: how often does the real result land inside the 80% range?
        lo, hi, med = (np.array(v) for v in zip(*lo_hi_med))
        coverage.append({
            "slate_size": k,
            "coverage_80": round(float(np.mean((lo <= actual) & (actual <= hi))), 3),
            "median_abs_error": round(float(np.median(np.abs(med / actual - 1))), 3),
            "predicted_fail_rate": round(float(np.mean(risk["model"])), 3),
            "actual_fail_rate": round(float(failed.mean()), 3),
        })

    return {"risk_ranking": risk_ranking, "coverage": coverage}


def year_effects(test_years, actual_log, predicted_log):
    """Average actual / predicted revenue for each release year (1.30 = films earned 30% more)."""
    diff = np.asarray(actual_log) - np.asarray(predicted_log)
    years = np.asarray(test_years)
    return [{"year": int(y), "actual_over_predicted": round(float(10 ** diff[years == y].mean()), 3)}
            for y in sorted(set(years.tolist()))]
