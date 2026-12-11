"""Check that the app reproduces the numbers we present. Run from the repo root after building:

    python -m core.build data/raw/tmdb_5000_movies.csv
    python -m model_check.build data/raw/tmdb_5000_movies.csv
    python scripts/check_results.py            # TODO for features not implemented yet
    python scripts/check_results.py --strict   # final rehearsal: TODO counts as failure

Expected values (seed 0) are listed in examples/*/README.md.
"""

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from core.schemas import FilmInput  # noqa: E402

PASS, FAIL, TODO = "PASS", "FAIL", "TODO"
rows = []


def check(section, name, expected, tol, get_actual):
    """expected ± tol (absolute) for numbers; exact match when tol is None."""
    try:
        actual = get_actual()
    except (NotImplementedError, ImportError, AttributeError, KeyError) as exc:
        rows.append((section, name, expected, "-", TODO, f"{type(exc).__name__}: {exc}"[:70]))
        return
    except Exception as exc:  # anything else is a real failure
        rows.append((section, name, expected, "-", FAIL, f"{type(exc).__name__}: {exc}"[:70]))
        traceback.print_exc()
        return
    ok = actual == expected if tol is None else abs(actual - expected) <= tol
    rows.append((section, name, expected, round(actual, 4) if isinstance(actual, float) else actual,
                 PASS if ok else FAIL, "" if tol is None else f"±{tol}"))


def film(budget, genres, month, runtime, **flags):
    return FilmInput(budget=budget, genres=genres, release_month=month, runtime=runtime, **flags)


HORROR = film(5e6, ["Horror", "Thriller"], 10, 95)
DRAMA = film(25e6, ["Drama"], 10, 120)
ACTION = film(150e6, ["Action", "Adventure"], 7, 130, is_sequel=True, major_studio=True)
SLATES = {
    "1 x $5M horror": [HORROR],
    "10 x $5M horror": [HORROR.model_copy(update={"release_month": m}) for m in [1, 2, 3, 4, 6, 8, 9, 10, 10, 11]],
    "1 x $25M drama": [DRAMA],
    "10 x $25M drama": [DRAMA.model_copy(update={"release_month": m}) for m in [1, 2, 3, 4, 5, 9, 10, 10, 11, 12]],
    "1 x $150M action sequel": [ACTION],
    "5 x $150M action sequels": [ACTION.model_copy(update={"release_month": m}) for m in [5, 6, 7, 11, 12]],
    "Mixed 10": ([ACTION, film(150e6, ["Animation", "Family"], 6, 95, major_studio=True)]
                 + [film(5e6, ["Horror"], m, 92) for m in [1, 4, 8, 10]]
                 + [film(25e6, ["Comedy"], m, 100, major_studio=True) for m in [2, 5, 8, 11]]),
}


# ---- Core ----
def core_checks():
    from core.db import connect
    from core.model import load_artifacts
    with connect() as conn:
        count = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        check("core", "cleaned films", 2937, None, lambda: count("SELECT COUNT(*) FROM movies"))
        check("core", "train films 1980-2010", 2175, None, lambda: count("SELECT COUNT(*) FROM movies WHERE year <= 2010"))
        check("core", "test films 2011-2016", 762, None, lambda: count("SELECT COUNT(*) FROM movies WHERE year >= 2011"))
    _, unc = load_artifacts()
    check("core", "market-wide shock sd (log10)", 0.052, 0.005, lambda: unc["shock_sd"])
    for edge, expected in zip(unc["band_edges_log10"], [14, 29, 56]):
        check("core", f"budget band edge ${expected}M", expected, 1.0, lambda e=edge: round(10 ** e / 1e6, 1))


# ---- Film Forecast ----
def forecast_checks():
    from forecast.service import forecast
    res = {}

    def horror():
        if "h" not in res:
            res["h"] = forecast(HORROR, 2.5)
        return res["h"]
    check("forecast", "horror median revenue ($M)", 19.28, 0.5, lambda: horror()["revenue"]["median"] / 1e6)
    check("forecast", "horror 10th pct revenue ($M)", 1.84, 0.1, lambda: horror()["revenue"]["p10"] / 1e6)
    check("forecast", "horror 90th pct revenue ($M)", 107.4, 3.0, lambda: horror()["revenue"]["p90"] / 1e6)
    check("forecast", "horror P($100M+)", 0.109, 0.01, lambda: horror()["p_over_100m"])
    check("forecast", "horror P(< 2.5x)", 0.387, 0.01, lambda: horror()["p_below_breakeven"])
    check("forecast", "drama P(< 2.5x)", 0.601, 0.01, lambda: forecast(DRAMA, 2.5)["p_below_breakeven"])


# ---- Slate Simulation ----
def slate_checks():
    from slates.service import simulate
    expected = {"1 x $5M horror": 0.387, "10 x $5M horror": 0.032, "1 x $25M drama": 0.601,
                "10 x $25M drama": 0.328, "1 x $150M action sequel": 0.264, "5 x $150M action sequels": 0.027,
                "Mixed 10": 0.102}
    for name, value in expected.items():
        check("slates", f"{name}: P(< 2.5x)", value, 0.01,
              lambda n=name: simulate(SLATES[n], 10_000, 2.5)["p_below_breakeven"])


# ---- Strategy Backtest ----
def backtest_checks():
    from backtest.service import run_backtest, strategy_pool
    strategies = [("horror <$10M", ["Horror"], 0, 10e6, 97, [0.334, 0.053, 0.0008]),
                  ("action $100M+", ["Action"], 100e6, 1e9, 191, [0.454, 0.252, 0.079]),
                  ("drama $10-40M", ["Drama"], 10e6, 40e6, 634, [0.607, 0.498, 0.370])]
    for name, genres, lo, hi, pool_size, fails in strategies:
        check("backtest", f"{name}: pool size", pool_size, None, lambda g=genres, a=lo, b=hi: len(strategy_pool(g, a, b)))
        for k, value in zip([1, 5, 20], fails):
            check("backtest", f"{name}: P(< 2.5x), {k} films", value, 0.02,
                  lambda g=genres, a=lo, b=hi, k=k: run_backtest(strategy_pool(g, a, b), [k], 4000, 2.5)[0]["p_below_breakeven"])


# ---- Model Check v2 ----
def model_check_checks():
    from model_check import metrics
    from model_check.db import load_evaluation, load_predictions

    def r2(column):
        df = load_predictions()
        return metrics.r2_score(np.log10(df.actual_revenue), np.log10(df[column]))
    check("model_check", "log R2, full model (raw)", 0.448, 0.01, lambda: r2("raw_predicted_revenue"))
    check("model_check", "log R2, budget only (raw)", 0.435, 0.01, lambda: r2("raw_baseline_revenue"))
    ev = {}

    def evaluation():
        if "e" not in ev:
            ev["e"] = load_evaluation()
        return ev["e"]
    by_size = lambda key: {r["slate_size"]: r for r in evaluation()[key]}  # noqa: E731
    check("model_check", "20-film AUC, model", 0.736, 0.03, lambda: by_size("risk_ranking")[20]["model"]["auc"])
    check("model_check", "20-film AUC, budget only", 0.517, 0.05, lambda: by_size("risk_ranking")[20]["budget_only"]["auc"])
    check("model_check", "20-film safest quarter fail", 0.035, 0.03,
          lambda: by_size("risk_ranking")[20]["model"]["safest_quarter_fail"])
    check("model_check", "20-film riskiest quarter fail", 0.296, 0.05,
          lambda: by_size("risk_ranking")[20]["model"]["riskiest_quarter_fail"])
    check("model_check", "1-film 80% coverage", 0.788, 0.03, lambda: by_size("coverage")[1]["coverage_80"])
    check("model_check", "2012 actual / predicted", 1.331, 0.03,
          lambda: {r["year"]: r for r in evaluation()["year_effects"]}[2012]["actual_over_predicted"])


def main():
    strict = "--strict" in sys.argv
    for section in (core_checks, forecast_checks, slate_checks, backtest_checks, model_check_checks):
        name = section.__name__.replace("_checks", "")
        try:
            section()
        except FileNotFoundError as exc:
            rows.append((name, "data built?", "-", "-", FAIL, f"missing {exc}. Run core.build / model_check.build first"))
        except (ImportError, AttributeError, NotImplementedError) as exc:
            rows.append((name, "whole section", "-", "-", TODO, f"{type(exc).__name__}: {exc}"[:70]))
    width = max(len(r[1]) for r in rows)
    for section, name, expected, actual, status, note in rows:
        print(f"{status:4}  {section:11} {name:<{width}}  expected {str(expected):>8}  actual {str(actual):>8}  {note}")
    counts = {s: sum(r[4] == s for r in rows) for s in (PASS, FAIL, TODO)}
    print(f"\n{counts[PASS]} PASS · {counts[FAIL]} FAIL · {counts[TODO]} TODO (feature not implemented yet)")
    sys.exit(1 if counts[FAIL] or (strict and counts[TODO]) else 0)


if __name__ == "__main__":
    main()
