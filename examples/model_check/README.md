# Model Check v2 (owner: Thanatorn, branch `feature/model-check-v2`)

**User action → result:** the user opens the page and sees how well the shared model held up on 2011–2016 films it never saw. That covers revenue size versus budget-only, the risk-ranking headline, the pooling error curve, range coverage, and market-wide year effects.

![Target screen](screen.png)

Shared conventions (core, API, UI, tests) are in [`examples/README.md`](../README.md).

## What changes from v1 (PR #1)

v1 is merged and stays on `main` until v2 replaces it. v2 makes Model Check evaluate **the exact model the app serves** and adds the project's headline result.

1. **Evaluate the shared model.** The build loads it with `core.model.load_artifacts()` and builds features with `core`. It doesn't train its own model, and `model_check/prep.py` goes away. The budget-only baseline and the correction factor stay in Model Check.
2. **Fair single-film metrics.** Log R², median error and share within 50% use the **raw** predictions. `/slate-error` totals use the corrected ones. Add a **no-information** predictor: every film is predicted at the training-mean revenue.
3. **New stored results:** risk ranking, coverage and year effects, saved by the build into SQLite and served by three new endpoints.
4. **The page** uses the shared look and adds the risk-ranking section.

## How to connect to the core

```python
from core.data import load_movies, clean_movies
from core.features import movie_attributes, movie_features
from core.model import load_artifacts, make_model, TRAIN_LAST_YEAR, TEST_FIRST_YEAR
from core.uncertainty import fit_uncertainty, band_of

attrs = movie_attributes(clean_movies(load_movies(path)))
X = movie_features(attrs)
model, unc = load_artifacts()   # the exact model the app serves; unc has shock_sd, band_edges_log10, pools
```

## 1. Build (`model_check/build.py`)

### 1.1 Data and predictions

1. Load the data with `attrs = movie_attributes(clean_movies(load_movies(path)))` and `X = movie_features(attrs)`. **Delete `model_check/prep.py`.**
2. Load the model with `model, unc = load_artifacts()`. Don't train your own.
3. Split:
   - `train = attrs.year <= TRAIN_LAST_YEAR` (a boolean mask)
   - `test = attrs[attrs.year >= TEST_FIRST_YEAR].reset_index(drop=True)` (762 films), and `X_test` = the same rows of `X`, also with `reset_index(drop=True)`
4. Compute the predictions:
   - **Raw predictions:** `raw_log = model.predict(X_test)`.
   - **Budget-only baseline:** `baseline = LinearRegression().fit(attrs.loc[train, ["log_budget"]], attrs.log_revenue[train])`, then `base_log = baseline.predict(test[["log_budget"]])`.
   - **Correction factors:** keep your `_total_ratio_factor` (total actual ÷ total held-out prediction, `KFold(5, shuffle=True, random_state=0)`, on training films).
     - Model: pass `make_model()` from `core.model` (the shared model's untrained estimator) with `X[train]`. Expect ×1.41.
     - Baseline: pass `LinearRegression()` with `attrs.loc[train, ["log_budget"]]`. Expect ×1.63.
     - These factors are used **only** in `predicted_revenue` and `baseline_revenue`, which feed `/slate-error`. The risk simulation below doesn't use them.
   - **No-information predictor:** `attrs.revenue[train].mean()` for every film.
5. **Save the predictions** with `save_predictions(df)` to `model_check_predictions`:

   | Column | Value |
   |---|---|
   | `title`, `year`, `budget`, `actual_revenue` | from `test` |
   | `raw_predicted_revenue` | `10 ** raw_log` |
   | `predicted_revenue` | `10 ** raw_log * model_factor` |
   | `raw_baseline_revenue` | `10 ** base_log` |
   | `baseline_revenue` | `10 ** base_log * base_factor` |
   | `noinfo_revenue` | the training-mean revenue |

### 1.2 Budget-only error model

The budget-only model needs its own error pools, built the same way as the shared model's:

```python
budget_unc = fit_uncertainty(LinearRegression(), attrs.loc[train, ["log_budget"]],
                             attrs.log_revenue[train].to_numpy(), attrs.year[train].to_numpy(),
                             attrs.log_budget[train].to_numpy())
```

### 1.3 Slate evaluation (`model_check/evaluation.py`)

```python
TOP_GENRES = ["Action", "Comedy", "Drama", "Thriller", "Horror", "Adventure", "Romance", "Crime", "Family",
              "Science Fiction"]   # keep this order

models = {"model": (model.predict, unc, X_test),                                   # keep this order too
          "budget_only": (baseline.predict, budget_unc, test[["log_budget"]])}
slate_evaluation(test, models, sizes=(1, 5, 10, 20), n_slates=1500, n_sims=2000, breakeven=2.5, seed=0)
```

Use **one** `rng = np.random.default_rng(0)` and draw from it in exactly this order. Any change in order changes the numbers.

1. **Film draws, once per model** (`model`, then `budget_only`):
   - `mu = predict(X)` for all test films
   - `bands = band_of(test.log_budget, u["band_edges_log10"])`, with that model's own edges
   - for each film, in test order: `rng.choice(pools[band], n_sims)`, where `pools = [np.asarray(p) for p in u["pools"]]`
   - stack them to shape `(n_films, n_sims)`, then `draws = 10 ** (mu[:, None] + residuals)`

   These draws are made **once** and reused by every slate.
2. **Shocks, once per model** (same order): `10 ** rng.normal(0, u["shock_sd"], n_sims)`.
3. **Budget band of each test film**, for strategy slates: `band_of(test.log_budget, unc["band_edges_log10"])`, with the shared model's edges. This uses no rng.
4. **For each size `k`** in (1, 5, 10, 20), build 1,500 slates:
   ```python
   slates = []
   while len(slates) < 1500:
       if rng.random() < 0.5:                                   # random slate
           slates.append(rng.choice(len(test), k, replace=False))
           continue
       genre, b = rng.choice(TOP_GENRES), rng.integers(0, 4)    # strategy slate: one genre, one budget band
       pool = indices of test films that have `genre` and are in band `b`
       if len(pool) >= k:                                       # otherwise just loop again
           slates.append(rng.choice(pool, k, replace=False))
   ```
5. **For each slate `s`:**
   - `actual = revenue[s].sum() / budget[s].sum()`, and `failed = actual < 2.5`
   - for each model: `sims = draws[s].sum(axis=0) * shock / budget[s].sum()` (2,000 values), and `risk = mean(sims < 2.5)`
6. **One `risk_ranking` row per size:**
   ```python
   {"slate_size": k, "actual_fail_rate": mean(failed),
    "model":       {"auc": roc_auc_score(failed, risk), "predicted_fail_rate": mean(risk),
                    "safest_quarter_fail": ..., "riskiest_quarter_fail": ...},
    "budget_only": {...same keys...}}
   ```
   The quarter helper:
   ```python
   def quartile_fail_rates(predicted_risk, failed):
       order = np.argsort(np.asarray(predicted_risk), kind="stable")
       failed = np.asarray(failed)[order]
       q = max(len(failed) // 4, 1)
       return failed[:q].mean(), failed[-q:].mean()   # safest, riskiest
   ```
7. **One `coverage` row per size**, for `model` only:
   - `lo, hi = np.percentile(sims, [10, 90], axis=1)` per slate
   - `coverage_80 = mean(lo <= actual <= hi)`
   - `median_abs_error = median(|median(sims, axis=1) / actual − 1|)`
   - `predicted_fail_rate`, `actual_fail_rate` as above
8. Round every value to 3 decimals.

### 1.4 Year effects

Group `test.log_revenue − raw_log` by `test.year`, take the mean, and return `[{"year": y, "actual_over_predicted": round(10 ** mean, 3)}, ...]`.

### 1.5 Save

Add `save_evaluation(results)` and `load_evaluation()` to `model_check/db.py`:
- **Table:** `model_check_evaluation (name TEXT PRIMARY KEY, value_json TEXT)`.
- **`save_evaluation`:** delete the old rows, then insert one row per key, with the value as JSON.
- **`load_evaluation`:** return `{name: parsed JSON}`. Raise `FileNotFoundError` when the table doesn't exist, so the API returns 503.
- **What the build saves:**

  ```python
  save_evaluation({"correction_factors": {"model": model_factor, "budget_only": base_factor},
                   "year_effects": [...], "coverage": [...], "risk_ranking": [...]})
  ```

The whole build takes about 10 seconds.

## 2. API (`api/model_check_api.py`)

| Endpoint | Returns | Example |
|---|---|---|
| `GET /model-check/summary` | `{"films", "years", "model", "baseline", "no_info"}`, each with `r2_log`, `median_pct_error` and `share_within_50pct` on **raw** predictions (`raw_predicted_revenue`, `raw_baseline_revenue`, `noinfo_revenue`). Compute `r2_log` on `log10` of actual and predicted. Log R²: 0.448 / 0.435 / −0.12. | `summary_response.json` |
| `GET /model-check/slate-error` | Same parameters as v1 (`sizes="1,5,10,20"`, `trials` 50–5,000, default 500). Each row is now `{"slate_size", "model", "budget_only", "no_info"}`: `metrics.slate_error` on `predicted_revenue`, `baseline_revenue` and `noinfo_revenue`. | `slate_error_response.json` |
| `GET /model-check/risk-ranking` | `load_evaluation()["risk_ranking"]` | `risk_ranking_response.json` |
| `GET /model-check/coverage` | `load_evaluation()["coverage"]` | `coverage_response.json` |
| `GET /model-check/year-effects` | `load_evaluation()["year_effects"]` | `year_effects_response.json` |

When nothing is built, return 503 with the message that tells the user to run `python -m model_check.build ...`.

## 3. Page

- Rename the file to `ui/pages/4_Model_Check.py` and update its line in `ui/Home.py`.
- Use `page()`, `table()`, `chart()` and `note()` from `layout`, and `get()` from `api_client`, instead of the page's own `get()` and `st.dataframe`.
- Sections, matching `screen.png`:
  1. **Revenue size:** a table for model / budget only / no information, with a neutral caption: "the extra features add little to predicting how much a film earns".
  2. **Investment risk (headline):**
     - left: AUC by slate size, model in blue and budget-only in grey, with a dashed "coin flip" line at 0.5
     - right: grouped bars of the actual fail rate, safest 25% (aqua) vs. riskiest 25% (orange)
     - a sentence that pulls the 20-film numbers from the API
  3. **Pooling error:** lines for model, budget-only and no information over a slate-size multiselect.
  4. **Are the ranges honest?** The coverage table.
  5. **Market-wide risk:** bars of actual ÷ predicted by year, with a dashed line at 1.0.
  6. **Film by film:** the predicted-vs-real scatter, now using raw predictions.
  7. **A "Limitations" expander:**
     - survivorship bias
     - box office only, not inflation-adjusted
     - the correction factor is used only for totals
     - one test period

## 4. Tests

- Update the fixture to the v2 columns.
- Add:
  - a hand-checked test of `quartile_fail_rates` (for example, risk `[0.1, 0.2, 0.3, 0.4]` with failed `[0, 0, 1, 1]` gives 0.0 safest and 1.0 riskiest)
  - tests that `/summary` uses the raw predictions
  - tests that the three new endpoints return what was stored
  - a 503 test when nothing is built

## Numbers your feature must reproduce

| Check | Value |
|---|---|
| Log R²: full model / budget only (raw predictions) | 0.448 / 0.435 |
| Correction factors: model / budget only | ×1.41 / ×1.63 |
| Risk-ranking AUC at 1 / 5 / 10 / 20 films (model vs budget-only) | 0.61 vs 0.52 · 0.67 vs 0.49 · 0.66 vs 0.52 · 0.74 vs 0.52 |
| 20-film slates: actual fail rate, model's safest vs riskiest quarter | 3.5% vs 29.6% |
| 80% range coverage at 1 / 5 / 10 / 20 films | 0.788 / 0.905 / 0.908 / 0.928 |
| Actual ÷ predicted revenue, 2012 / 2013 / 2014 | 1.331 / 1.255 / 1.336 |

**Takeaway:**

- Budget explains revenue *size* but cannot tell good investments from bad ones (AUC ≈ 0.5). The model can.
- That signal sharpens as films are pooled: the 20-film slates the model called safest failed 3.5% of the time, the riskiest 30%.
- The 2012–2014 boom (films beat the model by 26–34%) is market-wide risk that diversification cannot remove.

## Check your work

Compare your page with `screen.png`. After `python -m model_check.build data/raw/tmdb_5000_movies.csv`, your endpoints should return the values in the table above and in the `*_response.json` files.
