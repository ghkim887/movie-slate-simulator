# Movie Slate Investment Simulator

DS3500 final project · ML Model Integration

One film is a gamble. Studios and investors often fund a **slate** of several films instead. This app forecasts each film's box-office revenue as an honest range, then simulates how the risk of the whole investment changes when films are pooled together.

The Streamlit app sends HTTP requests to a FastAPI server. The server runs the shared model and simulator, reads and writes SQLite, and caches repeated requests.

```
Streamlit page ──HTTP/JSON──▶ FastAPI router ──▶ feature service ──▶ core (model + uncertainty)
                                                       └──────────────▶ SQLite (data/movies.db)
```

## Target results

Measured on 2011–2016 films the model never saw. `scripts/check_results.py` verifies them.

1. **Budget explains how big a film's revenue will be** (log R² 0.435), and the full model barely adds to that (0.448).
2. **Budget cannot tell whether a film pays off.** Ranking slates by their risk of missing 2.5× budget, budget alone is near a coin flip (AUC 0.52), while the model's other features reach AUC 0.61.
3. **The model's signal sharpens when films are pooled.** Among 20-film slates, the quarter the model rated safest actually failed **3.5%** of the time, versus **29.6%** for its riskiest quarter (AUC 0.74).
4. **Pooling cuts the error on total revenue from ~55% to ~14%, but not to zero.** Films from 2012–2014 beat the model by 25–34%. That market-wide risk can't be diversified away.
5. **Ranges are honest for single films and conservative for slates.** The 80% range contains the actual result 79% of the time for single films, and 91–93% of the time for slates.

### Which feature shows what

Together the features tell one story: a single film is a gamble, pooling films cuts the risk, real history agrees without any model, and the model's risk ranking holds up on films it never saw, except for market-wide swings.

| Feature (owner) | What it shows | Result it supports |
|---|---|---|
| Film Forecast (Alex) | One $5M horror film: median $19.3M, middle 80% $1.8M–$107.4M, 38.7% chance of missing 2.5× | A single film is close to a coin flip, with a long tail |
| Slate Simulation (Kenneth) | Ten such films: 3.2% chance of missing 2.5×; ten $25M dramas: 32.8% | Pooling cuts the risk, in the simulator |
| Strategy Backtest (Wyatt) | Real low-budget horror slates miss 2.5× 33.4% / 5.3% / 0.1% of the time at 1 / 5 / 20 films | The same pooling effect in real 1980–2016 history, with no model: an independent check on the simulator |
| Model Check v2 (Thanatorn) | Log R² 0.448 vs 0.435; risk-ranking AUC 0.74 vs 0.52 at 20 films; safest vs riskiest quarter 3.5% vs 29.6%; coverage 0.79–0.93; 2012–2014 year effects 1.26–1.34 | Results 1–5: the model's risk ranking is real and its ranges are honest, but market-wide risk remains |
| Overview (Kenneth) | The headline numbers from Model Check v2 on the landing page | Results 1–3 at a glance |

**Limitations:**
- TMDB 5000 leans toward well-known films, so flops are under-represented.
- Revenue is worldwide box office, not profit, and is not adjusted for inflation.
- 2.5× break-even is a rule of thumb.

## Setup and run

Use Python 3.13. From the repo root, create a virtual environment and install the dependencies:

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download `tmdb_5000_movies.csv` from the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) into `data/raw/`. Then build the database, the model and the Model Check results (about 40 seconds):

```bash
python -m core.build data/raw/tmdb_5000_movies.csv
python -m model_check.build data/raw/tmdb_5000_movies.csv
```

Run the API and the app in two terminals:

```bash
uvicorn api.main:app --reload     # http://localhost:8000/docs
streamlit run ui/Home.py          # http://localhost:8501
```

Run the tests, then check that the presented numbers are reproduced:

```bash
pytest
python scripts/check_results.py
```

## Project layout

| Path | What it holds |
|---|---|
| `core/` | Shared foundation (all modules listed below) |
| `forecast/`, `slates/`, `backtest/`, `model_check/` | One package per feature (service logic) |
| `api/` | FastAPI app (`main.py`), one router per feature, shared TTL cache (`cache.py`) |
| `ui/` | Streamlit entry with top navigation (`Home.py`), shared look (`layout.py`), API client, one page per feature |
| `tests/` | Core and feature tests (they use a small synthetic model, so no data download is needed) |
| `examples/` | Real request/response pairs, target screens and expected numbers for each feature |
| `scripts/check_results.py` | Verifies the numbers we present |
| `experiments/` | The original prototype analyses |

The modules in `core/`:
- `data.py`: cleaning
- `features.py`: the 37 pre-release model features, with a fixed genre list
- `schemas.py`: `FilmInput` validation
- `db.py`: SQLite tables
- `model.py`: the revenue model and sampler
- `uncertainty.py`: the honest error model
- `build.py`: the build CLI

**How the model works**
- **Data:** released TMDB films from 1980 onward, with budget ≥ $1M and revenue ≥ $10K. That leaves 2,937 films.
- **Model:** gradient-boosted trees on log10(revenue). It uses only pre-release features; post-release columns such as vote counts are excluded because they leak the outcome.
- **Train/test split:** trained on 1980–2010 (2,175 films) and evaluated on 2011–2016 (762 films).
- **Uncertainty:** each simulated revenue is the prediction plus a market-wide shock shared by every film in a simulation, plus a film-level error. The film-level error is drawn from real out-of-fold errors of films in the same budget band.

**Caching:** repeated slate simulations and backtests with the same parameters are served from an in-process cache, and the response carries an `X-Cache: HIT`/`MISS` header. The cache key is the endpoint plus every parameter that affects the result, plus the model version. Entries expire after 10 minutes. Rebuilding the data needs a server restart, which also empties the cache.

**Errors:**
- 422: invalid input
- 400: a valid request that can't be answered (for example, an empty backtest pool)
- 404: unknown slate
- 503: the data or model hasn't been built (the message includes the command to run)

## Team features

Each member owns one feature end to end: service, API, page and tests. Guides with expected outputs are in [examples/](examples/README.md).

| Member | Feature | Branch | What the user can do | Tests |
|---|---|---|---|---|
| Kenneth | Shared core + Slate Simulation | `setup/core`, `feature/slate-sim` | Build a slate of films and simulate the whole investment | `tests/test_core.py`, `tests/test_slates.py` |
| Alex | Film Forecast | `feature/film-forecast` | Forecast one film's revenue range and break-even risk | `tests/test_forecast.py` |
| Wyatt | Strategy Backtest | `feature/backtest` | Compare how real historical slates of a given kind performed | `tests/test_backtest.py` |
| Thanatorn | Model Check | `feature/model-check`, `feature/model-check-v2` | See how well the model held up on unseen films | `tests/test_model_check.py` |

### Shared core and Slate Simulation — Kenneth Kim (`setup/core`, `feature/slate-sim`, `feature/overview-results`)

The shared foundation every feature builds on, the Slate Builder page, and the Overview landing page.

- **What the user does:** opens *Slate Builder*, loads a preset (for example ten $5M horror films) or adds films one by one, sets the break-even multiple and the number of simulations, and runs the slate. The page shows the typical outcome, the chance of missing break-even, a bad case and the chance of losing money, with a histogram of total revenue ÷ total budget. Slates can be saved to SQLite and loaded again. *Overview* is the landing page with the headline results.
- **How it works:** `core/` cleans the TMDB data, builds the 37 pre-release features, validates input, trains the revenue model and fits the uncertainty model. `slates/service.py` draws every film's revenue `n_sims` times with `core.model.sample_log_revenue` (one market-wide shock per simulation, shared by all films, plus a film-level error from films in the same budget band), adds up the revenue, divides by the total budget and summarizes the distribution. `scripts/check_results.py` recomputes every number we present and compares it with the expected value.
- **Endpoints:** `POST /slates/simulate` (1–30 films, 1,000–50,000 simulations; a repeated identical request comes from the cache with `X-Cache: HIT`), `POST /slates` to save, `GET /slates` to list and `GET /slates/{id}` to load (404 for an unknown id).
- **Results:** one $5M horror film misses 2.5× its budget 38.7% of the time; ten of them together, 3.2%. Ten $25M dramas drop from 60.1% to 32.8%, five $150M action sequels from 26.4% to 2.7%, and a mixed slate of ten sits at 10.2%. The risk never reaches zero, because the market-wide shock hits every film in a slate at once.
- **Tests:** `tests/test_core.py` checks that the 37 features come out in the same order for training rows and for user input, that cleaning keeps only usable films and sorts them by id whatever the file order, that unknown genres and bad budgets are rejected, that the same seed gives the same draws, and that films are independent without the common shock. `tests/test_slates.py` checks that the same seed gives the same result, that pooling identical films narrows the range, that a one-film slate matches the core sampler, the slate size limits, the cache, and saving, listing and loading slates.

### Model Check — Thanatorn Onraksa (`feature/model-check`, `feature/model-check-v2`)

A page that shows how well the app's shared model held up on 2011–2016 films it never saw.

- **What the user does:** opens *Model Check* and reads seven sections: revenue-size accuracy (full model vs. budget only vs. no information), the investment-risk headline (does the model rank risky slates correctly?), how the error on a slate's total shrinks as films are added (with a slate-size picker), whether the 80% ranges are honest, market-wide year effects, and a film-by-film predicted-vs-real chart with a year filter.
- **How it works:** `model_check/build.py` loads the shared model from `core` (it does not train its own), predicts the 762 test films, and stores raw and corrected predictions in `model_check_predictions`. `model_check/evaluation.py` builds 1,500 real test slates per size (half random, half one genre in one budget band), simulates each one like the Slate Builder, and compares the simulated risk of missing 2.5× with what actually happened. The results (risk ranking, coverage, year effects, correction factors) are stored as JSON in `model_check_evaluation`. Single-film metrics use raw predictions; slate totals use predictions scaled by a correction factor learned on training films, because a log-scale model on its own adds up too low.
- **Endpoints:** `GET /model-check/summary`, `/predictions?year=2014`, `/slate-error?sizes=1,5,10,20&trials=500` (cached 10 minutes per sizes + trials, `X-Cache` header), `/risk-ranking`, `/coverage`, `/year-effects`. All return 503 until `python -m model_check.build ...` has run.
- **Results:** log R² 0.448 (full) vs 0.435 (budget only) vs −0.12 (no information), so budget does most of the work for revenue size. Ranking 20-film slates by risk, the model reaches AUC 0.74 while budget alone is about a coin flip (0.52): the 20-film slates it rated safest actually missed 2.5× only 3.5% of the time, against 29.6% for the ones it rated riskiest. Pooling cuts the error on total revenue from about 54% (1 film) to about 16% (20 films), and films from 2012–2014 earned about 25–34% more than predicted, which is market-wide risk that pooling can't remove. Correction factors: ×1.41 (model), ×1.63 (budget only).
- **Tests:** `tests/test_model_check.py` — hand-checked metrics, `quartile_fail_rates` and year effects; the slate evaluation is deterministic; `/summary` uses raw predictions; the three stored-result endpoints return what was saved; slate-error caching; input validation; 503 on every endpoint when nothing is built.

### Strategy Backtest — Wyatt Bruch (`feature/backtest`)

A page that checks the simulator against real history, with no model: how often did real slates of a given kind miss break-even?

- **What the user does:** opens *Strategy Backtest*, sets up to three strategies (a name, any of several genres, and a budget band), picks slate sizes, the break-even multiple and the number of random slates per size. The page shows one line per strategy of the share of slates below break-even by slate size (log x axis), and a table with the median, bad case (10th percentile) and good case (90th percentile) of total revenue ÷ total budget.
- **How it works:** `backtest/service.py` has two functions. `strategy_pool` queries SQLite (`movies` joined with `movie_genres`) for the released 1980–2016 films with any of the chosen genres and `min_budget <= budget < max_budget`, sorted by `movie_id` because films are picked by row position. `run_backtest` is a bootstrap: for each slate size k it draws `trials` slates of k films with replacement, using one seeded `numpy` generator, and computes total revenue ÷ total budget for each slate. The core model is never used, so this is an independent check on the Slate Builder.
- **Endpoint:** `GET /backtest?genres=Horror&min_budget=0&max_budget=10000000&sizes=1,5,20&trials=4000&breakeven=2.5&seed=0`. Unknown genre or an out-of-range number (trials 500–20,000, break-even 1–5) returns 422; `min_budget >= max_budget`, bad sizes (1–6 sizes, each 1–50) or a strategy that matches no films returns 400. A pool under 30 films comes back with a "numbers are rough" warning. Responses are cached for 10 minutes; the key holds the sorted genres, both budgets, sizes, trials, break-even and seed, and the `X-Cache` header says HIT or MISS.
- **Results** (4,000 slates per size, seed 0, share below 2.5×):

  | Strategy | Pool | 1 film | 5 films | 20 films |
  |---|---|---|---|---|
  | Horror, under $10M | 97 | 33.4% | 5.3% | 0.1% |
  | Action, $100M and up | 191 | 45.4% | 25.2% | 7.9% |
  | Drama, $10M–$40M | 634 | 60.7% | 49.8% | 37.0% |

  Real history shows the same pooling effect as the simulator (one $5M horror film 38.7%, ten 3.2%). Pooling only helps when the strategy beats break-even on average: horror at $40M–$100M earns a median 2.15×, so its risk rises from 58% at 1 film to 84% at 20. The low-budget horror result holds without its five biggest hits (35% → 7% → 0.1%). Two caveats: TMDB keeps the famous films (survivorship bias), and random slates mix release years, which spreads out the market-wide year swings shown in Model Check. Both mean real risk is higher than shown.
- **Tests:** `tests/test_backtest.py` uses a six-film database that can be checked by hand. It checks that the genre and budget filters return exactly the expected films, sorted by id even when a film has two of the chosen genres; that the same seed gives the same result; that a one-film pool earning 2× misses 2.5× every time and 1.5× never; the API errors (empty pool 400, unknown genre 422, `sizes=abc` 400, `min_budget >= max_budget` 400) and the small-pool warning; and that a repeated identical request is served from the cache (`X-Cache: HIT`).
