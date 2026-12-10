# Movie Slate Investment Simulator

DS3500 final project · ML Model Integration

The project explores how film budgets, genres, and other pre-release attributes relate to box-office revenue. It uses those forecasts to estimate the distribution of total revenue relative to production budget for a slate of films.

## Experiments

Two standalone experiments explored the idea before the app was built.

- [Revenue model and historical strategy experiments](experiments/prototype_finance_ideas.py)
- [Slate simulation and model validation](experiments/prototype_slate_validation.py)

They were run before the app's shared model and use slightly different setups, so a few numbers differ from the app's results below. In the prototype, the revenue model reached a log R² of 0.448 versus 0.440 for a budget-only model (0.435 in the app), and the median error on total revenue fell from about 54% for one film to 14% for 20-film slates.

## Reproduce the prototype

Use Python 3.13 and install the dependencies.

```bash
python -m pip install -r requirements.txt
mkdir -p data/raw
```

Download `tmdb_5000_movies.csv` and place it in `data/raw/`. [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

```bash
python -c "import pandas as pd; pd.read_csv('data/raw/tmdb_5000_movies.csv').to_parquet('data/raw/tmdb_5000_movies.parquet', index=False)"
python experiments/prototype_finance_ideas.py data/raw/tmdb_5000_movies.parquet
python experiments/prototype_slate_validation.py data/raw/tmdb_5000_movies.parquet
```

## Target results

What the finished app should show. The model is trained on 1980–2010 films (2,175) and measured on 2011–2016 films it never saw (762). Each feature's exact numbers are in `examples/<feature>/README.md`.

1. **Budget explains how big a film's revenue will be** (log R² 0.435), and the full model barely adds to that (0.448).
2. **Budget cannot tell whether a film pays off.** Ranking slates by their risk of missing 2.5× budget, budget alone is near a coin flip (AUC 0.52), while the model's other features reach AUC 0.61.
3. **The model's signal sharpens when films are pooled.** Among 20-film slates, the quarter the model rated safest actually failed **3.5%** of the time, versus **29.6%** for its riskiest quarter (AUC 0.74).
4. **Pooling cuts the error on total revenue from ~55% to ~14%, but not to zero.** Films from 2012–2014 beat the model by 26–34%. That market-wide risk can't be diversified away.
5. **Ranges are honest for single films and conservative for slates.** The 80% range contains the actual result 79% of the time for single films, and 91–93% of the time for slates.

### Which feature shows what

Together the features tell one story: a single film is a gamble, pooling films cuts the risk, real history agrees without any model, and the model's risk ranking holds up on films it never saw, except for market-wide swings.

| Feature (owner) | What it shows | Result it supports |
|---|---|---|
| Film Forecast (Alex) | One $5M horror film: median $19.3M, middle 80% $1.8M–$107.4M, 38.7% chance of missing 2.5× | A single film is close to a coin flip, with a long tail |
| Slate Simulation (Kenneth) | Ten such films: 3.2% chance of missing 2.5×; ten $25M dramas: 32.8% | Pooling cuts the risk, in the simulator |
| Strategy Backtest (Wyatt) | Real low-budget horror slates miss 2.5× 33.4% / 5.3% / 0.1% of the time at 1 / 5 / 20 films | The same pooling effect in real 1980–2016 history, with no model: an independent check on the simulator |
| Model Check v2 (Thanatorn) | Log R² 0.448 vs 0.435; risk-ranking AUC 0.74 vs 0.52 at 20 films; safest vs riskiest quarter 3.5% vs 29.6%; coverage 0.79–0.93; 2012–2014 year effects 1.26–1.34 | Results 1–5: the model's risk ranking is real and its ranges are honest, but market-wide risk remains |

**Limitations:**
- TMDB 5000 leans toward well-known films, so flops are under-represented.
- Revenue is worldwide box office, not profit, and is not adjusted for inflation.
- 2.5× break-even is a rule of thumb.

## Running the app

Use Python 3.13. From the repo root, create a virtual environment and install the dependencies:

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download `tmdb_5000_movies.csv` into `data/raw/` (link above), then build the data, the model and the Model Check results:

```bash
python -m core.build data/raw/tmdb_5000_movies.csv
python -m model_check.build data/raw/tmdb_5000_movies.csv
```

Run the API and the app in two terminals, then the tests:

```bash
uvicorn api.main:app --reload     # http://localhost:8000/docs
streamlit run ui/Home.py          # http://localhost:8501
pytest
```

## Project layout

| Path | What it holds |
|---|---|
| `core/` | Shared foundation (modules listed below) |
| `api/` | FastAPI app (`main.py`), one router per feature, shared TTL cache (`cache.py`) |
| `ui/` | Streamlit entry with top navigation (`Home.py`), shared look (`layout.py`), API client (`api_client.py`), one page per feature in `pages/` |
| `model_check/` and the other feature folders | One package per feature |
| `tests/` | Tests; `conftest.py` trains a small synthetic model, so tests need no data download |
| `examples/` | Real request/response pairs, target screens and the expected numbers for each feature |
| `experiments/` | The original prototype analyses |

The modules in `core/`:
- `data.py`: cleaning
- `features.py`: the 37 pre-release model features, with a fixed genre list
- `schemas.py`: `FilmInput` validation
- `db.py`: SQLite tables
- `model.py`: revenue model and sampler
- `uncertainty.py`: error model
- `build.py`: build CLI

## Team features

| Member | Feature | Branch | What the user can do | Tests |
|---|---|---|---|---|
| Kenneth | Shared core + Slate Simulation | `setup/core`, `feature/slate-sim` | Build a slate of films and simulate the whole investment | `tests/test_core.py`, `tests/test_slates.py` |
| Alex | Film Forecast | `feature/film-forecast` | Forecast one film's revenue range and break-even risk | `tests/test_forecast.py` |
| Wyatt | Strategy Backtest | `feature/backtest` | Compare how real historical slates of a given kind performed | `tests/test_backtest.py` |
| Thanatorn | Model Check | `feature/model-check`, `feature/model-check-v2` | See how well the model held up on unseen films | `tests/test_model_check.py` |

### Model Check — Thanatorn Onraksa (`feature/model-check`, `feature/model-check-v2`)

A page that shows how well the app's shared model held up on 2011–2016 films it never saw.

- **What the user does:** opens *Model Check* and reads seven sections: revenue-size accuracy (full model vs. budget only vs. no information), the investment-risk headline (does the model rank risky slates correctly?), how the error on a slate's total shrinks as films are added (with a slate-size picker), whether the 80% ranges are honest, market-wide year effects, and a film-by-film predicted-vs-real chart with a year filter.
- **How it works:** `model_check/build.py` loads the shared model from `core` (it does not train its own), predicts the 762 test films, and stores raw and corrected predictions in `model_check_predictions`. `model_check/evaluation.py` builds 1,500 real test slates per size (half random, half one genre in one budget band), simulates each one like the Slate Builder, and compares the simulated risk of missing 2.5× with what actually happened. The results (risk ranking, coverage, year effects, correction factors) are stored as JSON in `model_check_evaluation`. Single-film metrics use raw predictions; slate totals use predictions scaled by a correction factor learned on training films, because a log-scale model on its own adds up too low.
- **Endpoints:** `GET /model-check/summary`, `/predictions?year=2014`, `/slate-error?sizes=1,5,10,20&trials=500` (cached 10 minutes per sizes + trials, `X-Cache` header), `/risk-ranking`, `/coverage`, `/year-effects`. All return 503 until `python -m model_check.build ...` has run.
- **Results:** log R² 0.448 (full) vs 0.435 (budget only) vs −0.12 (no information), so budget does most of the work for revenue size. Ranking 20-film slates by risk, the model reaches AUC 0.74 while budget alone is about a coin flip (0.52): the 20-film slates it rated safest actually missed 2.5× only 3.5% of the time, against 29.6% for the ones it rated riskiest. Pooling cuts the error on total revenue from about 54% (1 film) to about 16% (20 films), and films from 2012–2014 earned about 25–34% more than predicted, which is market-wide risk that pooling can't remove. Correction factors: ×1.41 (model), ×1.63 (budget only).
- **Tests:** `tests/test_model_check.py` — hand-checked metrics, `quartile_fail_rates` and year effects; the slate evaluation is deterministic; `/summary` uses raw predictions; the three stored-result endpoints return what was saved; slate-error caching; input validation; 503 on every endpoint when nothing is built.
