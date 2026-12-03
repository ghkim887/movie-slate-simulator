# Movie Slate Investment Simulator

DS3500 final project · ML Model Integration

The project explores how film budgets, genres, and other pre-release attributes relate to box-office revenue. It uses those forecasts to estimate the distribution of total revenue relative to production budget for a slate of films.

## Experiments

Two standalone experiments reproduce the preliminary results below.

- [Revenue model and historical strategy experiments](experiments/prototype_finance_ideas.py)
- [Slate simulation and model validation](experiments/prototype_slate_validation.py)

## Reproduce the prototype

Use Python 3.13 and install the dependencies.

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path data/raw
```

Download `tmdb_5000_movies.csv` and place it in `data/raw/`. [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

```powershell
python -c "import pandas as pd; pd.read_csv('data/raw/tmdb_5000_movies.csv').to_parquet('data/raw/tmdb_5000_movies.parquet', index=False)"
python experiments/prototype_finance_ideas.py data/raw/tmdb_5000_movies.parquet
python experiments/prototype_slate_validation.py data/raw/tmdb_5000_movies.parquet
```

## Preliminary findings

The cleaned dataset contains 2,937 films. The revenue model achieved an R² of 0.448 on log revenue for 762 held-out films from 2011 to 2016, compared with 0.440 for a budget-only model. In a same-year resampling experiment, median absolute percentage error on total revenue was about 54% for one-film slates and 14% for 20-film slates. These estimates reflect the films represented in the historical dataset and the simulation assumptions.

## Running the app

From the repo root, after installing requirements and downloading `tmdb_5000_movies.csv` into `data/raw/`:

```powershell
python -m model_check.build data/raw/tmdb_5000_movies.csv   # trains the model, saves predictions to data/movies.db
uvicorn api.main:app --reload                               # terminal 1: API at http://localhost:8000
streamlit run ui/Home.py                                    # terminal 2: app at http://localhost:8501
pytest                                                      # run all tests
```

## Team features

### Model Check — Thanatorn Onraksa (`feature/model-check`)

A page that shows how accurate the revenue model is on films it never saw.

- **What the user does:** opens *Model Check* in the sidebar, picks a release year to see predicted vs. real revenue for each film, and picks slate sizes to see how the error on a slate's *total* revenue shrinks as films are added.
- **How it works:** `model_check/build.py` trains on 1980–2010 films, predicts 2011–2016 films, and stores the results in the `model_check_predictions` table in SQLite. Predictions are scaled by a correction factor learned from held-out training films, because a log-scale model on its own under-predicts totals. The API (`api/model_check_api.py`) reads that table and computes the metrics in `model_check/metrics.py`.
- **Endpoints:** `GET /model-check/summary`, `GET /model-check/predictions?year=2014`, `GET /model-check/slate-error?sizes=1,5,10,20&trials=500`.
- **Results:** the typical single film is off by about 53%, a 20-film slate total by about 14%. The model only slightly beats a budget-only baseline (R² 0.45 vs 0.43 on log revenue).
- **Tests:** `tests/test_model_check.py` (metric calculations checked by hand, API responses, input validation, missing-database error).
