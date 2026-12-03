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
