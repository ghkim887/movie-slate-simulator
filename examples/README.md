# Examples: what each feature must produce, and how to build it

Expected requests, responses and screens for each feature, produced with the TMDB data, the shared model and seed 0. Use them to see how your feature plugs into the shared core and what it should output.

| Folder | Feature | Owner | Branch |
|---|---|---|---|
| [`forecast/`](forecast/README.md) | Film Forecast | Alex | `feature/film-forecast` |
| [`slates/`](slates/README.md) | Slate Simulation | Kenneth | `feature/slate-sim` |
| [`backtest/`](backtest/README.md) | Strategy Backtest | Wyatt | `feature/backtest` |
| [`model_check/`](model_check/README.md) | Model Check v2 | Thanatorn | `feature/model-check-v2` |

Each folder has:

| File | What it is |
|---|---|
| `README.md` | The files to create, step-by-step service, API and page details, tests to write, and the numbers your feature must reproduce |
| `*_request.json` / `*_response.json` | Real API calls and answers. Match the JSON keys exactly. A `_headers` key only records response headers, and a `status` key only records the HTTP status code of an error; neither is part of the body. |
| `screen.png` | The finished page |

This page covers the conventions every feature shares. Read it first, then your feature's README.

---

## How the pieces fit

```
Streamlit page (ui/pages/…) ──HTTP/JSON──▶ FastAPI router (api/<feature>_api.py)
                                                 │  validates input (Pydantic), returns JSON
                                                 ▼
                                    feature service (<feature>/service.py)
                                                 │  the actual logic
                                                 ▼
                       core/ (model, sampling, features)  +  SQLite (data/movies.db)
```

- **Pages never compute results themselves.** They call the API through `ui/api_client.py`.
- **Routers stay thin:** validate input, call the service, cache when useful, log one line, return JSON.
- **Services hold the logic.** They use `core/` for the model and the database.

**Suggested order for every feature:**
1. **Service:** write the logic and try it in a Python shell.
2. **API:** add the router and test it at `/docs`.
3. **Page:** build it to match `screen.png`.
4. **Tests.**

Commit after each step with a clear message.

---

## The shared core (`core/`)

Import from these modules; you don't need to change them.

| Module | What it gives you |
|---|---|
| `core/data.py` | `load_movies(path)` reads the TMDB CSV. `clean_movies(df)` keeps released films from 1980 on with budget ≥ $1M and revenue ≥ $10K, which leaves **2,937 films**. |
| `core/features.py` | `GENRES`: the fixed list of 19 genres. `MAJOR_STUDIOS`. `FEATURE_COLUMNS`: the 37 model inputs. `film_features(films)` turns `FilmInput`s into model rows. `movie_attributes(df)` and `movie_features(attrs)` do the same for the TMDB table. |
| `core/schemas.py` | `FilmInput`: the one input shape for a film (see below). Limits: `BUDGET_MIN/MAX`, `RUNTIME_MIN/MAX`, `BREAKEVEN_DEFAULT/MIN/MAX` (2.5 / 1.0 / 5.0). |
| `core/db.py` | `connect(path=None)`: a context manager that opens SQLite, creates any missing tables, commits on success and always closes. `db_path()` reads the `MOVIES_DB` environment variable and defaults to `data/movies.db`. |
| `core/model.py` | `sample_log_revenue(films, n_sims, seed=0, include_shock=True)`, `predict_log(films)`, `load_artifacts()` → `(model, uncertainty)`, and the constants `MODEL_VERSION`, `TRAIN_LAST_YEAR = 2010`, `TEST_FIRST_YEAR = 2011`. |
| `core/uncertainty.py` | How the model's errors are measured: out-of-fold residuals, a yearly market-wide shock, and error pools per budget band. Provides `fit_uncertainty(...)` and `band_of(log_budget, edges)`. |
| `core/build.py` | `python -m core.build data/raw/tmdb_5000_movies.csv` fills `movies` and `movie_genres`, trains the model on 1980–2010 films, and saves `models/revenue_model.joblib` and `models/uncertainty.json`. |

**`FilmInput`.** When it is a request body, an invalid value returns 422 automatically.

| Field | Rule |
|---|---|
| `title` | optional, ≤ 100 characters |
| `budget` | dollars, 1,000,000 – 400,000,000 |
| `genres` | 1–3 items from `GENRES` (duplicates removed) |
| `release_month` | 1–12 |
| `runtime` | minutes, 60–240 |
| `is_sequel`, `based_on_book`, `major_studio` | booleans, default `False` |
| `english` | boolean, default `True` |

**Sampling.** `sample_log_revenue` returns an array of shape `(n_sims, n_films)` in **log10 dollars**. Each value is built from three parts:
- the model's prediction
- one market-wide shock, shared by every film in that simulation
- a film-level error drawn from real past errors of films in the same budget band

Convert to dollars with `10 ** draws`. The same `seed` always gives the same numbers.

```python
from core.schemas import FilmInput
from core.model import sample_log_revenue

film = FilmInput(budget=5e6, genres=["Horror", "Thriller"], release_month=10, runtime=95)
revenue = 10 ** sample_log_revenue([film], 10_000, seed=0)[:, 0]   # 10,000 simulated revenues, median ≈ $19.3M
```

**SQLite tables** (created by `connect()`):

| Table | Columns | Written by |
|---|---|---|
| `movies` | movie_id, title, year, month, budget, revenue, multiple, runtime, english, major_studio, is_sequel, based_on_book | `core.build` |
| `movie_genres` | movie_id, genre (one row per genre) | `core.build` |
| `forecasts` | id, created_at, title, input_json, revenue_p10, revenue_median, revenue_p90, p_over_100m, p_below_breakeven, breakeven | Film Forecast |
| `slates` | id, name, created_at, breakeven, films_json | Slate Simulation |
| `model_check_*` | (Model Check's own tables) | Model Check |

Always pass user values as `?` parameters, never by formatting them into the SQL string.

---

## API conventions (`api/`)

- **Register your router in `api/main.py`** with two lines:
  ```python
  from api.forecast_api import router as forecast_router   # with the other router imports
  app.include_router(forecast_router)                      # with the other include_router lines
  ```
- **Built-in endpoints:** `GET /health` reports whether the model is built. `GET /options` returns the genre list and input limits, for building widgets.
- **Missing data:** a `FileNotFoundError` (data or model not built) becomes a 503 automatically.
- **Caching** (`api/cache.py`, in-process, 10-minute TTL):
  ```python
  from api.cache import cache, make_key
  key = make_key("backtest", params_dict)   # endpoint name + every parameter that changes the result
  result = cache.get(key)                   # None on a miss
  response.headers["X-Cache"] = "HIT" if result is not None else "MISS"
  if result is None:
      result = ...compute...
      cache.set(key, result)
  ```
- **Error codes:**

  | Code | When |
  |---|---|
  | 422 | Invalid input. Pydantic does this for you. |
  | 400 | A valid request that can't be answered, such as an empty backtest pool |
  | 404 | Unknown id |
  | 503 | Data or model not built |

  For 400 and 404, raise `HTTPException(status_code=..., detail="readable sentence")`.
- **Logging:** use `log = logging.getLogger("api.<feature>")` and write one `log.info(...)` line per request, with its key parameters.

---

## UI conventions (`ui/`)

- **Register your page in `ui/Home.py`** with one line: `st.Page("pages/1_Film_Forecast.py", title="Film Forecast"),`
- **`ui/layout.py`:**

  | Helper | What it does |
  |---|---|
  | `page(title, lead)` | Call this **first** on every page. It draws the top bar (title, API status, API docs link) and a one-line description. |
  | `note(text)` | Grey notice box (may contain `<b>`) |
  | `table(df)` | Plain table |
  | `chart(altair_chart)` | Quiet chart styling, full width |
- **Column dividers:** wrap a row of `st.columns` in `st.container(key="steps-…")`, and thin lines are drawn between the columns.
- **`ui/api_client.py`:**

  | Name | What it does |
  |---|---|
  | `get(path, **params)`, `post(path, payload)` | Call the API. On an error they show a friendly message and stop the page. |
  | `call(method, path, **kwargs)` | Also returns the headers, so you can show `X-Cache`. |
  | `try_call(...)` | Returns `(None, headers, message)` on a 4xx instead of stopping the page. |
  | `money(x)`, `times(x)`, `pct(x)` | Formatting: `$19.3M`, `3.9×`, `39%` |
  | `MONTHS` | Month names |
  | `BLUE`, `ORANGE`, `AQUA`, `INK`, `INK_SOFT` | Chart colors. Use blue/orange/aqua in that order for series 1–3. |
- **Don't** call `st.set_page_config` in a page (`Home.py` does it), and don't use `type="primary"` buttons.
- **Every chart** gets a one-line `st.caption` explaining how to read it.

---

## Tests (`tests/`)

`tests/conftest.py` makes tests fast and independent of the real data:

| Fixture or constant | What it gives you |
|---|---|
| `model_dir` (session) | Trains the real model class on 300 synthetic films and saves it to a temp folder |
| `isolated` (automatic) | Every test points `MODELS_DIR` at that synthetic model and `MOVIES_DB` at a fresh temporary SQLite file, and the caches are cleared |
| `client` | A FastAPI `TestClient` for calling endpoints |
| `HORROR`, `DRAMA` | Ready-made film dicts: `from tests.conftest import HORROR, DRAMA` |

Because the test model is synthetic, **test properties, not the real numbers**: ordering, ranges, validation codes, saving and reading back, cache HIT/MISS, and determinism with a seed. Check the real numbers by hand against the table in your feature's README, after building the real data.

To check every feature at once after building the real data, run `python scripts/check_results.py`. It prints PASS, FAIL, or TODO (not implemented yet) for each number.
