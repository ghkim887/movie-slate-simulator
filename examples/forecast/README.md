# Film Forecast (owner: Alex, branch `feature/film-forecast`)

**User action → result:** the user enters one film: budget, genres, month, runtime, flags, and a break-even multiple. They see the median revenue, the middle-80% range, the chance of a $100M+ gross, and the chance of missing break-even. Every forecast is saved to SQLite and listed below as history.

![Target screen](screen.png)

Shared conventions (core, API, UI, tests) are in [`examples/README.md`](../README.md).

## Files

| File | What goes in it |
|---|---|
| `forecast/__init__.py`, `forecast/service.py` | `forecast(film, breakeven, n_sims=10_000, seed=0)`, `save_forecast(film, result, path=None)`, `history(limit, path=None)` |
| `api/forecast_api.py` | `POST /forecast` and `GET /forecast/history?limit=20` |
| `ui/pages/1_Film_Forecast.py` | The page in `screen.png` |
| `tests/test_forecast.py` | Tests for the feature |
| `api/main.py` | Add one line: `app.include_router(forecast_router)` (plus its import) |
| `ui/Home.py` | Add one line: `st.Page("pages/1_Film_Forecast.py", title="Film Forecast")` |

## How to connect to the core

```python
from core.schemas import FilmInput
from core.model import sample_log_revenue

film = FilmInput(budget=5e6, genres=["Horror", "Thriller"], release_month=10, runtime=95)
draws = sample_log_revenue([film], 10_000, seed=0)   # shape (10000, 1), log10 of dollars
revenue = 10 ** draws[:, 0]                          # median ≈ $19.3M
```

## Service (`forecast/service.py`)

### `forecast(film, breakeven, n_sims=10_000, seed=0) -> dict`

1. Draw `revenue = 10 ** sample_log_revenue([film], n_sims, seed=seed)[:, 0]`.
2. Compute `multiple = revenue / film.budget`.
3. Return:

```python
{"revenue":  {"p10": int, "median": int, "p90": int},          # np.percentile(revenue, [10, 50, 90]), rounded dollars
 "multiple": {"p10": float, "median": float, "p90": float},    # same percentiles of multiple, 3 decimals
 "p_over_100m": float,        # mean(revenue >= 100_000_000), 4 decimals
 "p_below_breakeven": float,  # mean(multiple < breakeven), 4 decimals
 "breakeven": breakeven}
```

Keep the defaults `n_sims=10_000` and `seed=0`. Slate Simulation uses the same draws for a one-film slate, so the two pages agree.

### `save_forecast(film, result, path=None) -> int`

- Insert one row into `forecasts` with:
  - `created_at`: UTC ISO time
  - `film.title`
  - `film.model_dump_json()`
  - the three revenue values, both probabilities, and `breakeven`
- Return `cur.lastrowid`.
- Use `with connect(path) as conn:`.

### `history(limit, path=None) -> list[dict]`

- Run `SELECT * FROM forecasts ORDER BY id DESC LIMIT ?`.
- Turn each row into a dict, and replace `input_json` with `input` (the parsed dict). See `history_response.json`.

## API (`api/forecast_api.py`)

- **Router:** `router = APIRouter(prefix="/forecast", tags=["film forecast"])`.
- **Request model:** `class ForecastRequest(FilmInput): breakeven: float = Field(BREAKEVEN_DEFAULT, ge=BREAKEVEN_MIN, le=BREAKEVEN_MAX)`. The constants come from `core.schemas`. Invalid input returns **422** and is not saved.
- **`POST /forecast`:**
  1. `film = FilmInput(**req.model_dump(exclude={"breakeven"}))`
  2. `result = service.forecast(film, req.breakeven)`
  3. `forecast_id = service.save_forecast(film, result)`
  4. Log one line, then return `{"forecast_id": forecast_id, **result}`.
- **`GET /forecast/history`:** `limit: int = Query(20, ge=1, le=100)`, returns `service.history(limit)`.
- **Recommended:** declare response models so FastAPI documents and checks your output:
  - `ForecastResponse`: forecast_id, revenue {p10, median, p90}, multiple {p10, median, p90}, p_over_100m, p_below_breakeven, breakeven
  - `HistoryItem`: id, created_at, title, input, revenue_p10, revenue_median, revenue_p90, p_over_100m, p_below_breakeven, breakeven
- **Examples:** `request.json` → `response.json`, and `history_response.json`.

## Page (`ui/pages/1_Film_Forecast.py`)

1. Call `page("Film Forecast", "How much could one film make, and how likely is it to earn back its budget? …")`.
2. Get the input limits with `opts = get("/options")`.
3. **Build a form** (`st.form(..., border=False)`) with three columns inside `st.container(key="steps-film")`:
   - **Column 1:** working title, budget in $M (`number_input`, 1–400).
   - **Column 2:** genres (`multiselect`, `max_selections=3`, default Horror + Thriller), release month (`selectbox` with `MONTHS` names).
   - **Column 3:** runtime slider (60–240, default 95), break-even slider (1.0–5.0, step 0.1, default 2.5, with a help tooltip explaining 2.5×).
   - **Below the columns:** a row with four checkboxes (sequel, based on a book or comic, major studio, English-language) and the **Forecast** submit button.
4. **On submit:**
   - If no genre is chosen, show `st.warning(...)` and stop.
   - Otherwise, `post("/forecast", payload)` with `budget` in dollars, and keep the result and the budget in `st.session_state`.
5. **"Forecast" section:**
   - **Four `st.metric`s** in columns `[1, 1.5, 1, 1.2]`:
     - typical revenue (median)
     - likely range, e.g. `$1.8M – $107M`
     - chance of a $100M+ gross
     - chance of missing break-even
   - **A range chart** (Altair, shown with `chart(...)`):
     - a thick blue horizontal bar from p10 to p90 on a **log** x axis
     - a dark diamond at the median
     - dashed grey vertical lines at the budget and at budget × break-even, with small labels
   - **A caption:** "The bar spans the middle 80% of 10,000 simulated outcomes; the diamond is the median (3.9× its budget). In those simulations this film earned less than 2.5× its budget 39% of the time."
6. **"Recent forecasts" section:**
   - `table(...)` of the last 10 forecasts: when, title, budget, genres, month, median revenue, 80% range, below break-even.
   - A caption: "Saved in SQLite · survives a server restart."

Helpers: `from layout import page, table, chart, note` and `from api_client import get, post, money, pct, times, MONTHS, BLUE, INK, INK_SOFT`.

## Tests to write (`tests/test_forecast.py`)

- The ranges are ordered (`p10 ≤ median ≤ p90`), and both probabilities are in [0, 1].
- A higher break-even gives a higher `p_below_breakeven`.
- Invalid input (month 13, unknown genre, break-even 9) returns 422, and nothing is saved (history stays empty).
- History is newest first and respects `limit`.
- The median matches `np.median(10 ** sample_log_revenue([film], 10_000, seed=0)[:, 0])`, which shows the core is used correctly.

## Numbers your feature must reproduce

| Film | Median revenue | 80% range | P(≥ $100M) | P(< 2.5× budget) |
|---|---|---|---|---|
| $5M horror/thriller, October, 95 min | $19.3M | $1.8M – $107.4M | 10.9% | 38.7% |
| $25M drama, October, 120 min | | | | 60.1% |

**Takeaway:** even a sensible single film is close to a coin flip, with a long tail. The middle 80% runs from about 0.4× to 21× its budget, which is why the page shows a range, not a single number.

## Check your work

Compare your page with `screen.png`, and your numbers with the table above. Use seed 0 and 10,000 draws so they match exactly.
