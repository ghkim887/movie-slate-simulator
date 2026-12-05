# Strategy Backtest (owner: Wyatt, branch `feature/backtest`)

**User action → result:** the user defines up to three strategies (a name, genres and a budget band) and picks slate sizes. The page shows how often **real** 1980–2016 slates of that kind missed break-even. No model is involved, so this is the independent check on the simulator.

![Target screen](screen.png)

Shared conventions (core, API, UI, tests) are in [`examples/README.md`](../README.md).

## Files

| File | What goes in it |
|---|---|
| `backtest/__init__.py`, `backtest/service.py` | `strategy_pool(genres, min_budget, max_budget, path=None)` and `run_backtest(pool, sizes, trials, breakeven, seed=0)` |
| `api/backtest_api.py` | `GET /backtest` |
| `ui/pages/3_Strategy_Backtest.py` | The page in `screen.png` |
| `tests/test_backtest.py` | Tests for the feature |
| `api/main.py` | Add one line: `app.include_router(backtest_router)` (plus its import) |
| `ui/Home.py` | Add one line: `st.Page("pages/3_Strategy_Backtest.py", title="Strategy Backtest")` |

## How to connect to the core

```python
from core.db import connect
import pandas as pd

with connect() as conn:   # tables `movies` and `movie_genres` are filled by `python -m core.build ...`
    films = pd.read_sql_query("SELECT movie_id, budget, revenue FROM movies WHERE budget < ?", conn, params=[10e6])
```

## Service (`backtest/service.py`)

Define `SMALL_POOL = 30`.

### `strategy_pool(genres, min_budget, max_budget, path=None) -> pandas.DataFrame`

Returns the columns `movie_id, title, budget, revenue`:

```sql
SELECT DISTINCT m.movie_id, m.title, m.budget, m.revenue FROM movies m
  [JOIN movie_genres g ON g.movie_id = m.movie_id AND g.genre IN (?, ?, …)]   -- only when genres are given
WHERE m.budget >= ? AND m.budget < ?
ORDER BY m.movie_id
```

- Use `pd.read_sql_query(sql, conn, params=[...])` inside `with connect(path) as conn:`.
- A film matches if it has **any** of the genres. Without genres, all films match.
- Keep **`ORDER BY m.movie_id`**. The bootstrap picks films by their row position, and without it SQLite doesn't guarantee the row order (it can change with the genres chosen or the SQLite version). A different order picks different films and changes the numbers.

### `run_backtest(pool, sizes, trials, breakeven, seed=0) -> list[dict]`

1. Create `rng = np.random.default_rng(seed)`.
2. For each `k` in `sizes`, draw `picks = rng.integers(0, len(pool), size=(trials, k))`. That is **with replacement**.
3. Compute `multiple = revenue[picks].sum(axis=1) / budget[picks].sum(axis=1)`.
4. Append `{"k", "p_below_breakeven", "median_multiple", "p10_multiple", "p90_multiple"}`. Round `p_below_breakeven` to 4 decimals and the multiples to 3.

Use one `rng` for all sizes, in the order given. That is what makes the numbers match the table below.

## API (`api/backtest_api.py`)

**Router:** `router = APIRouter(prefix="/backtest", tags=["strategy backtest"])`.

### `GET /backtest`

| Parameter | Rule |
|---|---|
| `genres` | `list[str] = Query(default=[])`, repeatable |
| `min_budget` | `Query(0, ge=0)` |
| `max_budget` | `Query(1e9, gt=0)` |
| `sizes` | string, default `"1,5,20"` |
| `trials` | `Query(4000, ge=500, le=20000)` |
| `breakeven` | `Query(2.5, ge=1.0, le=5.0)` |
| `seed` | `Query(0, ge=0)` |

The function also takes `response: Response`, to set the header.

Steps, in this order:

1. An unknown genre (not in `core.features.GENRES`) returns **422**.
2. `min_budget >= max_budget` returns **400**.
3. Parse `sizes` into sorted, de-duplicated ints: 1–6 values, each 1–50. Anything else returns **400** with a readable message.
4. Build the cache key with `make_key("backtest", {...})`. Include the sorted genres, both budgets, sizes, trials, break-even and seed. Set the `X-Cache` header.
5. On a miss:
   - Get the pool. If it is empty, return **400** ("No films match this strategy. Widen the genres or budget band.").
   - Set `warning = f"Only {n} films match, so these numbers are rough."` if `n < SMALL_POOL`, else `None`.
   - Build the result `{"pool_size", "breakeven", "results": run_backtest(...), "warning"}` and cache it.
6. Log one line and return the result.

**Examples:** `request.json` → `response.json`, plus `small_pool_response.json` and `empty_pool_response.json`. The `_headers` key in `response.json` only records the `X-Cache` header that came back. It is **not** part of the JSON body, so don't return it.

## Page (`ui/pages/3_Strategy_Backtest.py`)

1. Call `page("Strategy Backtest", "Pick a strategy … No model is involved …")`.
2. **Budget bands:**

   | Label | Range |
   |---|---|
   | Under $10M | 0 – 10M |
   | $10M–$40M | 10M – 40M |
   | $40M–$100M | 40M – 100M |
   | $100M and up | 100M – 1e9 |
   | Any budget | 0 – 1e9 |

3. **Three strategy columns** inside `st.container(key="steps-strategies")`, so they get dividers. Each has a name `text_input`, a genres `multiselect`, a budget band `selectbox`, and an **Include** checkbox. The defaults are:
   - Low-budget horror: Horror, under $10M
   - Action tentpoles: Action, $100M and up
   - Mid-budget drama: Drama, $10M–$40M
4. **A controls row:**
   - slate sizes `multiselect` (from 1, 2, 5, 10, 20, 30, 50; default 1, 5, 10, 20)
   - a break-even slider
   - a `select_slider` for random slates per size (1,000 / 4,000 / 10,000)
5. **For each included strategy,** call `try_call("GET", "/backtest", params=...)`.
   - If one strategy fails (for example, an empty pool), show `note(...)` for it and keep the others.
   - Label each strategy in the legend as "Name (N films)".
6. **Chart:**
   - lines and points, with slate size on a **log** x axis (ticks at the chosen sizes) and the share below break-even on the y axis (percent)
   - one color per strategy, in the order `BLUE, ORANGE, AQUA`
   - the legend on top, with `labelLimit=0` so names aren't cut
   - a caption listing the pool sizes, the cache status and any warnings
7. **A `table(...)`** of all rows (strategy, size, P(below), median, bad case p10, good case p90), formatted with `pct` and `times`.
8. **A caption on survivorship bias:** TMDB keeps the famous hits, so real risk is higher than shown.

Helpers: `from layout import page, table, chart, note` and `from api_client import get, try_call, pct, times, BLUE, ORANGE, AQUA`.

## Tests to write (`tests/test_backtest.py`)

Build a tiny database you can reason about by hand:

```python
import pandas as pd
from core.db import connect, replace_movies

attrs = pd.DataFrame([{"id": 1, "title": "Film 1", "year": 2000, "month": 6, "budget": 5e6, "revenue": 50e6,
                       "multiple": 10.0, "runtime": 100, "english": 1, "major_studio": 0, "is_sequel": 0,
                       "based_on_book": 0, "genre_list": ["Horror"]}, ...])
with connect() as conn:
    replace_movies(conn, attrs)
```

Then test:

- Genre and budget filters return exactly the films you expect, sorted by `movie_id` even when two genres are given.
- The same seed gives the same result.
- A pool with one film earning exactly 2× has `p_below_breakeven` 1.0 at 2.5× and 0.0 at 1.5×.
- API errors: an empty pool returns 400, an unknown genre 422, `sizes=abc` 400, and `min >= max` 400. A small pool returns a warning.
- The second identical request has `X-Cache: HIT`.

## Numbers your feature must reproduce

Values are 4,000 slates per size, seed 0, P(< 2.5× budget):

| Strategy | Pool | 1 film | 5 films | 20 films |
|---|---|---|---|---|
| Horror, under $10M | 97 | 33.4% | 5.3% | 0.1% |
| Action, $100M and up | 191 | 45.4% | 25.2% | 7.9% |
| Drama, $10M to under $40M | 634 | 60.7% | 49.8% | 37.0% |

**Takeaway:** real history shows the same diversification pattern as the simulator, without any model. One low-budget horror film misses break-even a third of the time; five of them, 5%. Low-budget horror looks safe partly because TMDB keeps the famous hits (survivorship bias).

## Check your work

Compare your page with `screen.png`, and your numbers with the table above. With seed 0 and the same draw order, they match exactly.
