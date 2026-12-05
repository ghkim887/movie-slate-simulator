# Slate Simulation (owner: Kenneth, branch `feature/slate-sim`)

**User action → result:** the user builds a slate of 1–30 films (presets or their own), simulates it 10,000 times, and sees the distribution of total revenue ÷ total budget. The page shows the chance of missing break-even, a bad-case (10th percentile) multiple, and cache hits. Slates can be saved and loaded.

![Target screen](screen.png)

## Files

| File | What to do |
|---|---|
| `slates/service.py` | `simulate`, `save_slate`, `list_slates`, `get_slate` |
| `api/slates_api.py` | Four endpoint bodies. The models are fixed. `/simulate` is cached and sets an `X-Cache` header. |
| `ui/pages/2_Slate_Builder.py` | The page in `screen.png` |
| `tests/test_slates.py` | Tests for the feature |
| `api/main.py`, `ui/Home.py` | One line each: register the router and the page |

## How to connect to the core

```python
from core.model import sample_log_revenue

draws = sample_log_revenue(films, n_sims, seed=0, include_shock=True)  # (n_sims, n_films), log10 dollars
multiple = (10 ** draws).sum(axis=1) / sum(f.budget for f in films)    # total revenue / total budget
```

Do **not** apply Model Check's correction factor: drawing residuals already puts totals at the right level.

## Request and response

- `simulate_request.json` (10 low-budget horror films) → `simulate_response.json`. The second identical call returns `X-Cache: HIT`.
- `save_request.json` → `save_response.json`
- `GET /slates/{id}` → `get_response.json`
- An unknown id returns **404** (`not_found_response.json`)

## Numbers the feature must reproduce

The values are P(slate revenue < 2.5× slate budget), with the market-wide shock on and seed 0:

| Slate | P(< 2.5×) |
|---|---|
| 1 × $5M horror | 38.7% |
| 10 × $5M horror (spread months) | 3.2% (p10 multiple 3.37×) |
| 1 × $25M drama | 60.1% |
| 10 × $25M drama | 32.8% |
| 1 × $150M action sequel, July, major studio | 26.4% |
| 5 × $150M action sequels | 2.7% |
| Mixed 10 (2 tentpoles, 4 horror, 4 comedy) | 10.2% |

**Takeaway:** the same kind of film goes from about a 40% chance of missing break-even to about 3% once ten are pooled. Diversification is the point of a slate.

## Check your work

Compare the page with `screen.png`, and the numbers with the table above (seed 0, 10,000 simulations).
