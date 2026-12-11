"""Strategy Backtest page: how real historical slates of a given kind performed (no model)."""

import altair as alt
import pandas as pd
import streamlit as st

from api_client import AQUA, BLUE, ORANGE, get, pct, times, try_call
from layout import chart, note, page, table

page("Strategy Backtest", "Pick a strategy (genres and a budget band) and see how often <b>real</b> slates of "
                          "1980–2016 films of that kind missed break-even. No model is involved, so this is an "
                          "independent check on the simulator.")

opts = get("/options")
BANDS = {"Under $10M": (0, 10e6), "$10M–$40M": (10e6, 40e6), "$40M–$100M": (40e6, 100e6),
         "$100M and up": (100e6, 1e9), "Any budget": (0, 1e9)}
DEFAULTS = [("Low-budget horror", ["Horror"], "Under $10M"),
            ("Action tentpoles", ["Action"], "$100M and up"),
            ("Mid-budget drama", ["Drama"], "$10M–$40M")]
COLORS = [BLUE, ORANGE, AQUA]

strategies = []
with st.container(key="steps-strategies"):
    for i, (col, (name, genres, band)) in enumerate(zip(st.columns(3), DEFAULTS)):
        with col:
            label = st.text_input(f"Strategy {i + 1}", name, key=f"name{i}", max_chars=40)
            g = st.multiselect("Genres (any of)", opts["genres"], default=genres, key=f"genres{i}",
                               help="Empty means all genres.")
            b = st.selectbox("Budget band", list(BANDS), index=list(BANDS).index(band), key=f"band{i}")
            if st.checkbox("Include", value=True, key=f"use{i}"):
                strategies.append((label, g, BANDS[b]))

c1, c2, c3 = st.columns(3)
sizes = c1.multiselect("Slate sizes", [1, 2, 5, 10, 20, 30, 50], default=[1, 5, 10, 20])
breakeven = c2.slider("Break-even multiple", opts["breakeven"]["min"], opts["breakeven"]["max"],
                      opts["breakeven"]["default"], 0.1)
trials = c3.select_slider("Random slates per size", options=[1_000, 4_000, 10_000], value=4_000)

if not strategies or not sizes:
    st.caption("Include at least one strategy and one slate size.")
    st.stop()

rows, notes, skipped = [], [], []
for label, genres, (lo, hi) in strategies:
    body, headers, problem = try_call("GET", "/backtest", params={
        "genres": genres, "min_budget": lo, "max_budget": hi, "sizes": ",".join(map(str, sorted(sizes))),
        "breakeven": breakeven, "trials": trials, "seed": 0})
    if problem:
        skipped.append(f"<b>{label}</b>: {problem}")
        continue
    legend = f"{label} ({body['pool_size']} films)"
    notes.append(f"{label}: {body['pool_size']} films, cache {headers.get('X-Cache', '?')}"
                 + (f". {body['warning']}" if body["warning"] else ""))
    for r in body["results"]:
        rows.append({"Strategy": legend, "Slate size": r["k"], "P(below)": r["p_below_breakeven"],
                     "Median": r["median_multiple"], "Bad case (p10)": r["p10_multiple"],
                     "Good case (p90)": r["p90_multiple"]})

for message in skipped:
    note(message)
if not rows:
    st.stop()

df = pd.DataFrame(rows)
size_domain = [min(sizes), max(sizes)] if len(set(sizes)) > 1 else [max(sizes) / 2, max(sizes) * 2]
order = list(dict.fromkeys(df.Strategy))
color = alt.Color("Strategy:N", scale=alt.Scale(domain=order, range=COLORS[:len(order)]),
                  legend=alt.Legend(orient="top", title=None, labelLimit=0))
base = alt.Chart(df).encode(
    x=alt.X("Slate size:Q", title="Films in the slate (log scale)",
            scale=alt.Scale(type="log", domain=size_domain, nice=False),
            axis=alt.Axis(values=sorted(sizes), format="d")),
    y=alt.Y("P(below):Q", title=f"Share of slates below {breakeven:g}× budget", axis=alt.Axis(format="%")),
    color=color,
    tooltip=["Strategy", "Slate size", alt.Tooltip("P(below):Q", format=".0%"),
             alt.Tooltip("Median:Q", format=".2f"), alt.Tooltip("Bad case (p10):Q", format=".2f")])
st.subheader("Share of slates that missed break-even")
chart((base.mark_line(strokeWidth=2) + base.mark_point(size=70, filled=True)).properties(height=320))
st.caption(" · ".join(notes))

table(df.assign(**{"P(below)": df["P(below)"].map(pct), "Median": df.Median.map(times),
                   "Bad case (p10)": df["Bad case (p10)"].map(times),
                   "Good case (p90)": df["Good case (p90)"].map(times)}))
st.caption("Each point draws that many real films from the strategy's pool, thousands of times, and checks total "
           "revenue ÷ total budget. TMDB 5000 leans toward well-known films, so flops are under-represented and "
           "real risk is higher than shown.")
