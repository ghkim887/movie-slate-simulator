"""Film Forecast page: one film's revenue range and break-even risk (owner: Alex)."""

import math
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from api_client import BLUE, INK, INK_SOFT, MONTHS, get, money, pct, post, times
from layout import chart, page, table

page("Film Forecast",
     "How much could one film make, and how likely is it to earn back its budget? The model gives a "
     "<b>range</b>; a single number would hide how uncertain box office is.")

opts = get("/options")
be_opts = opts["breakeven"]

# --- Input form ------------------------------------------------------------
with st.form("film-forecast", border=False):
    with st.container(key="steps-film"):
        c1, c2, c3 = st.columns(3)
        with c1:
            title = st.text_input("Working title (optional)", value="Untitled Horror", max_chars=100)
            budget_m = st.number_input("Production budget ($M)", min_value=opts["budget"]["min"] / 1e6,
                                       max_value=opts["budget"]["max"] / 1e6, value=5.0, step=1.0, format="%.2f")
        with c2:
            default_genres = [g for g in ("Horror", "Thriller") if g in opts["genres"]]
            genres = st.multiselect("Genres (up to 3)", opts["genres"], default=default_genres, max_selections=3)
            month_name = st.selectbox("Release month", MONTHS, index=9)
        with c3:
            runtime = st.slider("Runtime (minutes)", int(opts["runtime"]["min"]), int(opts["runtime"]["max"]), 95)
            breakeven = st.slider(
                "Break-even multiple (revenue ÷ budget)", float(be_opts["min"]), float(be_opts["max"]),
                float(be_opts["default"]), step=0.1, format="%.2f",
                help="How many times its budget a film must gross to earn its money back. 2.5× is a common "
                     "rule of thumb: cinemas keep roughly half the box office, and marketing costs about as "
                     "much again as production.")

    f1, f2, f3, f4, f5 = st.columns([1, 1.3, 1, 1.3, 1.2], vertical_alignment="center")
    is_sequel = f1.checkbox("Sequel")
    based_on_book = f2.checkbox("Based on a book or comic")
    major_studio = f3.checkbox("Major studio")
    english = f4.checkbox("English-language", value=True)
    submitted = f5.form_submit_button("Forecast", width="stretch")

if submitted:
    if not genres:
        st.warning("Choose at least one genre to forecast this film.")
        st.stop()
    payload = {
        "title": title.strip() or None,
        "budget": budget_m * 1e6,
        "genres": genres,
        "release_month": MONTHS.index(month_name) + 1,
        "runtime": runtime,
        "is_sequel": is_sequel,
        "based_on_book": based_on_book,
        "major_studio": major_studio,
        "english": english,
        "breakeven": round(breakeven, 2),
    }
    st.session_state["forecast_result"] = post("/forecast", payload)
    st.session_state["forecast_budget"] = payload["budget"]

# --- Forecast ----------------------------------------------------------------
st.subheader("Forecast")
result = st.session_state.get("forecast_result")
if result is None:
    st.caption("Enter a film above and press Forecast.")
else:
    budget = st.session_state["forecast_budget"]
    rev, be = result["revenue"], result["breakeven"]

    with st.container(key="steps-metrics"):
        m1, m2, m3, m4 = st.columns([1, 1.5, 1, 1.2])
        m1.metric("Typical revenue (median)", money(rev["median"]))
        m2.metric("Likely range (middle 80%)", f"{money(rev['p10'])} – {money(rev['p90'])}")
        m3.metric("Chance of a $100M+ gross", pct(result["p_over_100m"]))
        m4.metric(f"Chance of missing {times(be)} budget", pct(result["p_below_breakeven"]))

    # Range chart on a log axis, in $M.
    lo_m, med_m, hi_m = rev["p10"] / 1e6, rev["median"] / 1e6, rev["p90"] / 1e6
    budget_m_val, be_line = budget / 1e6, budget * be / 1e6
    domain = [10 ** math.floor(math.log10(min(lo_m, budget_m_val) * 0.9)),
              10 ** math.ceil(math.log10(max(hi_m, be_line) * 1.1))]
    x_scale = alt.Scale(type="log", domain=domain)
    x_axis = alt.Axis(title="Worldwide revenue ($M, log scale)", format=",.0f", grid=True)
    # Every layer hides its y axis: mixing hidden and shown axes on the shared y scale breaks Vega.
    y_enc = alt.Y("y:Q", scale=alt.Scale(domain=[-1, 1.6]), axis=None)

    band = alt.Chart(pd.DataFrame({"lo": [lo_m], "hi": [hi_m], "y": [0]})).mark_rule(
        color=BLUE, strokeWidth=10, strokeCap="round").encode(
        x=alt.X("lo:Q", scale=x_scale, axis=x_axis), x2="hi:Q",
        y=y_enc)
    median = alt.Chart(pd.DataFrame({"m": [med_m], "y": [0]})).mark_point(
        shape="diamond", size=110, filled=True, color=INK, opacity=1).encode(
        x=alt.X("m:Q", scale=x_scale), y=y_enc,
        tooltip=[alt.Tooltip("m:Q", title="Median ($M)", format=",.1f")])
    refs = pd.DataFrame({"x": [budget_m_val, be_line], "label": ["Budget", f"Break-even ({times(be)})"]})
    rules = alt.Chart(refs).mark_rule(color=INK_SOFT, strokeDash=[4, 3], strokeWidth=1.5).encode(
        x=alt.X("x:Q", scale=x_scale))
    labels = alt.Chart(refs.assign(y=1.05)).mark_text(
        align="left", dx=5, fontSize=11, color=INK_SOFT).encode(
        x=alt.X("x:Q", scale=x_scale), y=y_enc, text="label:N")
    chart((rules + labels + band + median).properties(height=110))

    st.caption(
        f"The bar spans the middle 80% of 10,000 simulated outcomes; the diamond is the median "
        f"({times(result['multiple']['median'])} its budget). In those simulations this film earned less than "
        f"{times(be)} its budget {pct(result['p_below_breakeven'])} of the time.")

# --- Recent forecasts ------------------------------------------------------
st.subheader("Recent forecasts")
rows = get("/forecast/history", limit=10)
if not rows:
    st.caption("No forecasts saved yet.")
else:
    table(pd.DataFrame([{
        "When (UTC)": datetime.fromisoformat(r["created_at"]).strftime("%Y-%m-%d %H:%M"),
        "Title": r["title"] or "—",
        "Budget": money(r["input"]["budget"]),
        "Genres": ", ".join(r["input"]["genres"]),
        "Month": MONTHS[r["input"]["release_month"] - 1][:3],
        "Median revenue": money(r["revenue_median"]),
        "80% range": f"{money(r['revenue_p10'])} – {money(r['revenue_p90'])}",
        "Below break-even": f"{pct(r['p_below_breakeven'])} (at {times(r['breakeven'])})",
    } for r in rows]))
    st.caption("Saved in SQLite · survives a server restart.")
