"""Slate Builder page: combine films and simulate the whole investment."""

import altair as alt
import pandas as pd
import streamlit as st

from api_client import BLUE, INK_SOFT, MONTHS, call, get, money, pct, post, times
from layout import chart, note, page, table

page("Slate Builder", "Fund several films at once and simulate the whole investment many times. Each simulation "
                      "draws every film's revenue from its own range, plus one market-wide shock shared by all.")

MAX_FILMS = 30
opts = get("/options")
be_opts = opts["breakeven"]


def film(title, budget, genres, month, runtime, **flags):
    return {"title": title, "budget": budget, "genres": genres, "release_month": month, "runtime": runtime,
            "is_sequel": flags.get("is_sequel", False), "based_on_book": flags.get("based_on_book", False),
            "major_studio": flags.get("major_studio", False), "english": flags.get("english", True)}


PRESETS = {
    "1 horror film ($5M)": [film("Horror 1", 5e6, ["Horror", "Thriller"], 10, 95)],
    "10 low-budget horror": [film(f"Horror {i + 1}", 5e6, ["Horror", "Thriller"], m, 95)
                             for i, m in enumerate([1, 2, 3, 4, 6, 8, 9, 10, 10, 11])],
    "10 mid-budget dramas": [film(f"Drama {i + 1}", 25e6, ["Drama"], m, 120)
                             for i, m in enumerate([1, 2, 3, 4, 5, 9, 10, 10, 11, 12])],
    "5 action sequels": [film(f"Action sequel {i + 1}", 150e6, ["Action", "Adventure"], m, 130,
                              is_sequel=True, major_studio=True) for i, m in enumerate([5, 6, 7, 11, 12])],
    "Mixed 10": ([film("Tentpole action", 150e6, ["Action", "Adventure"], 7, 130, is_sequel=True, major_studio=True),
                  film("Family animation", 150e6, ["Animation", "Family"], 6, 95, major_studio=True)]
                 + [film(f"Horror {i + 1}", 5e6, ["Horror"], m, 92) for i, m in enumerate([1, 4, 8, 10])]
                 + [film(f"Comedy {i + 1}", 25e6, ["Comedy"], m, 100, major_studio=True)
                    for i, m in enumerate([2, 5, 8, 11])]),
}

if "slate" not in st.session_state:
    st.session_state.slate = [dict(f) for f in PRESETS["10 low-budget horror"]]

# ---------------- top row: presets · simulation settings · run ----------------------------------
with st.container(key="steps-slate"):
    c1, c2, c3 = st.columns([1.3, 1.2, 0.8])
    with c1:
        st.markdown("**Start from a preset**")
        preset = st.selectbox("Preset", list(PRESETS), index=1, label_visibility="collapsed")
        if st.button("Load preset", width="stretch"):
            st.session_state.slate = [dict(f) for f in PRESETS[preset]]
            st.session_state.pop("sim", None)
        st.caption("Loading a preset replaces the current slate.")
    with c2:
        st.markdown("**Simulation settings**")
        breakeven = st.slider("Break-even multiple", be_opts["min"], be_opts["max"], be_opts["default"], 0.1,
                              help="Total revenue ÷ total budget needed to break even. 2.5× is a common rule of thumb.")
        include_shock = st.checkbox("Include market-wide shock", value=True,
                                    help="Some years every film beats (or misses) expectations together. "
                                         "Diversifying across films cannot remove this part of the risk.")
    with c3:
        st.markdown("**Run**")
        n_sims = st.select_slider("Simulations", options=[2_000, 10_000, 50_000], value=10_000)
        run = st.button("Run simulation", width="stretch")
        st.caption("Repeat a run to see a cache hit.")

with st.expander("Add a film"):
    with st.form("add_film", clear_on_submit=True, border=False):
        a, b, c = st.columns(3)
        title = a.text_input("Title", f"Film {len(st.session_state.slate) + 1}", max_chars=100)
        budget_m = a.number_input("Budget ($M)", 1.0, 400.0, 20.0, 1.0)
        genres = b.multiselect("Genres (up to 3)", opts["genres"], default=["Comedy"], max_selections=3)
        month = b.selectbox("Release month", list(range(1, 13)), index=5, format_func=lambda m: MONTHS[m - 1])
        runtime = c.slider("Runtime (minutes)", 60, 240, 105)
        g1, g2, g3, g4, g5 = st.columns([1, 1.4, 1, 1.2, 1])
        flags = {"is_sequel": g1.checkbox("Sequel"), "based_on_book": g2.checkbox("Based on a book or comic"),
                 "major_studio": g3.checkbox("Major studio"), "english": g4.checkbox("English-language", value=True)}
        if g5.form_submit_button("Add to slate", width="stretch"):
            if not genres:
                st.warning("Pick at least one genre.")
            elif len(st.session_state.slate) >= MAX_FILMS:
                st.warning(f"A slate holds at most {MAX_FILMS} films.")
            else:
                st.session_state.slate.append(film(title, budget_m * 1e6, genres, month, runtime, **flags))
                st.session_state.pop("sim", None)

slate = st.session_state.slate
if not slate:
    note("The slate is empty. Load a preset or add a film.")
    st.stop()

if run or "sim" not in st.session_state:
    body, headers = call("POST", "/slates/simulate", json={
        "films": slate, "n_sims": n_sims, "breakeven": breakeven, "include_shock": include_shock, "seed": 0})
    st.session_state.sim = body
    st.session_state.sim_cache = headers.get("X-Cache", "?")

# ---------------- result -------------------------------------------------------------------------
sim = st.session_state.sim
mult = sim["multiple"]
cache = st.session_state.sim_cache
if cache == "HIT":
    note("<b>Cache HIT</b>: this result came from the API cache, so no simulation had to run.")
st.subheader(f"Your slate ({len(slate)} films · {money(sum(f['budget'] for f in slate))})")
with st.container(key="steps-sim"):
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Typical outcome (median)", times(mult["median"]), help="Total revenue ÷ total budget")
    m2.metric(f"Chance of missing {sim['breakeven']:g}×", pct(sim["p_below_breakeven"]))
    m3.metric("Bad case (10th percentile)", times(mult["p10"]), help="1 in 10 simulations did worse than this.")
    m4.metric("Chance revenue < budget", pct(sim["p_below_1x"]))

edges, counts = sim["histogram"]["edges"], sim["histogram"]["counts"]
total = sum(counts) or 1
hist = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "share": [c / total for c in counts]})
bars = alt.Chart(hist).mark_bar(color=BLUE).encode(
    x=alt.X("from:Q", title="Total revenue ÷ total budget"), x2="to:Q",
    y=alt.Y("share:Q", title="Share of simulations", axis=alt.Axis(format="%")), y2=alt.datum(0),
    tooltip=[alt.Tooltip("from:Q", title="From", format=".2f"), alt.Tooltip("to:Q", title="To", format=".2f"),
             alt.Tooltip("share:Q", title="Share", format=".1%")])
be_df = pd.DataFrame({"x": [sim["breakeven"]], "label": [f"break-even {sim['breakeven']:g}×"]})
be_rule = alt.Chart(be_df).mark_rule(color=INK_SOFT, strokeDash=[4, 4], strokeWidth=2).encode(x="x:Q")
be_text = alt.Chart(be_df).mark_text(align="left", dx=5, dy=-8, color=INK_SOFT, fontSize=12).encode(
    x="x:Q", y=alt.value(0), text="label:N")
chart((bars + be_rule + be_text).properties(height=260))
st.caption(f"{sim['n_sims']:,} simulations · bars left of the dashed line missed break-even · middle 98% of "
           f"outcomes shown · Cache {cache}")

table(pd.DataFrame([{
    "No.": i + 1, "Title": f["title"], "Budget": money(f["budget"]), "Genres": ", ".join(f["genres"]),
    "Month": MONTHS[f["release_month"] - 1][:3], "Runtime": f"{f['runtime']:.0f} min",
    "Sequel": "yes" if f["is_sequel"] else "", "Major studio": "yes" if f["major_studio"] else "",
} for i, f in enumerate(slate)]))

r1, r2, r3 = st.columns([3, 1, 1])
to_remove = r1.multiselect("Remove films", options=list(range(len(slate))),
                           format_func=lambda i: f"#{i + 1} {slate[i]['title']}", label_visibility="collapsed",
                           placeholder="Choose films to remove")
if r2.button("Remove selected", disabled=not to_remove, width="stretch"):
    st.session_state.slate = [f for i, f in enumerate(slate) if i not in to_remove]
    st.session_state.pop("sim", None)
    st.rerun()
if r3.button("Clear slate", width="stretch"):
    st.session_state.slate = []
    st.session_state.pop("sim", None)
    st.rerun()

with st.expander("Save or load a slate"):
    s1, s2 = st.columns(2)
    name = s1.text_input("Slate name", "My slate", max_chars=60)
    if s1.button("Save slate"):
        saved = post("/slates", {"name": name, "breakeven": be_opts["default"], "films": slate})
        s1.caption(f"Saved as slate #{saved['id']} in SQLite.")
    saved_slates = get("/slates")
    if saved_slates:
        pick = s2.selectbox("Saved slates", saved_slates,
                            format_func=lambda s: f"#{s['id']} {s['name']} ({s['n_films']} films)")
        if s2.button("Load slate"):
            st.session_state.slate = get(f"/slates/{pick['id']}")["films"]
            st.session_state.pop("sim", None)
            st.rerun()
    else:
        s2.caption("No saved slates yet.")

with st.expander("Histogram data"):
    table(hist.assign(share=hist.share.map(lambda s: f"{100 * s:.1f}%")).round(2))
