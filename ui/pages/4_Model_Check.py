"""Model Check page: how well did the app's model hold up on films it never saw? (owner: Thanatorn Onraksa)"""

import altair as alt
import pandas as pd
import streamlit as st

from api_client import AQUA, BLUE, INK_SOFT, ORANGE, get, pct
from layout import chart, page, table

GREY = "#777777"
page("Model Check", "The model learned from films released <b>1980–2010</b> and is tested on "
                    "<b>2011–2016</b> films it never saw.")

# --- 1. Revenue size ----------------------------------------------------
st.subheader("1. Revenue size: budget does most of the work")
summary = get("/model-check/summary")
labels = {"model": "Full model", "baseline": "Budget only", "no_info": "No information (average film)"}
table(pd.DataFrame([
    {"Predictor": label,
     "R² (log revenue)": f"{summary[key]['r2_log']:.2f}",
     "Typical miss (median error)": pct(summary[key]["median_pct_error"]),
     "Within 50% of real revenue": pct(summary[key]["share_within_50pct"])}
    for key, label in labels.items()
]))
st.caption(f"{summary['films']} test films. The extra features (genre, month, studio, sequel...) add little to "
           "predicting how much a film earns: budget alone explains almost as much.")

# --- 2. Investment risk (headline) --------------------------------------
st.subheader("2. Investment risk: the model sees what budget can't")
ranking = get("/model-check/risk-ranking")
sizes_x = alt.X("slate_size:Q", title="Films in the slate (log scale)",
                scale=alt.Scale(type="log"), axis=alt.Axis(values=[r["slate_size"] for r in ranking]))

auc = pd.DataFrame([{"slate_size": r["slate_size"], "Predictor": name, "AUC": r[key]["auc"]}
                    for r in ranking for key, name in [("model", "Full model"), ("budget_only", "Budget only")]])
quarters = pd.DataFrame([{"slate_size": str(r["slate_size"]), "Group": group, "Fail rate": r["model"][key]}
                         for r in ranking for key, group in [("safest_quarter_fail", "Rated safest 25%"),
                                                             ("riskiest_quarter_fail", "Rated riskiest 25%")]])

with st.container(key="steps-risk"):
    left, right = st.columns(2)
    with left:
        lines = alt.Chart(auc).mark_line(point=True).encode(
            x=sizes_x,
            y=alt.Y("AUC:Q", title="Ability to rank slates by risk (AUC)", scale=alt.Scale(domain=[0.4, 0.8])),
            color=alt.Color("Predictor:N", scale=alt.Scale(domain=["Full model", "Budget only"], range=[BLUE, GREY]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["slate_size", "Predictor", alt.Tooltip("AUC:Q", format=".2f")])
        coin = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color=INK_SOFT, strokeDash=[4, 4]).encode(y="y:Q")
        coin_label = alt.Chart(pd.DataFrame({"x": [ranking[-1]["slate_size"]], "y": [0.5]})).mark_text(
            text="coin flip", align="right", dy=-8, fontSize=11, color=INK_SOFT).encode(x=alt.X("x:Q", scale=alt.Scale(type="log")), y="y:Q")
        chart((lines + coin + coin_label).properties(height=260))
    with right:
        bars = alt.Chart(quarters).mark_bar().encode(
            x=alt.X("slate_size:N", title="Films in the slate", sort=[str(r["slate_size"]) for r in ranking],
                    axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Group:N", sort=["Rated safest 25%", "Rated riskiest 25%"]),
            y=alt.Y("Fail rate:Q", title="Slates that actually missed 2.5×", axis=alt.Axis(format="%")),
            color=alt.Color("Group:N", sort=["Rated safest 25%", "Rated riskiest 25%"],
                            scale=alt.Scale(domain=["Rated safest 25%", "Rated riskiest 25%"], range=[AQUA, ORANGE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["slate_size", "Group", alt.Tooltip("Fail rate:Q", format=".1%")])
        chart(bars.properties(height=260))

last = ranking[-1]
budget_auc = sum(r["budget_only"]["auc"] for r in ranking) / len(ranking)
st.markdown(
    f"Budget alone can't tell good investments from bad ones (AUC ≈ {budget_auc:.2f}, about a coin flip). "
    f"The model can, and the signal sharpens as films are pooled. At {last['slate_size']} films, the slates it "
    f"rated safest actually failed **{pct(last['model']['safest_quarter_fail'])}** of the time, against "
    f"**{pct(last['model']['riskiest_quarter_fail'])}** for the ones it rated riskiest.")
with st.expander("Risk-ranking data"):
    table(pd.DataFrame([
        {"Slate size": r["slate_size"], "Actually missed 2.5×": pct(r["actual_fail_rate"]),
         "AUC (model)": f"{r['model']['auc']:.2f}", "AUC (budget only)": f"{r['budget_only']['auc']:.2f}",
         "Safest 25% missed": pct(r["model"]["safest_quarter_fail"]),
         "Riskiest 25% missed": pct(r["model"]["riskiest_quarter_fail"])}
        for r in ranking]))
st.caption("Slates are real test films: half drawn at random, half one genre within one budget band (how an "
           "investor would pick). Each slate is simulated exactly like the Slate Builder does.")

# --- 3. Pooling error ---------------------------------------------------
st.subheader("3. Pooling films shrinks the error, but not to zero")
sizes = st.multiselect("Slate sizes to test", [1, 2, 5, 10, 15, 20, 30, 40, 50], default=[1, 5, 10, 20, 40])
if sizes:
    rows = get("/model-check/slate-error", sizes=",".join(map(str, sorted(sizes))))
    names = {"model": "Full model", "budget_only": "Budget only", "no_info": "No information"}
    err = pd.DataFrame([{"slate_size": r["slate_size"], "Predictor": label, "Error": r[key]}
                        for r in rows for key, label in names.items()])
    curve = alt.Chart(err).mark_line(point=True).encode(
        x=alt.X("slate_size:Q", title="Films in the slate (log scale)", scale=alt.Scale(type="log"),
                axis=alt.Axis(values=sorted(sizes))),
        y=alt.Y("Error:Q", title="Median error on total revenue", axis=alt.Axis(format="%")),
        color=alt.Color("Predictor:N", scale=alt.Scale(domain=list(names.values()), range=[BLUE, GREY, ORANGE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["slate_size", "Predictor", alt.Tooltip("Error:Q", format=".0%")])
    chart(curve.properties(height=280))
st.caption("Over- and under-predictions cancel out as films are added (film-specific risk). The curves flatten "
           "instead of reaching zero because some error hits every film at once (market-wide risk).")

# --- 4. Coverage --------------------------------------------------------
st.subheader("4. Are the ranges honest?")
cov = get("/model-check/coverage")
table(pd.DataFrame([
    {"Slate size": r["slate_size"], "Actual result inside the 80% range": pct(r["coverage_80"]),
     "Predicted chance of missing 2.5×": pct(r["predicted_fail_rate"]),
     "Actually missed": pct(r["actual_fail_rate"]), "Median error": pct(r["median_abs_error"])}
    for r in cov]))
st.caption("For single films the 80% range holds about 80% of the time. For slates the ranges are wider than "
           "needed and the risk is overstated: the app errs on the side of caution.")

# --- 5. Market-wide risk ------------------------------------------------
st.subheader("5. Market-wide risk: some years every film beats the model")
years = pd.DataFrame(get("/model-check/year-effects"))
years["label"] = years.actual_over_predicted.map(lambda v: f"{v:.2f}×")
base = alt.Chart(years).encode(x=alt.X("year:O", title="Release year", axis=alt.Axis(labelAngle=0)))
year_bars = base.mark_bar(color=BLUE).encode(
    y=alt.Y("actual_over_predicted:Q", title="Actual ÷ predicted"),
    tooltip=["year", alt.Tooltip("actual_over_predicted:Q", format=".2f")])
year_text = base.mark_text(dy=12, color="white", fontSize=11, fontWeight="bold").encode(
    y="actual_over_predicted:Q", text="label:N")
par = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color=INK_SOFT, strokeDash=[4, 4]).encode(y="y:Q")
chart((year_bars + year_text + par).properties(height=240))
boom = years[years.actual_over_predicted >= 1.25]   # the clear boom years
if len(boom):
    st.caption(f"Films released in {boom.year.min()}–{boom.year.max()} earned "
               f"{(boom.actual_over_predicted.min() - 1) * 100:.0f}–{(boom.actual_over_predicted.max() - 1) * 100:.0f}% "
               "more than the model expected. That error hits every film in a slate at once, so diversifying across "
               "films cannot remove it.")

# --- 6. Film by film ----------------------------------------------------
st.subheader("6. Predicted vs real revenue, film by film")
year = st.selectbox("Release year", ["All", 2011, 2012, 2013, 2014, 2015, 2016])
df = pd.DataFrame(get("/model-check/predictions", **({} if year == "All" else {"year": year})))
df["Real ($M)"] = df.actual_revenue / 1e6
df["Predicted ($M)"] = df.raw_predicted_revenue / 1e6
df["Budget ($M)"] = df.budget / 1e6
points = alt.Chart(df).mark_circle(size=36, opacity=0.55, color=BLUE).encode(
    x=alt.X("Predicted ($M):Q", scale=alt.Scale(type="log")),
    y=alt.Y("Real ($M):Q", scale=alt.Scale(type="log")),
    tooltip=["title", "year", alt.Tooltip("Budget ($M):Q", format=",.0f"),
             alt.Tooltip("Predicted ($M):Q", format=",.0f"), alt.Tooltip("Real ($M):Q", format=",.0f")])
lo = df[["Real ($M)", "Predicted ($M)"]].min().min()
hi = df[["Real ($M)", "Predicted ($M)"]].max().max()
perfect = alt.Chart(pd.DataFrame({"Predicted ($M)": [lo, hi], "Real ($M)": [lo, hi]})).mark_line(
    color=INK_SOFT, strokeDash=[4, 4]).encode(x="Predicted ($M):Q", y="Real ($M):Q")
chart((points + perfect).properties(height=380))
st.caption("Dots on the dashed line were predicted perfectly; dots above it earned more than predicted. "
           "Hover a dot to see the film.")

# --- 7. Limitations -----------------------------------------------------
with st.expander("Limitations"):
    st.markdown(
        "- **Survivorship bias:** TMDB leans toward well-known films. Flops and films with missing revenue are "
        "dropped, so real-world errors are probably larger.\n"
        "- **Box office only:** revenue is worldwide box office, not profit, streaming or home video, and isn't "
        "adjusted for inflation.\n"
        "- **Correction factor:** a log-scale model on its own adds up too low, so slate *totals* (section 3) are "
        "scaled by a factor learned from training films. Single-film numbers use the raw predictions.\n"
        "- **One test period:** 2011–2016 only. A different period (for example the 2020 pandemic) could look "
        "very different.")
