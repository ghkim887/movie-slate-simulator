"""Model Check page: how accurate is the revenue model? (owner: Thanatorn Onraksa)"""

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")


def get(path, **params):
    """Call our FastAPI server. Shows a friendly error and stops the page if it fails."""
    try:
        resp = requests.get(f"{API_URL}{path}", params=params, timeout=30)
    except requests.ConnectionError:
        st.error(f"Can't reach the API at {API_URL}. Start it with: uvicorn api.main:app --reload")
        st.stop()
    if resp.status_code != 200:
        st.error(f"API error {resp.status_code}: {resp.json().get('detail', resp.text)}")
        st.stop()
    return resp.json()


st.title("🔍 Model Check")
st.write(
    "The model learned from films released **1980–2010** and is tested on "
    "**2011–2016** films it never saw. This shows how well it would have "
    "predicted the future."
)

# --- 1. Headline numbers -------------------------------------------------
summary = get("/model-check/summary")
model, base = summary["model"], summary["baseline"]
st.subheader(f"Single films ({summary['films']} test films)")
c1, c2, c3 = st.columns(3)
c1.metric("Typical miss (median error)", f"{model['median_pct_error']:.0%}",
          f"{(model['median_pct_error'] - base['median_pct_error']) * 100:+.1f} pts vs budget-only",
          delta_color="inverse")
c2.metric("Within 50% of real revenue", f"{model['share_within_50pct']:.0%}",
          f"{(model['share_within_50pct'] - base['share_within_50pct']) * 100:+.1f} pts vs budget-only")
c3.metric("R² (log revenue)", f"{model['r2_log']:.2f}",
          f"{model['r2_log'] - base['r2_log']:+.2f} vs budget-only")
st.caption("The budget-only baseline predicts revenue from budget alone. "
           "Beating it shows genre, studio, sequel and release month add information.")

# --- 2. Predicted vs real scatter ---------------------------------------
st.subheader("Predicted vs real revenue")
year = st.selectbox("Release year", ["All", 2011, 2012, 2013, 2014, 2015, 2016])
rows = get("/model-check/predictions", **({} if year == "All" else {"year": year}))
df = pd.DataFrame(rows)
df["Real ($M)"] = df.actual_revenue / 1e6
df["Predicted ($M)"] = df.predicted_revenue / 1e6
df["Budget ($M)"] = df.budget / 1e6

points = alt.Chart(df).mark_circle(size=40, opacity=0.5).encode(
    x=alt.X("Predicted ($M):Q", scale=alt.Scale(type="log")),
    y=alt.Y("Real ($M):Q", scale=alt.Scale(type="log")),
    tooltip=["title", "year", alt.Tooltip("Budget ($M):Q", format=",.0f"),
             alt.Tooltip("Predicted ($M):Q", format=",.0f"), alt.Tooltip("Real ($M):Q", format=",.0f")],
)
lo, hi = df[["Real ($M)", "Predicted ($M)"]].min().min(), df[["Real ($M)", "Predicted ($M)"]].max().max()
perfect = alt.Chart(pd.DataFrame({"Predicted ($M)": [lo, hi], "Real ($M)": [lo, hi]})).mark_line(
    color="gray", strokeDash=[4, 4]).encode(x="Predicted ($M):Q", y="Real ($M):Q")
st.altair_chart(points + perfect, use_container_width=True)
st.caption("Dots on the dashed line were predicted perfectly. Dots above it earned more than "
           "predicted; dots below earned less. Hover a dot to see the film.")

# --- 3. Slate error ----------------------------------------------------
st.subheader("Does a slate make the total easier to predict?")
sizes = st.multiselect("Slate sizes to test", [1, 2, 5, 10, 15, 20, 30, 40, 50], default=[1, 5, 10, 20, 40])
trials = st.slider("Random slates per size", 100, 2000, 500, step=100)
if sizes:
    slate = pd.DataFrame(get("/model-check/slate-error", sizes=",".join(map(str, sizes)), trials=trials))
    slate["Median error (%)"] = slate.median_pct_error * 100
    line = alt.Chart(slate).mark_line(point=True).encode(
        x=alt.X("slate_size:Q", title="Films in slate"),
        y=alt.Y("Median error (%):Q", title="Median error on total revenue (%)"),
        tooltip=["slate_size", alt.Tooltip("Median error (%):Q", format=".0f")],
    )
    st.altair_chart(line, use_container_width=True)
    first, last = slate.iloc[0], slate.iloc[-1]
    st.write(
        f"With {int(first.slate_size)} film(s), the total is typically off by "
        f"**{first.median_pct_error:.0%}**. With {int(last.slate_size)} films it's off by "
        f"**{last.median_pct_error:.0%}**. Over- and under-predictions cancel out "
        "(film-specific risk). The curve flattens instead of reaching zero because some "
        "error hits every film at once (market-wide risk)."
    )

# --- 4. Limitations -----------------------------------------------------
with st.expander("Limitations"):
    st.markdown(
        "- **Survivorship bias:** TMDB leans toward well-known films. Flops and films with "
        "missing revenue are dropped, so real-world errors are probably larger.\n"
        "- **Box office only:** revenue is worldwide box office, not streaming or home video, "
        "and isn't adjusted for inflation.\n"
        "- **Correction factor:** predictions are scaled up by a factor learned from training "
        "films, because a log-scale model on its own under-predicts totals.\n"
        "- **2011–2016 only:** a different period (for example 2020's pandemic) could look very different."
    )
