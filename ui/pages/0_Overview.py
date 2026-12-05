"""Overview page: what the app does and the headline results."""

import requests
import streamlit as st

from api_client import API_URL
from layout import note, page

page("Movie Slate Investment Simulator",
     "One film is a gamble. Studios and investors often fund a <b>slate</b> of several films instead. "
     "This app forecasts each film's revenue as an honest range, then shows how the risk of the whole "
     "investment changes when films are pooled together.")

st.subheader("What we found on 2011–2016 films the model never saw")
try:
    summary = requests.get(f"{API_URL}/model-check/summary", timeout=10).json()
    ranking = requests.get(f"{API_URL}/model-check/risk-ranking", timeout=10).json()
    one, big = ranking[0], ranking[-1]
    with st.container(key="steps-findings"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Budget explains revenue size", f"R² {summary['baseline']['r2_log']:.2f}")
        c1.caption(f"The full model reaches only {summary['model']['r2_log']:.2f}.")
        c2.metric("…but not whether a film pays off", f"AUC {one['budget_only']['auc']:.2f} → {one['model']['auc']:.2f}")
        c2.caption("Ranking films by risk of missing 2.5× budget: budget alone is near a coin flip (0.5).")
        c3.metric(f"Clear in a {big['slate_size']}-film slate",
                  f"{100 * big['model']['safest_quarter_fail']:.0f}% vs {100 * big['model']['riskiest_quarter_fail']:.0f}%")
        c3.caption("Actual fail rate of the slates the model rated safest vs riskiest.")
except (requests.RequestException, KeyError, ValueError, IndexError):
    note("Results appear here once the API is running and <b>python -m model_check.build</b> has been run.")

st.subheader("Pages")
with st.container(key="steps-pages"):
    cols = st.columns(4)
    for col, (name, text) in zip(cols, [
        ("Film Forecast", "One film's revenue range and its chance of missing break-even."),
        ("Slate Builder", "Combine films and simulate the whole investment 10,000 times."),
        ("Strategy Backtest", "How real historical slates of a given kind performed. No model."),
        ("Model Check", "How the model's ranges and risk estimates held up on unseen films."),
    ]):
        col.markdown(f"**{name}**")
        col.caption(text)

st.caption("Data: TMDB 5000 Movie Dataset, 2,937 released films from 1980 to 2016 with a budget of at least $1M. "
           "Revenue is worldwide box office, not profit, and is not adjusted for inflation.")
