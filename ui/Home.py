"""Streamlit entry point: page setup and top navigation. Each feature adds its page here.

Run from the repo root (with the API already running):
    streamlit run ui/Home.py
"""

import streamlit as st

st.set_page_config(page_title="Movie Slate Simulator", layout="wide", initial_sidebar_state="collapsed")
st.navigation([
    st.Page("pages/0_Overview.py", title="Overview", default=True),
    st.Page("pages/1_Film_Forecast.py", title="Film Forecast"),
    st.Page("pages/2_Slate_Builder.py", title="Slate Builder"),
    st.Page("pages/3_Strategy_Backtest.py", title="Strategy Backtest"),
    st.Page("pages/4_Model_Check.py", title="Model Check"),
], position="top").run()
