"""Streamlit entry point. Each teammate adds their page as a file in ui/pages/.

Run from the repo root (with the API already running):
    streamlit run ui/Home.py
"""

import streamlit as st

st.set_page_config(page_title="Movie Slate Simulator", page_icon="🎬")
st.title("🎬 Movie Slate Investment Simulator")
st.write(
    "One movie is a gamble. This app shows how much the risk drops when you "
    "invest in a slate of 10 or 20 films instead. Pick a page in the sidebar."
)
