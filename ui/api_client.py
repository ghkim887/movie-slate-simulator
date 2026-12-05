"""Shared helpers for the Streamlit pages: call our FastAPI server and format numbers."""

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

# Chart colors for up to three series (color-blind-safe order) and neutral inks for reference lines.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_SOFT = "#191919", "#666666"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def _detail(resp):
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text
    if isinstance(detail, list):  # FastAPI validation errors: list of {loc, msg}
        return "; ".join(f"{'.'.join(str(p) for p in d.get('loc', [])[1:])}: {d.get('msg')}" for d in detail)
    return detail


def call(method, path, **kwargs):
    """Call the API. Shows a friendly error and stops the page if it fails. Returns (json, headers)."""
    try:
        resp = requests.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
    except requests.ConnectionError:
        st.error(f"Can't reach the API at {API_URL}. Start it with: uvicorn api.main:app --reload")
        st.stop()
    if resp.status_code >= 400:
        st.error(f"API error {resp.status_code}: {_detail(resp)}")
        st.stop()
    return resp.json(), resp.headers


def try_call(method, path, **kwargs):
    """Like call(), but a 4xx answer comes back as (None, headers, message) instead of stopping the page."""
    try:
        resp = requests.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
    except requests.ConnectionError:
        st.error(f"Can't reach the API at {API_URL}. Start it with: uvicorn api.main:app --reload")
        st.stop()
    if 400 <= resp.status_code < 500:
        return None, resp.headers, _detail(resp)
    if resp.status_code >= 500:
        st.error(f"API error {resp.status_code}: {_detail(resp)}")
        st.stop()
    return resp.json(), resp.headers, None


def get(path, **params):
    return call("GET", path, params=params)[0]


def post(path, payload):
    return call("POST", path, json=payload)[0]


def money(x):
    x = float(x)
    if abs(x) >= 1e9:
        return f"${x / 1e9:.2f}B"
    if abs(x) >= 1e8:
        return f"${x / 1e6:.0f}M"
    if abs(x) >= 1e6:
        return f"${x / 1e6:.1f}M"
    return f"${x / 1e3:.0f}K"


def times(x):
    return f"{float(x):.1f}×"


def pct(x):
    return f"{100 * float(x):.0f}%"
