"""Shared page chrome: top bar, notices, plain tables, quiet charts."""

import html

import requests
import streamlit as st

from api_client import API_URL

CSS = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 3.2rem; padding-bottom: 3rem; }
header[data-testid="stHeader"] { border-bottom: 1px solid #d6d6d6; }
.mp-topbar { display: flex; align-items: center; justify-content: space-between; gap: 20px;
             min-height: 64px; border-bottom: 1px solid #d6d6d6; margin-bottom: 18px; }
.mp-topbar h1 { font-size: 22px; font-weight: 600; margin: 0; padding: 0; }
.mp-topbar-right { display: flex; gap: 22px; font-size: 12px; color: #606060; }
.mp-topbar-right a { color: #222; text-decoration: underline; }
.mp-offline { color: #9b2020; }
.mp-lead { font-size: 13px; line-height: 1.6; color: #606060; margin: -4px 0 8px; }
.mp-notice { border-left: 3px solid #777; background: #f5f5f5; padding: 11px 14px; margin: 6px 0 12px;
             font-size: 12px; line-height: 1.6; color: #222; }
[data-testid="stCaptionContainer"] { color: #606060; font-size: 12px; }
h2 { padding-top: 0.6rem !important; }
/* buttons: plain grey */
[data-testid^="stBaseButton"] { background: #f6f6f6 !important; color: #222 !important;
    border: 1px solid #aaa !important; font-size: 12px !important; min-height: 36px; box-shadow: none !important; }
[data-testid^="stBaseButton"]:hover { background: #e9e9e9 !important; }
[data-testid^="stBaseButton"] p { font-size: 12px !important; }
/* inputs and chips */
[data-testid="stMultiSelectTagsContainer"] [data-tag] { background: #ececec !important; color: #222 !important;
    border: 1px solid #cfcfcf; }
[data-testid="stMultiSelectTagsContainer"] [data-tag] * { color: #222 !important; fill: #222 !important; }
[data-testid="stWidgetLabel"] p { font-size: 12px; color: #606060; }
/* metrics */
[data-testid="stMetricLabel"] p { font-size: 12px; color: #606060; }
/* tables: plain rows */
[data-testid="stTable"] table { font-size: 13px; }
[data-testid="stTable"] th { background: #f5f5f5; font-size: 12px; font-weight: 600; color: #222; }
[data-testid="stTable"] td { font-variant-numeric: tabular-nums; }
/* expanders */
[data-testid="stExpander"] details { border-color: #d6d6d6; }
[data-testid="stExpander"] summary p { font-size: 13px; font-weight: 600; }
/* step rows: columns separated by thin vertical lines */
[class*="st-key-steps"] [data-testid="stColumn"] + [data-testid="stColumn"] { border-left: 1px solid #d6d6d6; padding-left: 22px; }
</style>
"""


def page(title, lead=None):
    """Top bar (title left; API status and docs link right) plus an optional one-line description."""
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        ok = requests.get(f"{API_URL}/health", timeout=3).json().get("model_ready", False)
        status = "API online" if ok else '<span class="mp-offline">Model not built</span>'
    except requests.RequestException:
        status = '<span class="mp-offline">API offline</span>'
    st.markdown(
        f'<div class="mp-topbar"><h1>{html.escape(title)}</h1><div class="mp-topbar-right">'
        f'<span>{status}</span><a href="{API_URL}/docs" target="_blank" rel="noopener">API docs</a></div></div>',
        unsafe_allow_html=True)
    if lead:
        st.markdown(f'<p class="mp-lead">{lead}</p>', unsafe_allow_html=True)


def note(text):
    """Grey left-bar notice. `text` may contain <b> tags."""
    st.markdown(f'<div class="mp-notice">{text}</div>', unsafe_allow_html=True)


def table(df):
    st.table(df, hide_index=True, border="horizontal")


def chart(c):
    """Quiet chart styling (Arial, grey axes, faint grid) and full width."""
    c = (c.configure(font="Arial")
          .configure_axis(labelColor="#606060", titleColor="#606060", gridColor="#eeeeee", domainColor="#d6d6d6",
                          tickColor="#d6d6d6", labelFontSize=11, titleFontSize=12, titleFontWeight="normal")
          .configure_legend(labelColor="#222222", labelFontSize=12, titleFontSize=12)
          .configure_view(stroke=None))
    st.altair_chart(c, theme=None, width="stretch")
