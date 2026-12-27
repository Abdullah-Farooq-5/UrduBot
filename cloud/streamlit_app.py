"""Streamlit Community Cloud entry point for the browser-based UrduBot demo."""

import streamlit as st
from streamlit.components.v1 import iframe

SPACE = "https://doooodaaaahhhh-urdubot.static.hf.space/"

st.set_page_config(page_title="UrduBot · English and Urdu", page_icon="📖", layout="wide")
st.caption(
    "UrduBot V6 runs in your browser. If the embedded demo doesn't load, "
    f"[open it in a new tab]({SPACE})."
)
iframe(SPACE, height=920, scrolling=True)
