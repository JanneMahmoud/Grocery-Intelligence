"""
Grocery Intelligence - Streamlit app entry point.

Run from the project folder:
    streamlit run app/app.py

This file only sets up the page, the theme and the navigation.
Each page lives in app/views/.
"""

import sys
from pathlib import Path

import streamlit as st

# Make "import utils" work however the app is started
sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils  # noqa: E402

st.set_page_config(
    page_title="Grocery Intelligence",
    page_icon=str(utils.ASSETS_DIR / "logo.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
)
utils.load_css()

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/big_data.py", title="Big Data Analysis", icon=":material/bar_chart:"),
    st.Page("views/machine_learning.py", title="Machine Learning", icon=":material/psychology:"),
    st.Page("views/predictions.py", title="Predictions & Recommendations", icon=":material/lightbulb:"),
    st.Page("views/what_if.py", title="What-if Predictor", icon=":material/tune:"),
    st.Page("views/about.py", title="About", icon=":material/info:"),
]

# position="hidden": we draw our own branded menu in the sidebar
navigation = st.navigation(pages, position="hidden")
utils.sidebar(pages, current=navigation)
navigation.run()
