"""
Shelf Life: an AI book recommender.
Run with:  streamlit run app.py

This file is the entry point. It sets up the theme and sidebar once, then
hands over to whichever page is open (the page files live in pages/).
"""

import streamlit as st

from src.ui import apply_theme, render_sidebar

st.set_page_config(page_title="Shelf Life", page_icon="📚", layout="wide")

pages = [
    st.Page("pages/1_Discover.py", title="Discover", icon="🔍", default=True),
    st.Page("pages/2_More_Like_This.py", title="More Like This", icon="📖"),
    st.Page("pages/3_Explore.py", title="Explore", icon="🗺️"),
    st.Page("pages/4_Blend_Books.py", title="Blend Books", icon="🧪"),
    st.Page("pages/5_How_It_Works.py", title="How It Works", icon="🧠"),
]
# We draw the page links ourselves (in render_sidebar) so the logo sits on top.
current_page = st.navigation(pages, position="hidden")

apply_theme()
render_sidebar(pages)
current_page.run()
