"""Discover (home page): describe a book you're in the mood for, get matches."""

import streamlit as st

from src.recommender import load_embeddings, recommend_by_text
from src.ui import book_grid, more_like_this_button


st.markdown(
    '<div class="hero">'
    '<div class="eyebrow">Shelf Life · AI book recommender</div>'
    "<h1>Find your next favorite book</h1>"
    "<p>Describe the book you're in the mood for. An AI language model reads your words, "
    "understands what they mean, and finds the closest matches among 10,000 popular books.</p>"
    "</div>",
    unsafe_allow_html=True,
)

# Make sure the model and book embeddings are ready before the first search.
load_embeddings()

EXAMPLES = [
    "a cozy mystery set in a small English village",
    "epic fantasy with dragons and political intrigue",
    "a heartbreaking story about friendship and growing up",
    "hard science fiction about surviving on another planet",
]

# Clicking an example fills the search box. We set the box's value through
# session_state *before* the text input is drawn, which Streamlit allows.
if "pending_query" in st.session_state:
    st.session_state["query"] = st.session_state.pop("pending_query")

with st.form("search"):
    query = st.text_input(
        "Describe the book you're in the mood for",
        key="query",
        placeholder="e.g. " + EXAMPLES[0],
    )
    count = st.select_slider("How many recommendations?", options=[8, 12, 16, 20], value=12)
    st.form_submit_button("Find books ✨")

st.caption("Or try one of these:")
example_cols = st.columns(len(EXAMPLES))
for col, example in zip(example_cols, EXAMPLES):
    if col.button(example, key=f"ex-{example}", width="stretch"):
        st.session_state["pending_query"] = example
        st.rerun()

query = st.session_state.get("query", "").strip()
if query:
    with st.spinner("Reading between the lines..."):
        results = recommend_by_text(query, k=count)
    st.markdown(f"### Books for “{query}”")
    st.caption("Match % is the cosine similarity between your description and each book's embedding.")
    book_grid(results, extra=more_like_this_button)
else:
    st.info("Type a description above, or pick an example, to get recommendations.")
