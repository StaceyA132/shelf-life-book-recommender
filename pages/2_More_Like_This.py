"""More Like This: pick a book you loved, get the 10 most similar books."""

import html

import streamlit as st

from src.recommender import load_books, recommend_by_book, shared_tags
from src.ui import (
    book_card_html, chips_html, cover_html, go_to_book, meta_html, split_title,
)


st.markdown('<h1 class="page-title">More like this</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-sub">Pick a book you loved. We compare its embedding with every other '
    "book's and show the closest ones.</p>",
    unsafe_allow_html=True,
)

books = load_books()
# Sort the dropdown by popularity so well-known books come first.
options = books.sort_values("ratings_count", ascending=False)["id"].tolist()
titles = dict(zip(books["id"], books["title"] + " · " + books["authors"]))

# "Surprise me" and the "More like this" buttons send a book here.
if "pending_book_id" in st.session_state:
    st.session_state["picked_book"] = st.session_state.pop("pending_book_id")

book_id = st.selectbox(
    "Search for a book you loved",
    options,
    format_func=lambda i: titles[i],
    key="picked_book",
    help="Start typing a title or author to search.",
)

book = books[books["id"] == book_id].iloc[0]
title, series = split_title(book["title"])
series_html = f'<div class="card-series">{html.escape(series)}</div>' if series else ""
st.markdown(
    '<div class="featured">'
    f'<div class="cover-wrap">{cover_html(book)}</div>'
    "<div>"
    f"<h2>{html.escape(title)}</h2>{series_html}"
    f'<div class="card-author">by {html.escape(book["authors"])}</div>'
    f"{meta_html(book)}"
    f'{chips_html(book["tag_list"])}'
    "</div></div>",
    unsafe_allow_html=True,
)

st.markdown("### The 10 most similar books")
results = recommend_by_book(book_id, k=10)

COLUMNS = 4
for start in range(0, len(results), COLUMNS):
    cols = st.columns(COLUMNS, gap="medium")
    for col, (_, match) in zip(cols, results.iloc[start:start + COLUMNS].iterrows()):
        with col:
            st.markdown(book_card_html(match, match["score"]), unsafe_allow_html=True)
            with st.expander("Why this match?"):
                common = shared_tags(book, match)
                if common:
                    st.markdown(
                        f"Both books share {len(common)} tag{'s' if len(common) > 1 else ''}:"
                        + chips_html(common, highlight=common),
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown("No tags in common: the model matched them on title and author meaning.")
                st.caption(f"Cosine similarity: {match['score']:.3f}")
            if st.button("More like this →", key=f"mlt-{match['id']}", width="stretch"):
                go_to_book(match["id"])
