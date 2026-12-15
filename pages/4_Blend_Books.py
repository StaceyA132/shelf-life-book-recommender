"""Blend Books: pick two books, slide between them, find books in the middle."""

import html

import streamlit as st

from src.recommender import load_books, recommend_by_blend
from src.ui import book_grid, cover_html, more_like_this_button, split_title

st.markdown('<h1 class="page-title">Blend two books</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-sub">Loved two very different books? Pick them both, then slide the mixer. '
    "We look for books that are close in meaning to <b>both</b>, leaning toward whichever side "
    "you choose.</p>",
    unsafe_allow_html=True,
)

books = load_books()
options = books.sort_values("ratings_count", ascending=False)["id"].tolist()
titles = dict(zip(books["id"], books["title"] + " · " + books["authors"]))

# Defaults: The Hunger Games + Pride and Prejudice (a surprisingly fun mix).
DEFAULT_A, DEFAULT_B = 1, 10

pick_a, pick_b = st.columns(2, gap="large")
book_a_id = pick_a.selectbox("Book A", options, index=options.index(DEFAULT_A),
                             format_func=lambda i: titles[i], key="blend_a")
book_b_id = pick_b.selectbox("Book B", options, index=options.index(DEFAULT_B),
                             format_func=lambda i: titles[i], key="blend_b")
book_a = books[books["id"] == book_a_id].iloc[0]
book_b = books[books["id"] == book_b_id].iloc[0]


def mini_card(book, side: str) -> str:
    title, _ = split_title(book["title"])
    return (
        f'<div class="blend-pick blend-{side.lower()}">'
        f'<div class="cover-wrap">{cover_html(book)}</div>'
        f'<div><div class="blend-side">Book {side}</div>'
        f'<div class="card-title">{html.escape(title)}</div>'
        f'<div class="card-author">{html.escape(book["authors"])}</div></div>'
        "</div>"
    )


left, middle, right = st.columns([1.2, 1.6, 1.2], gap="medium", vertical_alignment="center")
left.markdown(mini_card(book_a, "A"), unsafe_allow_html=True)
right.markdown(mini_card(book_b, "B"), unsafe_allow_html=True)
with middle:
    percent_b = st.slider(
        "Mix", 0, 100, 50, step=10, format="%d%%",
        help="0% = all Book A, 100% = all Book B, 50% = an even blend.",
    )
    st.markdown(
        f'<div class="mix-labels"><span>{100 - percent_b}% A</span><span>{percent_b}% B</span></div>',
        unsafe_allow_html=True,
    )
    skip_series = st.checkbox("Skip books from the same author or series", value=True)

if book_a_id == book_b_id:
    st.warning("Pick two different books to blend.")
    st.stop()

results = recommend_by_blend(book_a_id, book_b_id, mix=percent_b / 100, k=12,
                             skip_same_series=skip_series)


def lean_bar(book, key: str) -> None:
    """A little tug-of-war bar: how close this result is to Book A vs Book B."""
    a, b = max(book["score_a"], 0), max(book["score_b"], 0)
    share_a = a / (a + b) if a + b else 0.5
    st.markdown(
        '<div class="lean">'
        f'<div class="lean-bar"><div class="lean-a" style="width:{share_a:.0%}"></div></div>'
        f'<div class="lean-text"><span>A {a:.0%}</span><span>B {b:.0%}</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    more_like_this_button(book, key)


st.markdown(f"### Your blend: {100 - percent_b}% A + {percent_b}% B")
st.caption(
    "The badge is the blend score. Under each card, the bar shows how similar the book is to "
    "Book A (amber) versus Book B (violet)."
)
book_grid(results, extra=lean_bar)

with st.expander("🧠 How does blending work?"):
    st.markdown(
        "Every book has an embedding, so for each book we know its cosine similarity to Book A "
        "and to Book B. We combine the two with a **weighted harmonic mean**:\n\n"
        "`score = 1 / ((1 − mix) / similarity_to_A + mix / similarity_to_B)`\n\n"
        "A plain average would happily recommend Book A's sequels (very close to A, far from B). "
        "The harmonic mean stays low unless a book is reasonably close to **both**, which is "
        "what makes a real blend. The slider sets `mix`, from 0 (all A) to 1 (all B)."
    )
