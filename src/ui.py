"""
ui.py: shared look-and-feel pieces used by every page:
the CSS loader, the sidebar, and the HTML book cards.
"""

import html
import random
import re
from pathlib import Path

import streamlit as st

from src.recommender import load_books

ROOT = Path(__file__).resolve().parent.parent
GITHUB_URL = "https://github.com/StaceyA132/shelf-life-book-recommender"
MORE_LIKE_THIS_PAGE = "pages/2_More_Like_This.py"


def apply_theme() -> None:
    """Load the custom CSS from assets/style.css (called once, in app.py)."""
    css = (ROOT / "assets" / "style.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar(pages) -> None:
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-logo">📚 Shelf<span>Life</span></div>'
            '<div class="sidebar-tagline">AI book recommendations</div>',
            unsafe_allow_html=True,
        )
        for page in pages:
            st.page_link(page)
        st.divider()
        if st.button("🎲 Surprise me", width="stretch"):
            books = load_books()
            # Pick from reasonably popular books so the surprise is a good one.
            pool = books[books["ratings_count"] > 20_000]["id"].tolist()
            go_to_book(random.choice(pool))
        st.link_button("⭐ View on GitHub", GITHUB_URL, width="stretch")


def go_to_book(book_id: int) -> None:
    """Open the More Like This page for a book."""
    # The More Like This page reads this key before drawing its select box.
    st.session_state["pending_book_id"] = int(book_id)
    st.switch_page(MORE_LIKE_THIS_PAGE)


# ---------- Formatting helpers ----------

def split_title(title: str):
    """'Dune (Dune Chronicles, #1)' -> ('Dune', 'Dune Chronicles, #1')."""
    match = re.match(r"^(.*?)\s*\(([^()]*#[^()]*)\)$", title)
    return (match.group(1), match.group(2)) if match else (title, "")


def format_year(year) -> str:
    if year is None or str(year) in ("<NA>", "nan"):
        return "Unknown year"
    year = int(year)
    return f"{-year} BC" if year < 0 else str(year)


def format_tag(tag: str) -> str:
    return tag.replace("-", " ")


def cover_html(book) -> str:
    """The cover image, or a styled placeholder when Goodreads has no cover."""
    url = str(book["image_url"])
    if url and "nophoto" not in url and url != "nan":
        return f'<img src="{html.escape(url)}" alt="Cover of {html.escape(book["title"])}" loading="lazy">'
    short_title, _ = split_title(book["title"])
    return f'<div class="cover-placeholder"><div class="glyph">📖</div>{html.escape(short_title)}</div>'


def chips_html(tags, highlight=()) -> str:
    chips = "".join(
        f'<span class="chip{" shared" if t in highlight else ""}">{html.escape(format_tag(t))}</span>'
        for t in tags
    )
    return f'<div class="chips">{chips}</div>'


def meta_html(book) -> str:
    return (
        f'<div class="card-meta"><span class="stars">★ {book["rating"]:.2f}</span>'
        f' · {format_year(book["year"])} · {int(book["ratings_count"]):,} ratings</div>'
    )


def book_card_html(book, score=None, is_new: bool = False) -> str:
    """One book card. `score` is the cosine similarity (0 to 1) when we have one."""
    title, series = split_title(book["title"])
    badge = f'<span class="match-badge">{max(score, 0):.0%} match</span>' if score is not None else ""
    if is_new:
        badge += '<span class="new-badge">✨ New</span>'
    series_html = f'<div class="card-series">{html.escape(series)}</div>' if series else ""
    # Note: no indentation or blank lines here, or Markdown would show it as code.
    return (
        '<div class="book-card">'
        f'<div class="cover-wrap">{cover_html(book)}{badge}</div>'
        '<div class="card-body">'
        f'<div class="card-title" title="{html.escape(book["title"])}">{html.escape(title)}</div>'
        f"{series_html}"
        f'<div class="card-author">{html.escape(book["authors"])}</div>'
        f"{meta_html(book)}"
        f'{chips_html(book["tag_list"][:3])}'
        "</div></div>"
    )


def featured_html(book, label: str = "") -> str:
    """A large card for one book: cover on the left, details on the right."""
    title, series = split_title(book["title"])
    series_html = f'<div class="card-series">{html.escape(series)}</div>' if series else ""
    label_html = f'<div class="featured-label">{html.escape(label)}</div>' if label else ""
    return (
        '<div class="featured">'
        f'<div class="cover-wrap">{cover_html(book)}</div>'
        "<div>"
        f"{label_html}<h2>{html.escape(title)}</h2>{series_html}"
        f'<div class="card-author">by {html.escape(book["authors"])}</div>'
        f"{meta_html(book)}"
        f'{chips_html(book["tag_list"])}'
        "</div></div>"
    )


def book_grid(books, columns: int = 4, show_score: bool = True, extra=None, new_ids=()) -> None:
    """
    Draw books as a grid of cards, `columns` per row.
    `extra(book, key)` is an optional function that adds widgets under each card.
    Books whose id is in `new_ids` get a "✨ New" badge.
    """
    rows = [books.iloc[i:i + columns] for i in range(0, len(books), columns)]
    for row_number, row in enumerate(rows):
        cols = st.columns(columns, gap="medium")
        for col, (_, book) in zip(cols, row.iterrows()):
            with col:
                score = book["score"] if show_score and "score" in book else None
                card = book_card_html(book, score, is_new=book["id"] in new_ids)
                st.markdown(card, unsafe_allow_html=True)
                if extra:
                    extra(book, f"{row_number}-{book['id']}")


def more_like_this_button(book, key: str) -> None:
    if st.button("More like this →", key=f"mlt-{key}", width="stretch"):
        go_to_book(book["id"])
