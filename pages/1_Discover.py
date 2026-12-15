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

# ---------- Thumbs up / down feedback ----------
# We remember which results you liked and disliked *for this search*.
# A new search starts with a clean slate.
feedback = st.session_state.setdefault("feedback", {"query": "", "liked": [], "disliked": []})
if feedback["query"] != query:
    feedback.update(query=query, liked=[], disliked=[])


def vote(book_id: int, kind: str) -> None:
    """Toggle a 👍 ('liked') or 👎 ('disliked') vote for a book."""
    other = "disliked" if kind == "liked" else "liked"
    if book_id in feedback[kind]:
        feedback[kind].remove(book_id)
    else:
        feedback[kind].append(book_id)
        if book_id in feedback[other]:
            feedback[other].remove(book_id)


def feedback_buttons(book, key: str) -> None:
    """The 👍 / 👎 / More like this buttons under each result card."""
    book_id = int(book["id"])
    up, down = st.columns(2)
    up.button("👍", key=f"up-{key}", width="stretch", help="More like this, please",
              type="primary" if book_id in feedback["liked"] else "secondary",
              on_click=vote, args=(book_id, "liked"))
    down.button("👎", key=f"down-{key}", width="stretch", help="Not for me",
                type="primary" if book_id in feedback["disliked"] else "secondary",
                on_click=vote, args=(book_id, "disliked"))
    more_like_this_button(book, key)


if query:
    with st.spinner("Reading between the lines..."):
        results = recommend_by_text(query, k=count, liked=feedback["liked"],
                                    disliked=feedback["disliked"])
        # The plain search (no feedback), so we can flag books your votes brought in.
        original_ids = set(recommend_by_text(query, k=count)["id"])

    st.markdown(f"### Books for “{query}”")
    n_up, n_down = len(feedback["liked"]), len(feedback["disliked"])
    if n_up or n_down:
        info, reset = st.columns([4, 1])
        info.success(
            f"🎯 Tuned by your feedback: {n_up} 👍 · {n_down} 👎. The search moved toward the books "
            "you liked and away from the ones you didn't. ✨ marks books your votes brought in."
        )
        if reset.button("↺ Reset feedback", width="stretch"):
            feedback.update(liked=[], disliked=[])
            st.rerun()
    else:
        st.caption(
            "Match % is the cosine similarity between your description and each book's embedding. "
            "Use 👍 / 👎 to teach the search what you like: results update instantly."
        )
    new_ids = set(results["id"]) - original_ids
    book_grid(results, extra=feedback_buttons, new_ids=new_ids)
else:
    st.info("Type a description above, or pick an example, to get recommendations.")
