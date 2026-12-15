"""How It Works: a short, visual explanation of the AI behind Shelf Life."""

import numpy as np
import streamlit as st

from src.recommender import MODEL_NAME, load_model


st.markdown('<h1 class="page-title">How it works</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-sub">Shelf Life uses <b>semantic search</b>: the same idea that powers '
    "chat-with-your-PDF tools and RAG systems. It takes four steps.</p>",
    unsafe_allow_html=True,
)

STEPS = [
    ("📝", "Text", "Each book becomes one sentence: <i>“Dune by Frank Herbert. Genres: science "
     "fiction, classics, fantasy”</i>. Your search is text too."),
    ("🧠", "Embedding", f"The free <b>{MODEL_NAME}</b> model turns each sentence into 384 numbers "
     'that capture its meaning: <span class="vector">[0.04, -0.11, 0.07, …]</span>'),
    ("📐", "Cosine similarity", "Two embeddings are compared by the angle between them. "
     "Same direction = similar meaning (close to 1). Unrelated = close to 0."),
    ("🏆", "Ranked results", "We score your search against all 10,000 books in one fast NumPy "
     "calculation and show the highest scores as a “% match”."),
]
cols = st.columns(4, gap="medium")
for i, (col, (icon, title, text)) in enumerate(zip(cols, STEPS), start=1):
    col.markdown(
        f'<div class="step"><div class="num">{i}</div><h4>{icon} {title}</h4><p>{text}</p></div>',
        unsafe_allow_html=True,
    )

st.markdown("### Try it yourself")
st.markdown(
    '<p class="muted">Type two sentences and see how similar the model thinks they are. '
    "Notice that they don't need to share any words.</p>",
    unsafe_allow_html=True,
)
a_col, b_col = st.columns(2)
text_a = a_col.text_input("Sentence A", "a detective solving a murder in a quiet village")
text_b = b_col.text_input("Sentence B", "an amateur sleuth investigates a death in the countryside")

if text_a.strip() and text_b.strip():
    # Embed both sentences. normalize_embeddings=True makes each vector length 1,
    # so their dot product IS the cosine similarity.
    vec_a, vec_b = load_model().encode([text_a, text_b], normalize_embeddings=True)
    similarity = float(np.dot(vec_a, vec_b))

    c1, c2 = st.columns([1, 2])
    c1.metric("Cosine similarity", f"{similarity:.3f}", help="1 = same meaning, 0 = unrelated")
    c2.markdown("**First 8 of 384 numbers in each embedding**")
    c2.markdown(
        f'<div class="vector">A: [{", ".join(f"{v:.3f}" for v in vec_a[:8])}, …]</div>'
        f'<div class="vector">B: [{", ".join(f"{v:.3f}" for v in vec_b[:8])}, …]</div>',
        unsafe_allow_html=True,
    )

st.markdown("### What does “92% match” mean?")
st.markdown(
    "The match badge is the cosine similarity shown as a percentage. Book-to-book matches "
    "(More Like This) often score 80–95%, because both sides are written in the same format. "
    "Free-text searches usually score lower, around 40–60%, because a short description looks "
    "less like a book's “title by author, genres” sentence. What counts is the **ranking**: "
    "the top results are the closest in meaning."
)

st.markdown("### Tech stack")
st.markdown(
    "- **Data:** goodbooks-10k (10,000 popular Goodreads books, public dataset)\n"
    f"- **AI model:** sentence-transformers `{MODEL_NAME}` (free, runs on a laptop CPU)\n"
    "- **Search:** cosine similarity with NumPy; embeddings cached in `data/embeddings.npy`\n"
    "- **Map:** PCA from scikit-learn, drawn with Plotly\n"
    "- **App:** Streamlit"
)
