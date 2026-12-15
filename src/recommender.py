"""
recommender.py: the AI part of Shelf Life.

The big idea in three steps:

1. EMBED. A sentence-transformer model reads a piece of text and turns it into
   an "embedding": a list of 384 numbers that captures its meaning. Texts with
   similar meanings get similar lists of numbers, even when they share no words
   ("cozy village mystery" lands near "Agatha Christie detective story").

2. COMPARE. To measure how similar two embeddings are, we use cosine
   similarity: the cosine of the angle between the two vectors. 1.0 means they
   point the same way (very similar meaning), around 0 means unrelated.

3. RANK. Embed the user's query (or a book they loved), compare it with all
   10,000 book embeddings at once, and return the highest scores.

That's the same "similarity search" behind semantic search and RAG systems.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
BOOKS_PATH = ROOT / "data" / "books_clean.csv"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.npy"
MODEL_NAME = "all-MiniLM-L6-v2"  # free, small (~90 MB), runs fine on a laptop CPU

# Broad genres used to color the Explore map. A book's main genre is the first
# of its tags (tags are ordered by how often readers used them) that maps here.
BROAD_GENRES = {
    "Fantasy": {"fantasy", "epic-fantasy", "urban-fantasy", "magic", "dragons", "fae",
                "witches", "mythology", "fairy-tales", "retellings", "paranormal",
                "vampires", "werewolves", "shapeshifters", "angels", "supernatural"},
    "Science Fiction": {"science-fiction", "dystopian", "post-apocalyptic", "space",
                        "time-travel", "steampunk"},
    "Mystery & Thriller": {"mystery", "crime", "detective", "thriller", "suspense",
                           "psychological-thriller", "cozy-mystery", "spy",
                           "legal-thriller", "true-crime"},
    "Romance": {"romance", "contemporary-romance", "historical-romance",
                "paranormal-romance", "erotica", "chick-lit", "love", "new-adult",
                "sports-romance"},
    "Horror": {"horror", "zombies", "ghosts", "gothic"},
    "Classics & Literary": {"classics", "literary-fiction", "literature", "poetry",
                            "plays", "historical-fiction", "magical-realism",
                            "short-stories"},
    "Young Adult & Kids": {"young-adult", "middle-grade", "childrens", "picture-books",
                           "coming-of-age", "graphic-novels", "comics", "manga"},
    "Non-fiction": {"non-fiction", "biography", "memoir", "history", "science",
                    "psychology", "philosophy", "self-help", "business", "economics",
                    "politics", "religion", "christian", "spirituality", "travel",
                    "food", "health", "productivity", "feminism", "sports", "music", "art"},
}
OTHER_GENRE = "Other"


def _main_genre(tags: list) -> str:
    for tag in tags:
        for genre, members in BROAD_GENRES.items():
            if tag in members:
                return genre
    return OTHER_GENRE


@st.cache_data(show_spinner=False)
def load_books() -> pd.DataFrame:
    """Read the cleaned CSV and add a few handy columns."""
    books = pd.read_csv(BOOKS_PATH)
    books["tags"] = books["tags"].fillna("")
    books["tag_list"] = books["tags"].apply(lambda t: [x for x in t.split("|") if x])
    books["main_genre"] = books["tag_list"].apply(_main_genre)
    books["year"] = books["year"].astype("Int64")
    return books


def book_to_text(row) -> str:
    """The text we feed the model for each book: 'Title by Author. Genres: a, b, c'."""
    genres = ", ".join(t.replace("-", " ") for t in row["tag_list"])
    return f"{row['title']} by {row['authors']}. Genres: {genres}"


@st.cache_resource(show_spinner="Loading the AI model (first run downloads ~90 MB)...")
def load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner="Embedding 10,000 books (only happens once)...")
def load_embeddings() -> np.ndarray:
    """
    Return a (num_books x 384) matrix: one embedding row per book, in the same
    order as load_books(). Computing these takes a minute or two, so we save
    them to data/embeddings.npy and just load the file on later runs.
    """
    books = load_books()
    if EMBEDDINGS_PATH.exists():
        embeddings = np.load(EMBEDDINGS_PATH)
        if embeddings.shape[0] == len(books):  # still matches the CSV
            return embeddings

    texts = [book_to_text(row) for _, row in books.iterrows()]
    # normalize_embeddings=True scales every vector to length 1. For length-1
    # vectors, cosine similarity is just the dot product, which is very fast.
    embeddings = load_model().encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)
    np.save(EMBEDDINGS_PATH, embeddings)
    return embeddings


def _top_k(scores: np.ndarray, k: int, exclude_index=None) -> pd.DataFrame:
    """Turn an array of similarity scores (one per book) into the k best books."""
    if exclude_index is not None:
        scores = scores.copy()
        scores[exclude_index] = -np.inf  # never recommend the book itself
    best = np.argsort(-scores)[:k]  # indices of the highest scores, best first
    results = load_books().iloc[best].copy()
    results["score"] = scores[best]
    return results


def recommend_by_text(query: str, k: int = 12) -> pd.DataFrame:
    """Find the k books whose meaning is closest to a free-text description."""
    query_vector = load_model().encode([query], normalize_embeddings=True)[0]
    # One matrix-vector product gives the cosine similarity with every book.
    scores = load_embeddings() @ query_vector
    return _top_k(scores, k)


def recommend_by_book(book_id: int, k: int = 10) -> pd.DataFrame:
    """Find the k books most similar to the book with this id."""
    books = load_books()
    index = int(np.flatnonzero(books["id"].to_numpy() == book_id)[0])
    embeddings = load_embeddings()
    scores = embeddings @ embeddings[index]
    return _top_k(scores, k, exclude_index=index)


@st.cache_data(show_spinner=False)
def embeddings_2d() -> np.ndarray:
    """
    Squash the 384-dimensional embeddings down to 2D with PCA so we can plot
    them. PCA keeps the two directions along which the books vary the most.
    """
    from sklearn.decomposition import PCA

    return PCA(n_components=2, random_state=42).fit_transform(load_embeddings())


def shared_tags(book_a, book_b) -> list:
    """Tags two books have in common (used for 'Why this match?')."""
    return [t for t in book_a["tag_list"] if t in set(book_b["tag_list"])]
