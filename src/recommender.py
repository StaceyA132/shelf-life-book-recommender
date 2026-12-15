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

import re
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


def _top_k(scores: np.ndarray, k: int, exclude=None) -> pd.DataFrame:
    """
    Turn an array of similarity scores (one per book) into the k best books.
    `exclude` is a list of row positions (or a True/False mask) to leave out.
    """
    if exclude is not None:
        scores = scores.copy()
        scores[exclude] = -np.inf  # these books can never make the list
    best = np.argsort(-scores)[:k]  # positions of the highest scores, best first
    results = load_books().iloc[best].copy()
    results["score"] = scores[best]
    return results


def _index_of(book_id: int) -> int:
    """Row position of a book in load_books() (and in the embeddings matrix)."""
    return int(np.flatnonzero(load_books()["id"].to_numpy() == book_id)[0])


def _unit(vector: np.ndarray) -> np.ndarray:
    """Rescale a vector to length 1, so dot products are cosine similarities again."""
    return vector / np.linalg.norm(vector)


def recommend_by_text(query: str, k: int = 12, liked=(), disliked=()) -> pd.DataFrame:
    """
    Find the k books whose meaning is closest to a free-text description.

    `liked` / `disliked` are book ids the user gave a thumbs up / down. We nudge
    the query vector toward the average liked book and away from the average
    disliked one (the classic "Rocchio" relevance-feedback trick from search
    engines), then search again with the nudged vector.
    """
    embeddings = load_embeddings()
    query_vector = load_model().encode([query], normalize_embeddings=True)[0]

    if liked:
        liked_rows = [_index_of(i) for i in liked]
        query_vector = query_vector + 0.75 * embeddings[liked_rows].mean(axis=0)
    if disliked:
        disliked_rows = [_index_of(i) for i in disliked]
        query_vector = query_vector - 0.5 * embeddings[disliked_rows].mean(axis=0)
    query_vector = _unit(query_vector)

    # One matrix-vector product gives the cosine similarity with every book.
    scores = embeddings @ query_vector
    exclude = [_index_of(i) for i in disliked]  # never show a book you rejected
    return _top_k(scores, k, exclude=exclude or None)


def recommend_by_book(book_id: int, k: int = 10) -> pd.DataFrame:
    """Find the k books most similar to the book with this id."""
    embeddings = load_embeddings()
    index = _index_of(book_id)
    scores = embeddings @ embeddings[index]
    return _top_k(scores, k, exclude=[index])


def recommend_by_blend(book_a: int, book_b: int, mix: float = 0.5, k: int = 12,
                       skip_same_series: bool = True) -> pd.DataFrame:
    """
    Find books "in between" two books.

    For every book we already know how similar it is to A and to B (cosine
    similarity). We combine the two with a *weighted harmonic mean*:

        score = 1 / ((1 - mix) / sim_a + mix / sim_b)

    `mix` goes from 0 (all A) to 1 (all B). Unlike a plain average, the
    harmonic mean stays low unless a book is reasonably close to BOTH books,
    so you get real blends instead of A's sequels plus B's sequels.
    The result also has `score_a` and `score_b` columns.
    """
    books = load_books()
    embeddings = load_embeddings()
    a, b = _index_of(book_a), _index_of(book_b)
    sim_a = embeddings @ embeddings[a]
    sim_b = embeddings @ embeddings[b]
    # Clip at a small positive number: the harmonic mean needs positive values.
    safe_a, safe_b = np.clip(sim_a, 1e-3, None), np.clip(sim_b, 1e-3, None)
    scores = 1.0 / ((1 - mix) / safe_a + mix / safe_b)

    exclude = np.zeros(len(books), dtype=bool)
    exclude[[a, b]] = True
    if skip_same_series:
        # Otherwise the rest of each series tends to fill the whole list.
        # We compare each book's main (first-listed) author with A's and B's.
        main_authors = {books.iloc[a]["authors"].split(", ")[0],
                        books.iloc[b]["authors"].split(", ")[0]}
        exclude |= books["authors"].str.split(", ").str[0].isin(main_authors).to_numpy()
        # Also skip spin-offs, e.g. "House Atreides (Prelude to Dune #1)" for Dune:
        # books whose series name (the part in brackets) contains A's or B's title.
        series = books["title"].str.extract(r"\(([^()]*)\)\s*$")[0].fillna("").str.lower()
        for row in (a, b):
            base = re.sub(r"\s*\(.*\)\s*$", "", books.iloc[row]["title"]).lower()
            base = re.sub(r"^the ", "", base).strip()
            if len(base) >= 4:  # very short titles would match too much
                exclude |= series.str.contains(base, regex=False).to_numpy()

    results = _top_k(scores, k, exclude=exclude)
    rows = [_index_of(i) for i in results["id"]]
    results["score_a"] = sim_a[rows]
    results["score_b"] = sim_b[rows]
    return results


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
