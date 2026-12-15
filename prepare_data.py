"""
prepare_data.py
---------------
Downloads the free goodbooks-10k dataset (10,000 popular Goodreads books)
and cleans it into data/books_clean.csv, which the app reads.

Run it once:
    python prepare_data.py

Output columns: id, title, authors, year, rating, ratings_count, image_url, tags
`tags` is a "|"-separated list of up to 6 genre tags, e.g. "fantasy|young-adult|magic".
"""

from pathlib import Path

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
OUT_PATH = Path(__file__).parent / "data" / "books_clean.csv"
TAGS_PER_BOOK = 6

# Goodreads tags are user "shelves", so most of them are noise
# ("to-read", "owned", "kindle", "favorites"). We keep only tags that
# describe what a book is about. Each entry maps a raw tag to a clean name.
GENRE_TAGS = {
    "fantasy": "fantasy", "high-fantasy": "fantasy", "epic-fantasy": "epic-fantasy",
    "urban-fantasy": "urban-fantasy", "paranormal": "paranormal", "magic": "magic",
    "science-fiction": "science-fiction", "sci-fi": "science-fiction", "scifi": "science-fiction",
    "dystopian": "dystopian", "dystopia": "dystopian", "post-apocalyptic": "post-apocalyptic",
    "space": "space", "time-travel": "time-travel", "steampunk": "steampunk",
    "mystery": "mystery", "mysteries": "mystery", "crime": "crime", "detective": "detective",
    "thriller": "thriller", "thrillers": "thriller", "suspense": "suspense",
    "psychological-thriller": "psychological-thriller", "cozy-mystery": "cozy-mystery",
    "horror": "horror", "vampires": "vampires", "zombies": "zombies", "ghosts": "ghosts",
    "supernatural": "supernatural", "gothic": "gothic",
    "romance": "romance", "contemporary-romance": "contemporary-romance",
    "historical-romance": "historical-romance", "paranormal-romance": "paranormal-romance",
    "erotica": "erotica", "chick-lit": "chick-lit", "love": "love",
    "historical-fiction": "historical-fiction", "historical": "historical-fiction",
    "classics": "classics", "classic": "classics", "literary-fiction": "literary-fiction",
    "literature": "literature", "contemporary": "contemporary", "humor": "humor",
    "comedy": "humor", "funny": "humor", "satire": "satire", "drama": "drama",
    "adventure": "adventure", "action": "action", "war": "war", "western": "western",
    "young-adult": "young-adult", "ya": "young-adult", "teen": "young-adult",
    "middle-grade": "middle-grade", "childrens": "childrens", "children": "childrens",
    "picture-books": "picture-books", "coming-of-age": "coming-of-age",
    "graphic-novels": "graphic-novels", "comics": "comics", "manga": "manga",
    "poetry": "poetry", "plays": "plays", "short-stories": "short-stories",
    "non-fiction": "non-fiction", "nonfiction": "non-fiction", "biography": "biography",
    "memoir": "memoir", "memoirs": "memoir", "autobiography": "memoir",
    "history": "history", "science": "science", "psychology": "psychology",
    "philosophy": "philosophy", "self-help": "self-help", "business": "business",
    "economics": "economics", "politics": "politics", "religion": "religion",
    "christian": "christian", "spirituality": "spirituality", "true-crime": "true-crime",
    "travel": "travel", "food": "food", "cooking": "food", "sports": "sports",
    "music": "music", "art": "art", "nature": "nature", "health": "health",
    "productivity": "productivity", "feminism": "feminism", "lgbt": "lgbt",
    "mythology": "mythology", "fairy-tales": "fairy-tales", "retellings": "retellings",
    "dragons": "dragons", "witches": "witches", "fae": "fae", "angels": "angels",
    "werewolves": "werewolves", "shapeshifters": "shapeshifters", "pirates": "pirates",
    "spy": "spy", "espionage": "spy", "legal-thriller": "legal-thriller",
    "medical": "medical", "military": "military", "family": "family",
    "friendship": "friendship", "school": "school", "boarding-school": "school",
    "animals": "animals", "magical-realism": "magical-realism", "southern": "southern",
    "british": "british", "england": "england", "france": "france", "india": "india",
    "japan": "japan", "africa": "africa", "russia": "russia", "ireland": "ireland",
    "new-adult": "new-adult", "sports-romance": "sports-romance",
}


def load(name: str) -> pd.DataFrame:
    print(f"Downloading {name} ...")
    return pd.read_csv(BASE_URL + name)


def main() -> None:
    books = load("books.csv")
    tags = load("tags.csv")
    book_tags = load("book_tags.csv")

    # Attach tag names to the (book, tag, count) rows and keep genre tags only.
    book_tags = book_tags.merge(tags, on="tag_id")
    book_tags["genre"] = book_tags["tag_name"].str.lower().map(GENRE_TAGS)
    book_tags = book_tags.dropna(subset=["genre"])

    # For each book, add up counts per clean genre and keep the most-used ones.
    genre_counts = (
        book_tags.groupby(["goodreads_book_id", "genre"])["count"].sum().reset_index()
        .sort_values(["goodreads_book_id", "count"], ascending=[True, False])
    )
    top_tags = (
        genre_counts.groupby("goodreads_book_id")["genre"]
        .apply(lambda g: "|".join(g.head(TAGS_PER_BOOK)))
        .rename("tags")
    )

    df = books.merge(top_tags, left_on="goodreads_book_id", right_index=True, how="left")
    df["tags"] = df["tags"].fillna("")

    clean = pd.DataFrame({
        "id": df["book_id"],
        "title": df["title"].str.strip(),
        "authors": df["authors"].str.replace(",", ", ").str.replace("  ", " "),
        "year": df["original_publication_year"].astype("Int64"),
        "rating": df["average_rating"].round(2),
        "ratings_count": df["ratings_count"],
        "image_url": df["image_url"],
        "tags": df["tags"],
    })

    OUT_PATH.parent.mkdir(exist_ok=True)
    clean.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(clean):,} books to {OUT_PATH}")


if __name__ == "__main__":
    main()
