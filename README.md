# 📚 Shelf Life: an AI book recommender

**Describe the book you're in the mood for, and Shelf Life finds it.**
Shelf Life is a semantic book recommender built on AI text embeddings. Type something like
*"a cozy mystery set in a small English village"* and it searches 10,000 popular Goodreads books
by **meaning**, not keywords. It uses the same similarity-search technique that powers
semantic search, chat-with-your-PDF tools and RAG systems.

Runs entirely on a laptop with a free, open-source model. No API keys, no paid services.

![Discover page](docs/screenshots/discover.png)

## ✨ Features

- **🔍 Discover:** describe a mood, plot or vibe in plain English and get a grid of matching books,
  each with a "% match" score, cover, rating and genre tags.
- **📖 More Like This:** pick a book you loved and get its 10 nearest neighbours, with a
  *"Why this match?"* panel showing the tags the two books share.
- **🗺️ Explore:** a 2D "meaning map" of all 10,000 books (embeddings reduced with PCA). Highlight
  up to three genres and watch them form their own neighbourhoods; filter by year and rating.
- **🧠 How It Works:** a visual walkthrough of text → embeddings → cosine similarity → ranking,
  plus a live demo that compares any two sentences.
- **🎲 Surprise me:** jump to a random well-loved book and its recommendations.
- A custom dark **"Midnight Library"** theme (Playfair Display + Inter, amber and violet accents).

## 🛠️ Tech stack

| Part | Tool |
|---|---|
| Data | [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k): 10,000 popular Goodreads books |
| AI model | [sentence-transformers](https://www.sbert.net/) `all-MiniLM-L6-v2` (384-dim embeddings, CPU friendly) |
| Search | Cosine similarity with NumPy (embeddings cached to disk) |
| Visualisation | scikit-learn PCA + Plotly |
| App | Streamlit (multipage, custom CSS theme) |
| Data prep | pandas |

## 🚀 Getting started

Requires Python 3.9+.

```bash
git clone https://github.com/StaceyA132/shelf-life-book-recommender.git
cd shelf-life-book-recommender

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

The first run downloads the model (~90 MB) and embeds all 10,000 books, which takes a minute or
two. The embeddings are saved to `data/embeddings.npy`, so every later start is instant.

The cleaned dataset (`data/books_clean.csv`) is included. To rebuild it from the raw
goodbooks-10k files, run `python prepare_data.py`.

## 🧠 How it works

1. **Text.** Each book is turned into one sentence:
   `"Dune by Frank Herbert. Genres: science fiction, classics, fantasy"`.
   Genre tags come from Goodreads user shelves, filtered down to real genres by `prepare_data.py`
   (shelves like *to-read* or *owned* are thrown away).
2. **Embeddings.** The `all-MiniLM-L6-v2` model converts each sentence into a vector of 384 numbers
   that captures its meaning. Sentences with similar meanings get vectors that point in similar
   directions, even if they share no words.
3. **Cosine similarity.** To compare two books (or your search and a book) we measure the angle
   between their vectors. The vectors are normalised to length 1, so cosine similarity is just a
   dot product, and one matrix multiplication scores all 10,000 books at once.
4. **Ranking.** The highest scores become your recommendations; the score is shown as the
   "% match" badge.

The Explore map uses **PCA** to squash the 384 dimensions down to the 2 that vary most, so you can
literally see that fantasy, mystery and romance books live in different regions of meaning-space.

## 📸 Screenshots

| Discover | More Like This |
|---|---|
| ![Search results](docs/screenshots/discover-results.png) | ![More Like This](docs/screenshots/more-like-this.png) |
| **Explore** | **How It Works** |
| ![Explore map](docs/screenshots/explore.png) | ![How it works](docs/screenshots/how-it-works.png) |

## 📁 Project structure

```
shelf-life-book-recommender/
├── app.py                   # Streamlit entry point: theme, sidebar, page navigation
├── pages/
│   ├── 1_Discover.py        # free-text search (home page)
│   ├── 2_More_Like_This.py  # book-to-book recommendations
│   ├── 3_Explore.py         # filters + 2D embedding map
│   └── 4_How_It_Works.py    # explainer + live similarity demo
├── src/
│   ├── recommender.py       # embeddings, caching, recommend_by_text / recommend_by_book
│   └── ui.py                # book cards, sidebar, shared helpers
├── prepare_data.py          # downloads + cleans goodbooks-10k
├── data/books_clean.csv     # cleaned dataset (embeddings.npy is generated on first run)
├── assets/style.css         # Midnight Library styles
├── .streamlit/config.toml   # Streamlit theme
└── requirements.txt
```

## 🔭 Ideas for next steps

- Swap the NumPy search for **FAISS** to scale to millions of books.
- Embed book descriptions or reviews, not just titles and tags, for richer matches.
- Combine embedding similarity with ratings ("hybrid" recommendations).
- Deploy to Streamlit Community Cloud.

## 📄 Data credit

Book data from [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) by Zygmunt Zając,
based on public Goodreads data.
