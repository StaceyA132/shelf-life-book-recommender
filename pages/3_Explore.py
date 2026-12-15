"""Explore: filter the catalog and see all 10,000 books on a 2D 'meaning map'."""

import plotly.graph_objects as go
import streamlit as st

from src.recommender import BROAD_GENRES, embeddings_2d, load_books
from src.ui import book_grid, more_like_this_button


st.markdown('<h1 class="page-title">Explore the library</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-sub">Every dot is a book, placed by its embedding. Books the model thinks '
    "are similar sit close together, so genres form their own neighborhoods.</p>",
    unsafe_allow_html=True,
)

books = load_books().copy()
coords = embeddings_2d()
books["x"], books["y"] = coords[:, 0], coords[:, 1]

# Colors come from a colorblind-checked palette (validated on the dark card
# surface). Only 3 colors can stay clearly distinct from each other on a
# scatter plot, so you compare up to 3 genres at a time, and everything else
# is drawn as faint gray context.
PALETTE = ["#338ced", "#e76624", "#00a888"]
MAX_GENRES = len(PALETTE)
GENRES = list(BROAD_GENRES)

# ---------- Filters (one row) ----------
f1, f2, f3 = st.columns([2, 1.3, 1])
with f1:
    picked = st.multiselect(
        f"Genres to highlight (up to {MAX_GENRES})",
        GENRES,
        default=["Fantasy", "Mystery & Thriller", "Romance"],
        max_selections=MAX_GENRES,
    )
# A few classics go back to ancient times (e.g. 750 BC), which would squash the
# slider, so the left end means "1800 or earlier".
EARLIEST = 1800
max_year = int(books["year"].max())
with f2:
    year_range = st.slider(
        "Publication year", EARLIEST, max_year, (1900, max_year),
        help=f"{EARLIEST} includes everything published in {EARLIEST} or earlier.",
    )
with f3:
    min_rating = st.slider("Minimum rating", 2.5, 5.0, 3.5, step=0.1)

# Give each genre its own color and keep it while the selection changes,
# so a genre never changes color when you add or remove another one.
color_of = st.session_state.setdefault("genre_colors", {})
for genre in list(color_of):
    if genre not in picked:
        del color_of[genre]
for genre in picked:
    if genre not in color_of:
        used = set(color_of.values())
        color_of[genre] = next(c for c in PALETTE if c not in used)

in_filters = (
    books["year"].clip(lower=EARLIEST).between(*year_range)
    & (books["rating"] >= min_rating)
).fillna(False)
visible = books[in_filters]
highlighted = visible[visible["main_genre"].isin(picked)]

m1, m2, m3 = st.columns(3)
m1.metric("Books matching filters", f"{len(visible):,}")
m2.metric("In highlighted genres", f"{len(highlighted):,}")
m3.metric("Average rating", f"{visible['rating'].mean():.2f}" if len(visible) else "n/a")

# ---------- The map ----------
HOVER = "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]} · ★ %{customdata[3]:.2f}<extra></extra>"

fig = go.Figure()
context = visible[~visible["main_genre"].isin(picked)]
fig.add_trace(go.Scatter(
    x=context["x"], y=context["y"], mode="markers", name="Other genres",
    marker=dict(size=5, color="rgba(148,163,184,0.18)"),
    customdata=context[["title", "authors", "main_genre", "rating"]],
    hovertemplate=HOVER,
))
for genre in picked:
    group = visible[visible["main_genre"] == genre]
    fig.add_trace(go.Scatter(
        x=group["x"], y=group["y"], mode="markers", name=genre,
        marker=dict(size=8, color=color_of[genre], opacity=0.85,
                    line=dict(width=1, color="#1E293B")),  # thin ring separates overlapping dots
        customdata=group[["title", "authors", "main_genre", "rating"]],
        hovertemplate=HOVER,
    ))
    if len(group):
        # Name each cluster right on the map, at its center, so color is never the only clue.
        fig.add_annotation(
            x=group["x"].median(), y=group["y"].median(), text=f"<b>{genre}</b>",
            showarrow=False, font=dict(color="#F8FAFC", size=13),
            bgcolor="rgba(15,23,42,0.75)", borderpad=4,
        )

axis = dict(showgrid=True, gridcolor="rgba(148,163,184,0.08)", zeroline=False,
            showticklabels=False, title=None)
fig.update_layout(
    height=620, margin=dict(l=10, r=10, t=10, b=10),
    paper_bgcolor="#1E293B", plot_bgcolor="#1E293B",
    font=dict(family="Inter, sans-serif", color="#94A3B8"),
    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, font=dict(color="#F8FAFC")),
    hoverlabel=dict(bgcolor="#0F172A", font=dict(color="#F8FAFC", family="Inter")),
    xaxis=axis, yaxis=axis,
)
st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
st.caption(
    "The axes have no units: PCA squashes each 384-number embedding down to the 2 directions "
    "where books differ most. Hover a dot to see the book."
)

# ---------- Top books in the current selection ----------
st.markdown("### Top-rated books in your selection")
pool = highlighted if picked else visible
top = pool[pool["ratings_count"] > 5_000].sort_values("rating", ascending=False).head(8)
if len(top):
    book_grid(top, show_score=False, extra=more_like_this_button)
else:
    st.info("No books match these filters. Try widening the year range or lowering the rating.")

with st.expander("See the selection as a table"):
    st.dataframe(
        pool[["title", "authors", "year", "rating", "ratings_count", "main_genre"]]
        .sort_values("ratings_count", ascending=False),
        width="stretch", hide_index=True,
    )
