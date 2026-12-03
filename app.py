import os
import pickle
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv
from sklearn.metrics.pairwise import linear_kernel


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE = Path(__file__).parent

load_dotenv(BASE / ".env")

TMDB_API_KEY = os.getenv("TMDB_API_KEY")

TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w500"

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)


# ==========================================
# 2. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101014;
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #ffffff;
}

.movie-title {
    font-size: 17px;
    font-weight: 700;
    min-height: 45px;
    color: white;
}

.stButton button {
    border-radius: 10px;
    font-weight: 600;
}

div[data-testid="stImage"] img {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL ARTIFACTS
# ==========================================

@st.cache_resource(show_spinner="Loading movie database...")
def load_artifacts():

    def load(name):
        file_path = BASE / name

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing required file: {name}"
            )

        with open(file_path, "rb") as f:
            return pickle.load(f)

    df = load("df.pkl")
    tfidf_matrix = load("tfidf_matrix.pkl")

    title_to_pos = {}

    for pos, title in enumerate(df["title"].tolist()):
        title_to_pos.setdefault(title, pos)

    return df, tfidf_matrix, title_to_pos


# ==========================================
# 4. RECOMMENDATION ENGINE
# ==========================================

def recommend(title, df, tfidf_matrix, title_to_pos, n=5):

    pos = title_to_pos[title]

    scores = linear_kernel(
        tfidf_matrix[pos],
        tfidf_matrix
    ).ravel()

    results = []
    seen = {title}

    for i in scores.argsort()[::-1]:

        movie_title = df.iloc[i]["title"]

        if movie_title in seen:
            continue

        seen.add(movie_title)

        results.append((i, float(scores[i])))

        if len(results) == n:
            break

    return results


# ==========================================
# 5. TMDB POSTER FETCHING
# ==========================================

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_movie_poster(movie_title, year=None):

    if not TMDB_API_KEY:
        return None

    params = {
        "api_key": TMDB_API_KEY,
        "query": movie_title
    }

    if year:
        params["primary_release_year"] = str(year)

    try:

        response = requests.get(
            TMDB_SEARCH_URL,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        results = response.json().get("results", [])

        for movie in results:

            poster_path = movie.get("poster_path")

            if poster_path:
                return TMDB_IMAGE_URL + poster_path

    except requests.RequestException as e:

        print(f"TMDB error: {e}")

    return None


# ==========================================
# 6. SAFE MOVIE FIELD ACCESS
# ==========================================

def get_value(movie, column, default="N/A"):

    value = movie.get(column, default)

    if value is None:
        return default

    if isinstance(value, str) and not value.strip():
        return default

    return value


def get_movie_year(movie):

    release_date = get_value(
        movie, "release_date", ""
    )

    if release_date != "N/A" and len(str(release_date)) >= 4:
        return str(release_date)[:4]

    return None


# ==========================================
# 7. DISPLAY MOVIE CARDS
# ==========================================

def display_movie(movie, score):

    title = str(get_value(movie, "title"))

    year = get_movie_year(movie)

    poster_url = fetch_movie_poster(title, year)

    # Movie poster
    if poster_url:

        st.image(
            poster_url,
            use_container_width=True
        )

    else:

        st.markdown("""
        <div style="
            height: 280px;
            background-color: #252b38;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            text-align: center;
        ">
            🎬 Poster unavailable
        </div>
        """, unsafe_allow_html=True)

    # Movie title
    st.markdown(
        f"<div class='movie-title'>{title}</div>",
        unsafe_allow_html=True
    )

    # Rating
    rating = get_value(movie, "vote_average", 0)

    try:
        rating = float(rating)
    except (ValueError, TypeError):
        rating = 0.0

    st.caption(f"⭐ {rating:.1f}/10")

    # Similarity score
    st.progress(
        min(max(score, 0.0), 1.0),
        text=f"Match: {score:.0%}"
    )

    # Movie details
    with st.expander("Movie Details"):

        st.write(
            f"**Release Year:** {year or 'N/A'}"
        )

        st.write(
            f"**Genres:** {get_value(movie, 'genres')}"
        )

        tagline = get_value(movie, "tagline")

        if tagline != "N/A":
            st.write(f"*{tagline}*")

        st.write(
            f"**Overview:** {get_value(movie, 'overview', 'No overview available.')}"
        )


# ==========================================
# 8. LOAD DATA
# ==========================================

try:

    df, tfidf_matrix, title_to_pos = load_artifacts()

except Exception as e:

    st.error(f"Unable to load movie database: {e}")
    st.stop()


# ==========================================
# 9. APPLICATION HEADER
# ==========================================

st.title("🎬 Movie Recommender")

st.subheader("Discover your next favourite movie")

st.caption(
    "Personalized content-based recommendations "
    "using TF-IDF and cosine similarity."
)

st.divider()


# ==========================================
# 10. MOVIE SEARCH
# ==========================================

col1, col2 = st.columns([3, 1])

with col1:

    choice = st.selectbox(
        "Choose a movie you like",
        sorted(title_to_pos.keys()),
        index=None,
        placeholder="Search for a movie..."
    )

with col2:

    n_recs = st.slider(
        "Number of recommendations",
        min_value=3,
        max_value=10,
        value=5
    )


# ==========================================
# 11. RECOMMENDATION BUTTON
# ==========================================

if st.button(
    "✨ Recommend Movies",
    type="primary",
    disabled=choice is None,
    use_container_width=True
):

    if not TMDB_API_KEY:

        st.error(
            "TMDB API key not found. "
            "Please check your .env file."
        )

    else:

        with st.spinner("Finding movies for you..."):

            recommendations = recommend(
                choice,
                df,
                tfidf_matrix,
                title_to_pos,
                n_recs
            )

        st.subheader(
            f"Movies similar to {choice}"
        )

        if not recommendations:

            st.info("No recommendations found.")

        else:

            # Five movie cards per row
            columns_per_row = 5

            for start in range(
                0,
                len(recommendations),
                columns_per_row
            ):

                batch = recommendations[
                    start:start + columns_per_row
                ]

                cols = st.columns(columns_per_row)

                for col, (i, score) in zip(cols, batch):

                    with col:

                        movie = df.iloc[i]

                        display_movie(movie, score)


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "Built with Python, Streamlit and Scikit-learn."
)

st.caption(
    "Movie posters and metadata powered by TMDB."
)

st.markdown(
    "[Visit The Movie Database](https://www.themoviedb.org/)"
)






