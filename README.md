# Movie Recommender

A content-based movie recommendation app built with Streamlit. It uses a TF-IDF
representation of each movie's overview, genres and tagline, and ranks movies by
cosine similarity to the one you pick.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py` - Streamlit app
- `df.pkl` - movie metadata (title, overview, genres, tagline, rating)
- `tfidf_matrix.pkl` - sparse TF-IDF matrix, one row per movie
- `tfidf.pkl`, `indices.pkl` - fitted vectorizer and title index from training
