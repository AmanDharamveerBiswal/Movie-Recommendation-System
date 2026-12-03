# 🎬 Movie Recommendation System

### Discover your next favourite movie with Machine Learning.

A content-based movie recommendation application built using **Python, Scikit-learn, Streamlit, and TMDB API**. It uses TF-IDF vectorization and cosine similarity to recommend movies based on content similarity, with dynamically fetched movie posters and metadata.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![TMDB](https://img.shields.io/badge/TMDB-01B4E4?style=for-the-badge&logo=themoviedatabase&logoColor=white)

[![Live Demo](https://img.shields.io/badge/LIVE_DEMO-Visit_Application-success?style=for-the-badge)](YOUR_STREAMLIT_APP_URL)

---

## 📌 Overview

Finding movies worth watching can be difficult when there are thousands of options available.

This project addresses that problem through a **Content-Based Filtering Recommendation System**.

The system analyzes movie information, represents textual features using TF-IDF, and calculates cosine similarity to identify movies with similar content.

Users can select a movie and receive recommendations through an interactive Streamlit interface.

Each recommendation includes movie posters, ratings, genres, release information, and descriptions retrieved through the TMDB API.

## ✨ Key Features

- **Content-Based Recommendation:** Suggests movies based on similarity in their content.
- **TF-IDF Vectorization:** Represents textual movie information as numerical feature vectors.
- **Cosine Similarity:** Measures similarity between movie representations.
- **Dynamic Movie Posters:** Retrieves posters using the TMDB API.
- **Interactive Movie Search:** Select movies through a searchable dropdown.
- **Customizable Results:** Choose between 3 and 10 recommendations.
- **Movie Information:** Displays ratings, genres, release year, tagline, and overview.
- **Cloud Deployment:** Accessible through Streamlit Community Cloud.

## 🧠 Machine Learning Architecture

The recommendation engine follows a content-based filtering approach.

### Workflow

1. **Data Preparation:** Load the preprocessed movie dataset.
2. **Feature Representation:** Use the precomputed TF-IDF feature matrix.
3. **Movie Selection:** Identify the selected movie's corresponding vector.
4. **Similarity Calculation:** Calculate cosine similarity against other movie vectors.
5. **Ranking:** Sort movies by similarity scores.
6. **Recommendation:** Return the top-N similar movies.
7. **Metadata Retrieval:** Fetch movie posters and related information through TMDB.

### Recommendation Algorithm

**1. TF-IDF (Term Frequency–Inverse Document Frequency)**

TF-IDF converts textual movie features into numerical vectors by assigning importance to terms based on their frequency and distribution across documents.

**2. Cosine Similarity**

Cosine similarity measures the angle between two feature vectors to determine their similarity.


A higher similarity score indicates greater content similarity.

The application calculates similarity on demand using Scikit-learn's `linear_kernel`, avoiding the need to store a full movie-to-movie similarity matrix.

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Python | Core development |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | TF-IDF and similarity computation |
| Streamlit | Interactive web interface |
| TMDB API | Movie posters and metadata |
| Requests | HTTP API communication |
| Pickle | Storage and loading of model artifacts |
| python-dotenv | Local environment configuration |

## 🏗️ Project Structure

```text
Movie-Recommendation-System/
│
├── app.py
├── main.py
│
├── df.pkl
├── tfidf_matrix.pkl
├── indices.pkl
├── tfidf.pkl
│
├── requirements.txt
├── README.md
├── .gitignore
│
└── .env  (local only, not uploaded)
```

## ⚙️ Installation & Setup

Follow these steps to run the application locally.

### 1. Clone the repository

```bash
git clone https://github.com/AmanDharamveerBiswal/Movie-Recommendation-System.git
```

### 2. Navigate to the project directory

```bash
cd Movie-Recommendation-System
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the TMDB API key

Create a `.env` file in the project root:

```env
TMDB_API_KEY=your_tmdb_api_key
```

Get your API key from the [TMDB Developer Settings](https://www.themoviedb.org/settings/api).

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## 🔐 API Configuration

The application uses the TMDB API to retrieve movie posters.

For local development, the API key is loaded from `.env` using `python-dotenv`.

For Streamlit Community Cloud, configure the key under **App Settings → Secrets**:

```toml
TMDB_API_KEY = "your_tmdb_api_key"
```

**Security:** API keys and other credentials must never be committed to the public repository.

## 📸 Application Preview

![Movie Recommendation System](screenshots/movie-recommender.png)

*Interactive movie selection, recommendations, and poster display.*

Place your application screenshot at `screenshots/movie-recommender.png` to display it here.

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud** and integrated with the GitHub repository.

The deployment process involves:

1. Connecting the GitHub repository to Streamlit Community Cloud.
2. Selecting `app.py` as the main application file.
3. Installing dependencies from `requirements.txt`.
4. Configuring the TMDB API key through Streamlit Secrets.
5. Deploying the application.

**Live Application:** [Open Movie Recommendation System](https://movie-recommendation-system-9qpuenxmgtyue4hosjkls4.streamlit.app/)

## 🔮 Future Enhancements

- Implement hybrid recommendation techniques combining content-based and collaborative filtering.
- Introduce genre-based filtering.
- Add movie trailers and detailed metadata.
- Improve movie search and filtering capabilities.
- Develop user-specific watchlists and rating functionality.
- Experiment with alternative text representations and recommendation algorithms.

## 👨‍💻 Author

**Aman Dharamveer Biswal**

B.Tech | Electronics and Communication Engineering

Interested in Machine Learning, Data Science, Natural Language Processing, and Generative AI.

- **GitHub:** [AmanDharamveerBiswal](https://github.com/AmanDharamveerBiswal)

## 🙏 Acknowledgements

- [The Movie Database (TMDB)](https://www.themoviedb.org/) — Movie posters and metadata.
- [Scikit-learn](https://scikit-learn.org/) — Machine learning algorithms and similarity computation.
- [Streamlit](https://streamlit.io/) — Interactive application framework.

---

⭐ If you find this project useful, consider giving it a star!

*Built with Python and Machine Learning ❤️*
