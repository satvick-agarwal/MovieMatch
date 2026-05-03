# 🎬 Movie Recommendation System

A content-based movie recommender built with sentence embeddings, cosine similarity, and IMDb-weighted ranking — deployed as an interactive Streamlit app.

---

## ✨ Features

- **Movie-Based Recommendation** — Find movies similar to one you already love
- **Mood-Based Recommendation** — Get suggestions matched to your current mood (Happy, Romantic, Sad, Thriller, Action)
- **Hybrid Recommendation** — Blend movie similarity, mood preference, and IMDb rating with custom weights

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.13 |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Similarity | `scikit-learn` cosine similarity |
| Data | TMDB dataset (~1.1M movies → filtered to 30K) |
| UI | Streamlit |

---

## 📁 Project Structure

```
├── app.py                          # Streamlit application
├── recommender.py                  # Core recommendation logic
├── requirements.txt
├── data/
│   ├── TMDB_all_movies.csv         # Raw dataset (not included in repo)
│   ├── cleaned_movies.csv          # Intermediate cleaned data
│   ├── cleaned_movies_30k.csv      # Final 30K movie dataset
│   └── movie_embeddings.npy        # Precomputed sentence embeddings
└── notebooks/
    ├── data_preprocess.ipynb       # Data cleaning & filtering
    ├── embeddings.ipynb            # Embedding generation
    ├── movie_based_recommendation.ipynb
    ├── mood_based_recommendation.ipynb
    └── hybrid_recommendation.ipynb
```

---

## ⚙️ How It Works

### Data Pipeline
1. Raw TMDB data (~1.1M movies) is cleaned, filtered to English/Hindi films with a rating ≥ 5, and trimmed to the top 30K by popularity.
2. Each movie's `overview` and `genres` are combined into a `combined_text` field.
3. `all-MiniLM-L6-v2` encodes all 30K texts into 384-dimensional vectors, saved as `movie_embeddings.npy`.

### Scoring Formula

All three recommendation modes use a weighted blend:

```
final_score = α × similarity_score + (1 - α) × imdb_norm
```

- **Movie-based:** similarity is computed between the query movie's embedding and all others
- **Mood-based:** a mood phrase (e.g. *"feel good comedy light hearted joyful fun"*) is embedded and compared against all movies
- **Hybrid:** independently computes both movie and mood similarities, then combines with a custom IMDb weight:
  ```
  score = w_movie × movie_sim + w_mood × mood_sim + w_imdb × imdb_norm
  ```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/your-username/movie-recommender.git
cd movie-recommender
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the data

Download the [TMDB dataset](https://www.kaggle.com/) and place it at `data/TMDB_all_movies.csv`, then run the notebooks in order:

```
notebooks/data_preprocess.ipynb   →  generates cleaned_movies.csv
notebooks/embeddings.ipynb        →  generates cleaned_movies_30k.csv + movie_embeddings.npy
```

### 4. Launch the app

```bash
streamlit run app.py
```

---

## 🎛️ App Usage

| Tab | What to do |
|---|---|
| 🎥 Movie-Based | Pick a movie, adjust the α slider, get similar films |
| 😊 Mood-Based | Choose a mood, adjust α, discover matching movies |
| 🔀 Hybrid | Optionally pick a movie and mood, tune all three weights |

**α (alpha) slider** — controls similarity vs. IMDb influence. Higher α means recommendations lean more on content/mood match; lower α favours higher-rated films.

---

## 📊 Dataset

- Source: [TMDB All Movies](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies)
- Raw size: ~1.1M movies
- After filtering (English/Hindi, IMDb ≥ 5, top 30K by popularity): **30,000 movies**

---

## 👨‍💻 Author

**Satvick Agarwal**  
[LinkedIn](https://www.linkedin.com/in/satvick-agarwal)

---

*Built with Python • NLP Embeddings • Machine Learning • Streamlit*
