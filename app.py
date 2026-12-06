
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)


@st.cache_data
def load_data():
    movies = pd.read_csv("cleaned_movies_with_posters.csv")

    movies.columns = movies.columns.str.strip().str.lower()

    movies = movies.rename(columns={
        'genre': 'genres',
        'poster_url': 'poster_url'
    })

    movies = movies.dropna(subset=['title', 'genres', 'overview'])
    movies = movies.reset_index(drop=True)

    movies['combined_features'] = (
        movies['genres'] + " " +
        movies['genres'] + " " +
        movies['overview']
    )

    return movies


@st.cache_resource
def create_model():
    movies = load_data()

    tfidf = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2)
    )

    matrix = tfidf.fit_transform(
        movies['combined_features']
    )
    return matrix

movies = load_data()
tfidf_matrix = create_model()

st.title("🎬 Movie Recommendation System")
st.write("Find five similar movies based on your favourite movie.")

selected_movie = st.selectbox(
    "Select Your Favourite Movie",
    movies['title'].tolist()
)

if st.button("Recommend Movies", type="primary"):

    index = movies[
        movies['title'] == selected_movie
    ].index[0]

    similarity = cosine_similarity(
        tfidf_matrix[index],
        tfidf_matrix
    ).flatten()

    similar_movies = sorted(
        enumerate(similarity),
        key=lambda x: x[1],
        reverse=True
    )

    st.subheader("Top 5 Recommended Movies")

    count = 0

    for i, score in similar_movies:
        if i != index:
            count += 1

            movie = movies.iloc[i]
          
            st.markdown(f"### {count}. {movie['title']}")

            poster = movie.get('poster_url')

            if pd.notna(poster) and str(poster).startswith("http"):
                st.image(poster, width=180)
            else:
                st.write("Poster not available.")


        if count == 5:
            break

st.divider()
st.caption("Powered by TF-IDF and Cosine Similarity")
