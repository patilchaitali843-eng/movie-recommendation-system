import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------
# STEP 1: Load Dataset
# -------------------------------
# Download tmdb_5000_movies.csv from Kaggle
movies = pd.read_csv("tmdb_5000_movies.csv")

# -------------------------------
# STEP 2: Select Required Columns
# -------------------------------
movies = movies[['title', 'overview', 'genres']]
movies.dropna(inplace=True)


# -------------------------------
# STEP 3: Convert Genres (JSON → Text)
# -------------------------------
def convert(text):
    genres_list = []
    for i in ast.literal_eval(text):
        genres_list.append(i['name'])
    return " ".join(genres_list)

movies['genres'] = movies['genres'].apply(convert)


# -------------------------------
# STEP 4: Create Tags Column
# -------------------------------
movies['tags'] = movies['overview'] + " " + movies['genres']


# -------------------------------
# STEP 5: Text Vectorization
# -------------------------------
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
vectors = tfidf.fit_transform(movies['tags']).toarray()


# -------------------------------
# STEP 6: Calculate Similarity
# -------------------------------
similarity = cosine_similarity(vectors)


# -------------------------------
# STEP 7: Recommendation Function
# -------------------------------
def recommend(movie_name):
    movie_name = movie_name.lower()

    # Find movies that contain the search text
    matched_movies = movies[movies['title'].str.lower().str.contains(movie_name)]

    if matched_movies.empty:
        print("❌ No matching movie found.")
        return

    # Take the first matched movie
    index = matched_movies.index[0]
    distances = similarity[index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print(f"\n🎬 Movies similar to '{movies.iloc[index].title}':\n")
    for i in movies_list:
        print("•", movies.iloc[i[0]].title)


# -------------------------------
# STEP 8: Run the System
# -------------------------------
if __name__ == "__main__":
    print("🎥 Movie Recommendation System")
    print("-------------------------------")

    while True:
        movie = input("\nEnter a movie name (or type 'exit' to quit): ")

        if movie.lower() == 'exit':
            print("\nThank you for using the recommendation system!")
            break

        recommend(movie)
