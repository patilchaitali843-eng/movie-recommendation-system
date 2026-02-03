# 🎬 Movie Recommendation System

## 📌 Project Overview
This project is a content-based movie recommendation system built using Python and Machine Learning techniques.  
It recommends movies similar to a given movie based on textual features such as movie genres and descriptions.

The system uses Natural Language Processing (NLP) and cosine similarity to measure similarity between movies.

---

## 🧠 How It Works
1. Loads movie data from the TMDB dataset  
2. Cleans and preprocesses text data (overview and genres)  
3. Converts text into numerical vectors using TF-IDF vectorization  
4. Calculates similarity between movies using cosine similarity  
5. Recommends top 5 similar movies based on user input  

---

## 🛠️ Technologies Used
- Python  
- Pandas  
- scikit-learn  
- Natural Language Processing (NLP)  
- TF-IDF Vectorizer  
- Cosine Similarity  

---

## 📂 Dataset
TMDB 5000 Movie Dataset  
Source: Kaggle  

Dataset includes:
- Movie title  
- Overview  
- Genres  

Note: The dataset is not included in this repository. Please download it from Kaggle.

---

## ▶️ How to Run the Project
1. Clone the repository or download the project files  
2. Install required libraries:
pip install pandas scikit-learn

3. Download the TMDB dataset from Kaggle and place `tmdb_5000_movies.csv` in the project folder  
4. Run the program:
python program.py

5. Enter a movie name (full or partial) when prompted  

---

## ✨ Features
- Content-based movie recommendations  
- Partial movie name search  
- Case-insensitive input handling  
- Improved accuracy using TF-IDF vectorization  

---

## 🎯 Learning Outcomes
- Understanding of recommendation systems  
- Practical application of NLP techniques  
- Experience with TF-IDF and cosine similarity  
- Hands-on AIML project experience  

---

## 🔮 Future Enhancements
- Add movie posters using TMDB API  
- Build a web interface using Streamlit  
- Improve recommendations using additional features  

---

## 👩‍💻 Author
Chaitali Patil  
3rd Year AIML Student  
MGM University, Sambhajinagar  

---

## ⭐ Acknowledgements
TMDB Dataset provided by Kaggle

