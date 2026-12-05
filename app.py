import re
import unicodedata
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Intent Classifier", page_icon="🧠", layout="centered")

@st.cache_resource
def load_files():
    return joblib.load("best_model.pkl"), joblib.load("tfidf_vectorizer.pkl")

model, tfidf = load_files()

def clean_text(text):
    text = str(text).lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.replace("'", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

DESCRIPTIONS = {
    "AddToPlaylist": "Add a song/artist/album to a playlist",
    "BookRestaurant": "Book a table at a restaurant",
    "GetWeather": "Ask about the weather",
    "PlayMusic": "Play a song, artist or album",
    "RateBook": "Rate a book",
    "SearchCreativeWork": "Search for a book, movie, game, painting...",
    "SearchScreeningEvent": "Find movie showtimes / screenings",
}

st.title("🧠 Intent Classification App")
st.write("Type a sentence and the model will predict what the user wants to do.")

examples = {
    "-- choose an example --": "",
    "Play some jazz music": "Play some jazz music",
    "Book a table for two": "Book a table for two at an Italian restaurant tonight",
    "Weather": "What is the weather like in Lahore tomorrow?",
    "Add to playlist": "Add this song to my workout playlist",
    "Rate a book": "Rate this book five stars",
    "Movie showtimes": "What time is the movie playing at the cinema?",
}
choice = st.selectbox("Try an example (optional):", list(examples.keys()))
user_input = st.text_area("Enter your sentence:", value=examples[choice], height=100)

if st.button("Predict Intent", type="primary"):
    if user_input.strip():
        vec = tfidf.transform([clean_text(user_input)])
        probs = model.predict_proba(vec)[0]
        pred = model.classes_[probs.argmax()]

        st.success(f"Predicted Intent: **{pred}**")
        st.caption(DESCRIPTIONS.get(pred, ""))
        st.metric("Confidence", f"{probs.max() * 100:.2f}%")

        st.subheader("Probability of each class")
        prob_df = (pd.DataFrame({"Intent": model.classes_, "Probability (%)": probs * 100})
                   .sort_values("Probability (%)", ascending=False))
        st.bar_chart(prob_df.set_index("Intent"))
        st.dataframe(prob_df.round(2), hide_index=True, use_container_width=True)
    else:
        st.warning("Please enter a sentence first.")

st.markdown("---")
st.caption("NLP Semester Project | TF-IDF + Machine Learning | SNIPS dataset")
