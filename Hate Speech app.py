import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("linear_svm_model.joblib")
vectorizer = joblib.load("tfidf_vectorizer.joblib")

# App UI
st.title("🚨 Hate Speech & Offensive Language Detector")

st.markdown("""
Enter a tweet below, and the app will classify it as:
- **Hate Speech**
- **Offensive Language**
- **Neither**
""")

# Input text
tweet = st.text_area("✍️ Enter a tweet here:")

# Predict button
if st.button("🔍 Predict"):
    if tweet.strip() == "":
        st.warning("Please enter some text.")
    else:
        X_input = vectorizer.transform([tweet])
        prediction = model.predict(X_input)[0]
        st.success(f"🧠 Prediction: **{prediction}**")