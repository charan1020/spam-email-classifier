import streamlit as st
import pickle
from src.preprocess import clean_text
from src.local_ai_explainer import explain_message

model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📧 AI-Powered Spam Classifier")

user_input = st.text_area("Enter a message")

if st.button("Predict"):
    cleaned = clean_text(user_input)
    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]
    confidence = max(probability) * 100

    if prediction == 1:
        st.error(f"🚨 Spam (Confidence: {confidence:.2f}%)")
    else:
        st.success(f"✅ Not Spam (Confidence: {confidence:.2f}%)")

    st.subheader("🤖 AI Explanation")
    explanation = explain_message(user_input, prediction)
    st.write(explanation)