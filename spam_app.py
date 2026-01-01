import streamlit as st
import joblib
import nltk, string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download("punkt")
nltk.download("stopwords")

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t.isalnum()]
    tokens = [t for t in tokens if t not in stopwords.words('english') and t not in string.punctuation]
    tokens = [ps.stem(t) for t in tokens]
    return " ".join(tokens)

# Load your saved model and vectorizer
tfidf = joblib.load("vectorizer.joblib")
model = joblib.load("model.joblib")

st.title("📧 Spam Message Classifier")

input_sms = st.text_input("Enter your message:")

if st.button("Predict"):
    cleaned = transform_text(input_sms)
    vector_input = tfidf.transform([cleaned])
    pred = model.predict(vector_input)[0]

    if pred == 1:
        st.error("🚨 Spam")
    else:
        st.success("✅ Not Spam")
