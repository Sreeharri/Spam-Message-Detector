import pandas as pd
import joblib
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

ps = PorterStemmer()
le = LabelEncoder()



def transform_text(text):
    """Preprocess text: lowercase, tokenize, remove non-alphanumeric, remove stopwords, stem"""
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t.isalnum()]
    tokens = [t for t in tokens if t not in stopwords.words('english') and t not in string.punctuation]
    tokens = [ps.stem(t) for t in tokens]
    return " ".join(tokens)


# Load and prepare data
print("Loading data...")
df = pd.read_csv("spam.csv", encoding='latin-1')
df = df[['v1', 'v2']]  # Keep only relevant columns
df.columns = ['label', 'message']

#encoding the labels to 0 and 1
df['label'] = le.fit_transform(df['label'])

# Remove duplicates
df = df.drop_duplicates(keep='first')

# perform EDA and print dataset info 
# --- IGNORE --- i have done it in jupyter notebook

print(f"Dataset shape: {df.shape}")
print(f"Spam messages: {df['label'].sum()}")
print(f"Ham messages: {(df['label'] == 0).sum()}")

# Transform text
print("\nTransforming text...")
df['transformed'] = df['message'].apply(transform_text)

# Split data
X = df['transformed']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

# Train vectorizer and model
print("\nTraining TF-IDF vectorizer...")
tfidf = TfidfVectorizer(max_features=3000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("Training Multinomial Naive Bayes model...")
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*50}")
print(f"Model Accuracy: {accuracy:.4f}")
print(f"{'='*50}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# Save the model and vectorizer
print("\nSaving model and vectorizer...")
joblib.dump(tfidf, "vectorizer.joblib")
joblib.dump(model, "model.joblib")

print("\n✅ Model and vectorizer saved successfully!")
print("   - vectorizer.joblib")
print("   - model.joblib")
