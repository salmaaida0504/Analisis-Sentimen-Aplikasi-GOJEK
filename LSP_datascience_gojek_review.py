# --- LIBRARY ---
import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.tokenize import word_tokenize
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# --- UNDUH RESOURCE NLTK ---
nltk.download('punkt')

# --- LOAD DATA ---
df = pd.read_csv("GojekAppReviewV4.0.0-V4.9.3_Cleaned.csv")
print(df.head(10))
print(df.shape)
print(df.describe())

# --- INISIALISASI STEMMER DAN STOPWORD ---
stemmer = StemmerFactory().create_stemmer()
stop_words = set(StopWordRemoverFactory().get_stop_words())

# --- PREPROCESSING FUNCTION ---
def preprocessing(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = word_tokenize(text)
    words = [word for word in words if word not in stop_words]
    words = [stemmer.stem(word) for word in words]
    return ' '.join(words)

# --- SAMPEL 100 DATA PERTAMA ---
sample_df = df.head(500).copy()
sample_df['clean_content'] = sample_df['content'].astype(str).apply(preprocessing)

# --- KONVERSI SCORE KE SENTIMEN ---
def label_sentiment(score):
    if score >= 4:
        return 'positif'
    elif score == 3:
        return 'netral'
    else:
        return 'negatif'

sample_df['sentiment'] = sample_df['score'].apply(label_sentiment)

# --- TF-IDF VECTORIZER ---
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(sample_df['clean_content'])
y = sample_df['sentiment']

# --- SPLIT DATA ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- TRAINING MODEL ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- PREDIKSI & EVALUASI ---
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, zero_division=0))

# --- CONFUSION MATRIX ---
cm = confusion_matrix(y_test, y_pred, labels=['positif', 'netral', 'negatif'])

# --- VISUALISASI CONFUSION MATRIX ---
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['positif', 'netral', 'negatif'],
            yticklabels=['positif', 'netral', 'negatif'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# --- VISUALISASI DISTRIBUSI SENTIMEN ---
plt.figure(figsize=(6,4))
sns.countplot(data=sample_df, x='sentiment', order=['positif', 'netral', 'negatif'], palette='Set2')
plt.title('Distribusi Sentimen pada 500 Review')
plt.xlabel('Sentimen')
plt.ylabel('Jumlah')
plt.show()
