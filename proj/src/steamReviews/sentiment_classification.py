import pandas as pd
import re
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords') 
from nltk.corpus import stopwords
 
df = pd.read_csv("../../data/steamReviews/output.csv")

print(df.head())
 
df = df[["content", "is_positive"]]
 
df.dropna(inplace=True)
 
stop_words = set(stopwords.words("english"))

def clean_text(text): 
    text = text.lower() 
    text = re.sub(r"http\\S+", "", text) 
    text = re.sub(r"[^a-zA-Z ]", "", text) 
    words = text.split() 
    words = [word for word in words if word not in stop_words] 
    return " ".join(words)
 
df["content"] = df["content"].apply(clean_text)
 
X = df["content"]

y = df["is_positive"]
 
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)
 
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
 
model = LogisticRegression()

model.fit(X_train, y_train)
 
y_pred = model.predict(X_test)
 
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")

print("\nRaport:\n")

print(classification_report(y_test, y_pred)) 
while True:

    review = input("\nWpisz opińje: ")

    if review.lower() == "exit":
        break

    cleaned = clean_text(review)

    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)[0]

    print(f"Prediction: {prediction}")