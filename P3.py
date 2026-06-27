# Mental Health Assistant Project


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# -------------------------
# 1. Create dataset (expanded)
# -------------------------
data = {
    'text': [
        "I feel very stressed with exams",
        "I am anxious about my future",
        "I am happy today",
        "I feel depressed and lonely",
        "I am excited for my new job",
        "I am worried about money",
        "I feel nervous about my interview",
        "I am calm and relaxed",
        "I feel hopeful about tomorrow",
        "I am scared of failing"
    ],
    'label': [
        "stress",
        "anxiety",
        "positive",
        "depression",
        "positive",
        "anxiety",
        "anxiety",     # ✅ nervous → anxiety
        "positive",
        "positive",
        "anxiety"
    ]
}
df = pd.DataFrame(data)

# -------------------------
# 2. Split dataset
# -------------------------
X = df['text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# -------------------------
# 3. Convert text to numbers
# -------------------------
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# -------------------------
# 4. Train model
# -------------------------
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# -------------------------
# 5. Example prediction
# -------------------------
new_text = ["I feel nervous about my interview"]
new_text_tfidf = vectorizer.transform(new_text)
prediction = model.predict(new_text_tfidf)[0]

print("\n==============================================")
print("MENTAL HEALTH ASSISTANT")
print("==============================================")
print("User Input:", new_text[0])
print("Predicted Category:", prediction)

# -------------------------
# 6. Supportive responses
# -------------------------
responses = {
    "stress": "Try breaking tasks into smaller steps and take short breaks.",
    "anxiety": "Feeling nervous is normal. Prepare well, breathe slowly, and remind yourself you can handle it.",
    "depression": "You are not alone. Talking to a trusted person or professional can really help.",
    "positive": "That's wonderful! Keep focusing on what makes you feel good."
}

print("Assistant Response:", responses.get(prediction, "Stay strong, you got this!"))
print("==============================================")
