import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("spam.csv")

# Convert labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Split data
X = data['message']
y = data['label']

# Better text processing (IMPORTANT UPGRADE)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Better model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

# Test your own input
while True:
    msg = input("\nEnter message (or type exit): ")

    if msg == "exit":
        break

    msg_vector = vectorizer.transform([msg])
    result = model.predict(msg_vector)

    if result[0] == 1:
        print("🚨 Spam")
    else:
        print("✅ Not Spam")