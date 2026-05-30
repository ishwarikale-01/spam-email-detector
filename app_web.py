import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------- UI CONFIG ----------------
st.set_page_config(page_title="Spam Detector AI", page_icon="📧", layout="centered")

st.markdown("""
    <h1 style='text-align: center; color: #4CAF50;'>
        📧 Spam Email Detector AI
    </h1>
    <p style='text-align: center; font-size:18px; color: gray;'>
        Machine Learning based Email Classification System
    </p>
    <hr>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
data = pd.read_csv("spam.csv")
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# ---------------- TRAIN MODEL ----------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['message'])
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

# ---------------- INPUT UI ----------------
st.markdown("### ✉️ Enter Your Message")

msg = st.text_area("", height=120)

col1, col2, col3 = st.columns([1,2,1])

with col2:
    check = st.button("🔍 Check Message")

# ---------------- PREDICTION ----------------
if check:

    if msg.strip() == "":
        st.warning("Please enter a message")
    else:
        msg_vector = vectorizer.transform([msg])

        result = model.predict(msg_vector)
        prob = model.predict_proba(msg_vector)
        confidence = max(prob[0]) * 100

        st.markdown("---")

        if result[0] == 1:
            st.error(f"🚨 SPAM DETECTED ({confidence:.2f}% confidence)")
        else:
            st.success(f"✅ NOT SPAM ({confidence:.2f}% confidence)")

# ---------------- FOOTER ----------------
st.markdown("""
    <hr>
    <p style='text-align: center; color: gray;'>
        Built using Machine Learning + Streamlit
    </p>
""", unsafe_allow_html=True)