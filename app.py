import streamlit as st
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

# -----------------------------------------
# Load Model + Vectorizer
# -----------------------------------------
model = pickle.load(open("model.sav", "rb"))
vectorizer = pickle.load(open("vectorizer.sav", "rb"))

# -----------------------------------------
# Crisis Stage Map with Colors
# -----------------------------------------
crisis_map = {
    0: ("🟢 Normal", "#00C853"),
    1: ("🟡 Mild Struggle", "#FFD600"),
    3: ("🟠 Critical", "#FF9100"),
    2: ("🔴 Severe", "#D50000"),
}

# -----------------------------------------
# Cleaner
# -----------------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = " ".join([w for w in text.split() if w not in stop_words])
    return text


# -----------------------------------------
# Modern UI Styling
# -----------------------------------------
st.markdown(
    """
    <style>
        .title {
            text-align:center;
            font-size: 35px;
            color: white;
            padding: 18px;
            border-radius: 10px;
            background: linear-gradient(90deg, #3F51B5, #1A237E);
            margin-bottom: 20px;
        }

        .card {
            padding: 20px;
            background-color: #F5F5F5;
            border-radius: 12px;
            margin-top: 15px;
            box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
        }

        .prob-box {
            padding: 10px;
            border-radius: 8px;
            margin-bottom: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='title'>🧠 Mental Health Crisis Detector</div>", unsafe_allow_html=True)

st.write("Enter any social-media text to detect mental health crisis signals.")

# -----------------------------------------
# Input Box
# -----------------------------------------
input_text = st.text_area("✍️ Type your text here:", height=150)

if st.button("🔍 Predict Crisis Stage", use_container_width=True):

    if input_text.strip() == "":
        st.warning("⚠️ Please enter some text!")
    else:
        cleaned = clean_text(input_text)
        vector = vectorizer.transform([cleaned]).toarray()

        prediction = model.predict(vector)[0]
        probabilities = model.predict_proba(vector)[0]

        # -----------------------------------------
        # Prediction Result (Color Card)
        # -----------------------------------------
        label, color = crisis_map[prediction]

        st.markdown(
            f"""
            <div class="card" style="border-left: 10px solid {color};">
                <h3 style="color:{color};">{label}</h3>
                <p>Based on your input, this text shows signs of: <b>{label}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # -----------------------------------------
        # Probability Output
        # -----------------------------------------
        st.subheader("📊 Crisis Stage Probabilities")

        for i in range(len(probabilities)):
            label, color = crisis_map[i]
            st.markdown(
                f"""
                <div class="prob-box" style="background-color:{color}20;">
                    <b style="color:{color};">{label}</b> — {probabilities[i]:.4f}
                </div>
                """,
                unsafe_allow_html=True,
            )
# Severity Alert
        if prediction == 3:
            st.error("⚠ Severe crisis detected! Immediate support recommended.")
        elif prediction == 2:
            st.warning("⚠ Critical warning: User needs urgent support.")
        elif prediction == 1:
            st.info("ℹ Mild struggle detected. Early support may help.")
        else:
            st.success("✔ No crisis signals detected.")

 