import streamlit as st
import joblib
import numpy as np

# --- Load model assets ---
model = joblib.load('models/best_model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')
label_map = joblib.load('models/label_map.pkl')
reverse_label_map = {v: k for k, v in label_map.items()}

# --- Prediction Helper ---
def predict_news(text):
    X = vectorizer.transform([text.lower()])
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(X)[0]
        pred_idx = np.argmax(probas)
        confidence = probas[pred_idx] * 100
    else:
        pred_idx = model.predict(X)[0]
        confidence = None
    label = reverse_label_map[pred_idx]
    return label, confidence

# --- Streamlit Page: Set beautiful style ---
st.set_page_config(page_title="📰 Fake News Detector", page_icon="📰", layout="centered")

st.markdown("""
<style>
/* General background */
body {
    background-color: #f4f8fb !important;
}
/* Container width for centering */
.block-container {
    max-width: 660px;
    margin: auto;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
/* Headings */
h1, h3 {
    text-align: center;
    color: #293146;
}
.stTextArea textarea {
    background-color: #fffbe8 !important;          /* Pastel yellow box */
    border: 2px solid #ffe066 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    color: #374151 !important;
    line-height: 1.52 !important;
    min-height: 140px !important;
    padding: 12px !important;
    box-shadow: 0 3px 12px #ffe06633;
    transition: border-color 0.2s;
}
.stTextArea textarea:focus {
    border-color: #ffd600 !important;
    box-shadow: 0 0 8px #fff8d6;
}
/* Prediction */
.real {
    color: #36c16e;
    font-weight: bold;
}
.fake {
    color: #ec4747;
    font-weight: bold;
}
.confidence {
    color: #555c73;
    font-size: 1.09em;
    text-align: center;
    margin-top: 7px;
}
.stProgress > div > div > div > div {
    background-color: #36c16e !important;
}
.stButton > button {
    background: linear-gradient(90deg, #43e97b 0%, #38bdf8 100%);
    color: #213240 !important;
    font-weight: 700 !important;
    font-size: 18px !important;
    border-radius: 9px !important;
    padding: 0.45em 2.2em !important;
    margin: 1.3em auto 0em auto !important;
    border: none;
    transition: background 0.3s, color 0.3s;
    box-shadow: 0 6px 12px #38bdf823;
    display: block;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #38bdf8 0%, #43e97b 100%);
}
.stRadio label {
    color: #525375 !important;
    font-size: 17px !important;
    font-weight: 430 !important;
}
footer {
    text-align: center;
    font-size: 0.9em;
    color: #aeb6c1;
    padding-top: 2.3rem;
}
</style>
""", unsafe_allow_html=True)

# --- Header and Description ---
st.markdown("<h1>📰 Fake News Detector</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color:#475569; font-size:20px;'>Enter your news! See instantly if it's <b>REAL</b> or <b>FAKE</b> with confidence.</p>", unsafe_allow_html=True)

# --- News Input Area ---
st.markdown("<div style='margin-bottom:-15px'></div>", unsafe_allow_html=True)
news_text = st.text_area(
    "Paste or type your news headline or article below:",
    height=140,
    placeholder="e.g. 'NASA confirms successful Moon landing for Artemis II...'"
)

# --- Button centered below ---
col1, col2, col3 = st.columns([1, 2.2, 1])
with col2:
    predict = st.button("🚦 Predict")

# --- Prediction output ---
if predict:
    if news_text.strip():
        label, confidence = predict_news(news_text)
        emoji = "✅" if label == "REAL" else "❌"
        label_class = "real" if label == "REAL" else "fake"

        st.markdown(
            f"<h3 class='{label_class}' style='margin-top:26px;margin-bottom:10px;text-align:center;'>{emoji} {label}</h3>",
            unsafe_allow_html=True
        )
        if confidence is not None:
            st.markdown(
                f"<div class='confidence'>Confidence: <b>{confidence:.1f}%</b></div>",
                unsafe_allow_html=True
            )
            st.progress(confidence/100)
        # Feedback radio for light interaction
        feedback = st.radio("Did the prediction match your expectation?", options=["👍 Yes", "👎 No"], index=None, horizontal=True)
        if feedback:
            st.success("Thank you for your feedback! 🙏")
    else:
        st.warning("⚠️ Please enter some news text before predicting.")

# --- Footer ---
st.markdown(
    "<footer>Minimal, modern, and calming — Powered by Machine Learning  🔍<br>Crafted with ❤️ for you.</footer>",
    unsafe_allow_html=True
)
