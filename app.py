import streamlit as st
import numpy as np
import re
import os

# ── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="CineScore — Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0a0a0f;
    color: #e8e0d5;
}

.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 3.8rem;
    font-weight: 900;
    color: #f5c842;
    text-align: center;
    letter-spacing: -2px;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}

.sub-title {
    text-align: center;
    color: #8a8070;
    font-size: 1rem;
    font-weight: 300;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 2.5rem;
}

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #f5c842, transparent);
    margin: 1.5rem 0;
}

.result-card {
    background: #13131a;
    border: 1px solid #2a2a38;
    border-radius: 12px;
    padding: 1.8rem;
    margin-top: 1.5rem;
}

.result-positive {
    border-left: 4px solid #4ade80;
}

.result-negative {
    border-left: 4px solid #f87171;
}

.result-label {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
}

.score-bar-bg {
    background: #1e1e2e;
    border-radius: 99px;
    height: 10px;
    margin: 0.8rem 0;
}

.score-bar-fill {
    border-radius: 99px;
    height: 10px;
    transition: width 0.5s ease;
}

.score-pos { background: linear-gradient(90deg, #22c55e, #4ade80); }
.score-neg { background: linear-gradient(90deg, #ef4444, #f87171); }

.stat-box {
    background: #13131a;
    border: 1px solid #2a2a38;
    border-radius: 10px;
    padding: 1.2rem;
    text-align: center;
}

.stat-num {
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    color: #f5c842;
}

.stat-label {
    font-size: 0.75rem;
    color: #6b6060;
    text-transform: uppercase;
    letter-spacing: 2px;
}

div[data-testid="stTextArea"] textarea {
    background: #13131a !important;
    color: #e8e0d5 !important;
    border: 1px solid #2a2a38 !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: #f5c842 !important;
    box-shadow: 0 0 0 2px rgba(245,200,66,0.15) !important;
}

.stButton > button {
    background: #f5c842 !important;
    color: #0a0a0f !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.7rem 2rem !important;
    width: 100%;
    letter-spacing: 1px;
    text-transform: uppercase;
    transition: all 0.2s;
}

.stButton > button:hover {
    background: #ffe06e !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 24px rgba(245,200,66,0.3) !important;
}

.example-btn > button {
    background: transparent !important;
    color: #8a8070 !important;
    border: 1px solid #2a2a38 !important;
    font-size: 0.82rem !important;
    padding: 0.4rem 1rem !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
    font-weight: 400 !important;
}

.notice-box {
    background: #1a1a10;
    border: 1px solid #3a3010;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    color: #a09060;
    font-size: 0.88rem;
}

footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────
st.markdown('<div class="main-title">CineScore</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">IMDB Movie Review Sentiment Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ── Model Loading ─────────────────────────────────────────
@st.cache_resource
def load_model_and_tokenizer():
    """Load the trained model and tokenizer."""
    import json
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    errors = []

    # Load tokenizer
    tokenizer = None
    if os.path.exists('tokenizer.json'):
        with open('tokenizer.json', 'r') as f:
            tokenizer = tokenizer_from_json(f.read())
    else:
        errors.append("tokenizer.json not found")

    # Load model (try fine-tuned first, then frozen)
    model = None
    for model_path in ['model.h5', 'model_finetuned.h5', 'model_frozen.h5']:
        if os.path.exists(model_path):
            model = load_model(model_path)
            break
    if model is None:
        errors.append("No model file found (model.h5 / model_finetuned.h5 / model_frozen.h5)")

    return model, tokenizer, errors

def preprocess(text):
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return re.sub(r'\s+', ' ', text.lower().strip())

def predict_sentiment(review_text, model, tokenizer, max_len=200):
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    cleaned = preprocess(review_text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')
    score = float(model.predict(padded, verbose=0)[0][0])
    label = "POSITIVE" if score >= 0.5 else "NEGATIVE"
    confidence = score if score >= 0.5 else 1 - score
    return score, label, confidence

# ── Load Model ────────────────────────────────────────────
with st.spinner("Loading model..."):
    model, tokenizer, load_errors = load_model_and_tokenizer()

model_loaded = model is not None and tokenizer is not None

if not model_loaded:
    st.markdown("""
    <div class="notice-box">
    ⚠️ <strong>Model files not detected.</strong> To use this app:<br><br>
    Place the following files in the <strong>same folder as app.py</strong>:<br>
    &nbsp;&nbsp;• <code>model.h5</code> (or <code>model_finetuned.h5</code>)<br>
    &nbsp;&nbsp;• <code>tokenizer.json</code><br><br>
    These are generated by running your NLP training script.
    </div>
    """, unsafe_allow_html=True)
    st.info("👆 Follow the **Setup Steps** below to train your model and place files correctly.")

# ── Example Reviews ───────────────────────────────────────
EXAMPLES = {
    "🎉 Masterpiece": "Absolutely stunning film! The direction was masterful and performances breathtaking. A true cinematic achievement.",
    "😤 Terrible": "Total waste of time. Boring plot, terrible acting, the ending made absolutely no sense whatsoever.",
    "😐 Mixed": "It's a good movie from the story standpoint but the screenplay was pathetic and pacing dragged.",
    "🌟 Excellent": "One of the greatest films I have ever seen. A true cinematic masterpiece with unforgettable performances!",
    "💸 Disappointing": "Poorly written script, bad pacing, and CGI was embarrassingly cheap for such a big budget production.",
}

st.markdown("### ✍️ Enter Your Review")

col1, col2, col3, col4, col5 = st.columns(5)
cols = [col1, col2, col3, col4, col5]
example_keys = list(EXAMPLES.keys())

if 'review_text' not in st.session_state:
    st.session_state['review_text'] = ""

for i, col in enumerate(cols):
    with col:
        st.markdown('<div class="example-btn">', unsafe_allow_html=True)
        if st.button(example_keys[i], key=f"ex_{i}"):
            st.session_state['review_text'] = EXAMPLES[example_keys[i]]
        st.markdown('</div>', unsafe_allow_html=True)

review_input = st.text_area(
    label="",
    value=st.session_state['review_text'],
    height=140,
    placeholder="Type or paste a movie review here... (e.g. 'The film was absolutely breathtaking with stunning visuals and a gripping story.')",
    key="review_area"
)

analyze_clicked = st.button("🎬 Analyze Sentiment", use_container_width=True)

# ── Prediction ────────────────────────────────────────────
if analyze_clicked:
    if not review_input.strip():
        st.warning("Please enter a review to analyze.")
    elif not model_loaded:
        st.error("Model not loaded. Please add model files and restart.")
    else:
        with st.spinner("Analyzing..."):
            score, label, confidence = predict_sentiment(review_input, model, tokenizer)

        is_pos = label == "POSITIVE"
        emoji = "😊" if is_pos else "😞"
        card_class = "result-positive" if is_pos else "result-negative"
        bar_class = "score-pos" if is_pos else "score-neg"
        color = "#4ade80" if is_pos else "#f87171"
        bar_width = int(confidence * 100)

        st.markdown(f"""
        <div class="result-card {card_class}">
            <div class="result-label" style="color:{color};">{emoji} {label}</div>
            <div style="color:#8a8070; font-size:0.85rem; margin-top:0.3rem;">
                Confidence: <strong style="color:{color};">{confidence*100:.1f}%</strong> &nbsp;|&nbsp; Raw Score: <strong style="color:#e8e0d5;">{score:.4f}</strong>
            </div>
            <div class="score-bar-bg">
                <div class="score-bar-fill {bar_class}" style="width:{bar_width}%;"></div>
            </div>
            <div style="color:#6b6060; font-size:0.8rem;">0.0 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.0</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        word_count = len(review_input.split())
        with c1:
            st.markdown(f'<div class="stat-box"><div class="stat-num">{word_count}</div><div class="stat-label">Words</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-box"><div class="stat-num">{score:.3f}</div><div class="stat-label">Raw Score</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="stat-box"><div class="stat-num">{confidence*100:.1f}%</div><div class="stat-label">Confidence</div></div>', unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#3a3a4a; font-size:0.8rem; padding-bottom:1rem;">
    Trained on IMDB 50K Dataset · GloVe 100d Embeddings · Bi-LSTM Architecture
</div>
""", unsafe_allow_html=True)
