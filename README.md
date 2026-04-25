# CineScore — Movie Sentiment Analyzer
A Streamlit web app for IMDB movie review sentiment analysis using your trained GloVe + LSTM model.

## Files in this zip
```
sentiment_app/
├── app.py              ← Streamlit web app
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
└── nlp_project.py      ← Your original training script (unchanged)
```

## ⚠️ You Must Add These Files (from your Colab training)
After running your NLP training script, download and place in this folder:
- `model.h5`          ← Your trained model (or model_finetuned.h5)
- `tokenizer.json`    ← Your tokenizer

---

## 🚀 Deployment Options

### Option 1: Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open browser at http://localhost:8501

---

### Option 2: Deploy on Streamlit Cloud (FREE, Recommended)

1. Create account at https://share.streamlit.io
2. Push this folder to a GitHub repo
3. Also upload `model.h5` and `tokenizer.json` to the same GitHub repo
4. Go to Streamlit Cloud → New App → select your repo → set `app.py` as main file
5. Click Deploy!

> ⚠️ Note: model.h5 may be large for GitHub (limit 100MB). If so, use Git LFS or host on Google Drive and load remotely.

---

### Option 3: Deploy on Hugging Face Spaces (FREE)

1. Create account at https://huggingface.co
2. New Space → select Streamlit SDK
3. Upload app.py, requirements.txt, model.h5, tokenizer.json
4. It auto-deploys!

---

### Option 4: Deploy on Render (FREE tier)

1. Push to GitHub
2. Go to https://render.com → New Web Service
3. Connect repo, set:
   - Build: `pip install -r requirements.txt`
   - Start: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Deploy!
