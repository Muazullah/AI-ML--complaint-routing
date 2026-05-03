# 🎯 Complaint Routing System (ML-Based)

## Quick Start
```bash
pip install -r requirements.txt
python app.py
```
Then open http://localhost:7860 in your browser.

## Project Structure
| File | Description |
|---|---|
| `app.py` | Main Gradio application (run this) |
| `ml_model.py` | ML training, prediction, and all feature logic |
| `generate_dataset.py` | 3000-record dataset generator |
| `complaints_dataset.csv` | Pre-generated labeled dataset |
| `requirements.txt` | Python dependencies |

## Features
- ✅ Complaint classification (Billing / Delivery / Technical / Product)
- ✅ 3 ML models: Naive Bayes, Logistic Regression, Decision Tree
- ✅ Confidence score output with bar chart
- ✅ Priority detection (Urgent / Normal)
- ✅ Sentiment analysis (Angry / Negative / Neutral)
- ✅ TF-IDF keyword extraction
- ✅ Explainable AI (XAI) — why was it classified this way?
- ✅ Hybrid routing (ML + rule-based fallback)
- ✅ Auto-reply email generator
- ✅ Complaint volume trend analysis
- ✅ Analytics dashboard with 4 charts
- ✅ Dataset explorer with filters
