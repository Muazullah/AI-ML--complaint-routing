"""
ML Model Training Module for Complaint Routing System
Classical ML: Naive Bayes, Logistic Regression, Decision Tree
"""

import pandas as pd
import numpy as np
import pickle
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────
# TEXT PREPROCESSING
# ─────────────────────────────────────────────

STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "he", "him", "his", "himself", "she", "her", "hers",
    "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these",
    "those", "am", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the",
    "and", "but", "if", "or", "because", "as", "until", "while", "of", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "can", "will",
    "just", "should", "now",
}


def preprocess_text(text):
    """Clean and normalize complaint text."""
    text = str(text).lower()
    text = re.sub(r"#\w+", " ", text)          # remove hashtags/order numbers
    text = re.sub(r"\$[\d,.]+", " price ", text)  # normalize prices
    text = re.sub(r"\d+", " number ", text)      # normalize numbers
    text = re.sub(r"[^\w\s]", " ", text)         # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


# ─────────────────────────────────────────────
# KEYWORD BANKS FOR EXPLAINABILITY & HYBRID ROUTING
# ─────────────────────────────────────────────

CATEGORY_KEYWORDS = {
    "Billing": [
        "bill", "charge", "charged", "payment", "refund", "invoice", "fee",
        "amount", "price", "transaction", "deducted", "overcharged", "billing",
        "subscription", "debit", "credit", "coupon", "discount", "tax", "receipt",
    ],
    "Delivery": [
        "deliver", "delivery", "shipped", "shipping", "package", "parcel",
        "tracking", "courier", "arrived", "transit", "dispatch", "shipment",
        "missing", "order", "received", "delayed", "late", "address", "driver",
    ],
    "Technical Support": [
        "app", "crash", "login", "password", "error", "website", "server",
        "account", "loading", "bug", "fix", "broken", "technical", "otp",
        "verification", "update", "notification", "api", "portal", "access",
    ],
    "Product Issues": [
        "product", "quality", "defective", "damaged", "wrong", "fake",
        "counterfeit", "material", "size", "color", "broken", "manufacturing",
        "description", "expired", "return", "exchange", "warranty", "item",
    ],
}

PRIORITY_WORDS = [
    "urgent", "immediately", "asap", "critical", "emergency",
    "right now", "important", "serious", "extreme", "furious",
    "outrageous", "unacceptable",
]

SENTIMENT_WORDS = {
    "Angry": ["furious", "outrageous", "unacceptable", "worst", "terrible", "horrible", "disgusting", "ridiculous"],
    "Negative": ["disappointed", "unhappy", "frustrated", "poor", "bad", "wrong", "issue", "problem", "complaint"],
    "Neutral": [],
}

AUTO_REPLIES = {
    "Billing": (
        "Dear Customer,\n\nThank you for reaching out to us. Your complaint has been received "
        "and forwarded to our **Billing Department** (billing@company.com).\n\n"
        "Our billing team will thoroughly review your case and respond within **24–48 business hours**. "
        "Please keep your ticket ID handy for reference.\n\n"
        "We apologize for any inconvenience caused.\n\nBest regards,\nCustomer Support Team"
    ),
    "Delivery": (
        "Dear Customer,\n\nThank you for contacting us. Your complaint has been forwarded to our "
        "**Delivery & Logistics Team** (delivery@company.com).\n\n"
        "We will track your shipment and provide you with an update within **12–24 hours**. "
        "If your package is missing, we will initiate an investigation immediately.\n\n"
        "We sincerely apologize for the inconvenience.\n\nBest regards,\nCustomer Support Team"
    ),
    "Technical Support": (
        "Dear Customer,\n\nThank you for reporting this issue. Your complaint has been escalated to our "
        "**Technical Support Team** (tech-support@company.com).\n\n"
        "A technical engineer will reach out to you within **4–8 hours** to resolve your issue. "
        "Please ensure your device/app is up to date.\n\n"
        "We apologize for the technical difficulties.\n\nBest regards,\nCustomer Support Team"
    ),
    "Product Issues": (
        "Dear Customer,\n\nThank you for informing us. Your complaint has been forwarded to our "
        "**Product Quality Assurance Team** (product-quality@company.com).\n\n"
        "We take product quality very seriously. Our team will investigate and respond within **24–48 hours**. "
        "You may be asked to provide photos of the product for faster resolution.\n\n"
        "We apologize for the inconvenience caused.\n\nBest regards,\nCustomer Support Team"
    ),
}


# ─────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────

def train_models(df):
    """Train all three classifiers on the dataset."""
    df["clean_text"] = df["complaint_text"].apply(preprocess_text)

    X = df["clean_text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )

    models = {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("clf", DecisionTreeClassifier(max_depth=20, random_state=42)),
        ]),
    }

    results = {}
    trained_models = {}

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")

        results[name] = {
            "accuracy": acc,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "report": classification_report(y_test, y_pred, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classes": pipeline.classes_.tolist(),
        }
        trained_models[name] = pipeline

    return trained_models, results, X_test, y_test


# ─────────────────────────────────────────────
# INFERENCE FUNCTIONS
# ─────────────────────────────────────────────

def detect_sentiment(text):
    text_lower = text.lower()
    for sentiment, words in SENTIMENT_WORDS.items():
        if any(w in text_lower for w in words):
            return sentiment
    return "Neutral"


def detect_priority(text):
    text_lower = text.lower()
    if any(w in text_lower for w in PRIORITY_WORDS):
        return "🔴 Urgent"
    return "🟢 Normal"


def extract_keywords(text, category, tfidf_vectorizer, top_n=8):
    """Extract top TF-IDF keywords that influenced the prediction."""
    clean = preprocess_text(text)
    try:
        vec = tfidf_vectorizer.transform([clean])
        feature_names = tfidf_vectorizer.get_feature_names_out()
        scores = vec.toarray()[0]
        top_indices = scores.argsort()[::-1][:top_n]
        keywords = [feature_names[i] for i in top_indices if scores[i] > 0]

        # Also include category-specific keyword matches
        cat_kws = [k for k in CATEGORY_KEYWORDS.get(category, []) if k in text.lower()]
        all_kws = list(dict.fromkeys(cat_kws + keywords))[:top_n]
        return all_kws
    except Exception:
        return [k for k in CATEGORY_KEYWORDS.get(category, []) if k in text.lower()][:top_n]


def hybrid_routing(text, ml_category, ml_confidence):
    """
    Hybrid: ML prediction + rule-based fallback.
    If confidence < threshold, apply keyword rules.
    """
    THRESHOLD = 0.50
    text_lower = text.lower()

    rule_category = None
    rule_score = 0

    for cat, keywords in CATEGORY_KEYWORDS.items():
        matches = sum(1 for k in keywords if k in text_lower)
        if matches > rule_score:
            rule_score = matches
            rule_category = cat

    if ml_confidence >= THRESHOLD:
        final_category = ml_category
        routing_note = f"✅ ML Routing (confidence: {ml_confidence:.0%})"
    else:
        if rule_category:
            final_category = rule_category
            routing_note = f"⚠️ Rule-Based Fallback (ML confidence too low: {ml_confidence:.0%})"
        else:
            final_category = ml_category
            routing_note = f"⚙️ ML Routing (low confidence: {ml_confidence:.0%})"

    return final_category, routing_note


def predict_complaint(text, model_pipeline, model_name="Naive Bayes"):
    """Full prediction pipeline with all features."""
    clean = preprocess_text(text)

    # Probabilities
    proba = model_pipeline.predict_proba([clean])[0]
    classes = model_pipeline.classes_
    ml_category = classes[np.argmax(proba)]
    ml_confidence = float(np.max(proba))

    # Confidence scores dict
    confidence_scores = {cls: float(p) for cls, p in zip(classes, proba)}

    # Hybrid routing
    final_category, routing_note = hybrid_routing(text, ml_category, ml_confidence)

    # Other features
    sentiment = detect_sentiment(text)
    priority = detect_priority(text)

    # Keyword extraction
    tfidf = model_pipeline.named_steps["tfidf"]
    keywords = extract_keywords(text, final_category, tfidf)

    # Explainability
    explanation = (
        f"Classified as **{final_category}** because of keywords: "
        + ", ".join([f"`{k}`" for k in keywords[:5]])
        if keywords
        else f"Classified as **{final_category}** based on overall text pattern."
    )

    auto_reply = AUTO_REPLIES[final_category]

    return {
        "category": final_category,
        "confidence": ml_confidence,
        "confidence_scores": confidence_scores,
        "sentiment": sentiment,
        "priority": priority,
        "keywords": keywords,
        "explanation": explanation,
        "routing_note": routing_note,
        "auto_reply": auto_reply,
    }


if __name__ == "__main__":
    from generate_dataset import generate_dataset

    print("Generating dataset...")
    df = generate_dataset(3000)
    df.to_csv("complaints_dataset.csv", index=False)

    print("Training models...")
    trained_models, results, X_test, y_test = train_models(df)

    for name, res in results.items():
        print(f"\n{name}: acc={res['accuracy']:.4f}, cv={res['cv_mean']:.4f}±{res['cv_std']:.4f}")

    # Save best model (Naive Bayes)
    with open("complaint_model.pkl", "wb") as f:
        pickle.dump({"models": trained_models, "results": results}, f)
    print("\nModels saved to complaint_model.pkl")
