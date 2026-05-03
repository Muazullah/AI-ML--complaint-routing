"""
Complaint Routing System — Full Gradio Application
Classical ML | All Features | Professional UI
"""

import gradio as gr
import pandas as pd
import numpy as np
import pickle
import os
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from collections import Counter

# ─────────────────────────────────────────────
# BOOTSTRAP: Generate data & train if needed
# ─────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_dataset, DEPARTMENTS
from ml_model import (
    train_models,
    predict_complaint,
    preprocess_text,
    CATEGORY_KEYWORDS,
    AUTO_REPLIES,
)

MODEL_PATH = "complaint_model.pkl"
DATA_PATH = "complaints_dataset.csv"

print("⚙️  Loading dataset...")
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    df = generate_dataset(3000)
    df.to_csv(DATA_PATH, index=False)

print("🧠  Training models...")
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)
    TRAINED_MODELS = saved["models"]
    RESULTS = saved["results"]
else:
    TRAINED_MODELS, RESULTS, _, _ = train_models(df)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"models": TRAINED_MODELS, "results": RESULTS}, f)

print("✅  Ready!")

CATEGORY_ICONS = {
    "Billing": "💳",
    "Delivery": "🚚",
    "Technical Support": "🛠️",
    "Product Issues": "📦",
}

PRIORITY_COLOR = {"🔴 Urgent": "#ef4444", "🟢 Normal": "#22c55e"}
SENTIMENT_COLOR = {"Angry": "#ef4444", "Negative": "#f97316", "Neutral": "#6b7280"}

SAMPLE_COMPLAINTS = {
    "💳 Billing": "I was charged twice for the same order #54321. My bank statement shows a duplicate payment of $89.99 and I need a refund immediately!",
    "🚚 Delivery": "My order #67890 was supposed to arrive 5 days ago but tracking shows it's still in transit. The delivery is critically delayed and I need it urgently.",
    "🛠️ Technical": "The app keeps crashing every time I try to log in. I've tried resetting my password but the OTP is not being received. This is very frustrating!",
    "📦 Product": "I received a completely wrong product. The item I got is a different color and size from what I ordered. The quality is also very poor and nothing like the photos.",
}

# ─────────────────────────────────────────────
# CHART HELPERS
# ─────────────────────────────────────────────

def make_confidence_chart(confidence_scores):
    categories = list(confidence_scores.keys())
    values = [confidence_scores[c] * 100 for c in categories]
    colors = ["#6366f1" if v == max(values) else "#e2e8f0" for v in values]

    fig = go.Figure(go.Bar(
        x=categories,
        y=values,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title="Confidence Scores by Category",
        yaxis_title="Confidence (%)",
        yaxis=dict(range=[0, 115]),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=13),
        margin=dict(t=50, b=20, l=20, r=20),
        height=300,
    )
    return fig


def make_volume_trend_chart(dataframe):
    dataframe = dataframe.copy()
    dataframe["submission_date"] = pd.to_datetime(dataframe["submission_date"])
    monthly = (
        dataframe.groupby([dataframe["submission_date"].dt.to_period("M"), "category"])
        .size()
        .reset_index(name="count")
    )
    monthly["submission_date"] = monthly["submission_date"].astype(str)

    fig = px.line(
        monthly,
        x="submission_date",
        y="count",
        color="category",
        markers=True,
        title="Monthly Complaint Volume by Category",
        color_discrete_map={
            "Billing": "#6366f1",
            "Delivery": "#f59e0b",
            "Technical Support": "#10b981",
            "Product Issues": "#ef4444",
        },
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12),
        legend_title="Category",
        xaxis_title="Month",
        yaxis_title="Number of Complaints",
        margin=dict(t=50, b=30),
        height=350,
    )
    return fig


def make_category_pie(dataframe):
    counts = dataframe["category"].value_counts()
    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.45,
        marker_colors=["#6366f1", "#f59e0b", "#10b981", "#ef4444"],
    ))
    fig.update_layout(
        title="Complaint Distribution",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=13),
        height=300,
        margin=dict(t=50, b=20),
    )
    return fig


def make_sentiment_chart(dataframe):
    counts = dataframe["sentiment"].value_counts()
    color_map = {"Angry": "#ef4444", "Negative": "#f97316", "Neutral": "#64748b"}
    colors = [color_map.get(s, "#6366f1") for s in counts.index]

    fig = go.Figure(go.Bar(
        x=counts.index,
        y=counts.values,
        marker_color=colors,
        text=counts.values,
        textposition="outside",
    ))
    fig.update_layout(
        title="Sentiment Distribution",
        yaxis_title="Count",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=13),
        height=280,
        margin=dict(t=50, b=20),
    )
    return fig


def make_model_comparison_chart():
    names = list(RESULTS.keys())
    accs = [RESULTS[n]["accuracy"] * 100 for n in names]
    cvs = [RESULTS[n]["cv_mean"] * 100 for n in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Test Accuracy", x=names, y=accs,
                         marker_color="#6366f1", text=[f"{a:.1f}%" for a in accs], textposition="outside"))
    fig.add_trace(go.Bar(name="CV Mean Accuracy", x=names, y=cvs,
                         marker_color="#10b981", text=[f"{a:.1f}%" for a in cvs], textposition="outside"))
    fig.update_layout(
        barmode="group",
        title="Model Performance Comparison",
        yaxis=dict(range=[0, 115], title="Accuracy (%)"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=13),
        height=320,
        margin=dict(t=50, b=30),
    )
    return fig


# ─────────────────────────────────────────────
# MAIN PREDICTION FUNCTION
# ─────────────────────────────────────────────

def classify_complaint(complaint_text, model_choice):
    if not complaint_text or len(complaint_text.strip()) < 10:
        return (
            "⚠️ Please enter a complaint (at least 10 characters).",
            "", "", "", "", "", None, "",
        )

    model = TRAINED_MODELS[model_choice]
    result = predict_complaint(complaint_text, model, model_choice)

    cat = result["category"]
    icon = CATEGORY_ICONS.get(cat, "📋")
    conf = result["confidence"]
    sentiment = result["sentiment"]
    priority = result["priority"]
    keywords = result["keywords"]
    explanation = result["explanation"]
    routing_note = result["routing_note"]
    auto_reply = result["auto_reply"]
    dept_email = DEPARTMENTS.get(cat, "support@company.com")

    # ── Category card
    category_html = f"""
    <div style="background:linear-gradient(135deg,#1e1b4b,#312e81);border-radius:16px;padding:24px;text-align:center;color:white;">
      <div style="font-size:52px;margin-bottom:8px;">{icon}</div>
      <div style="font-size:24px;font-weight:700;letter-spacing:0.5px;">{cat}</div>
      <div style="margin-top:12px;background:rgba(255,255,255,0.15);border-radius:8px;padding:6px 16px;display:inline-block;">
        Confidence: <strong>{conf:.1%}</strong>
      </div>
    </div>"""

    # ── Routing card
    priority_color = "#ef4444" if "Urgent" in priority else "#22c55e"
    sentiment_color = SENTIMENT_COLOR.get(sentiment, "#6b7280")
    routing_html = f"""
    <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:16px;padding:20px;">
      <h3 style="margin:0 0 16px;color:#1e293b;font-size:16px;">📍 Routing Decision</h3>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
        <div style="background:white;border-radius:10px;padding:12px;border:1px solid #e2e8f0;">
          <div style="font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:1px;">Department</div>
          <div style="font-size:15px;font-weight:600;color:#1e293b;margin-top:4px;">{icon} {cat}</div>
        </div>
        <div style="background:white;border-radius:10px;padding:12px;border:1px solid #e2e8f0;">
          <div style="font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:1px;">Email</div>
          <div style="font-size:13px;font-weight:500;color:#6366f1;margin-top:4px;">{dept_email}</div>
        </div>
        <div style="background:white;border-radius:10px;padding:12px;border:1px solid #e2e8f0;">
          <div style="font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:1px;">Priority</div>
          <div style="font-size:15px;font-weight:600;color:{priority_color};margin-top:4px;">{priority}</div>
        </div>
        <div style="background:white;border-radius:10px;padding:12px;border:1px solid #e2e8f0;">
          <div style="font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:1px;">Sentiment</div>
          <div style="font-size:15px;font-weight:600;color:{sentiment_color};margin-top:4px;">{sentiment}</div>
        </div>
      </div>
      <div style="margin-top:12px;background:#f0f9ff;border-radius:8px;padding:10px;font-size:13px;color:#0369a1;">
        {routing_note}
      </div>
    </div>"""

    # ── Keywords
    kw_pills = "".join([
        f'<span style="background:#ede9fe;color:#6d28d9;padding:4px 12px;border-radius:20px;font-size:13px;margin:3px;display:inline-block;">{k}</span>'
        for k in keywords
    ])
    keywords_html = f"""
    <div style="background:#fefce8;border:1px solid #fef08a;border-radius:12px;padding:16px;">
      <h3 style="margin:0 0 12px;color:#713f12;font-size:15px;">🔑 Extracted Keywords</h3>
      <div>{kw_pills if kw_pills else "<em style='color:#64748b'>No strong keywords found</em>"}</div>
    </div>"""

    # ── Explanation
    explain_html = f"""
    <div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:12px;padding:16px;">
      <h3 style="margin:0 0 8px;color:#14532d;font-size:15px;">🧠 Explainable AI (XAI)</h3>
      <p style="margin:0;color:#1a2e1a;font-size:14px;line-height:1.6;">{explanation}</p>
    </div>"""

    # ── Confidence chart
    conf_chart = make_confidence_chart(result["confidence_scores"])

    return (
        category_html,
        routing_html,
        keywords_html,
        explain_html,
        auto_reply,
        conf_chart,
    )


def load_sample(sample_key):
    return SAMPLE_COMPLAINTS.get(sample_key, "")


def get_analytics():
    trend_chart = make_volume_trend_chart(df)
    pie_chart = make_category_pie(df)
    sentiment_chart = make_sentiment_chart(df)
    model_chart = make_model_comparison_chart()

    stats_html = f"""
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:8px;">
      <div style="background:linear-gradient(135deg,#6366f1,#8b5cf6);color:white;border-radius:14px;padding:18px;text-align:center;">
        <div style="font-size:32px;font-weight:700;">{len(df):,}</div>
        <div style="font-size:13px;opacity:0.9;margin-top:4px;">Total Complaints</div>
      </div>
      <div style="background:linear-gradient(135deg,#10b981,#059669);color:white;border-radius:14px;padding:18px;text-align:center;">
        <div style="font-size:32px;font-weight:700;">4</div>
        <div style="font-size:13px;opacity:0.9;margin-top:4px;">Departments</div>
      </div>
      <div style="background:linear-gradient(135deg,#f59e0b,#d97706);color:white;border-radius:14px;padding:18px;text-align:center;">
        <div style="font-size:32px;font-weight:700;">{RESULTS['Naive Bayes']['accuracy']*100:.1f}%</div>
        <div style="font-size:13px;opacity:0.9;margin-top:4px;">Best Model Acc</div>
      </div>
      <div style="background:linear-gradient(135deg,#ef4444,#dc2626);color:white;border-radius:14px;padding:18px;text-align:center;">
        <div style="font-size:32px;font-weight:700;">{df[df['priority']=='Urgent'].shape[0]}</div>
        <div style="font-size:13px;opacity:0.9;margin-top:4px;">Urgent Cases</div>
      </div>
    </div>"""

    return stats_html, trend_chart, pie_chart, sentiment_chart, model_chart


# ─────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

body, .gradio-container {
    font-family: 'Inter', sans-serif !important;
    background: #f1f5f9 !important;
}

.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}

.app-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4c1d95 100%);
    border-radius: 20px;
    padding: 36px 40px;
    margin-bottom: 24px;
    color: white;
    text-align: center;
}

.app-header h1 {
    font-size: 32px;
    font-weight: 700;
    margin: 0 0 8px 0;
    letter-spacing: -0.5px;
}

.app-header p {
    font-size: 16px;
    opacity: 0.85;
    margin: 0;
}

.tab-nav button {
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    font-weight: 500 !important;
}

.gradio-textbox textarea {
    font-family: 'Inter', sans-serif !important;
    border-radius: 10px !important;
}

.classify-btn {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
}

.reply-box textarea {
    font-family: 'Inter', sans-serif !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
    background: #f8fafc !important;
    border-radius: 10px !important;
}
"""

with gr.Blocks(
    title="Complaint Routing System",
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="indigo",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    ),
) as demo:

    # Header
    gr.HTML("""
    <div class="app-header">
      <h1>🎯 Complaint Routing System</h1>
      <p>ML-Based Automatic Classification & Intelligent Routing · Classical Machine Learning · Explainable AI</p>
    </div>
    """)

    with gr.Tabs():

        # ── TAB 1: CLASSIFY ─────────────────────────────
        with gr.TabItem("🔍 Classify Complaint"):
            with gr.Row():
                with gr.Column(scale=5):
                    complaint_input = gr.Textbox(
                        label="📝 Enter Customer Complaint",
                        placeholder="Type or paste a customer complaint here...",
                        lines=5,
                        elem_classes=["gradio-textbox"],
                    )
                    with gr.Row():
                        model_selector = gr.Dropdown(
                            choices=["Naive Bayes", "Logistic Regression", "Decision Tree"],
                            value="Naive Bayes",
                            label="🤖 Select ML Model",
                        )
                        sample_selector = gr.Dropdown(
                            choices=list(SAMPLE_COMPLAINTS.keys()),
                            label="📌 Load Sample Complaint",
                            value=None,
                        )
                    classify_btn = gr.Button(
                        "⚡ Classify & Route Complaint",
                        variant="primary",
                        elem_classes=["classify-btn"],
                        size="lg",
                    )

                with gr.Column(scale=4):
                    category_out = gr.HTML(label="Predicted Category")
                    routing_out = gr.HTML(label="Routing Information")

            gr.Markdown("---")

            with gr.Row():
                with gr.Column(scale=1):
                    keywords_out = gr.HTML(label="Keywords")
                    explain_out = gr.HTML(label="Explanation")
                with gr.Column(scale=1):
                    confidence_chart = gr.Plot(label="Confidence Scores")

            gr.Markdown("### 📧 Auto-Generated Response")
            auto_reply_out = gr.Textbox(
                label="Auto-Reply to Customer",
                lines=7,
                interactive=False,
                elem_classes=["reply-box"],
            )

        # ── TAB 2: ANALYTICS ────────────────────────────
        with gr.TabItem("📊 Analytics Dashboard"):
            refresh_btn = gr.Button("🔄 Load Analytics", variant="primary", size="lg")
            stats_html = gr.HTML()
            with gr.Row():
                pie_chart = gr.Plot()
                sentiment_chart = gr.Plot()
            trend_chart = gr.Plot()
            model_chart = gr.Plot()

        # ── TAB 3: DATASET ──────────────────────────────
        with gr.TabItem("📋 Dataset Explorer"):
            gr.Markdown("### 📂 Complaints Dataset (3000 records)")
            with gr.Row():
                cat_filter = gr.Dropdown(
                    choices=["All"] + sorted(df["category"].unique().tolist()),
                    value="All",
                    label="Filter by Category",
                )
                priority_filter = gr.Dropdown(
                    choices=["All", "Urgent", "Normal"],
                    value="All",
                    label="Filter by Priority",
                )
                sentiment_filter = gr.Dropdown(
                    choices=["All"] + sorted(df["sentiment"].unique().tolist()),
                    value="All",
                    label="Filter by Sentiment",
                )
            dataset_table = gr.Dataframe(
                value=df[["ticket_id", "complaint_text", "category", "priority", "sentiment", "submission_date"]].head(50),
                label="Complaints (showing up to 50 rows)",
                wrap=True,
            )
            filter_btn = gr.Button("🔍 Apply Filters", variant="secondary")

        # ── TAB 4: MODEL INFO ───────────────────────────
        with gr.TabItem("🧠 Model Information"):
            model_info_rows = []
            for name, res in RESULTS.items():
                model_info_rows.append({
                    "Model": name,
                    "Test Accuracy": f"{res['accuracy']*100:.2f}%",
                    "CV Mean": f"{res['cv_mean']*100:.2f}%",
                    "CV Std": f"{res['cv_std']*100:.4f}",
                    "Recommended": "✅ Yes" if name == "Naive Bayes" else "—",
                })
            gr.Dataframe(
                value=pd.DataFrame(model_info_rows),
                label="Model Performance Summary",
            )
            gr.Markdown("""
### ⚙️ Feature Engineering
- **TF-IDF Vectorization**: `max_features=5000`, `ngram_range=(1,2)`, `sublinear_tf=True`
- **Text Preprocessing**: Lowercasing, number normalization, stopword removal, punctuation cleaning
- **Hybrid Routing**: ML prediction + rule-based fallback when confidence < 50%

### 🔑 Category Keywords
| Department | Key Terms |
|---|---|
| 💳 Billing | charge, refund, invoice, payment, overcharged, fee... |
| 🚚 Delivery | delivered, shipment, tracking, courier, transit, package... |
| 🛠️ Technical | app, crash, login, error, password, server, OTP... |
| 📦 Product | defective, quality, damaged, counterfeit, wrong item... |

### 🧠 Explainable AI
The system explains every prediction by showing the top TF-IDF keywords that influenced the classification decision.

### 📊 Classical ML Algorithms Used
1. **Naive Bayes** (MultinomialNB) — Best for text classification ⭐ Recommended
2. **Logistic Regression** — Linear classifier with probability outputs
3. **Decision Tree** — Rule-based, highly interpretable
            """)

    # ─────────────────────────────────────────────
    # EVENT HANDLERS
    # ─────────────────────────────────────────────

    def handle_classify(text, model_name):
        res = classify_complaint(text, model_name)
        return res[0], res[1], res[2], res[3], res[4], res[5]

    classify_btn.click(
        fn=handle_classify,
        inputs=[complaint_input, model_selector],
        outputs=[category_out, routing_out, keywords_out, explain_out, auto_reply_out, confidence_chart],
    )

    sample_selector.change(
        fn=load_sample,
        inputs=[sample_selector],
        outputs=[complaint_input],
    )

    def handle_analytics():
        s, trend, pie, sent, model = get_analytics()
        return s, trend, pie, sent, model

    refresh_btn.click(
        fn=handle_analytics,
        inputs=[],
        outputs=[stats_html, trend_chart, pie_chart, sentiment_chart, model_chart],
    )

    def handle_filter(cat, priority, sentiment):
        filtered = df.copy()
        if cat != "All":
            filtered = filtered[filtered["category"] == cat]
        if priority != "All":
            filtered = filtered[filtered["priority"] == priority]
        if sentiment != "All":
            filtered = filtered[filtered["sentiment"] == sentiment]
        return filtered[["ticket_id", "complaint_text", "category", "priority", "sentiment", "submission_date"]].head(50)

    filter_btn.click(
        fn=handle_filter,
        inputs=[cat_filter, priority_filter, sentiment_filter],
        outputs=[dataset_table],
    )


if __name__ == "__main__":
    demo.launch(server_port=7860, share=False)
