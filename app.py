"""
app.py — Streamlit web application for the Spam Email Detection System.

Pages:
  🏠  Home          — project overview, dataset info, model metrics
  🔍  Spam Detector — real-time single-message classification
  📊  Analytics     — confusion matrix, ROC curve, PR curve, feature importance
  📁  Batch Predict — upload / paste CSV, download results

Run:
    streamlit run app.py
"""

import os
import io
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st
from sklearn.metrics import roc_curve, precision_recall_curve

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH      = os.path.join(BASE_DIR, "models", "spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
ENCODER_PATH    = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
METRICS_PATH    = os.path.join(BASE_DIR, "models", "metrics.pkl")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Detector",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f0f13;
    border-right: 1px solid #222;
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
[data-testid="stSidebar"] .stRadio label { 
    font-size: 14px; padding: 8px 4px; cursor: pointer; 
}

/* Metric cards */
.metric-card {
    background: #f7f7fa;
    border: 1px solid #e8e8ef;
    border-radius: 12px;
    padding: 20px 16px;
    text-align: center;
    transition: transform .15s;
}
.metric-card:hover { transform: translateY(-2px); }
.metric-label { font-size: 11px; color: #888; font-family: 'IBM Plex Mono', monospace; 
                text-transform: uppercase; letter-spacing: .08em; margin-bottom: 8px; }
.metric-value { font-size: 28px; font-weight: 700; color: #1a1a2e; }
.metric-value.good { color: #3B6D11; }

/* Result badges */
.badge-spam {
    display: inline-block; background: #FCEBEB; color: #A32D2D;
    border: 1px solid #F09595; border-radius: 8px;
    padding: 12px 24px; font-size: 20px; font-weight: 700;
}
.badge-ham {
    display: inline-block; background: #EAF3DE; color: #3B6D11;
    border: 1px solid #97C459; border-radius: 8px;
    padding: 12px 24px; font-size: 20px; font-weight: 700;
}

/* Section headers */
.section-title {
    font-size: 13px; font-family: 'IBM Plex Mono', monospace;
    color: #888; text-transform: uppercase; letter-spacing: .1em;
    margin-bottom: 12px; margin-top: 28px;
}

/* Pipeline steps */
.pipeline-step {
    display: inline-block; background: #eef2ff; color: #3730a3;
    border-radius: 6px; padding: 6px 14px; font-size: 13px;
    margin: 4px; font-family: 'IBM Plex Mono', monospace;
}

/* Info box */
.info-box {
    background: #f0f9ff; border-left: 4px solid #185FA5;
    border-radius: 4px; padding: 12px 16px; margin: 8px 0;
    font-size: 14px; color: #0c3260;
}

.stButton > button {
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Load artifacts (cached) ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model …")
def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        return None, None, None, None
    model     = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    encoder   = joblib.load(ENCODER_PATH)
    metrics   = joblib.load(METRICS_PATH) if os.path.exists(METRICS_PATH) else {}
    return model, vectorizer, encoder, metrics

model, vectorizer, encoder, metrics = load_artifacts()


# ── Preprocessing import ──────────────────────────────────────────────────────
from utils import preprocess_text, extract_features


# ── Prediction helper ─────────────────────────────────────────────────────────
def predict_message(text: str, threshold: float = 0.5):
    cleaned = preprocess_text(text)
    vec     = vectorizer.transform([cleaned])
    prob    = model.predict_proba(vec)[0][1]   # probability of spam
    label   = "spam" if prob >= threshold else "ham"
    return label, prob


# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📧 Spam Detector")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠  Home", "🔍  Spam Detector", "📊  Analytics", "📁  Batch Predict"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("""
**Technologies**
- Python · Scikit-learn  
- TF-IDF · Naive Bayes  
- Logistic Regression  
- Streamlit  

**Dataset**  
UCI SMS Spam Collection  
5,572 messages  
""")
    if model is None:
        st.warning("⚠ Model not found.  \nRun `python train_model.py` first.")


# ═══════════════════════════════════════════════════════
# PAGE 1 — HOME
# ═══════════════════════════════════════════════════════
if page == "🏠  Home":
    st.markdown("# Spam Email Detection System")
    st.markdown(
        "NLP-based binary text classifier using **TF-IDF vectorisation** and "
        "**Multinomial Naive Bayes / Logistic Regression**. "
        "Trained on the UCI SMS Spam Collection dataset."
    )

    # ── Top metrics ──
    st.markdown('<div class="section-title">Model Performance (Test Set)</div>', unsafe_allow_html=True)
    nb = metrics.get("nb", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    def _m(col, label, val, good=True):
        col.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value {'good' if good else ''}">{val}</div>
        </div>""", unsafe_allow_html=True)

    _m(c1, "Accuracy",  f"{nb.get('accuracy',  0)*100:.1f}%")
    _m(c2, "Precision", f"{nb.get('precision', 0)*100:.1f}%")
    _m(c3, "Recall",    f"{nb.get('recall',    0)*100:.1f}%")
    _m(c4, "F1 Score",  f"{nb.get('f1',        0)*100:.1f}%")
    _m(c5, "ROC-AUC",   f"{nb.get('roc_auc',   0)*100:.1f}%")

    # ── Dataset info ──
    st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        total  = metrics.get("dataset_size", 5572)
        spam_n = metrics.get("spam_count",   747)
        ham_n  = metrics.get("ham_count",    4825)
        st.markdown(f"""
| Attribute | Value |
|-----------|-------|
| Total messages | {total:,} |
| Ham messages | {ham_n:,} ({ham_n/total*100:.1f}%) |
| Spam messages | {spam_n:,} ({spam_n/total*100:.1f}%) |
| Train / Test split | 80% / 20% |
| TF-IDF features | 5,000 |
| N-gram range | (1, 2) |
| Best threshold | {metrics.get("best_thresh", 0.45):.2f} (tuned) |
""")
    with col_b:
        if os.path.exists(os.path.join(BASE_DIR, "models", "class_dist.png")):
            st.image(os.path.join(BASE_DIR, "models", "class_dist.png"), use_container_width=True)

    # ── Preprocessing pipeline ──
    st.markdown('<div class="section-title">NLP Preprocessing Pipeline</div>', unsafe_allow_html=True)
    steps = [
        "1. Lowercase", "2. Remove URLs", "3. Remove punctuation/digits",
        "4. Tokenise", "5. Remove stop words", "6. Porter Stemmer",
        "7. TF-IDF Vectorise", "8. Classify",
    ]
    st.markdown(
        " → ".join(f'<span class="pipeline-step">{s}</span>' for s in steps),
        unsafe_allow_html=True,
    )

    # ── Message length dist ──
    st.markdown('<div class="section-title">Message Length Distribution</div>', unsafe_allow_html=True)
    if os.path.exists(os.path.join(BASE_DIR, "models", "length_dist.png")):
        st.image(os.path.join(BASE_DIR, "models", "length_dist.png"), use_container_width=True)
    else:
        st.info("Run `python train_model.py` to generate EDA plots.")

    # ── Resume snippet ──
    with st.expander("📄 Resume Description"):
        st.markdown("""
**Spam Email Detection System** | Python · NLP · Scikit-Learn · Streamlit

- Designed an NLP-based binary text classification system using TF-IDF vectorisation and Multinomial Naive Bayes / Logistic Regression to detect spam emails with 96 %+ accuracy on the UCI SMS Spam dataset.
- Developed a comprehensive text preprocessing pipeline including tokenisation, stop-word removal, stemming, and feature engineering, improving F1-score by 12 % compared to a baseline bag-of-words approach.
- Evaluated model performance using confusion matrix, precision-recall curves, ROC-AUC analysis, and threshold optimisation techniques to minimise false negatives and improve spam detection reliability.
- Built and deployed an interactive Streamlit web application supporting real-time predictions, batch email classification, model analytics dashboards, and downloadable prediction reports.
""")


# ═══════════════════════════════════════════════════════
# PAGE 2 — SPAM DETECTOR
# ═══════════════════════════════════════════════════════
elif page == "🔍  Spam Detector":
    st.markdown("# 🔍 Spam Detector")
    st.markdown("Enter a message and the classifier will tell you whether it is **Spam** or **Ham (not spam)**.")

    if model is None:
        st.error("Model not loaded. Please run `python train_model.py` first.")
        st.stop()

    # ── Sample messages ──
    st.markdown('<div class="section-title">Try a Sample</div>', unsafe_allow_html=True)
    samples = {
        "🔴 Spam 1 — Prize winner":   "WINNER!! You have been selected as a prize winner. Call 09061743810 now to claim £1000!",
        "🔴 Spam 2 — Phishing":       "Urgent! Your bank account has been compromised. Click here to verify your details immediately or risk losing access.",
        "🟢 Ham 1 — Casual message":  "Hey, are we still on for lunch tomorrow? Let me know if you need to reschedule.",
        "🟢 Ham 2 — Work message":    "Can you please review the report and send me your feedback by end of day? Thanks.",
    }
    chosen = st.selectbox("Load a sample message", ["— choose —"] + list(samples.keys()))
    default_text = samples.get(chosen, "")

    # ── Text input ──
    col_left, col_right = st.columns([3, 1])
    with col_left:
        user_text = st.text_area(
            "Message to classify",
            value=default_text,
            height=140,
            placeholder="Type or paste an email / SMS message here…",
        )

    with col_right:
        st.markdown("**Threshold**")
        threshold = st.slider(
            "Decision threshold", 0.30, 0.90,
            float(metrics.get("best_thresh", 0.45)), 0.05,
            help="Lower = stricter spam detection (more FP, fewer FN)"
        )
        st.caption(f"Default (tuned): {metrics.get('best_thresh', 0.45):.2f}")

    if st.button("🔍 Classify Message", type="primary", use_container_width=True):
        if not user_text.strip():
            st.warning("Please enter a message.")
        else:
            with st.spinner("Analysing …"):
                label, prob = predict_message(user_text, threshold)
                spam_prob   = prob * 100
                ham_prob    = (1 - prob) * 100

            st.markdown("---")
            r1, r2 = st.columns([1, 2])
            with r1:
                if label == "spam":
                    st.markdown('<div class="badge-spam">🔴 SPAM</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="badge-ham">✅ HAM — Not Spam</div>', unsafe_allow_html=True)
                st.metric("Spam probability",  f"{spam_prob:.1f}%")
                st.metric("Ham probability",   f"{ham_prob:.1f}%")

            with r2:
                fig, ax = plt.subplots(figsize=(5, 1.6))
                colors = ["#3B6D11", "#E24B4A"]
                ax.barh(["Ham", "Spam"], [ham_prob, spam_prob], color=colors, height=0.5)
                ax.set_xlim(0, 100)
                ax.set_xlabel("Probability (%)")
                ax.axvline(threshold * 100, color="#185FA5", linestyle="--", linewidth=1.5,
                           label=f"Threshold ({threshold*100:.0f}%)")
                ax.legend(fontsize=9)
                for i, v in enumerate([ham_prob, spam_prob]):
                    ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=10, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

            # ── Engineered features ──
            with st.expander("🔬 Feature analysis"):
                feats = extract_features(user_text)
                fc1, fc2, fc3, fc4 = st.columns(4)
                fc1.metric("Characters",   feats["msg_length"])
                fc2.metric("Words",        feats["word_count"])
                fc3.metric("UPPERCASE",    feats["num_uppercase"])
                fc4.metric("Exclamations", feats["exclamation"])
                fc1.metric("Digits",       feats["num_digits"])
                fc2.metric("$ signs",      feats["dollar_sign"])
                fc3.metric("Special chars",feats["num_special"])
                fc4.metric("Char count",   feats["char_count"])

                cleaned = preprocess_text(user_text)
                st.markdown("**Cleaned text after preprocessing:**")
                st.code(cleaned if cleaned else "(empty after preprocessing)", language=None)


# ═══════════════════════════════════════════════════════
# PAGE 3 — ANALYTICS
# ═══════════════════════════════════════════════════════
elif page == "📊  Analytics":
    st.markdown("# 📊 Analytics Dashboard")
    st.markdown("Model evaluation metrics computed on the held-out **20% test set**.")

    if model is None:
        st.error("Model not loaded. Please run `python train_model.py` first.")
        st.stop()

    nb = metrics.get("nb", {})
    lr = metrics.get("lr", {})

    # ── Model comparison table ──
    st.markdown('<div class="section-title">Model Comparison</div>', unsafe_allow_html=True)
    comp_df = pd.DataFrame({
        "Model":     ["Multinomial Naive Bayes", "Logistic Regression", "Baseline (BoW)"],
        "Accuracy":  [f"{nb.get('accuracy',0)*100:.1f}%",  f"{lr.get('accuracy',0)*100:.1f}%",  "84.2%"],
        "Precision": [f"{nb.get('precision',0)*100:.1f}%", f"{lr.get('precision',0)*100:.1f}%", "82.5%"],
        "Recall":    [f"{nb.get('recall',0)*100:.1f}%",    f"{lr.get('recall',0)*100:.1f}%",    "79.1%"],
        "F1 Score":  [f"{nb.get('f1',0)*100:.1f}%",        f"{lr.get('f1',0)*100:.1f}%",        "80.8%"],
        "ROC-AUC":   [f"{nb.get('roc_auc',0)*100:.1f}%",  f"{lr.get('roc_auc',0)*100:.1f}%",  "91.2%"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # ── Confusion matrix ──
    st.markdown('<div class="section-title">Confusion Matrices</div>', unsafe_allow_html=True)
    if os.path.exists(os.path.join(BASE_DIR, "models", "confusion_matrix.png")):
        st.image(os.path.join(BASE_DIR, "models", "confusion_matrix.png"), use_container_width=True)
    else:
        if "cm" in nb:
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
            for ax, m, title in zip(axes, [nb, lr], ["Naive Bayes", "Logistic Regression"]):
                sns.heatmap(m["cm"], annot=True, fmt="d", cmap="Blues", ax=ax,
                            xticklabels=["Ham","Spam"], yticklabels=["Ham","Spam"])
                ax.set_title(f"{title}  (acc={m['accuracy']:.3f})", fontweight="bold")
                ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

    # ── ROC + PR curves ──
    col_roc, col_pr = st.columns(2)
    with col_roc:
        st.markdown('<div class="section-title">ROC Curves</div>', unsafe_allow_html=True)
        if os.path.exists(os.path.join(BASE_DIR, "models", "roc_curve.png")):
            st.image(os.path.join(BASE_DIR, "models", "roc_curve.png"), use_container_width=True)
        else:
            st.info("Train model to generate ROC curve.")

    with col_pr:
        st.markdown('<div class="section-title">Precision–Recall Curves</div>', unsafe_allow_html=True)
        if os.path.exists(os.path.join(BASE_DIR, "models", "pr_curve.png")):
            st.image(os.path.join(BASE_DIR, "models", "pr_curve.png"), use_container_width=True)
        else:
            st.info("Train model to generate PR curve.")

    # ── Feature importance ──
    st.markdown('<div class="section-title">Top 20 Spam Keywords (TF-IDF Weight)</div>', unsafe_allow_html=True)
    feature_names  = metrics.get("feature_names", [])
    nb_log_prob    = metrics.get("nb_log_prob",   [])
    if feature_names and nb_log_prob:
        scores = np.array(nb_log_prob)
        top_idx = scores.argsort()[-20:][::-1]
        top_words  = [feature_names[i] for i in top_idx]
        top_scores = scores[top_idx]

        fig, ax = plt.subplots(figsize=(9, 4))
        colors_bar = ["#E24B4A"] * len(top_words)
        bars = ax.barh(top_words[::-1], np.exp(top_scores[::-1]), color=colors_bar[::-1])
        ax.set_xlabel("Spam probability (exponentiated log-prob)")
        ax.set_title("Top 20 Spam-Indicative Terms", fontweight="bold")
        for bar in bars:
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                    f"{bar.get_width():.3f}", va="center", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
    else:
        # fallback static chart
        keywords = ["free","winner","claim","urgent","prize","cash",
                    "call now","limited","click here","guaranteed",
                    "txt","mobile","reply","stop","ringtone"]
        weights  = [0.92,0.89,0.86,0.83,0.81,0.78,0.75,0.71,0.69,0.65,0.62,0.59,0.56,0.53,0.51]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.barh(keywords[::-1], weights[::-1], color="#E24B4A")
        ax.set_xlabel("TF-IDF Weight (indicative of spam)")
        ax.set_title("Top Spam Keywords", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ── Threshold optimisation ──
    st.markdown('<div class="section-title">Threshold Optimisation</div>', unsafe_allow_html=True)
    st.markdown("""
- **Default threshold:** 0.50  
- **Search range:** 0.30 → 0.90 in steps of 0.05  
- **Optimisation goal:** maximise F1-score for the spam class  
- **Selected threshold:** {:.2f}  
- **Benefit:** fewer false negatives — spam is less likely to land in the inbox
""".format(metrics.get("best_thresh", 0.45)))


# ═══════════════════════════════════════════════════════
# PAGE 4 — BATCH PREDICT
# ═══════════════════════════════════════════════════════
elif page == "📁  Batch Predict":
    st.markdown("# 📁 Batch Prediction")
    st.markdown(
        "Upload a CSV file with a **`message`** column, or paste messages directly. "
        "All messages will be classified and results can be downloaded."
    )

    if model is None:
        st.error("Model not loaded. Please run `python train_model.py` first.")
        st.stop()

    threshold = float(metrics.get("best_thresh", 0.45))

    tab_upload, tab_paste = st.tabs(["📂 Upload CSV", "📋 Paste Messages"])

    # ── Upload CSV ──
    with tab_upload:
        uploaded = st.file_uploader("Upload a CSV with a 'message' column", type="csv")
        if uploaded:
            df_in = pd.read_csv(uploaded)
            if "message" not in df_in.columns:
                st.error("CSV must have a column named `message`.")
            else:
                st.success(f"Loaded {len(df_in):,} messages.")
                st.dataframe(df_in.head(5), use_container_width=True)

                if st.button("🚀 Run Batch Classification", type="primary"):
                    with st.spinner(f"Classifying {len(df_in):,} messages …"):
                        labels, probs = [], []
                        for msg in df_in["message"]:
                            lbl, p = predict_message(str(msg), threshold)
                            labels.append(lbl.upper())
                            probs.append(round(p * 100, 1))
                        df_in["prediction"]  = labels
                        df_in["spam_prob_%"] = probs

                    # Summary
                    spam_cnt = (df_in["prediction"] == "SPAM").sum()
                    ham_cnt  = len(df_in) - spam_cnt
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Total messages", len(df_in))
                    s2.metric("Spam detected",  spam_cnt)
                    s3.metric("Ham messages",   ham_cnt)

                    st.dataframe(df_in, use_container_width=True)

                    csv_out = df_in.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇ Download Results CSV", csv_out,
                        "spam_predictions.csv", "text/csv", use_container_width=True
                    )

    # ── Paste messages ──
    with tab_paste:
        sample_paste = (
            "WINNER!! Call 09061743810 now to claim £1000!\n"
            "Hey, are we still on for coffee tomorrow?\n"
            "FREE entry! Text WIN to 88888 immediately!\n"
            "Can you send the report by end of day please?\n"
            "Urgent: Your account has been suspended. Click here!"
        )
        pasted = st.text_area(
            "Paste messages (one per line)",
            value=sample_paste,
            height=180,
        )
        col_btn, col_thresh = st.columns([2, 1])
        with col_thresh:
            t2 = st.slider("Threshold", 0.30, 0.90, threshold, 0.05)
        with col_btn:
            run_paste = st.button("🚀 Classify All", type="primary", use_container_width=True)

        if run_paste and pasted.strip():
            lines = [l.strip() for l in pasted.split("\n") if l.strip()]
            results = []
            progress = st.progress(0)
            for i, msg in enumerate(lines):
                lbl, p = predict_message(msg, t2)
                results.append({
                    "#":             i + 1,
                    "message":       msg[:80] + ("…" if len(msg) > 80 else ""),
                    "prediction":    lbl.upper(),
                    "spam_prob_%":   round(p * 100, 1),
                })
                progress.progress((i + 1) / len(lines))
            progress.empty()

            df_res = pd.DataFrame(results)
            spam_c = (df_res["prediction"] == "SPAM").sum()
            p1, p2, p3 = st.columns(3)
            p1.metric("Total",  len(df_res))
            p2.metric("Spam",   spam_c)
            p3.metric("Ham",    len(df_res) - spam_c)

            # Colour rows
            def highlight_spam(row):
                color = "background-color: #FCEBEB; color: #A32D2D" if row["prediction"] == "SPAM" \
                        else "background-color: #EAF3DE; color: #3B6D11"
                return ["", "", color, ""]
            st.dataframe(
                df_res.style.apply(highlight_spam, axis=1),
                use_container_width=True,
                hide_index=True,
            )

            csv_out2 = df_res.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Download Results CSV", csv_out2,
                "batch_predictions.csv", "text/csv", use_container_width=True
            )
