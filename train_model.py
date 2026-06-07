"""
train_model.py — Download the UCI SMS Spam dataset, train Multinomial Naive Bayes
and Logistic Regression classifiers with TF-IDF features, evaluate them, and save
the best model + vectorizer to disk.

Run:
    python train_model.py
"""

import os
import io
import warnings
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")   # headless rendering
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report,
    roc_curve, precision_recall_curve,
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

SPAM_CSV        = os.path.join(DATA_DIR, "spam.csv")
MODEL_PATH      = os.path.join(MODEL_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
ENCODER_PATH    = os.path.join(MODEL_DIR, "label_encoder.pkl")
METRICS_PATH    = os.path.join(MODEL_DIR, "metrics.pkl")


# ── 1. Download / load dataset ───────────────────────────────────────────────
def load_dataset() -> pd.DataFrame:
    if not os.path.exists(SPAM_CSV):
        print("Downloading UCI SMS Spam dataset …")
        url = (
            "https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "00228/smsspamcollection.zip"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                with z.open("SMSSpamCollection") as f:
                    content = f.read().decode("latin-1")
            rows = []
            for line in content.strip().split("\n"):
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    rows.append({"label": parts[0].strip(), "message": parts[1].strip()})
            df = pd.DataFrame(rows)
            df.to_csv(SPAM_CSV, index=False)
            print(f"  Saved → {SPAM_CSV}  ({len(df):,} rows)")
        except Exception as e:
            print(f"  Download failed ({e}). Generating synthetic dataset …")
            df = _synthetic_dataset()
            df.to_csv(SPAM_CSV, index=False)
    else:
        df = pd.read_csv(SPAM_CSV, encoding="latin-1")
        # normalise column names from different source formats
        if "v1" in df.columns:
            df = df.rename(columns={"v1": "label", "v2": "message"})
        df = df[["label", "message"]].copy()

    # Tidy labels
    df["label"] = df["label"].str.strip().str.lower()
    df.dropna(subset=["label", "message"], inplace=True)
    df.drop_duplicates(subset="message", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Dataset: {len(df):,} messages | {df['label'].value_counts().to_dict()}")
    return df


def _synthetic_dataset() -> pd.DataFrame:
    """Fallback: 500 realistic synthetic messages (300 ham, 200 spam)."""
    spam_messages = [
        "WINNER!! You have been selected for a £1000 prize. Call 09061743810 to claim now!",
        "FREE entry in 2 a weekly comp to win FA Cup final tkts. Text FA to 87121",
        "Urgent! Your mobile number has won £500 prize. Call 09050000327 to collect.",
        "Congratulations! You have won a $1,000 Walmart gift card. Click here to claim.",
        "You have a guaranteed £900 prize! Call 09061743810 NOW to claim!",
        "Get cash now! Apply for up to £5000 in 1 hour. No credit checks. Call 08000930705.",
        "Claim your FREE ringtone now! Reply YES to 88888.",
        "Your account will be suspended! Verify now at http://phishing.example.com",
        "Earn £3000 a month from home! No experience needed. Call 0800321.",
        "XXX FREE video! Reply STOP to unsubscribe.",
        "Last chance to win £1000! Text WIN to 88888 now.",
        "SIX chances to win CASH! From 100 to 20,000 pounds txt CSH11 to 87575.",
        "You've been selected to receive a FREE iPhone 15. Limited time offer!",
        "URGENT: Your PayPal account has been limited. Login immediately!",
        "Congratulations! You are our lucky winner this week. Call 08712400700.",
        "We tried to call you. Call us back on 09066358152 to receive your prize.",
        "As a valued customer, please claim your reward at WAP.JAMBA.NET.",
        "FREE MESSAGE: Call FREEFONE 08006344447 for your chance to win.",
        "Send this to 10 people or you'll have bad luck for 7 years.",
        "DOUBLE your money with our exclusive investment scheme. Reply INVEST.",
    ] * 10
    ham_messages = [
        "Hey, are we still on for the movie tonight?",
        "Can you pick up some milk on your way home?",
        "The meeting has been rescheduled to 3pm tomorrow.",
        "Happy birthday! Hope you have a wonderful day.",
        "I'll be there in 10 minutes. Save me a seat.",
        "Did you see the game last night? Incredible finish!",
        "Thanks for the help yesterday, really appreciate it.",
        "Can you send me the report before end of day?",
        "Running a bit late, leaving now. See you soon.",
        "Don't forget we have dinner at mom's on Sunday.",
        "Just finished the project. Feels great to be done.",
        "Are you coming to the party this weekend?",
        "I left my keys at your place, can I pick them up?",
        "The kids had a great time at the park today.",
        "Let me know if you need anything from the store.",
    ] * 20
    import random
    random.shuffle(spam_messages)
    random.shuffle(ham_messages)
    rows  = [{"label": "spam", "message": m} for m in spam_messages[:200]]
    rows += [{"label": "ham",  "message": m} for m in ham_messages[:300]]
    return pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)


# ── 2. Preprocessing ─────────────────────────────────────────────────────────
from utils import preprocess_text, extract_features

def build_features(df: pd.DataFrame):
    print("\nPreprocessing text …")
    df["cleaned"] = df["message"].apply(preprocess_text)

    print("Extracting engineered features …")
    feat_df = df["message"].apply(lambda x: pd.Series(extract_features(x)))
    df = pd.concat([df, feat_df], axis=1)

    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df["label"])   # ham=0, spam=1
    print(f"  Classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return df, le


# ── 3. Vectorise ─────────────────────────────────────────────────────────────
def build_tfidf(X_train_text, X_test_text):
    print("\nFitting TF-IDF vectoriser (max_features=5000, ngram=(1,2)) …")
    vec = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    X_train_tfidf = vec.fit_transform(X_train_text)
    X_test_tfidf  = vec.transform(X_test_text)
    return vec, X_train_tfidf, X_test_tfidf


# ── 4. Train & evaluate ───────────────────────────────────────────────────────
def evaluate_model(name, model, X_test, y_test, threshold=0.5):
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    metrics = {
        "accuracy":  accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall":    recall_score(y_test, pred, zero_division=0),
        "f1":        f1_score(y_test, pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, prob),
        "cm":        confusion_matrix(y_test, pred),
        "prob":      prob,
        "pred":      pred,
        "threshold": threshold,
    }
    print(f"\n{'─'*50}")
    print(f"  {name} (threshold={threshold:.2f})")
    print(f"{'─'*50}")
    print(classification_report(y_test, pred, target_names=["Ham", "Spam"]))
    print(f"  ROC-AUC : {metrics['roc_auc']:.4f}")
    return metrics


def find_best_threshold(model, X_test, y_test):
    """Grid search over thresholds to maximise F1 for spam class."""
    prob = model.predict_proba(X_test)[:, 1]
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.3, 0.91, 0.05):
        pred = (prob >= t).astype(int)
        score = f1_score(y_test, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t  = t
    print(f"  Best threshold: {best_t:.2f}  →  F1 = {best_f1:.4f}")
    return round(best_t, 2)


# ── 5. Save plots ─────────────────────────────────────────────────────────────
def save_eda_plots(df: pd.DataFrame):
    plots_dir = os.path.join(BASE_DIR, "models")

    # Class distribution
    fig, ax = plt.subplots(figsize=(5, 3))
    counts = df["label"].value_counts()
    colors = ["#639922", "#E24B4A"]
    ax.bar(counts.index, counts.values, color=colors, width=0.5)
    ax.set_title("Class Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Label"); ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 20, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "class_dist.png"), dpi=100)
    plt.close()

    # Message length distribution
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, cls, color in zip(axes, ["ham", "spam"], ["#639922", "#E24B4A"]):
        data = df[df["label"] == cls]["msg_length"]
        ax.hist(data, bins=40, color=color, alpha=0.8, edgecolor="white")
        ax.set_title(f"{cls.upper()} message length", fontweight="bold")
        ax.set_xlabel("Characters"); ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "length_dist.png"), dpi=100)
    plt.close()
    print("  EDA plots saved.")


def save_eval_plots(nb_metrics, lr_metrics, y_test):
    plots_dir = os.path.join(BASE_DIR, "models")

    # Confusion matrix (NB)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, m, title in zip(axes, [nb_metrics, lr_metrics],
                             ["Naive Bayes", "Logistic Regression"]):
        sns.heatmap(m["cm"], annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Ham","Spam"], yticklabels=["Ham","Spam"])
        ax.set_title(f"{title}\n(acc={m['accuracy']:.3f})", fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "confusion_matrix.png"), dpi=100)
    plt.close()

    # ROC curve
    fig, ax = plt.subplots(figsize=(5, 4))
    for m, name, color in [
        (nb_metrics, "Naive Bayes", "#185FA5"),
        (lr_metrics, "Logistic Regression", "#993C1D"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, m["prob"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={m['roc_auc']:.3f})", color=color, lw=2)
    ax.plot([0,1],[0,1],"--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontweight="bold")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "roc_curve.png"), dpi=100)
    plt.close()

    # Precision-Recall curve
    fig, ax = plt.subplots(figsize=(5, 4))
    for m, name, color in [
        (nb_metrics, "Naive Bayes", "#185FA5"),
        (lr_metrics, "Logistic Regression", "#993C1D"),
    ]:
        prec, rec, _ = precision_recall_curve(y_test, m["prob"])
        ax.plot(rec, prec, label=f"{name} (F1={m['f1']:.3f})", color=color, lw=2)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves", fontweight="bold")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "pr_curve.png"), dpi=100)
    plt.close()
    print("  Evaluation plots saved.")


# ── 6. Main ───────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Spam Email Detection — Model Training")
    print("=" * 55)

    # Load
    df = load_dataset()
    df, le = build_features(df)

    # Train/test split
    X_text = df["cleaned"]
    y      = df["label_enc"]
    X_train_t, X_test_t, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )

    # Vectorise
    vec, X_train, X_test = build_tfidf(X_train_t, X_test_t)

    # ── Naive Bayes ──
    print("\nTraining Multinomial Naive Bayes …")
    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_train, y_train)
    nb_thresh = find_best_threshold(nb, X_test, y_test)
    nb_metrics = evaluate_model("Multinomial Naive Bayes", nb, X_test, y_test, nb_thresh)

    # ── Logistic Regression ──
    print("\nTraining Logistic Regression …")
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_thresh = find_best_threshold(lr, X_test, y_test)
    lr_metrics = evaluate_model("Logistic Regression", lr, X_test, y_test, lr_thresh)

    # Choose best model by F1
    best_model, best_name, best_thresh = (
        (nb, "Multinomial Naive Bayes", nb_thresh)
        if nb_metrics["f1"] >= lr_metrics["f1"]
        else (lr, "Logistic Regression", lr_thresh)
    )
    print(f"\n✓ Best model: {best_name} (F1={max(nb_metrics['f1'], lr_metrics['f1']):.4f})")

    # EDA & eval plots
    save_eda_plots(df)
    save_eval_plots(nb_metrics, lr_metrics, y_test)

    # Save artefacts
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vec,        VECTORIZER_PATH)
    joblib.dump(le,         ENCODER_PATH)

    # Save metrics dict for the Streamlit dashboard
    all_metrics = {
        "nb":         nb_metrics,
        "lr":         lr_metrics,
        "best_name":  best_name,
        "best_thresh": best_thresh,
        "dataset_size": len(df),
        "spam_count": int((df["label"] == "spam").sum()),
        "ham_count":  int((df["label"] == "ham").sum()),
        "feature_names": vec.get_feature_names_out().tolist(),
        "nb_log_prob":   nb.feature_log_prob_[1].tolist(),   # spam class
    }
    joblib.dump(all_metrics, METRICS_PATH)

    print(f"\nArtifacts saved to {MODEL_DIR}/")
    print("  spam_model.pkl")
    print("  tfidf_vectorizer.pkl")
    print("  label_encoder.pkl")
    print("  metrics.pkl")
    print("\n✅  Training complete! Run:  streamlit run app.py")


if __name__ == "__main__":
    main()
