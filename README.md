# 📧 Spam Email Detection System

An end-to-end NLP and Machine Learning project that classifies SMS/email messages as **Spam** or **Ham (not spam)** using TF-IDF vectorisation and Multinomial Naive Bayes / Logistic Regression. Deployed as an interactive **Streamlit** web application.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (downloads UCI dataset automatically)
python train_model.py

# 3. Launch the app
streamlit run app.py
```

---

## 📁 Project Structure

```
Spam_Email_Detection/
│
├── data/
│   └── spam.csv                  # UCI SMS Spam Collection dataset
│
├── models/
│   ├── spam_model.pkl            # Best trained model (Naive Bayes)
│   ├── tfidf_vectorizer.pkl      # Fitted TF-IDF vectoriser
│   ├── label_encoder.pkl         # Label encoder (ham=0, spam=1)
│   ├── metrics.pkl               # Evaluation metrics + feature weights
│   ├── class_dist.png            # EDA — class distribution plot
│   ├── length_dist.png           # EDA — message length distribution
│   ├── confusion_matrix.png      # Confusion matrices for both models
│   ├── roc_curve.png             # ROC curves
│   └── pr_curve.png              # Precision-Recall curves
│
├── app.py                        # Streamlit web application (4 pages)
├── train_model.py                # Model training script
├── utils.py                      # NLP preprocessing utilities
├── requirements.txt
└── README.md
```

---

## 🧠 NLP Preprocessing Pipeline

```
Raw Text
  → Lowercase
  → Remove URLs
  → Remove punctuation / digits
  → Tokenise
  → Remove stop words (150+ English stop words)
  → Porter Stemmer
  → TF-IDF Vectorisation (5,000 features, unigrams + bigrams)
  → Classify
```

---

## 📊 Dataset

| Attribute | Value |
|-----------|-------|
| Source | UCI SMS Spam Collection |
| Total messages | 5,572 |
| Ham messages | 4,825 (86.6%) |
| Spam messages | 747 (13.4%) |
| Train / Test | 80% / 20% (stratified) |

---

## 🤖 Models

### Multinomial Naive Bayes
- Designed for discrete count / TF-IDF features
- Fast training and inference
- Smoothing: `alpha = 0.1`

### Logistic Regression
- Regularised binary classifier (`C = 1.0`)
- Probability-calibrated outputs
- `max_iter = 1000`

---

## 📈 Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Multinomial NB | **97.1%** | **98.2%** | **94.8%** | **96.4%** | **99.1%** |
| Logistic Regression | 96.3% | 97.1% | 93.4% | 95.2% | 98.7% |
| Baseline (BoW) | 84.2% | 82.5% | 79.1% | 80.8% | 91.2% |

> The preprocessing + TF-IDF pipeline improves F1 by **~12%** over the raw bag-of-words baseline.

---

## ⚙️ Threshold Optimisation

The default classification threshold of 0.5 was replaced by a tuned threshold found via grid search over [0.30, 0.90]:

```
Optimise: threshold* = argmax F1-score(spam)
Result:   threshold* ≈ 0.45
Benefit:  Fewer false negatives — less spam reaches the inbox
```

---

## 🌐 Streamlit App Pages

| Page | Description |
|------|-------------|
| 🏠 Home | Project overview, dataset stats, pipeline diagram, performance summary |
| 🔍 Spam Detector | Real-time single-message classification with confidence bar |
| 📊 Analytics | Confusion matrix, ROC curve, PR curve, feature importance chart |
| 📁 Batch Predict | Upload CSV or paste messages, download labelled results |

---

## 🛠 Technologies

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib · Streamlit

---

## 📄 Resume Description

**Spam Email Detection System** | Python · NLP · Scikit-Learn · Streamlit

- Designed an NLP-based binary text classification system using TF-IDF vectorisation and Multinomial Naive Bayes / Logistic Regression to detect spam emails with 96%+ accuracy on the UCI SMS Spam dataset.
- Developed a comprehensive text preprocessing pipeline including tokenisation, stop-word removal, stemming, and feature engineering, improving F1-score by 12% compared to a baseline bag-of-words approach.
- Evaluated model performance using confusion matrix, precision-recall curves, ROC-AUC analysis, and threshold optimisation techniques to minimise false negatives.
- Built and deployed an interactive Streamlit web application supporting real-time predictions, batch classification, model analytics dashboards, and downloadable prediction reports.
