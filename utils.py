"""
utils.py — Text preprocessing utilities for the Spam Email Detection System.
Uses regex-based stop-word removal and a simple Porter Stemmer implementation
so the project runs without requiring NLTK data downloads.
"""

import re
import string

# ── Stop words (English, from NLTK's list) ─────────────────────────────────
STOP_WORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","no","nor","not","only","own","same","so","than",
    "too","very","s","t","can","will","just","don","should","now","d","ll",
    "m","o","re","ve","y","ain","aren","couldn","didn","doesn","hadn","hasn",
    "haven","isn","ma","mightn","mustn","needn","shan","shouldn","wasn",
    "weren","won","wouldn",
}

# ── Minimal Porter Stemmer (handles common suffixes well enough for TF-IDF) ─
def _stem(word: str) -> str:
    """Apply simplified Porter stemming rules."""
    if len(word) <= 3:
        return word
    # Step 1a
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s") and len(word) > 4:
        word = word[:-1]
    # Step 1b
    if word.endswith("eed") and len(word) > 5:
        word = word[:-1]
    elif word.endswith("ed") and len(word) > 5:
        word = word[:-2]
    elif word.endswith("ing") and len(word) > 6:
        word = word[:-3]
    # Step 1c
    if word.endswith("y") and len(word) > 4:
        word = word[:-1] + "i"
    # Step 2/3 common suffixes
    replacements = [
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
        ("anci", "ance"), ("izer", "ize"), ("iser", "ise"),
        ("alism", "al"), ("ation", "ate"), ("ator", "ate"),
        ("alism", "al"), ("ness", ""), ("ment", ""), ("ful", ""),
        ("ous", ""), ("ive", ""), ("al", ""),
    ]
    for suffix, replacement in replacements:
        if word.endswith(suffix) and len(word) - len(suffix) > 3:
            word = word[: -len(suffix)] + replacement
            break
    return word


def preprocess_text(text: str) -> str:
    """
    Full NLP preprocessing pipeline:
    1. Lowercase
    2. Remove URLs
    3. Remove punctuation and special characters
    4. Remove digits
    5. Tokenise
    6. Remove stop words
    7. Stem with Porter Stemmer
    8. Rejoin and strip extra whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)           # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)                   # remove non-alpha
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    tokens = [_stem(t) for t in tokens]
    return " ".join(tokens)


def extract_features(text: str) -> dict:
    """Engineer additional numeric features from raw text."""
    if not isinstance(text, str):
        text = ""
    return {
        "msg_length":      len(text),
        "word_count":      len(text.split()),
        "char_count":      len(text.replace(" ", "")),
        "num_special":     sum(1 for c in text if c in string.punctuation),
        "num_uppercase":   sum(1 for w in text.split() if w.isupper() and len(w) > 1),
        "num_digits":      sum(1 for c in text if c.isdigit()),
        "exclamation":     text.count("!"),
        "dollar_sign":     text.count("$"),
    }
