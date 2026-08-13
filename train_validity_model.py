"""
train_validity_model.py
Trains ML Model 2: a classifier that decides whether a piece of text
is valid English or garbage (a failed decode attempt).

Usage:
    python3 train_validity_model.py
Output:
    Prints accuracy and confusion matrix.
    Saves the trained model to validity_model.joblib
"""

import csv
import math
import string
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

ENGLISH_FREQ = {
    'e': 12.70, 't': 9.06, 'a': 8.17, 'o': 7.51, 'i': 6.97, 'n': 6.75,
    's': 6.33, 'h': 6.09, 'r': 5.99, 'd': 4.25, 'l': 4.03, 'c': 2.78,
    'u': 2.76, 'm': 2.41, 'w': 2.36, 'f': 2.23, 'g': 2.02, 'y': 1.97,
    'p': 1.93, 'b': 1.49, 'v': 0.98, 'k': 0.77, 'j': 0.15, 'x': 0.15,
    'q': 0.10, 'z': 0.07
}
COMMON_WORDS = {"the", "and", "to", "of", "a", "in", "is", "it", "that",
                "was", "he", "she", "for", "on", "with", "as", "his", "her"}
VOWELS = set("aeiou")

def shannon_entropy(text):
    if len(text) == 0:
        return 0.0
    counts = Counter(text)
    length = len(text)
    entropy = 0.0
    for c in counts.values():
        p = c / length
        entropy -= p * math.log2(p)
    return entropy

def letter_freq_distance(text):
    letters = [c for c in text.lower() if c.isalpha()]
    if not letters:
        return 999.0
    counts = Counter(letters)
    total = len(letters)
    distance = 0.0
    for letter, expected_pct in ENGLISH_FREQ.items():
        observed_pct = (counts.get(letter, 0) / total) * 100
        distance += (observed_pct - expected_pct) ** 2
    return distance

def extract_validity_features(text):
    feats = {}
    feats["length"] = len(text)
    feats["entropy"] = shannon_entropy(text)
    feats["letter_freq_distance"] = letter_freq_distance(text)

    words = text.lower().split()
    feats["num_words"] = len(words)
    feats["avg_word_len"] = (sum(len(w) for w in words) / len(words)) if words else 0
    common_hits = sum(1 for w in words if w.strip(string.punctuation) in COMMON_WORDS)
    feats["common_word_ratio"] = (common_hits / len(words)) if words else 0

    letters = [c for c in text.lower() if c.isalpha()]
    vowel_count = sum(1 for c in letters if c in VOWELS)
    feats["vowel_ratio"] = (vowel_count / len(letters)) if letters else 0

    feats["space_ratio"] = (text.count(" ") / len(text)) if len(text) > 0 else 0
    return feats

def main():
    rows_out = []
    fieldnames = None

    with open("validity_dataset.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row["text"]
            label = row["is_valid_english"]
            feats = extract_validity_features(text)
            feats["label"] = label
            rows_out.append(feats)
            if fieldnames is None:
                fieldnames = list(feats.keys())

    with open("validity_features.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    df = pd.read_csv("validity_features.csv")
    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("=== Accuracy ===")
    print(accuracy_score(y_test, y_pred))

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    print("\n=== Confusion Matrix ===")
    print("Labels order:", sorted(y.unique()))
    print(confusion_matrix(y_test, y_pred, labels=sorted(y.unique())))

    joblib.dump(clf, "validity_model.joblib")
    print("\nSaved trained model to validity_model.joblib")

if __name__ == "__main__":
    main()
