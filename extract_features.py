"""
extract_features.py
Reads dataset.csv (ciphertext, label) and converts every ciphertext
into a numeric feature vector so a machine learning model can use it.

Usage:
    python3 extract_features.py
Output:
    features.csv  -- numeric features + label, ready for training
"""

import csv
import math
import string
from collections import Counter

BASE64_CHARS = set(string.ascii_letters + string.digits + "+/=")
HEX_CHARS = set("0123456789abcdefABCDEF")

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

def charset_ratios(text):
    length = len(text) if len(text) > 0 else 1
    alpha = sum(1 for ch in text if ch.isalpha())
    digit = sum(1 for ch in text if ch.isdigit())
    space = sum(1 for ch in text if ch.isspace())
    hex_only = sum(1 for ch in text if ch in HEX_CHARS)
    base64_only = sum(1 for ch in text if ch in BASE64_CHARS)
    return {
        "alpha_ratio": alpha / length,
        "digit_ratio": digit / length,
        "space_ratio": space / length,
        "hex_ratio": hex_only / length,
        "base64_ratio": base64_only / length,
    }

def is_pure_hex(text):
    return all(ch in HEX_CHARS for ch in text) and len(text) > 0

def is_pure_base64_alphabet(text):
    return all(ch in BASE64_CHARS for ch in text) and len(text) > 0

def top_letter_freq_deviation(text):
    english_common = set("etaoinshr")
    letters = [ch.lower() for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    counts = Counter(letters)
    most_common = counts.most_common(5)
    common_letter_hits = sum(1 for ch, _ in most_common if ch in english_common)
    return common_letter_hits / 5.0

def extract_features(text):
    feats = {}
    feats["length"] = len(text)
    feats["entropy"] = shannon_entropy(text)
    feats.update(charset_ratios(text))
    feats["is_pure_hex"] = 1 if is_pure_hex(text) else 0
    feats["is_pure_base64_alpha"] = 1 if is_pure_base64_alphabet(text) else 0
    feats["english_letter_signal"] = top_letter_freq_deviation(text)
    feats["has_space"] = 1 if " " in text else 0
    return feats

def main():
    rows_out = []
    fieldnames = None

    with open("dataset.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ciphertext = row["ciphertext"]
            label = row["label"]
            feats = extract_features(ciphertext)
            feats["label"] = label
            rows_out.append(feats)
            if fieldnames is None:
                fieldnames = list(feats.keys())

    with open("features.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Wrote {len(rows_out)} feature rows to features.csv")
    print(f"Feature columns: {fieldnames}")

if __name__ == "__main__":
    main()
