"""
pipeline.py
Full integration: ML Model 1 (cipher type) -> cracking algorithm ->
ML Model 2 (validity check) -> final result.

Now includes a fallback: if the top prediction from ML Model 1 fails
the validity check, the next most likely cipher types are tried in
order of confidence, up to max_attempts.
"""

import joblib
import pandas as pd
from extract_features import extract_features
from crack_ciphers import crack
from train_validity_model import extract_validity_features

MODEL1_COLUMNS = [
    "length", "entropy", "alpha_ratio", "digit_ratio", "space_ratio",
    "hex_ratio", "base64_ratio", "is_pure_hex", "is_pure_base64_alpha",
    "english_letter_signal", "has_space"
]
MODEL2_COLUMNS = [
    "length", "entropy", "letter_freq_distance", "num_words",
    "avg_word_len", "common_word_ratio", "vowel_ratio", "space_ratio"
]

def load_models():
    return joblib.load("model.joblib"), joblib.load("validity_model.joblib")

def identify_and_crack(ciphertext, model1, model2, max_attempts=7):
    feats1 = extract_features(ciphertext)
    X1 = pd.DataFrame([feats1])[MODEL1_COLUMNS]
    probabilities = model1.predict_proba(X1)[0]
    classes = model1.classes_
    ranked = sorted(zip(classes, probabilities), key=lambda x: x[1], reverse=True)

    best_result = None
    attempts_tried = []

    for label, conf in ranked[:max_attempts]:
        result = crack(ciphertext, label)
        candidate_plaintext = result["plaintext"]

        feats2 = extract_validity_features(candidate_plaintext)
        X2 = pd.DataFrame([feats2])[MODEL2_COLUMNS]
        is_valid_pred = model2.predict(X2)[0]
        valid_probabilities = model2.predict_proba(X2)[0]
        valid_confidence = max(valid_probabilities) * 100

        attempts_tried.append(label)
        current = {
            "predicted_cipher": label,
            "cipher_confidence": round(conf * 100, 1),
            "key_found": result.get("key", "N/A"),
            "plaintext": candidate_plaintext,
            "is_valid_english": bool(int(is_valid_pred)),
            "validity_confidence": round(valid_confidence, 1),
            "attempts_tried": list(attempts_tried),
        }

        if current["is_valid_english"]:
            return current

        if candidate_plaintext.strip() == "":
            continue

        if best_result is None or valid_confidence > best_result["validity_confidence"]:
            best_result = current

    return best_result
