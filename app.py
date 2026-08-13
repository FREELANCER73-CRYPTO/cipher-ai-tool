"""
app.py
Streamlit web interface for the AI cipher identifier and cracker.
Polished, gradient-themed UI with 7 cipher types.
"""

import streamlit as st
import joblib
import pandas as pd

from extract_features import extract_features
from crack_ciphers import crack
from train_validity_model import extract_validity_features
from generate_dataset import (
    caesar_encrypt, vigenere_encrypt, xor_encrypt, base64_encode, hex_encode,
    atbash_encrypt, rail_fence_encrypt
)

MODEL1_COLUMNS = [
    "length", "entropy", "alpha_ratio", "digit_ratio", "space_ratio",
    "hex_ratio", "base64_ratio", "is_pure_hex", "is_pure_base64_alpha",
    "english_letter_signal", "has_space"
]

MODEL2_COLUMNS = [
    "length", "entropy", "letter_freq_distance", "num_words",
    "avg_word_len", "common_word_ratio", "vowel_ratio", "space_ratio"
]

CIPHER_ICONS = {
    "caesar": "🏛️", "vigenere": "🗝️", "xor": "⚡", "base64": "📦",
    "hex": "🔢", "atbash": "🔁", "railfence": "🚂"
}

@st.cache_resource
def load_models():
    model1 = joblib.load("model.joblib")
    model2 = joblib.load("validity_model.joblib")
    return model1, model2

def identify_and_crack(ciphertext, model1, model2):
    feats1 = extract_features(ciphertext)
    X1 = pd.DataFrame([feats1])[MODEL1_COLUMNS]
    predicted_label = model1.predict(X1)[0]
    probabilities = model1.predict_proba(X1)[0]
    confidence = max(probabilities) * 100

    result = crack(ciphertext, predicted_label)
    candidate_plaintext = result["plaintext"]

    feats2 = extract_validity_features(candidate_plaintext)
    X2 = pd.DataFrame([feats2])[MODEL2_COLUMNS]
    is_valid_pred = model2.predict(X2)[0]
    valid_probabilities = model2.predict_proba(X2)[0]
    valid_confidence = max(valid_probabilities) * 100

    return {
        "predicted_cipher": predicted_label,
        "cipher_confidence": round(confidence, 1),
        "key_found": result.get("key", "N/A"),
        "plaintext": candidate_plaintext,
        "is_valid_english": bool(int(is_valid_pred)),
        "validity_confidence": round(valid_confidence, 1),
    }

st.set_page_config(page_title="AI Cipher Tool", page_icon="🔐", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

.hero {
    background: linear-gradient(135deg, #6a3bd6 0%, #a24bd6 50%, #d64bb0 100%);
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 24px;
    box-shadow: 0 8px 30px rgba(150, 60, 220, 0.25);
}
.hero h1 {
    color: white;
    font-size: 30px;
    font-weight: 700;
    margin: 0;
}
.hero p {
    color: rgba(255,255,255,0.85);
    margin: 6px 0 0;
    font-size: 14px;
}

.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-right: 10px;
}
.badge-ml { background: linear-gradient(90deg,#8a5cf6,#c084fc); color: white; }
.badge-algo { background: linear-gradient(90deg,#f5a524,#fbbf24); color: #2b1a00; }
.badge-verify { background: linear-gradient(90deg,#22c55e,#4ade80); color: #002b0d; }

.result-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 12px;
    transition: transform 0.15s ease;
}
.result-card:hover { transform: translateX(4px); border-color: rgba(255,255,255,0.2); }

.result-card-success {
    background: linear-gradient(135deg, rgba(34,197,94,0.12), rgba(74,222,128,0.06));
    border: 1px solid rgba(74,222,128,0.35);
    border-radius: 14px;
    padding: 18px 22px;
    margin-top: 10px;
}

.mono-box {
    font-family: 'Courier New', monospace;
    background-color: #0d0f13;
    border-radius: 10px;
    padding: 12px 16px;
    margin-top: 8px;
    font-size: 15px;
    letter-spacing: 0.5px;
}

.section-title {
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 4px;
    background: linear-gradient(90deg, #a855f7, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.stButton>button {
    border-radius: 10px;
    font-weight: 600;
    padding: 8px 20px;
    background: linear-gradient(90deg, #8a5cf6, #d64bb0);
    border: none;
    color: white;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #9d6ffb, #e35cc0);
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🔐 AI Cipher Identifier and Cracker</h1>
    <p>Caesar &nbsp;•&nbsp; Vigenere &nbsp;•&nbsp; XOR &nbsp;•&nbsp; Base64 &nbsp;•&nbsp; Hex &nbsp;•&nbsp; Atbash &nbsp;•&nbsp; Rail Fence</p>
</div>
""", unsafe_allow_html=True)

model1, model2 = load_models()

tab1, tab2 = st.tabs(["🔒  Encrypt", "🔓  Decrypt / Crack"])

with tab1:
    st.markdown('<div class="section-title">Plain text to cipher text</div>', unsafe_allow_html=True)
    plaintext_input = st.text_area("Enter plain text", "Hello World", key="enc_input")
    cipher_choice = st.selectbox(
        "Choose cipher",
        ["Caesar", "Vigenere", "XOR", "Base64", "Hex", "Atbash", "Rail Fence"]
    )

    key_value = None
    if cipher_choice == "Caesar":
        key_value = st.number_input("Shift value", min_value=1, max_value=25, value=3)
    elif cipher_choice in ["Vigenere", "XOR"]:
        key_value = st.text_input("Key", value="key")
    elif cipher_choice == "Rail Fence":
        key_value = st.number_input("Number of rails", min_value=2, max_value=8, value=3)

    if st.button("✨ Encrypt", type="primary"):
        if cipher_choice == "Caesar":
            output = caesar_encrypt(plaintext_input, int(key_value))
        elif cipher_choice == "Vigenere":
            output = vigenere_encrypt(plaintext_input, key_value)
        elif cipher_choice == "XOR":
            output = xor_encrypt(plaintext_input, key_value)
        elif cipher_choice == "Base64":
            output = base64_encode(plaintext_input)
        elif cipher_choice == "Hex":
            output = hex_encode(plaintext_input)
        elif cipher_choice == "Atbash":
            output = atbash_encrypt(plaintext_input)
        elif cipher_choice == "Rail Fence":
            output = rail_fence_encrypt(plaintext_input, int(key_value))

        st.markdown(f"""
        <div class="result-card-success">
            <b>✅ Cipher text (result)</b>
            <div class="mono-box">{output}</div>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="section-title">Cipher text to plain text</div>', unsafe_allow_html=True)
    ciphertext_input = st.text_area(
        "Enter cipher text (type unknown)", "Khoor Zruog Wklv Lv D Whvw", key="dec_input"
    )

    if st.button("🔍 Identify and Crack", type="primary"):
        output = identify_and_crack(ciphertext_input, model1, model2)
        icon = CIPHER_ICONS.get(output["predicted_cipher"], "🔐")

        st.markdown(f"""
        <div class="result-card">
            <span class="badge badge-ml">ML MODEL 1</span>
            {icon} Predicted cipher: <b>{output['predicted_cipher'].upper()}</b> ({output['cipher_confidence']}% confidence)
        </div>
        <div class="result-card">
            <span class="badge badge-algo">ALGORITHM</span>
            Key found: <b>{output['key_found']}</b>
        </div>
        <div class="result-card">
            <span class="badge badge-verify">ML MODEL 2</span>
            Valid English: <b>{output['is_valid_english']}</b> ({output['validity_confidence']}% confidence)
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="result-card-success">
            <b>✅ Plain text (result)</b>
            <div class="mono-box">{output['plaintext']}</div>
        </div>
        """, unsafe_allow_html=True)
