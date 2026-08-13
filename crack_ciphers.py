"""
crack_ciphers.py
Classical cryptanalysis modules -- given ciphertext and a predicted cipher
type, attempts to recover the plaintext. No AI here -- pure algorithms.
"""

import base64
import string
from collections import Counter

ENGLISH_FREQ = {
    'e': 12.70, 't': 9.06, 'a': 8.17, 'o': 7.51, 'i': 6.97, 'n': 6.75,
    's': 6.33, 'h': 6.09, 'r': 5.99, 'd': 4.25, 'l': 4.03, 'c': 2.78,
    'u': 2.76, 'm': 2.41, 'w': 2.36, 'f': 2.23, 'g': 2.02, 'y': 1.97,
    'p': 1.93, 'b': 1.49, 'v': 0.98, 'k': 0.77, 'j': 0.15, 'x': 0.15,
    'q': 0.10, 'z': 0.07
}
COMMON_WORDS = {"the", "and", "to", "of", "a", "in", "is", "it", "that", "was"}

def english_score(text):
    text_lower = text.lower()
    letters = [c for c in text_lower if c.isalpha()]
    if not letters:
        return -9999
    counts = Counter(letters)
    total = len(letters)
    distance = 0.0
    for letter, expected_pct in ENGLISH_FREQ.items():
        observed_pct = (counts.get(letter, 0) / total) * 100
        distance += (observed_pct - expected_pct) ** 2
    freq_score = -distance
    words = text_lower.split()
    word_hits = sum(1 for w in words if w.strip(string.punctuation) in COMMON_WORDS)
    return freq_score + (word_hits * 50)

def caesar_decrypt(text, shift):
    result = []
    for ch in text:
        if ch.isalpha():
            base = 65 if ch.isupper() else 97
            result.append(chr((ord(ch) - base - shift) % 26 + base))
        else:
            result.append(ch)
    return "".join(result)

def crack_caesar(ciphertext):
    best_shift, best_score, best_text = 0, float("-inf"), ""
    for shift in range(26):
        candidate = caesar_decrypt(ciphertext, shift)
        score = english_score(candidate)
        if score > best_score:
            best_shift, best_score, best_text = shift, score, candidate
    return {"plaintext": best_text, "key": f"shift={best_shift}", "score": best_score}

def vigenere_decrypt(text, key):
    result = []
    key = key.upper()
    ki = 0
    for ch in text:
        if ch.isalpha():
            base = 65 if ch.isupper() else 97
            shift = ord(key[ki % len(key)]) - 65
            result.append(chr((ord(ch) - base - shift) % 26 + base))
            ki += 1
        else:
            result.append(ch)
    return "".join(result)

def crack_vigenere(ciphertext, max_key_len=8):
    letters_only_positions = [i for i, ch in enumerate(ciphertext) if ch.isalpha()]
    best_overall = {"plaintext": "", "key": "", "score": float("-inf")}

    for key_len in range(1, max_key_len + 1):
        key_chars = []
        for offset in range(key_len):
            subset_indices = [
                pos for j, pos in enumerate(letters_only_positions)
                if j % key_len == offset
            ]
            subset_text = "".join(ciphertext[i] for i in subset_indices)
            if not subset_text:
                key_chars.append('a')
                continue
            best_shift, best_score = 0, float("-inf")
            for shift in range(26):
                candidate = caesar_decrypt(subset_text, shift)
                score = english_score(candidate)
                if score > best_score:
                    best_shift, best_score = shift, score
            key_chars.append(chr(best_shift + 97))
        candidate_key = "".join(key_chars)
        candidate_plain = vigenere_decrypt(ciphertext, candidate_key)
        score = english_score(candidate_plain)
        if score > best_overall["score"]:
            best_overall = {"plaintext": candidate_plain, "key": candidate_key, "score": score}

    return best_overall

def crack_xor(hex_ciphertext, max_key_len=6):
    try:
        data = bytes.fromhex(hex_ciphertext)
    except ValueError:
        return {"plaintext": "", "key": "", "score": float("-inf")}

    best_overall = {"plaintext": "", "key": "", "score": float("-inf")}

    for key_len in range(1, max_key_len + 1):
        key_bytes = []
        for offset in range(key_len):
            block = data[offset::key_len]
            best_byte, best_score = 0, float("-inf")
            for k in range(256):
                candidate = bytes(b ^ k for b in block)
                try:
                    text = candidate.decode("utf-8", errors="ignore")
                except Exception:
                    text = ""
                score = english_score(text)
                if score > best_score:
                    best_byte, best_score = k, score
            key_bytes.append(best_byte)
        key = bytes(key_bytes)
        decoded = bytes(b ^ key[i % key_len] for i, b in enumerate(data))
        text = decoded.decode("utf-8", errors="ignore")
        score = english_score(text)
        if score > best_overall["score"]:
            best_overall = {"plaintext": text, "key": key.hex(), "score": score}

    return best_overall

def decode_base64(ciphertext):
    try:
        decoded = base64.b64decode(ciphertext).decode("utf-8", errors="ignore")
        return {"plaintext": decoded, "key": "N/A", "score": english_score(decoded)}
    except Exception:
        return {"plaintext": "", "key": "N/A", "score": float("-inf")}

def decode_hex(ciphertext):
    try:
        decoded = bytes.fromhex(ciphertext).decode("utf-8", errors="ignore")
        return {"plaintext": decoded, "key": "N/A", "score": english_score(decoded)}
    except Exception:
        return {"plaintext": "", "key": "N/A", "score": float("-inf")}

def crack(ciphertext, predicted_label):
    if predicted_label == "caesar":
        return crack_caesar(ciphertext)
    elif predicted_label == "vigenere":
        return crack_vigenere(ciphertext)
    elif predicted_label == "xor":
        return crack_xor(ciphertext)
    elif predicted_label == "base64":
        return decode_base64(ciphertext)
    elif predicted_label == "hex":
        return decode_hex(ciphertext)
    elif predicted_label == "atbash":
        return decode_atbash(ciphertext)
    elif predicted_label == "railfence":
        return crack_railfence_best(ciphertext)
    else:
        return {"plaintext": "", "key": "", "score": float("-inf")}

if __name__ == "__main__":
    sample = "Khoor Zruog Wklv Lv D Whvw"
    result = crack_caesar(sample)
    print("Caesar test:", result)

def decode_atbash(ciphertext):
    result = []
    for ch in ciphertext:
        if ch in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ':
            base = 65 if ch.isupper() else 97
            result.append(chr(base + (25 - (ord(ch) - base))))
        else:
            result.append(ch)
    decoded = "".join(result)
    return {"plaintext": decoded, "key": "N/A (fixed)", "score": english_score(decoded)}

def decode_railfence(ciphertext, rails=3):
    if rails < 2 or len(ciphertext) == 0:
        return {"plaintext": ciphertext, "key": f"rails={rails}", "score": english_score(ciphertext)}
    pattern = []
    rail = 0
    direction = 1
    for i in range(len(ciphertext)):
        pattern.append(rail)
        rail += direction
        if rail == 0 or rail == rails - 1:
            direction *= -1
    counts = [pattern.count(r) for r in range(rails)]
    rows = []
    idx = 0
    for c in counts:
        rows.append(list(ciphertext[idx:idx + c]))
        idx += c
    row_positions = [0] * rails
    result = []
    for r in pattern:
        result.append(rows[r][row_positions[r]])
        row_positions[r] += 1
    decoded = "".join(result)
    return {"plaintext": decoded, "key": f"rails={rails}", "score": english_score(decoded)}

def crack_railfence_best(ciphertext, max_rails=6):
    best = {"plaintext": "", "key": "", "score": float("-inf")}
    for rails in range(2, max_rails + 1):
        result = decode_railfence(ciphertext, rails)
        if result["score"] > best["score"]:
            best = result
    return best
