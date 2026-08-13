"""
generate_dataset.py
Builds a labeled dataset of (ciphertext, label) pairs for training
the cipher-type classifier. Now supports 7 types.
"""

import sys
import random
import base64
import string
import csv

random.seed(42)

def caesar_encrypt(text, shift):
    result = []
    for ch in text:
        if ch.isalpha():
            base = 65 if ch.isupper() else 97
            result.append(chr((ord(ch) - base + shift) % 26 + base))
        else:
            result.append(ch)
    return "".join(result)

def vigenere_encrypt(text, key):
    result = []
    key = key.upper()
    ki = 0
    for ch in text:
        if ch.isalpha():
            base = 65 if ch.isupper() else 97
            shift = ord(key[ki % len(key)]) - 65
            result.append(chr((ord(ch) - base + shift) % 26 + base))
            ki += 1
        else:
            result.append(ch)
    return "".join(result)

def xor_encrypt(text, key):
    data = text.encode("utf-8", errors="ignore")
    key_bytes = key.encode("utf-8")
    out = bytes(b ^ key_bytes[i % len(key_bytes)] for i, b in enumerate(data))
    return out.hex()

def base64_encode(text):
    return base64.b64encode(text.encode("utf-8", errors="ignore")).decode("ascii")

def hex_encode(text):
    return text.encode("utf-8", errors="ignore").hex()

def atbash_encrypt(text):
    result = []
    for ch in text:
        if ch in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ':
            base = 65 if ch.isupper() else 97
            result.append(chr(base + (25 - (ord(ch) - base))))
        else:
            result.append(ch)
    return "".join(result)

def rail_fence_encrypt(text, rails=3):
    if rails < 2:
        return text
    fence = [[] for _ in range(rails)]
    rail = 0
    direction = 1
    for ch in text:
        fence[rail].append(ch)
        rail += direction
        if rail == 0 or rail == rails - 1:
            direction *= -1
    return "".join("".join(row) for row in fence)

def load_chunks(path, chunk_size=120, num_chunks=1200):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    raw = " ".join(raw.split())
    chunks = []
    i = 0
    while len(chunks) < num_chunks and i + chunk_size < len(raw):
        chunks.append(raw[i:i + chunk_size])
        i += chunk_size
    return chunks

def random_key(min_len=4, max_len=10):
    length = random.randint(min_len, max_len)
    return "".join(random.choice(string.ascii_lowercase) for _ in range(length))

def build_dataset(chunks):
    rows = []
    for chunk in chunks:
        shift = random.randint(1, 25)
        rows.append((caesar_encrypt(chunk, shift), "caesar"))

        vkey = random_key()
        rows.append((vigenere_encrypt(chunk, vkey), "vigenere"))

        xkey = random_key(2, 6)
        rows.append((xor_encrypt(chunk, xkey), "xor"))

        rows.append((base64_encode(chunk), "base64"))
        rows.append((hex_encode(chunk), "hex"))
        rows.append((atbash_encrypt(chunk), "atbash"))

        rail_count = random.randint(2, 5)
        rows.append((rail_fence_encrypt(chunk, rail_count), "railfence"))
    return rows

def main():
    if len(sys.argv) != 2:
        print("Usage: python3 generate_dataset.py <path_to_text_file>")
        sys.exit(1)

    path = sys.argv[1]
    chunks = load_chunks(path)
    print(f"Loaded {len(chunks)} plaintext chunks from {path}")

    rows = build_dataset(chunks)
    random.shuffle(rows)

    with open("dataset.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ciphertext", "label"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} labeled samples to dataset.csv")
    from collections import Counter
    counts = Counter(label for _, label in rows)
    print("Class balance:", dict(counts))

if __name__ == "__main__":
    main()
