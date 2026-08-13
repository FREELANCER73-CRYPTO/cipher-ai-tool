"""
generate_validity_dataset.py
Builds a labeled dataset for ML Model 2: given a piece of text, is it
real English (a successful decode) or garbage (a failed/wrong decode)?

Usage:
    python3 generate_validity_dataset.py pride_and_prejudice.txt
Output:
    validity_dataset.csv -- columns: text, is_valid_english
"""

import sys
import random
import string
import csv

random.seed(7)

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

def make_garbage(length):
    alphabet = string.ascii_letters + " "
    return "".join(random.choice(alphabet) for _ in range(length))

def make_wrong_shift_garbage(text):
    wrong_shift = random.randint(1, 25)
    result = []
    for ch in text:
        if ch.isalpha():
            base = 65 if ch.isupper() else 97
            result.append(chr((ord(ch) - base + wrong_shift) % 26 + base))
        else:
            result.append(ch)
    return "".join(result)

def main():
    if len(sys.argv) != 2:
        print("Usage: python3 generate_validity_dataset.py <path_to_text_file>")
        sys.exit(1)

    chunks = load_chunks(sys.argv[1])
    print(f"Loaded {len(chunks)} plaintext chunks")

    rows = []
    for chunk in chunks:
        rows.append((chunk, 1))
        rows.append((make_garbage(len(chunk)), 0))
        rows.append((make_wrong_shift_garbage(chunk), 0))

    random.shuffle(rows)

    with open("validity_dataset.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "is_valid_english"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to validity_dataset.csv")
    valid_count = sum(1 for _, label in rows if label == 1)
    print(f"Valid English: {valid_count}, Garbage: {len(rows) - valid_count}")

if __name__ == "__main__":
    main()
