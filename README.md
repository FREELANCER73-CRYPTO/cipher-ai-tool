# Cipher AI Tool 🔐🤖

An intelligent, machine learning-powered tool designed to analyze, extract features, and crack or decipher various ciphers and encrypted text structures.

---

## 🚀 Features

* **Cipher Analysis & Cracking:** Automatically analyzes encrypted text and attempts to decode it using trained models.
* **Feature Extraction:** Extracts linguistic and statistical features from ciphertexts.
* **Dataset Generation:** Built-in scripts to generate synthetic datasets for training and validation.
* **Machine Learning Pipeline:** Utilizes custom-trained models (`model.joblib`) for predicting and cracking cipher types.

---

## 📁 Project Structure

```text
cipher-ai-tool/
│
├── app.py                     # Main application interface / runner
├── crack_ciphers.py           # Core logic for deciphering and cracking
├── extract_features.py        # Feature extraction module from ciphers
├── generate_dataset.py        # Script for creating training datasets
├── generate_validity_dataset.py # Script for validation dataset generation
├── pipeline.py                # ML pipeline configurations
├── dataset.csv                # Training dataset
├── features.csv               # Extracted features dataset
├── model.joblib               # Trained machine learning model
└── README.md                  # Project documentation
