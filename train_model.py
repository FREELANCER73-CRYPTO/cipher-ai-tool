"""
train_model.py
Trains a Random Forest classifier on features.csv to predict cipher type
from statistical features of ciphertext.

Usage:
    python3 train_model.py
Output:
    Prints accuracy, classification report, and confusion matrix.
    Saves the trained model to model.joblib
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

def main():
    df = pd.read_csv("features.csv")

    X = df.drop(columns=["label"])
    y = df["label"]

    # split: 80% train, 20% test (test = unseen data to check real performance)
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

    print("\n=== Feature Importance ===")
    importances = pd.Series(clf.feature_importances_, index=X.columns)
    print(importances.sort_values(ascending=False))

    joblib.dump(clf, "model.joblib")
    print("\nSaved trained model to model.joblib")

if __name__ == "__main__":
    main()
