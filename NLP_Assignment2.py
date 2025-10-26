"""
imdb_tfidf_lr.py
TF-IDF + Logistic Regression on the 'imdb_reviews' dataset from tensorflow_datasets.
Fast baseline suitable for assignment/demo.
"""

import tensorflow_datasets as tfds
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
import pandas as pd

def load_imdb_as_lists():
    ds_train, ds_test = tfds.load('imdb_reviews', split=['train', 'test'], as_supervised=True)
    # Convert to python lists
    texts_train = []
    y_train = []
    for text, label in tfds.as_numpy(ds_train):
        texts_train.append(text.decode('utf-8'))
        y_train.append(int(label))
    texts_test = []
    y_test = []
    for text, label in tfds.as_numpy(ds_test):
        texts_test.append(text.decode('utf-8'))
        y_test.append(int(label))
    return texts_train, y_train, texts_test, y_test

def main():
    print("Loading dataset...")
    X_train_texts, y_train, X_test_texts, y_test = load_imdb_as_lists()
    print(f"Train samples: {len(X_train_texts)}, Test samples: {len(X_test_texts)}")

    # Optionally combine and re-split to have a validation set
    X_all = X_train_texts + X_test_texts
    y_all = y_train + y_test
    X_train, X_val, y_train, y_val = train_test_split(X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)

    print("Vectorizing with TF-IDF (unigrams + bigrams)...")
    vect = TfidfVectorizer(max_features=30000, ngram_range=(1,2), stop_words='english')
    X_train_vec = vect.fit_transform(X_train)
    X_val_vec = vect.transform(X_val)

    print("Training Logistic Regression...")
    clf = LogisticRegression(max_iter=1000, solver='saga', n_jobs=-1)
    clf.fit(X_train_vec, y_train)

    print("Evaluating on validation set...")
    y_pred = clf.predict(X_val_vec)
    acc = accuracy_score(y_val, y_pred)
    print(f"Validation accuracy: {acc:.4f}\n")
    print("Classification report:")
    print(classification_report(y_val, y_pred, target_names=['negative','positive']))

    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    # Example predictions
    samples = [
        "I absolutely loved this movie. The acting was superb and the story was moving.",
        "This was the worst film I have seen. Complete waste of time."
    ]
    print("\nSample predictions:")
    for s, p in zip(samples, clf.predict(vect.transform(samples))):
        print(f"{p} -> {s}")

    # Save model artifacts (optional)
    import joblib
    joblib.dump({'vectorizer': vect, 'classifier': clf}, 'tfidf_lr_imdb.joblib')
    print("\nSaved model to tfidf_lr_imdb.joblib")

if __name__ == "__main__":
    main()

