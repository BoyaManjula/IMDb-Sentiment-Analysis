# IMDb Movie Review Sentiment Analysis

This project is a **sentiment analysis tool** for IMDb movie reviews. It predicts whether a given review is **positive** or **negative** using **TF-IDF vectorization** and **Logistic Regression**.

---

## Features

- Train a **Logistic Regression** model on IMDb reviews.
- Use **TF-IDF** vectorization (unigrams + bigrams) to convert text into features.
- Predict sentiment for **new movie reviews** (not in dataset).
- Simple **command-line interface** to test reviews.

---

## Files

- `train_imdb_model.py` → Script to train the model and save it as `tfidf_lr_imdb.joblib`.
- `predict_imdb.py` → Script to test new reviews using the trained model.
- `tfidf_lr_imdb.joblib` → Trained model saved using joblib.
- `requirements.txt` → Python dependencies.
- `.gitignore` → Files/folders to ignore when pushing to GitHub.

---

## Requirements

- Python 3.8+
- Libraries in `requirements.txt`:

```text
scikit-learn
tensorflow-datasets
joblib
numpy
pandas

1. Train the model --->python train_imdb_model.py
This will train the Logistic Regression model and save it as tfidf_lr_imdb.joblib.

2.Predict new reviews--->python predict_imdb.py


