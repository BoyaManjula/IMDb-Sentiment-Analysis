import joblib

# Load the saved model dictionary
saved = joblib.load("tfidf_lr_imdb.joblib")

# Extract vectorizer and classifier
vectorizer = saved['vectorizer']
classifier = saved['classifier']

print("✅ Model loaded successfully. You can now test movie reviews.")
print("Type 'exit' to quit.\n")

# Interactive loop for user input
while True:
    text = input("Enter a movie review (or 'exit'): ")
    if text.lower() == 'exit':
        print("Exiting...")
        break

    # Transform text using the saved TF-IDF vectorizer
    X = vectorizer.transform([text])

    # Predict sentiment using the trained classifier
    pred = classifier.predict(X)[0]

    # Show result
    print("Sentiment →", "Positive ✅" if pred == 1 else "Negative ❌")
    print("-" * 40)
