"""
Movie Genre Classifier
======================
Predicts movie genres from plot summaries using TF-IDF + Linear SVM.

Benchmark Results (54,200 test samples, 27 genres):
  - Complement Naive Bayes : 55.90%
  - Linear SVM (TF-IDF)    : 61.15%  <-- best model used

Usage:
    python genre_classifier.py

Outputs:
    predictions.csv      -- full test predictions with true labels
    genre_accuracy.csv   -- per-genre accuracy breakdown
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings("ignore")


TRAIN_PATH    = "train_data.txt"
TEST_PATH     = "test_data.txt"
SOLUTION_PATH = "test_data_solution.txt"

TFIDF_PARAMS = dict(
    sublinear_tf=True,    # log(1+tf): dampens very frequent terms
    max_features=60_000,  # vocabulary cap
    ngram_range=(1, 2),   # unigrams + bigrams
    min_df=2,             # ignore rare terms
)
TITLE_REPEAT = 3          # boost title by repeating before description


def load_data(train_path, test_path, solution_path):
    train = pd.read_csv(train_path, sep=" ::: ", header=None,
        names=["id","title","genre","description"], engine="python")
    test = pd.read_csv(test_path, sep=" ::: ", header=None,
        names=["id","title","description"], engine="python")
    solution = pd.read_csv(solution_path, sep=" ::: ", header=None,
        names=["id","title","genre","description"], engine="python")
    return train, test, solution


def build_features(df, title_repeat=TITLE_REPEAT):
    df = df.copy()
    df["title"]       = df["title"].fillna("").str.strip()
    df["description"] = df["description"].fillna("").str.strip()
    df["text"] = df["title"] * title_repeat + " " + df["description"]
    return df


def predict_genre(text_input, pipeline):
    return pipeline.predict([text_input])[0]


if __name__ == "__main__":
    print("=" * 60)
    print("  MOVIE GENRE CLASSIFIER  —  TF-IDF + Linear SVM")
    print("=" * 60)

    print("\n[1/4] Loading data...")
    train, test, solution = load_data(TRAIN_PATH, TEST_PATH, SOLUTION_PATH)
    print(f"  Train: {len(train):,} | Test: {len(test):,} | Genres: {train['genre'].nunique()}")
    print(f"  Genre distribution (top 10):")
    for g, c in train['genre'].value_counts().head(10).items():
        print(f"    {g:<18} {c:>6}")

    print("\n[2/4] Building TF-IDF features (unigrams + bigrams)...")
    train = build_features(train)
    test  = build_features(test)
    X_train, y_train = train["text"].values, train["genre"].values
    X_test,  y_true  = test["text"].values,  solution["genre"].values

    print("[3/4] Training Linear SVM...")
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf",   LinearSVC(C=0.8, max_iter=2000)),
    ])
    pipe.fit(X_train, y_train)
    print("  Done.")

    print("[4/4] Evaluating on test set...")
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_true, y_pred)

    result_df = test.copy()
    result_df["predicted_genre"] = y_pred
    result_df["true_genre"]      = y_true
    result_df["correct"]         = (y_pred == y_true)

    per_genre = (
        result_df.groupby("true_genre")["correct"]
        .agg(["sum","count"])
        .rename(columns={"sum":"correct","count":"total"})
    )
    per_genre["accuracy"] = per_genre["correct"] / per_genre["total"]
    per_genre = per_genre.sort_values("accuracy", ascending=False)

    print(f"\n  Overall accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print("\n  Per-genre breakdown:")
    print(f"  {'Genre':<18} {'Correct':>8} {'Total':>7}  Accuracy")
    print(f"  {'-'*48}")
    for genre, row in per_genre.iterrows():
        bar = "█" * int(row["accuracy"] * 15)
        print(f"  {genre:<18} {int(row['correct']):>8} {int(row['total']):>7}  {row['accuracy']:.3f}  {bar}")

    result_df[["id","title","predicted_genre","true_genre","correct","description"]]\
        .to_csv("predictions.csv", index=False)
    per_genre.to_csv("genre_accuracy.csv")

    print(f"\n  Saved predictions.csv and genre_accuracy.csv")
    print("\n" + "=" * 60)
    print(f"  FINAL TEST ACCURACY: {acc*100:.2f}%")
    print("=" * 60)