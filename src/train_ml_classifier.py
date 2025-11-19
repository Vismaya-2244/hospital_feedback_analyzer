import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
import joblib

#PATHS / CONFIG
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

os.makedirs(MODELS_DIR, exist_ok=True)

INPUT_FILE = os.path.join(DATA_PROCESSED_DIR, "feedback_classified_offline.csv")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "category_classifier.joblib")


def main():
    print("=== Training ML Category Classifier ===")
    print("Reading:", INPUT_FILE)

    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] File not found: {INPUT_FILE}")
        print("Run src/main_offline.py first so feedback_classified_offline.csv exists.")
        return

    df = pd.read_csv(INPUT_FILE)
    print("Rows available for training:", len(df))

    if "Feedback_clean" not in df.columns or "Category_offline" not in df.columns:
        print("[ERROR] Required columns 'Feedback_clean' and 'Category_offline' not found.")
        print("Make sure classify_offline.py ran and saved those columns.")
        return

    # Prepare X, y
    X_text = df["Feedback_clean"].astype(str)
    y = df["Category_offline"].astype(str)

    # Drop empty labels
    mask = y.notna() & (y.str.strip() != "")
    X_text = X_text[mask]
    y = y[mask]

    if len(y) < 10:
        print(f"[WARN] Only {len(y)} labelled samples. Model will train, "
              "but accuracy won’t be very meaningful.")

    #Handle rare classes for stratification 
    value_counts = y.value_counts()
    print("\nClass distribution before filtering:")
    print(value_counts)

    valid_classes = value_counts[value_counts >= 2].index.tolist()

    if len(valid_classes) < 2:
        print("\n[WARN] Fewer than 2 classes have at least 2 samples.")
        print("Training on all classes WITHOUT stratify.")
        X_train, X_test, y_train, y_test = train_test_split(
            X_text, y, test_size=0.2, random_state=42
        )
    else:
        # Drop super-rare classes that break stratify
        if len(valid_classes) < len(value_counts):
            dropped = sorted(set(value_counts.index) - set(valid_classes))
            print("\n[INFO] Dropping very rare classes (<2 samples):", ", ".join(dropped))
            keep_mask = y.isin(valid_classes)
            X_text = X_text[keep_mask]
            y = y[keep_mask]

        X_train, X_test, y_train, y_test = train_test_split(
            X_text, y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

    print("\nTraining samples:", len(y_train))
    print("Test samples:", len(y_test))

    #Vectoriser 
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        min_df=1,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    #Classifier
    clf = LogisticRegression(
        max_iter=300,
        n_jobs=-1,
        multi_class="auto",
    )
    clf.fit(X_train_vec, y_train)

    #Evaluation 
    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    print("\n=== Evaluation on hold-out set ===")
    print("Accuracy:", round(acc, 3))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    #Save model + vectoriser 
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(clf, MODEL_PATH)

    print("\n[OK] Saved TF-IDF vectorizer to:", VECTORIZER_PATH)
    print("[OK] Saved classifier to:", MODEL_PATH)
    print("\n[DONE] ML category classifier training complete.")


if __name__ == "__main__":
    main()
