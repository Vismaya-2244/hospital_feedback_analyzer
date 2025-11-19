import os
import pandas as pd
import joblib

#PATHS / CONFIG 
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

INPUT_FILE = os.path.join(DATA_PROCESSED_DIR, "feedback_cleaned.csv")
OUTPUT_FILE = os.path.join(DATA_PROCESSED_DIR, "feedback_classified_ml.csv")
OFFLINE_FILE = os.path.join(DATA_PROCESSED_DIR, "feedback_classified_offline.csv")

VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "category_classifier.joblib")


def main():
    print("=== ML classification (no API) ===")
    print("Reading:", INPUT_FILE)

    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] File not found: {INPUT_FILE}")
        print("Run src/main_offline.py at least until cleaning step first.")
        return

    if not (os.path.exists(VECTORIZER_PATH) and os.path.exists(MODEL_PATH)):
        print("[ERROR] Trained model/vectorizer not found.")
        print("Run src/train_ml_classifier.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    print("Rows to classify:", len(df))

    if "Feedback_clean" not in df.columns:
        print("[ERROR] Column 'Feedback_clean' not found in cleaned file.")
        print("Make sure clean_feedback.py created it.")
        return

    # Load model + vectoriser
    vectorizer = joblib.load(VECTORIZER_PATH)
    clf = joblib.load(MODEL_PATH)

    # Vectorise and predict
    X_vec = vectorizer.transform(df["Feedback_clean"].astype(str))
    preds = clf.predict(X_vec)

    df["Category_ml"] = preds

    # Optionally merge offline rule-based labels + sentiment if available
    if os.path.exists(OFFLINE_FILE):
        offline_df = pd.read_csv(OFFLINE_FILE)
        for col in ["Category_offline", "Sentiment_offline"]:
            if col in offline_df.columns and col not in df.columns:
                df[col] = offline_df[col]

    print("\nPreview of ML-classified data:")
    preview_cols = [
        c for c in ["Feedback", "Feedback_clean", "Category_offline", "Category_ml"]
        if c in df.columns
    ]
    print(df[preview_cols].head())

    df.to_csv(OUTPUT_FILE, index=False)
    print("\n[OK] Saved ML-classified file as:", OUTPUT_FILE)
    print("[DONE] ML classification complete.")


if __name__ == "__main__":
    main()
