import os
import pandas as pd
from transformers import pipeline

# Paths (consistent with your project)
INPUT_FILE = "data/processed/feedback_classified_offline.csv"
OUTPUT_FILE = INPUT_FILE   # we will overwrite the same file


def load_feedback():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"{INPUT_FILE} not found. Run main_offline.py up to "
            "classification step first."
        )
    df = pd.read_csv(INPUT_FILE)
    if "Feedback" not in df.columns:
        raise ValueError("Column 'Feedback' not found in CSV.")
    return df


def build_emotion_pipeline():
    """
    Use a DistilBERT model fine-tuned on GoEmotions.
    This model is publicly available on HuggingFace.
    """
    clf = pipeline(
        "text-classification",
        model="joeddav/distilbert-base-uncased-go-emotions-student",
        top_k=3,              # get top 3 emotions per feedback
        truncation=True
    )
    return clf


def predict_emotions(df, clf):
    texts = df["Feedback"].fillna("").astype(str).tolist()

    # Store results
    top_labels = []
    top_scores = []
    all_labels = []

    print(f"[INFO] Predicting emotions for {len(texts)} feedback entries...")

    for text in texts:
        if not text.strip():
            top_labels.append("")
            top_scores.append(0.0)
            all_labels.append("")
            continue

        preds = clf(text)  # list of dicts: [{"label": "...", "score": ...}, ...]
        # pipeline with top_k returns list-of-list; handle both cases
        if isinstance(preds, list) and preds and isinstance(preds[0], list):
            preds = preds[0]

        # sort by score (just to be safe)
        preds = sorted(preds, key=lambda x: x["score"], reverse=True)

        # top emotion
        top = preds[0]
        top_labels.append(top["label"])
        top_scores.append(float(top["score"]))

        # concatenated labels for all top_k emotions
        label_str = "; ".join(
            f"{p['label']}({p['score']:.2f})" for p in preds
        )
        all_labels.append(label_str)

    df["Emotion_primary"] = top_labels
    df["Emotion_primary_score"] = top_scores
    df["Emotion_topk"] = all_labels

    return df


def main():
    print("=== Emotion tagging with DistilBERT (GoEmotions) ===")
    print(f"Reading: {INPUT_FILE}")

    df = load_feedback()
    print(f"Rows loaded: {len(df)}")

    clf = build_emotion_pipeline()
    df = predict_emotions(df, clf)

    # Save back to same file
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"[OK] Saved emotion-tagged feedback to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
