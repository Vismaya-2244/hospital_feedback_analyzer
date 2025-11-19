import os
import re
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

INPUT_FILE = os.path.join(RAW_DIR, "feedback.csv")
OUTPUT_FILE = os.path.join(PROCESSED_DIR, "feedback_cleaned.csv")


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def main():
    print("=== Cleaning feedback... ===")
    print("Input:", INPUT_FILE)

    if not os.path.exists(INPUT_FILE):
        print("[ERROR] feedback.csv missing.")
        return

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)
    df["Feedback_clean"] = df["Feedback"].apply(clean_text)

    df.to_csv(OUTPUT_FILE, index=False)
    print("[OK] Saved cleaned file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
