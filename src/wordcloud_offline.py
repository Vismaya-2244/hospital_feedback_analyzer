# src/wordcloud_offline.py
import os
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt

INPUT_FILE = "data/processed/feedback_classified_offline.csv"
OUTPUT_DIR = "reports"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "wordcloud_feedback.png")


def main():
    print("=== Wordcloud generation (offline) ===")
    print(f"Reading: {INPUT_FILE}")

    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] Input file not found: {INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE)

    if "Feedback" not in df.columns:
        print("[ERROR] 'Feedback' column not found in CSV.")
        print("Columns present:", list(df.columns))
        return

    text = " ".join(str(t) for t in df["Feedback"].dropna())
    if not text.strip():
        print("[ERROR] Feedback text is empty – cannot build wordcloud.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    wc = WordCloud(
        width=800,
        height=400,
        background_color="white"
    ).generate(text)

    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)

    plt.savefig(OUTPUT_FILE)
    plt.close()

    print(f"[OK] Saved wordcloud to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
