import os
import pandas as pd

# ====== PATH SETUP ======
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

INPUT_FILE = os.path.join(PROCESSED_DIR, "feedback_classified_offline.csv")
CSV_OUTPUT = os.path.join(PROCESSED_DIR, "weekly_summary_offline.csv")
XLSX_OUTPUT = os.path.join(PROCESSED_DIR, "weekly_summary_offline.xlsx")


def main():
    print("=== Weekly summary (offline) ===")
    print("Reading:", INPUT_FILE)

    if not os.path.exists(INPUT_FILE):
        print("[ERROR] Missing:", INPUT_FILE)
        return

    df = pd.read_csv(INPUT_FILE)

    print("Rows loaded:", len(df))
    print(df.head())

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Category counts
    cat_counts = (
        df["Category_offline"]
        .value_counts()
        .reset_index()
        .rename(columns={"index": "Category", "Category_offline": "Count"})
    )

    # Sentiment counts
    sent_counts = (
        df["Sentiment_offline"]
        .value_counts()
        .reset_index()
        .rename(columns={"index": "Sentiment", "Sentiment_offline": "Count"})
    )

    # Save CSV summary
    combined = pd.concat(
        {"Category Summary": cat_counts, "Sentiment Summary": sent_counts},
        axis=1,
    )
    combined.to_csv(CSV_OUTPUT, index=False)

    # Save Excel summary
    with pd.ExcelWriter(XLSX_OUTPUT) as writer:
        cat_counts.to_excel(writer, sheet_name="Category", index=False)
        sent_counts.to_excel(writer, sheet_name="Sentiment", index=False)

    print(f"\n[OK] Saved weekly summary CSV: {CSV_OUTPUT}")
    print(f"[OK] Saved weekly summary Excel: {XLSX_OUTPUT}")


if __name__ == "__main__":
    main()
