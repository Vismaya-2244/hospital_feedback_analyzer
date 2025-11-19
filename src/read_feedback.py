import os
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
INPUT_FILE = os.path.join(RAW_DIR, "feedback.csv")


def main():
    print("=== Hospital Feedback Reader ===")
    print("Working directory:", PROJECT_ROOT)
    print("Raw folder:", RAW_DIR)
    print("Trying to read:", INPUT_FILE)

    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] feedback.csv not found in raw folder.")
        print("Files inside raw folder:", os.listdir(RAW_DIR))
        return

    df = pd.read_csv(INPUT_FILE)
    print("\n[OK] CSV loaded.")
    print(df.head())


if __name__ == "__main__":
    main()
