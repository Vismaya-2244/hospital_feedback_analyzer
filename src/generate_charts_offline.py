import os
import pandas as pd
import matplotlib.pyplot as plt

#PATH SETUP
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
CHART_DIR = os.path.join(PROJECT_ROOT, "charts")

INPUT_FILE = os.path.join(PROCESSED_DIR, "feedback_classified_offline.csv")


def save_bar_chart(keys, values, title, filename):
    plt.figure(figsize=(7, 5))
    plt.bar(keys, values)
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, filename))
    plt.close()


def main():
    print("=== Generating charts (offline) ===")

    if not os.path.exists(INPUT_FILE):
        print("[ERROR] Missing:", INPUT_FILE)
        return

    os.makedirs(CHART_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    print("Rows loaded:", len(df))

    # Category chart
    if "Category_offline" in df.columns:
        cat_counts = df["Category_offline"].value_counts()
        save_bar_chart(
            cat_counts.index,
            cat_counts.values,
            "Category Distribution",
            "category_chart.png",
        )
        print("[OK] Saved category chart.")

    # Sentiment chart
    if "Sentiment_offline" in df.columns:
        sent_counts = df["Sentiment_offline"].value_counts()
        save_bar_chart(
            sent_counts.index,
            sent_counts.values,
            "Sentiment Distribution",
            "sentiment_chart.png",
        )
        print("[OK] Saved sentiment bar chart.")

    # Pie chart (sentiment)
    if "Sentiment_offline" in df.columns:
        plt.figure(figsize=(7, 5))
        df["Sentiment_offline"].value_counts().plot(kind="pie", autopct="%1.1f%%")
        plt.ylabel("")
        plt.title("Sentiment Pie Chart")
        plt.tight_layout()
        plt.savefig(os.path.join(CHART_DIR, "sentiment_pie.png"))
        plt.close()
        print("[OK] Saved sentiment pie chart.")

    print("[OK] All charts generated.")


if __name__ == "__main__":
    main()
