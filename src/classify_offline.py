import os
import pandas as pd

# Paths (relative to project root)
INPUT_FILE = "data/processed/feedback_cleaned.csv"
OUTPUT_FILE = "data/processed/feedback_classified_offline.csv"


# ---------- Helpers ----------

def compute_sentiment(row):
    """
    Simple sentiment from OverallRating (1–5):

    1–2  -> Negative
    3    -> Neutral
    4–5  -> Positive
    """
    rating = row.get("OverallRating")
    try:
        rating = float(rating)
    except (TypeError, ValueError):
        return "Neutral"

    if rating <= 2:
        return "Negative"
    elif rating >= 4:
        return "Positive"
    else:
        return "Neutral"


def compute_issue_columns(row):
    """
    Build:
      - PrimaryIssue: single main category from lowest rating
      - IssueTags  : ';'-separated list of all parameters that are <= 3

    Parameters we track:
      StaffBehaviourRating
      WaitingTimeRating
      CleanlinessRating
      FacilitiesRating
      OverallRating
    """

    rating_map = {
        "Staff Behaviour": row.get("StaffBehaviourRating"),
        "Waiting Time": row.get("WaitingTimeRating"),
        "Cleanliness": row.get("CleanlinessRating"),
        "Facilities": row.get("FacilitiesRating"),
        "Overall Experience": row.get("OverallRating"),
    }

    # keep only valid numeric ratings
    clean = {}
    for k, v in rating_map.items():
        try:
            val = float(v)
            clean[k] = val
        except (TypeError, ValueError):
            continue

    if not clean:
        return pd.Series({"PrimaryIssue": "None", "IssueTags": ""})

    # ---- Primary issue: lowest rating, but only if there is any problem ----
    min_rating = min(clean.values())

    # If everything is >= 4, we treat it as "No major issue"
    if min_rating >= 4:
        primary = "None"
    else:
        worst_keys = [k for k, v in clean.items() if v == min_rating]
        # if multiple equally bad, join them with '/'
        primary = "/".join(worst_keys)

    # ---- Multi-category: everything that is <= 3 (problematic/average) ----
    issue_keys = [k for k, v in clean.items() if v <= 3]
    issue_tags = "; ".join(issue_keys) if issue_keys else ""

    return pd.Series({"PrimaryIssue": primary, "IssueTags": issue_tags})


# ---------- Main ----------

def main():
    print("=== Offline classification (ratings-based) ===")
    print("Reading:", INPUT_FILE)

    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] {INPUT_FILE} not found.")
        raise SystemExit(1)

    df = pd.read_csv(INPUT_FILE)
    print("Rows to process:", len(df))

    # 1) Sentiment from rating
    df["Sentiment_offline"] = df.apply(compute_sentiment, axis=1)

    # 2) Category from ratings (primary + multi)
    issue_df = df.apply(compute_issue_columns, axis=1)
    df["Category_from_rating"] = issue_df["PrimaryIssue"]
    df["IssueTags"] = issue_df["IssueTags"]

    # For backward compatibility with older scripts,
    # keep Category_offline = Category_from_rating
    df["Category_offline"] = df["Category_from_rating"]

    print("\nPreview of classified data:")
    print(df[[
        "Feedback",
        "StaffBehaviourRating",
        "WaitingTimeRating",
        "CleanlinessRating",
        "FacilitiesRating",
        "OverallRating",
        "Category_from_rating",
        "IssueTags",
        "Sentiment_offline",
    ]].head())

    # Save
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n[OK] Saved offline classified file as: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
