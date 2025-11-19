import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
OUT_FILE = os.path.join(RAW_DIR, "feedback.csv")


DEPARTMENTS = [
    "OPD", "Emergency", "General Ward", "Surgery", "Billing", "Pharmacy",
    "Laboratory", "Maternity", "Radiology", "Dermatology", "Pediatrics",
    "Gynecology", "ENT", "Cardiology", "Orthopedics", "Other"
]

VISIT_TYPES = ["Outpatient", "Inpatient", "Emergency", "Follow-up"]
AGE_GROUPS = ["<18", "18-30", "31-45", "46-60", ">60"]
GENDERS = ["Male", "Female", "Other"]


def random_demo_fields(n_rows: int) -> pd.DataFrame:
    """Generate Timestamp, VisitType, AgeGroup, Gender, Department/Ward."""
    base_date = datetime.today() - timedelta(days=90)
    timestamps = [
        base_date + timedelta(days=i % 60, hours=random.randint(8, 20))
        for i in range(n_rows)
    ]
    return pd.DataFrame(
        {
            "Timestamp": [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps],
            "VisitType": [random.choice(VISIT_TYPES) for _ in range(n_rows)],
            "AgeGroup": [random.choice(AGE_GROUPS) for _ in range(n_rows)],
            "Gender": [random.choice(GENDERS) for _ in range(n_rows)],
            "Department/Ward": [random.choice(DEPARTMENTS) for _ in range(n_rows)],
        }
    )


# ---------- Dataset B: hospital_survey.csv (text + rating) ----------

def load_hospital_survey():
    path = os.path.join(RAW_DIR, "hospital_survey.csv")
    if not os.path.exists(path):
        print(f"[WARN] File not found: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)

    # Expect columns: Feedback, Sentiment, Ratings
    text_col = None
    rating_col = None
    sent_col = None

    for c in df.columns:
        lc = c.lower()
        if "feedback" in lc or "review" in lc or "comment" in lc:
            text_col = c
        elif "rating" in lc or "score" in lc:
            rating_col = c
        elif "sentiment" in lc or "label" in lc:
            sent_col = c

    if text_col is None or rating_col is None:
        print("[WARN] hospital_survey.csv does not have obvious Feedback/Rating columns.")
        return pd.DataFrame()

    df_out = pd.DataFrame()
    df_out["Feedback"] = df[text_col].fillna("").astype(str).str.strip()
    df_out["OverallRating"] = pd.to_numeric(df[rating_col], errors="coerce").fillna(3).clip(1, 5).astype(int)

    # Reuse overall rating for parameter scores (better than nothing)
    for col in ["StaffBehaviourRating", "WaitingTimeRating", "CleanlinessRating", "FacilitiesRating"]:
        df_out[col] = df_out["OverallRating"]

    # WouldRecommend from sentiment if available
    if sent_col is not None:
        s = df[sent_col].astype(str).str.lower()
        cond_yes = s.isin(["positive", "pos", "1", "yes"])
        cond_no = s.isin(["negative", "neg", "0", "no"])
        df_out["WouldRecommend"] = np.where(cond_yes, "Yes", np.where(cond_no, "No", "Maybe"))
    else:
        df_out["WouldRecommend"] = np.where(df_out["OverallRating"] >= 4, "Yes",
                                            np.where(df_out["OverallRating"] <= 2, "No", "Maybe"))

    df_out["ImprovementsComplaints"] = ""

    demo = random_demo_fields(len(df_out))
    df_out = pd.concat([demo, df_out], axis=1)

    return df_out


# ---------- Dataset C: patient_satisfaction.csv (many numeric scores) ----------

def _mean_of_cols(row, cols):
    vals = [row[c] for c in cols if c in row and not pd.isna(row[c])]
    if not vals:
        return 3
    return int(round(float(np.mean(vals))))


def load_patient_satisfaction():
    path = os.path.join(RAW_DIR, "patient_satisfaction.csv")
    if not os.path.exists(path):
        print(f"[WARN] File not found: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)

    # try to guess column groups by name
    cols_lower = {c: c.lower() for c in df.columns}

    overall_cols = [c for c, lc in cols_lower.items() if "satisfaction" in lc]
    staff_cols = [c for c, lc in cols_lower.items() if any(k in lc for k in ["doctor", "nurse", "staff", "communication"])]
    wait_cols = [c for c, lc in cols_lower.items() if "wait" in lc or "queue" in lc]
    clean_cols = [c for c, lc in cols_lower.items() if "clean" in lc or "hygiene" in lc]
    facility_cols = [c for c, lc in cols_lower.items() if any(k in lc for k in ["parking", "room", "facility", "caf"])]  # cafe/cafeteria

    if not overall_cols:
        # fall back: first column as "overall"
        overall_cols = [df.columns[0]]

    df_out = pd.DataFrame()

    df_out["OverallRating"] = df.apply(lambda r: _mean_of_cols(r, overall_cols), axis=1)
    df_out["StaffBehaviourRating"] = df.apply(lambda r: _mean_of_cols(r, staff_cols or overall_cols), axis=1)
    df_out["WaitingTimeRating"] = df.apply(lambda r: _mean_of_cols(r, wait_cols or overall_cols), axis=1)
    df_out["CleanlinessRating"] = df.apply(lambda r: _mean_of_cols(r, clean_cols or overall_cols), axis=1)
    df_out["FacilitiesRating"] = df.apply(lambda r: _mean_of_cols(r, facility_cols or overall_cols), axis=1)

    def build_feedback(row):
        parts = []

        sb = row["StaffBehaviourRating"]
        wt = row["WaitingTimeRating"]
        cl = row["CleanlinessRating"]
        fa = row["FacilitiesRating"]

        # staff text
        if sb <= 2:
            parts.append("Staff were rude or unhelpful.")
        elif sb == 3:
            parts.append("Staff behaviour was average.")
        else:
            parts.append("Staff were friendly and supportive.")

        # waiting time
        if wt <= 2:
            parts.append("Waiting time was very long.")
        elif wt == 3:
            parts.append("Waiting time was acceptable.")
        else:
            parts.append("Waiting time was quick.")

        # cleanliness
        if cl <= 2:
            parts.append("Cleanliness in the hospital was poor.")
        elif cl == 3:
            parts.append("Cleanliness was okay.")
        else:
            parts.append("Hospital was clean and well maintained.")

        # facilities
        if fa <= 2:
            parts.append("Facilities like rooms and parking were inadequate.")
        elif fa == 3:
            parts.append("Facilities were decent.")
        else:
            parts.append("Facilities such as rooms and parking were very good.")

        return " ".join(parts)

    df_out["Feedback"] = df_out.apply(build_feedback, axis=1)

    def build_complaint(row):
        ratings = {
            "staff behaviour": row["StaffBehaviourRating"],
            "waiting time": row["WaitingTimeRating"],
            "cleanliness": row["CleanlinessRating"],
            "facilities": row["FacilitiesRating"],
        }
        worst = min(ratings, key=ratings.get)
        if ratings[worst] >= 4:
            return "No major complaints."
        return f"Main issue: {worst}."

    df_out["ImprovementsComplaints"] = df_out.apply(build_complaint, axis=1)

    df_out["WouldRecommend"] = np.where(df_out["OverallRating"] >= 4, "Yes",
                                        np.where(df_out["OverallRating"] <= 2, "No", "Maybe"))

    demo = random_demo_fields(len(df_out))
    df_out = pd.concat([demo, df_out], axis=1)

    return df_out


def main():
    print("=== Merging Kaggle datasets into unified feedback.csv ===")
    dfs = []

    survey_df = load_hospital_survey()
    if not survey_df.empty:
        print(f"[OK] Loaded hospital_survey.csv -> {len(survey_df)} rows")
        dfs.append(survey_df)

    sat_df = load_patient_satisfaction()
    if not sat_df.empty:
        print(f"[OK] Loaded patient_satisfaction.csv -> {len(sat_df)} rows")
        dfs.append(sat_df)

    if not dfs:
        print("[FATAL] No valid datasets loaded. Nothing to merge.")
        return

    full = pd.concat(dfs, ignore_index=True)

    # reorder columns to match your pipeline
    cols_order = [
        "Timestamp",
        "Department/Ward",
        "VisitType",
        "AgeGroup",
        "Gender",
        "Feedback",
        "StaffBehaviourRating",
        "WaitingTimeRating",
        "CleanlinessRating",
        "FacilitiesRating",
        "ImprovementsComplaints",
        "OverallRating",
        "WouldRecommend",
    ]
    for c in cols_order:
        if c not in full.columns:
            full[c] = ""

    full = full[cols_order]

    os.makedirs(RAW_DIR, exist_ok=True)
    full.to_csv(OUT_FILE, index=False)
    print(f"[OK] Saved merged feedback file: {OUT_FILE}")
    print(f"Rows in final feedback.csv: {len(full)}")


if __name__ == "__main__":
    main()
