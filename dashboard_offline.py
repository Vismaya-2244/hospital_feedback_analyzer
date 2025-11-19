import os
import pandas as pd
import streamlit as st

# ---------- CONFIG ----------
CLASSIFIED_FILE = "data/processed/feedback_classified_offline.csv"
WEEKLY_SUMMARY_FILE = "data/processed/weekly_summary_offline.csv"

WORDCLOUD_FILE = "reports/wordcloud_feedback.png"
PDF_FILE = "reports/weekly_report_offline.pdf"


# ---------- HELPERS ----------
def load_data():
    """Load processed feedback + weekly summary from CSV files."""
    if not os.path.exists(CLASSIFIED_FILE):
        st.error(
            f"Missing file: {CLASSIFIED_FILE}. "
            f"Run src/main_offline.py (offline pipeline) first to generate it."
        )
        return None, None

    df = pd.read_csv(CLASSIFIED_FILE)

    # Timestamp → datetime → Date (for trend & filters)
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        if df["Timestamp"].notna().any():
            df["Date"] = df["Timestamp"].dt.date

    weekly_df = None
    if os.path.exists(WEEKLY_SUMMARY_FILE):
        weekly_df = pd.read_csv(WEEKLY_SUMMARY_FILE)

    return df, weekly_df


def get_category_column(df: pd.DataFrame):
    """
    Decide which category column to use, in priority order.
    1) Category_from_rating (rating-based)
    2) Category_ml          (ML-based, if present)
    3) Category_offline     (simple rules)
    """
    preferred = ["Category_from_rating", "Category_ml", "Category_offline"]
    for col in preferred:
        if col in df.columns:
            return col
    return None


def unique_existing_columns(df: pd.DataFrame, col_candidates):
    """Return a list of unique column names that actually exist in df."""
    seen = set()
    out = []
    for c in col_candidates:
        if c in df.columns and c not in seen:
            seen.add(c)
            out.append(c)
    return out


# ---------- MAIN DASHBOARD ----------
def main():
    st.set_page_config(
        page_title="Hospital Feedback Analyzer (Offline)",
        page_icon="🏥",
        layout="wide",
    )

    # Small CSS touch to reduce Streamlit chrome / tighten look
    st.markdown(
        """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {padding-top: 1rem; padding-bottom: 1rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    df, weekly_df = load_data()
    if df is None:
        return

    # Decide which "category" column we are using
    cat_col = get_category_column(df)

    # ----------------------------------------------------
    # Sidebar filters
    # ----------------------------------------------------
    st.sidebar.title("⚙️ Filters")

    # Date range filter (only if Date column exists & has valid values)
    start_date, end_date = None, None
    if "Date" in df.columns and df["Date"].notna().any():
        valid_dates = df["Date"].dropna()
        min_date = valid_dates.min()
        max_date = valid_dates.max()
        start_date, end_date = st.sidebar.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    # Department filter
    if "Department/Ward" in df.columns:
        dept_list = ["All"] + sorted(df["Department/Ward"].dropna().unique().tolist())
    else:
        dept_list = ["All"]
    selected_dept = st.sidebar.selectbox("Department / Ward", dept_list)

    # Category filter
    if cat_col is not None and cat_col in df.columns:
        cat_list = ["All"] + sorted(df[cat_col].dropna().unique().tolist())
    else:
        cat_list = ["All"]
    selected_cat = st.sidebar.selectbox("Category", cat_list)

    # Sentiment filter
    if "Sentiment_offline" in df.columns:
        sent_list = ["All"] + sorted(df["Sentiment_offline"].dropna().unique().tolist())
    else:
        sent_list = ["All"]
    selected_sent = st.sidebar.selectbox("Sentiment", sent_list)

    # ----------------------------------------------------
    # Apply filters (for main “filtered” view)
    # ----------------------------------------------------
    filtered = df.copy()

    if (
        start_date is not None
        and end_date is not None
        and "Date" in filtered.columns
    ):
        filtered = filtered[
            (filtered["Date"] >= start_date) & (filtered["Date"] <= end_date)
        ]

    if selected_dept != "All" and "Department/Ward" in filtered.columns:
        filtered = filtered[filtered["Department/Ward"] == selected_dept]

    if selected_cat != "All" and cat_col in filtered.columns:
        filtered = filtered[filtered[cat_col] == selected_cat]

    if selected_sent != "All" and "Sentiment_offline" in filtered.columns:
        filtered = filtered[filtered["Sentiment_offline"] == selected_sent]

    # ----------------------------------------------------
    # Header
    # ----------------------------------------------------
    st.markdown(
        """
        <h1 style="margin-bottom:0.2rem;">🏥 Hospital Feedback Analyzer – Offline Dashboard</h1>
        <p style="color:#AAAAAA; margin-bottom:1.2rem;">
        Management view of patient feedback with ratings, sentiment, emotions and summary reports.
        </p>
        """,
        unsafe_allow_html=True,
    )

    # ----------------------------------------------------
    # TABS:
    #   1) Overview
    #   2) Department Comparison
    #   3) Feedback Details
    #   4) Reports & Wordcloud
    # ----------------------------------------------------
    tab_overview, tab_dept_cmp, tab_details, tab_reports = st.tabs(
        ["📊 Overview", "🏥 Department Comparison", "💬 Feedback Details", "📄 Reports & Wordcloud"]
    )

    # ====================================================
    # TAB 1: OVERVIEW
    # ====================================================
    with tab_overview:
        # ---------- KPI cards ----------
        st.subheader("Key Metrics")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total feedback (filtered)", len(filtered))

        with col2:
            if "Sentiment_offline" in filtered.columns:
                neg = (filtered["Sentiment_offline"] == "Negative").sum()
                pos = (filtered["Sentiment_offline"] == "Positive").sum()
                st.metric("Negative / Positive", f"{neg} / {pos}")
            else:
                st.metric("Negative / Positive", "–")

        with col3:
            # Your form tracks 5 numeric parameters: Staff, Waiting, Cleanliness,
            # Facilities, Overall rating (adjust if you change form later)
            st.metric("Parameters tracked", 5)

        st.markdown("---")

        # ---------- Category distribution ----------
        if cat_col is not None and cat_col in filtered.columns and not filtered.empty:
            st.subheader("Category-wise Feedback Count")
            cat_counts = filtered[cat_col].value_counts().reset_index()
            cat_counts.columns = [cat_col, "Count"]
            st.bar_chart(cat_counts.set_index(cat_col))

        # ---------- Sentiment distribution ----------
        if "Sentiment_offline" in filtered.columns and not filtered.empty:
            st.subheader("Sentiment Distribution")
            sent_counts = (
                filtered["Sentiment_offline"].value_counts().reset_index()
            )
            sent_counts.columns = ["Sentiment_offline", "Count"]
            st.bar_chart(sent_counts.set_index("Sentiment_offline"))

        st.markdown("---")

        # ---------- Emotion analytics (DistilBERT GoEmotions) ----------
        if "Emotion_primary" in filtered.columns and not filtered.empty:
            st.subheader("🧠 Emotion Distribution (GoEmotions)")

            # Overall emotion distribution (bar chart)
            emo_counts = (
                filtered["Emotion_primary"]
                .value_counts()
                .reset_index()
            )
            emo_counts.columns = ["Emotion", "Count"]
            st.bar_chart(emo_counts.set_index("Emotion"))

            # Emotion by Department (pivot table)
            if "Department/Ward" in filtered.columns:
                st.markdown("#### Emotion by Department")
                emo_dept = filtered.pivot_table(
                    index="Department/Ward",
                    columns="Emotion_primary",
                    aggfunc="size",
                    fill_value=0,
                )
                st.dataframe(emo_dept, use_container_width=True)

            # Most intense feedbacks (highest emotion score)
            if "Emotion_primary_score" in filtered.columns:
                st.markdown("#### Most Intense Feedback (by emotion score)")
                top_emotions = (
                    filtered
                    .sort_values("Emotion_primary_score", ascending=False)
                    .head(5)
                )
                cols_to_show = [
                    c
                    for c in [
                        "Timestamp",
                        "Department/Ward",
                        "Feedback",
                        "Emotion_primary",
                        "Emotion_primary_score",
                        "Sentiment_offline",
                    ]
                    if c in top_emotions.columns
                ]
                st.table(top_emotions[cols_to_show])
        else:
            st.info(
                "Emotion columns not found in the data. "
                "Make sure `emotion_offline.py` has been run and produced "
                "`Emotion_primary` and `Emotion_primary_score`."
            )

        st.markdown("---")

        # ---------- Sentiment trend ----------
        if (
            "Date" in filtered.columns
            and "Sentiment_offline" in filtered.columns
            and not filtered.empty
        ):
            st.subheader("📈 Sentiment Trend Over Time")
            trend_df = (
                filtered.groupby(["Date", "Sentiment_offline"])
                .size()
                .reset_index(name="Count")
            )
            trend_pivot = (
                trend_df.pivot(
                    index="Date", columns="Sentiment_offline", values="Count"
                )
                .fillna(0)
                .sort_index()
            )
            st.line_chart(trend_pivot)
            st.caption(
                "Trend becomes more meaningful as more days of feedback are collected."
            )

    # ====================================================
    # TAB 2: DEPARTMENT COMPARISON
    # ====================================================
    with tab_dept_cmp:
        st.subheader("🏥 Department Comparison")

        if "Department/Ward" not in df.columns:
            st.info("Department information is not available in the dataset.")
        else:
            # For comparison we respect date/category/sentiment filters,
            # but we ignore the specific Department filter (we want all depts).
            comp_df = df.copy()

            if (
                start_date is not None
                and end_date is not None
                and "Date" in comp_df.columns
            ):
                comp_df = comp_df[
                    (comp_df["Date"] >= start_date) & (comp_df["Date"] <= end_date)
                ]

            if selected_cat != "All" and cat_col in comp_df.columns:
                comp_df = comp_df[comp_df[cat_col] == selected_cat]

            if selected_sent != "All" and "Sentiment_offline" in comp_df.columns:
                comp_df = comp_df[comp_df["Sentiment_offline"] == selected_sent]

            if comp_df.empty:
                st.info("No data available for comparison with the current filters.")
            else:
                # --- Average Overall Rating per department ---
                if "OverallRating" in comp_df.columns:
                    st.markdown("#### Average Overall Rating by Department")
                    rating_summary = (
                        comp_df
                        .groupby("Department/Ward")["OverallRating"]
                        .mean()
                        .reset_index()
                    )
                    rating_summary["OverallRating"] = rating_summary["OverallRating"].round(2)
                    st.bar_chart(rating_summary.set_index("Department/Ward"))

                # --- Sentiment mix per department ---
                if "Sentiment_offline" in comp_df.columns:
                    st.markdown("#### Sentiment Mix by Department")
                    sent_dept = comp_df.pivot_table(
                        index="Department/Ward",
                        columns="Sentiment_offline",
                        aggfunc="size",
                        fill_value=0,
                    )
                    st.dataframe(sent_dept, use_container_width=True)

                # --- Emotion mix per department (optional) ---
                if "Emotion_primary" in comp_df.columns:
                    st.markdown("#### Emotion Mix by Department (GoEmotions)")
                    emo_dept_cmp = comp_df.pivot_table(
                        index="Department/Ward",
                        columns="Emotion_primary",
                        aggfunc="size",
                        fill_value=0,
                    )
                    st.dataframe(emo_dept_cmp, use_container_width=True)

    # ====================================================
    # TAB 3: FEEDBACK DETAILS
    # ====================================================
    with tab_details:
        st.subheader("Feedback Details (Filtered)")

        cols_order = [
            "Timestamp",
            "Date",
            "Department/Ward",
            "VisitType",
            "AgeGroup",
            "Gender",
            "Feedback",
            "Category_from_rating",
            "IssueTags",
            cat_col,  # whichever main category column we picked
            "Sentiment_offline",
            "OverallRating",
        ]
        show_cols = unique_existing_columns(filtered, cols_order)

        if not filtered.empty and show_cols:
            st.dataframe(filtered[show_cols], use_container_width=True)
        else:
            st.info("No feedback rows match the current filter selection.")

    # ====================================================
    # TAB 4: REPORTS & WORDCLOUD
    # ====================================================
    with tab_reports:
        # ---------- Weekly summary ----------
        st.subheader("📅 Weekly Summary (Offline)")
        if weekly_df is not None and not weekly_df.empty:
            st.dataframe(weekly_df, use_container_width=True)
        else:
            st.info("Weekly summary file not found or empty.")

        st.markdown("---")

        # ---------- Wordcloud ----------
        st.subheader("☁️ Wordcloud of Feedback Text")

        if os.path.exists(WORDCLOUD_FILE):
            st.image(
                WORDCLOUD_FILE,
                caption="Wordcloud of Feedback (all feedback text combined)",
                use_container_width=True,
            )
        else:
            st.info(
                f"No wordcloud image found at `{WORDCLOUD_FILE}`.\n\n"
                "Run `py src\\wordcloud_offline.py` after generating "
                "`data/processed/feedback_classified_offline.csv`."
            )

        st.markdown("---")

        # ---------- PDF download ----------
        st.subheader("📄 Download Weekly PDF Report")

        if os.path.exists(PDF_FILE):
            with open(PDF_FILE, "rb") as f:
                st.download_button(
                    label="📥 Download Weekly Report PDF",
                    data=f,
                    file_name="weekly_report_offline.pdf",
                    mime="application/pdf",
                )
        else:
            st.info(
                f"No PDF report found at `{PDF_FILE}`.\n\n"
                "Run `py src\\pdf_report_offline.py` to generate it."
            )


if __name__ == "__main__":
    main()
