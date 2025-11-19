# src/pdf_report_offline.py

import os
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

INPUT_FILE = "data/processed/feedback_classified_offline.csv"
WEEKLY_FILE = "data/processed/weekly_summary_offline.csv"
OUTPUT_PDF = "reports/weekly_report_offline.pdf"


def load_data():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"{INPUT_FILE} not found")

    df = pd.read_csv(INPUT_FILE)

    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df["Date"] = df["Timestamp"].dt.date

    weekly_df = None
    if os.path.exists(WEEKLY_FILE):
        weekly_df = pd.read_csv(WEEKLY_FILE)

    return df, weekly_df


def make_table(data, col_widths=None):
    t = Table(data, colWidths=col_widths)
    style = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
    )
    t.setStyle(style)
    return t


def build_pdf_report():
    df, weekly_df = load_data()

    # ---------- basic metrics ----------
    total = len(df)
    pos = (df["Sentiment_offline"] == "Positive").sum() if "Sentiment_offline" in df.columns else 0
    neg = (df["Sentiment_offline"] == "Negative").sum() if "Sentiment_offline" in df.columns else 0
    neu = (df["Sentiment_offline"] == "Neutral").sum() if "Sentiment_offline" in df.columns else 0

    avg_overall = df["OverallRating"].mean() if "OverallRating" in df.columns else None

    start_date = df["Date"].min() if "Date" in df.columns else None
    end_date = df["Date"].max() if "Date" in df.columns else None

    # ---------- report setup ----------
    os.makedirs(os.path.dirname(OUTPUT_PDF), exist_ok=True)
    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title", parent=styles["Title"], alignment=1, fontSize=20, spaceAfter=12
    )
    h1 = ParagraphStyle(
        "Heading1", parent=styles["Heading1"], spaceBefore=12, spaceAfter=6
    )
    normal = styles["BodyText"]

    story = []

    # ---------- Title ----------
    title_text = "Hospital Feedback – Weekly Report"
    story.append(Paragraph(title_text, title_style))

    meta_lines = [
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    ]
    if start_date and end_date:
        meta_lines.append(f"Reporting period: {start_date} to {end_date}")
    story.append(Paragraph("<br/>".join(meta_lines), normal))
    story.append(Spacer(1, 12))

    # ---------- Executive summary ----------
    story.append(Paragraph("1. Executive Summary", h1))

    summary_text = (
        f"Total feedback received in this period: <b>{total}</b>."
        f" Positive: <b>{pos}</b>, Neutral: <b>{neu}</b>, Negative: <b>{neg}</b>."
    )
    if avg_overall is not None:
        summary_text += f" Average overall rating: <b>{avg_overall:.2f}</b> / 5."
    story.append(Paragraph(summary_text, normal))
    story.append(Spacer(1, 6))

    # ---------- Overall statistics table ----------
    overall_data = [
        ["Metric", "Value"],
        ["Total feedback", total],
        ["Positive", pos],
        ["Neutral", neu],
        ["Negative", neg],
    ]
    if avg_overall is not None:
        overall_data.append(["Average Overall Rating", f"{avg_overall:.2f} / 5"])

    story.append(make_table(overall_data, col_widths=[6 * cm, 4 * cm]))
    story.append(Spacer(1, 12))

    # ---------- Department-wise summary ----------
    if "Department/Ward" in df.columns:
        story.append(Paragraph("2. Department-wise Summary", h1))

        dept_group = df.groupby("Department/Ward")

        rows = [["Department", "#Feedback", "Avg Rating", "#Negative", "#Positive"]]
        for dept, g in dept_group:
            c_total = len(g)
            c_neg = (g["Sentiment_offline"] == "Negative").sum() if "Sentiment_offline" in g.columns else 0
            c_pos = (g["Sentiment_offline"] == "Positive").sum() if "Sentiment_offline" in g.columns else 0
            avg_dep = g["OverallRating"].mean() if "OverallRating" in g.columns else None
            avg_text = f"{avg_dep:.2f}" if avg_dep is not None else "-"
            rows.append([dept, c_total, avg_text, c_neg, c_pos])

        story.append(make_table(rows, col_widths=[5 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm]))
        story.append(Spacer(1, 12))

    # ---------- Parameter-wise analysis ----------
    params = ["StaffRating", "WaitingRating", "CleanlinessRating", "FacilitiesRating", "OverallRating"]
    available = [p for p in params if p in df.columns]
    if available:
        story.append(Paragraph("3. Parameter-wise Ratings", h1))

        param_rows = [["Parameter", "Average Rating (1–5)"]]
        for p in available:
            param_rows.append([p.replace("Rating", ""), f"{df[p].mean():.2f}"])

        story.append(make_table(param_rows, col_widths=[7 * cm, 3 * cm]))
        story.append(Spacer(1, 12))

    # ---------- Key feedback ----------
    story.append(Paragraph("4. Key Feedback Highlights", h1))

    if "Sentiment_offline" in df.columns and "Feedback" in df.columns:
        neg_df = df[df["Sentiment_offline"] == "Negative"].copy()
        pos_df = df[df["Sentiment_offline"] == "Positive"].copy()

        def shorten(text, n=200):
            return text if len(str(text)) <= n else str(text)[: n - 3] + "..."

        story.append(Paragraph("<b>Top Negative Feedback:</b>", normal))
        if not neg_df.empty:
            for _, row in neg_df.head(5).iterrows():
                dept = row.get("Department/Ward", "Unknown")
                txt = shorten(row.get("Feedback", ""))
                story.append(Paragraph(f"• [{dept}] {txt}", normal))
        else:
            story.append(Paragraph("No negative feedback in this period.", normal))

        story.append(Spacer(1, 6))
        story.append(Paragraph("<b>Top Positive Feedback:</b>", normal))
        if not pos_df.empty:
            for _, row in pos_df.head(5).iterrows():
                dept = row.get("Department/Ward", "Unknown")
                txt = shorten(row.get("Feedback", ""))
                story.append(Paragraph(f"• [{dept}] {txt}", normal))
        else:
            story.append(Paragraph("No positive feedback in this period.", normal))

    if weekly_df is not None:
        story.append(Spacer(1, 12))
        story.append(Paragraph("5. Weekly Summary Table (Raw)", h1))
        story.append(Paragraph("This table is directly taken from weekly_summary_offline.csv.", normal))
        story.append(Spacer(1, 6))
        story.append(make_table([weekly_df.columns.tolist()] + weekly_df.values.tolist()))

    doc.build(story)
    print(f"[OK] PDF report saved to: {OUTPUT_PDF}")


if __name__ == "__main__":
    build_pdf_report()
