import pandas as pd
import numpy as np

def load_student_dataset() -> pd.DataFrame:
    """
    Generates a consistent panel dataset (2021-2024) for 6 students
    with Marks, Attendance, Study_Hours, and Weak_Subject insights.
    """
    np.random.seed(42)
    students = ["Aman", "Priya", "Rohit", "Sneha", "Karan", "Neha"]
    years = [2021, 2022, 2023, 2024]

    base_profiles = {
        "Aman":  {"marks": 64, "growth": 4.5, "att": 68, "hours": 5.8, "weak": "Database Systems"},
        "Priya": {"marks": 76, "growth": 1.2, "att": 82, "hours": 4.6, "weak": "Operating Systems"},
        "Rohit": {"marks": 70, "growth": 2.8, "att": 74, "hours": 4.8, "weak": "Data Structures"},
        "Sneha": {"marks": 72, "growth": 2.0, "att": 84, "hours": 6.3, "weak": "Machine Learning"},
        "Karan": {"marks": 64, "growth": 3.0, "att": 72, "hours": 3.7, "weak": "Data Structures"},
        "Neha":  {"marks": 59, "growth": 5.0, "att": 73, "hours": 5.1, "weak": "Machine Learning"},
    }

    records = []
    for student in students:
        prof = base_profiles[student]
        for idx, year in enumerate(years):
            marks = round(min(98.0, prof["marks"] + idx * prof["growth"] + np.random.uniform(-1.5, 1.5)), 2)
            attendance = round(min(99.0, prof["att"] + idx * 1.1 + np.random.uniform(-1.0, 1.5)), 2)
            study_hours = round(max(2.0, prof["hours"] + idx * 0.25 + np.random.uniform(-0.2, 0.2)), 2)
            
            if marks < 68 or attendance < 72:
                risk_level = "High Attention Needed"
            elif marks < 75 or attendance < 78:
                risk_level = "Moderate / On Track"
            else:
                risk_level = "Strong Performer"

            records.append({
                "Student": student,
                "Year": year,
                "Marks": marks,
                "Attendance": attendance,
                "Study_Hours": study_hours,
                "Focus_Subject": prof["weak"],
                "Status": risk_level
            })

    return pd.DataFrame(records)


def compute_student_metrics(df: pd.DataFrame, student_name: str) -> dict:
    """
    Computes exact structured metrics for a selected student to pass into the GenAI layer.
    """
    s_df = df[df["Student"] == student_name].sort_values("Year")
    class_avg_marks = round(df["Marks"].mean(), 2)
    class_avg_att = round(df["Attendance"].mean(), 2)

    first_year = s_df.iloc[0]
    latest_year = s_df.iloc[-1]

    marks_change = round(latest_year["Marks"] - first_year["Marks"], 2)
    att_change = round(latest_year["Attendance"] - first_year["Attendance"], 2)

    corr = s_df["Study_Hours"].corr(s_df["Marks"])
    corr_val = round(corr, 2) if not np.isnan(corr) else 0.0

    return {
        "student_name": student_name,
        "years_covered": f"{int(first_year['Year'])}-{int(latest_year['Year'])}",
        "avg_marks": round(s_df["Marks"].mean(), 2),
        "latest_marks": latest_year["Marks"],
        "marks_trend_delta": marks_change,
        "avg_attendance": round(s_df["Attendance"].mean(), 2),
        "latest_attendance": latest_year["Attendance"],
        "attendance_trend_delta": att_change,
        "avg_study_hours": round(s_df["Study_Hours"].mean(), 2),
        "latest_study_hours": latest_year["Study_Hours"],
        "study_marks_correlation": corr_val,
        "primary_weak_subject": latest_year["Focus_Subject"],
        "current_status": latest_year["Status"],
        "class_benchmark_marks": class_avg_marks,
        "class_benchmark_attendance": class_avg_att,
        "yearly_records": s_df[["Year", "Marks", "Attendance", "Study_Hours"]].to_dict(orient="records")
    }