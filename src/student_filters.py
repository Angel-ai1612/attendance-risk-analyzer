"""Selection helpers for the attendance dashboard."""


def filter_students_by_risk(students, risk_levels):
    """Return only students in the selected risk categories."""
    return students.loc[students["risk_label"].isin(risk_levels)].copy()
