"""Shared paths, column definitions and small helpers."""
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Student_Depression_Dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "Student_Depression_Detection_Pipeline.pkl"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

TARGET = "Depression"
POSITIVE_LABEL = "Yes"

NUMERICAL_COLS = ["Age", "Current_semester", "CGPA", "Cost_without_study"]
CATEGORICAL_COLS = [
    "Gender",
    "Family_background",
    "Relationship_status",
    "Marital_status",
    "Living_style",
    "friend_circle",
    "Health_condition",
    "Home_division",
]
# Column order the pipeline was trained with
FEATURE_COLS = [
    "Gender", "Age", "Family_background", "Relationship_status", "Marital_status",
    "Living_style", "Current_semester", "CGPA", "friend_circle", "Health_condition",
    "Cost_without_study", "Home_division",
]

# Friendlier labels for the UI
LABELS = {
    "Gender": "Gender",
    "Age": "Age",
    "Family_background": "Family background",
    "Relationship_status": "Relationship status",
    "Marital_status": "Marital status",
    "Living_style": "Living style",
    "Current_semester": "Current semester",
    "CGPA": "CGPA",
    "friend_circle": "Has a friend circle",
    "Health_condition": "Health condition",
    "Cost_without_study": "Monthly cost (non-study)",
    "Home_division": "Home division",
}


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def load_pipeline():
    return joblib.load(MODEL_PATH)
