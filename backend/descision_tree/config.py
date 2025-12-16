# backend/descision_tree/config.py
import os

# This file is in: COLLEGE PROJECT/backend/descision_tree/config.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Go UP TWO LEVELS to reach: COLLEGE PROJECT/
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))

CSV_DIR = os.path.join(PROJECT_ROOT, "csv")         
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results") 
MODEL_PATH = os.path.join(RESULTS_DIR, "decision_tree_model.pkl")

# Categorical features (MATCHING YOUR DATA)
CATEGORICAL_COLS = [
    "Program",
    "Stream",
    "Quota",
    "Category",
    "Seat Type",
    "District",
]

# Numeric features (MATCHING YOUR DATA)
NUMERIC_COLS = [
    "Year",
    "institute_rank",
    "average_ctc",
    "median_ctc",
    "highest_ctc",
    "overall_aspect_score",
    "placement_score",
]
