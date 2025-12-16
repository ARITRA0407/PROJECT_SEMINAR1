import os
import pandas as pd
import numpy as np
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error, explained_variance_score
import matplotlib.pyplot as plt

# -------------------------------
# FILE PATHS
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "..", "csv")
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")
MODEL_PATH = os.path.join(RESULTS_DIR, "decision_tree_model.pkl")
METRICS_PATH = os.path.join(RESULTS_DIR, "decision_tree_evaluation.json")
TREE_IMAGE_PATH = os.path.join(RESULTS_DIR, "decision_tree_depth3.png")
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------------
# CONFIG: Columns
# -------------------------------
CATEGORICAL_COLS = ["Program","Stream","Quota","Category","Seat Type","District"]
NUMERIC_COLS = ["Year","institute_rank","average_ctc","median_ctc","highest_ctc","overall_aspect_score","placement_score"]

# -------------------------------
# LOAD RANK DATA
# -------------------------------
rank_files = [f for f in os.listdir(CSV_DIR) if f.startswith("rank_20") and f.endswith(".csv")]
rank_dfs = []
for f in rank_files:
    path = os.path.join(CSV_DIR, f)
    df = pd.read_csv(path)
    year = int(f.split("_")[1].split(".")[0])
    df["Year"] = year
    for col in ["Seat Type","Stream"]:
        if col not in df.columns:
            df[col] = ""
    for col in ["Opening Rank","Closing Rank"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    text_cols = ["Institute","Program","Stream","Quota","Category","Seat Type"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower().replace("nan","").fillna("")
        else:
            df[col] = ""
    rank_dfs.append(df)
rank_df = pd.concat(rank_dfs, ignore_index=True)
rank_df = rank_df[rank_df["Closing Rank"].notna()]
rank_df["Closing Rank"] = pd.to_numeric(rank_df["Closing Rank"], errors="coerce")

# -------------------------------
# LOAD PLACEMENT DATA
# -------------------------------
placement_path = os.path.join(CSV_DIR, "placement.csv")
placement_df = pd.read_csv(placement_path) if os.path.exists(placement_path) else pd.DataFrame()
if not placement_df.empty:
    for col in ["Institute","Program"]:
        if col in placement_df.columns:
            placement_df[col] = placement_df[col].astype(str).str.strip().str.lower().replace("nan","").fillna("")
    for col in ["average_ctc","median_ctc","highest_ctc","inst_rank"]:
        if col in placement_df.columns:
            placement_df[col] = pd.to_numeric(placement_df[col], errors="coerce")
    # Rename inst_rank -> institute_rank for consistency
    if "inst_rank" in placement_df.columns:
        placement_df = placement_df.rename(columns={"inst_rank":"institute_rank"})
    agg_cols = [c for c in ["average_ctc","median_ctc","highest_ctc","institute_rank"] if c in placement_df.columns]
    placement_df = placement_df.groupby(["Institute","Program"]).agg({c:"max" for c in agg_cols}).reset_index()

# -------------------------------
# LOAD REVIEWS DATA
# -------------------------------
reviews_path = os.path.join(CSV_DIR, "reviews.csv")
reviews_df = pd.read_csv(reviews_path) if os.path.exists(reviews_path) else pd.DataFrame()
if not reviews_df.empty:
    reviews_df = reviews_df.rename(columns={"college_name":"Institute"})
    for col in ["Institute"]:
        if col in reviews_df.columns:
            reviews_df[col] = reviews_df[col].astype(str).str.strip().str.lower().replace("nan","").fillna("")
    review_cols = ["rating","sentiment_score","mess_score","professor_score",
                   "campus_score","placements_score","infrastructure_score","overall_aspect_score"]
    for col in review_cols:
        if col in reviews_df.columns:
            reviews_df[col] = pd.to_numeric(reviews_df[col], errors="coerce")
    agg_cols = [c for c in review_cols if c in reviews_df.columns]
    reviews_df = reviews_df.groupby("Institute").agg({c:"mean" for c in agg_cols}).reset_index()
    if "placements_score" in reviews_df.columns:
        reviews_df = reviews_df.rename(columns={"placements_score":"placement_score"})

# -------------------------------
# MERGE ALL DATA
# -------------------------------
train_df = rank_df.copy()
if not placement_df.empty:
    merge_cols = ["Institute","Program"] if "Program" in placement_df.columns else ["Institute"]
    train_df = train_df.merge(placement_df, on=merge_cols, how="left")
if not reviews_df.empty:
    train_df = train_df.merge(reviews_df, on="Institute", how="left")

# -------------------------------
# FILL MISSING VALUES
# -------------------------------
# Fill numeric columns
existing_numeric_cols = [c for c in NUMERIC_COLS if c in train_df.columns]
median_value = train_df[existing_numeric_cols].median().median() if existing_numeric_cols else 0
for col in NUMERIC_COLS:
    if col not in train_df.columns:
        train_df[col] = median_value
train_df["Closing Rank"] = pd.to_numeric(train_df["Closing Rank"], errors="coerce")

# Fill categorical columns
for col in CATEGORICAL_COLS:
    if col not in train_df.columns:
        train_df[col] = "unknown"

X = train_df[CATEGORICAL_COLS + NUMERIC_COLS]
y = train_df["Closing Rank"]

# -------------------------------
# SPLIT TRAIN/VALIDATION
# -------------------------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# MODEL PIPELINE
# -------------------------------
preprocessor = ColumnTransformer(transformers=[
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ("num", "passthrough", NUMERIC_COLS)
])
regressor = DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=42)
model = Pipeline(steps=[("preprocess", preprocessor), ("regressor", regressor)])

# -------------------------------
# TRAIN
# -------------------------------
model.fit(X_train, y_train)

# -------------------------------
# PREDICTIONS
# -------------------------------
y_train_pred = model.predict(X_train)
y_val_pred = model.predict(X_val)

# -------------------------------
# EXTENDED METRICS
# -------------------------------
def calculate_extended_metrics(y_true, y_pred):
    errors = y_true - y_pred
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "explained_variance": float(explained_variance_score(y_true, y_pred)),
        "prediction_mean": float(np.mean(y_pred)),
        "prediction_std": float(np.std(y_pred)),
        "prediction_min": float(np.min(y_pred)),
        "prediction_max": float(np.max(y_pred)),
        "residual_mean": float(np.mean(errors)),
        "residual_std": float(np.std(errors)),
        "residual_min": float(np.min(errors)),
        "residual_max": float(np.max(errors)),
        "percent_within_5": float(np.mean(np.abs(errors) <= 5) * 100),
        "percent_within_10": float(np.mean(np.abs(errors) <= 10) * 100)
    }

metrics = {
    "train": calculate_extended_metrics(y_train, y_train_pred),
    "validation": calculate_extended_metrics(y_val, y_val_pred)
}

# Save metrics
with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=4)
print(f"Metrics saved at: {METRICS_PATH}")

# -------------------------------
# FEATURE IMPORTANCE / TREE IMAGE
# -------------------------------
fitted_regressor = model.named_steps["regressor"]
fitted_preprocessor = model.named_steps["preprocess"]

try:
    feature_names = fitted_preprocessor.get_feature_names_out()
except AttributeError:
    n_features = fitted_regressor.n_features_in_
    feature_names = [f"f{i}" for i in range(n_features)]

plt.figure(figsize=(24,12))
plot_tree(fitted_regressor, feature_names=feature_names, filled=True, max_depth=3, rounded=True, fontsize=8)
plt.tight_layout()
plt.savefig(TREE_IMAGE_PATH, dpi=150)
plt.close()
print(f"Decision Tree image saved at: {TREE_IMAGE_PATH}")

# -------------------------------
# SAVE MODEL
# -------------------------------
joblib.dump(model, MODEL_PATH)
print(f"Decision Tree model saved at: {MODEL_PATH}")
