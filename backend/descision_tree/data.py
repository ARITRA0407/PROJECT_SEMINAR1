# backend/decision_tree/data.py
import os
import pandas as pd

from .config import CSV_DIR, CATEGORICAL_COLS, NUMERIC_COLS


def _clean_str_col(series: pd.Series) -> pd.Series:
    """Apply the same string cleaning logic you use in recommendation.py."""
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .replace("nan", "")
        .fillna("")
    )


def load_rank_data():
    """
    Rebuild a 'master_rank_df' very similar to _prepare_master_rank_df(),
    but standalone for the Decision Tree pipeline.
    """
    REQUIRED_COLUMNS = [
        "Year", "Round", "Institute", "Program", "Stream",
        "Seat Type", "Quota", "Category", "Opening Rank", "Closing Rank"
    ]

    combined_rank_data = []

    # Loop over all rank_20xx.csv files in csv/
    for fname in os.listdir(CSV_DIR):
        if not fname.startswith("rank_20") or not fname.endswith(".csv"):
            continue

        df_name = fname[:-4]  # e.g. 'rank_2024'
        path = os.path.join(CSV_DIR, fname)
        df = pd.read_csv(path).copy()

        # Year from file name
        try:
            year = int(df_name.split("_")[1])
        except Exception:
            year = pd.NA
        df["Year"] = year

        # Ensure Seat Type column
        if "Seat Type" not in df.columns:
            df["Seat Type"] = "N/A"

        # Normalize Stream similar to your code
        if "Stream" in df.columns and not df["Stream"].empty:
            df["Stream"] = (
                df["Stream"]
                .fillna("")
                .astype(str)
                .str.replace(
                    r"B\.E/B\.Tech.*|B\.E/B\.Arch.*|B\.Tech.*",
                    "b.e/b. tech",
                    regex=True,
                )
            )

        # Ensure all required columns exist
        for col in REQUIRED_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA

        combined_rank_data.append(df[REQUIRED_COLUMNS])

    if not combined_rank_data:
        raise RuntimeError("No rank_20xx CSV files found to build training data.")

    master_df = pd.concat(combined_rank_data, ignore_index=True)

    # Numeric conversion for ranks
    for col in ["Opening Rank", "Closing Rank"]:
        master_df[col] = pd.to_numeric(master_df[col], errors="coerce")

    # Standardize key text columns for reliable filtering
    text_cols_to_clean = ["Institute", "Program", "Stream", "Quota", "Category", "Seat Type"]
    for col in text_cols_to_clean:
        if col in master_df.columns:
            master_df[col] = _clean_str_col(master_df[col])
        else:
            master_df[col] = ""

    # Merge District from college.csv (like your _prepare_master_rank_df)
    college_path = os.path.join(CSV_DIR, "college.csv")
    if os.path.exists(college_path):
        college_df = pd.read_csv(college_path)[["Institute", "District"]].copy()
        college_df["Institute"] = _clean_str_col(college_df["Institute"])
        college_df["District"] = _clean_str_col(college_df["District"])
        master_df = master_df.merge(college_df, on="Institute", how="left")
    else:
        master_df["District"] = pd.NA

    # Clean District too
    master_df["District"] = _clean_str_col(master_df["District"])

    return master_df


def load_quality_data():
    """
    Build quality features from placement.csv and reviews.csv
    using the column names and renames from your _prepare_quality_data.
    """
    placement_path = os.path.join(CSV_DIR, "placement.csv")
    reviews_path = os.path.join(CSV_DIR, "reviews.csv")

    placement_df = pd.DataFrame()
    reviews_df = pd.DataFrame()

    if os.path.exists(placement_path):
        placement_df = pd.read_csv(placement_path).copy()
    if os.path.exists(reviews_path):
        reviews_df = pd.read_csv(reviews_path).copy()

    # ---------- Placement ----------
    quality_placement = pd.DataFrame()
    if not placement_df.empty:
        if "Institute" in placement_df.columns:
            placement_df["Institute"] = _clean_str_col(placement_df["Institute"])
        if "Program" in placement_df.columns:
            placement_df["Program"] = _clean_str_col(placement_df["Program"])

        # Rename to match your code
        placement_df = placement_df.rename(
            columns={
                "top_recruiters": "top recruiter",
                "job_titles": "job_title",
                "inst_rank": "institute_rank",
            }
        )

        # Convert CTC columns to numeric
        for col in ["average_ctc", "median_ctc", "highest_ctc"]:
            if col in placement_df.columns:
                placement_df[col] = pd.to_numeric(placement_df[col], errors="coerce")

        # Aggregate per (Institute, Program)
        agg_funcs = {}
        for col in ["average_ctc", "median_ctc", "highest_ctc"]:
            if col in placement_df.columns:
                agg_funcs[col] = "max"  # best case
        if "institute_rank" in placement_df.columns:
            agg_funcs["institute_rank"] = "min"  # best rank

        grp_cols = [c for c in ["Institute", "Program"] if c in placement_df.columns]
        if agg_funcs and grp_cols:
            quality_placement = placement_df.groupby(grp_cols).agg(agg_funcs).reset_index()

    # ---------- Reviews ----------
    quality_reviews = pd.DataFrame()
    if not reviews_df.empty:
        # In your _prepare_quality_data, you rename college_name -> Institute
        reviews_df = reviews_df.rename(columns={"college_name": "Institute"})
        if "Institute" in reviews_df.columns:
            reviews_df["Institute"] = _clean_str_col(reviews_df["Institute"])

        # Numeric conversion for scores
        review_cols = [
            "rating",
            "sentiment_score",
            "mess_score",
            "professor_score",
            "campus_score",
            "placements_score",
            "infrastructure_score",
            "overall_aspect_score",
        ]
        for col in review_cols:
            if col in reviews_df.columns:
                reviews_df[col] = pd.to_numeric(reviews_df[col], errors="coerce")

        # Aggregate per institute
        present_review_cols = [c for c in review_cols if c in reviews_df.columns]
        if present_review_cols:
            quality_reviews = (
                reviews_df.groupby("Institute")[present_review_cols]
                .mean()
                .reset_index()
            )
            # For the model we want:
            #   overall_aspect_score (same name)
            #   placement_score      (from placements_score)
            if "placements_score" in quality_reviews.columns:
                quality_reviews = quality_reviews.rename(
                    columns={"placements_score": "placement_score"}
                )

    # Merge placement (Institute, Program) with reviews (Institute)
    if not quality_placement.empty and not quality_reviews.empty:
        quality_df = quality_placement.merge(
            quality_reviews,
            on="Institute",
            how="left"
        )
    elif not quality_placement.empty:
        quality_df = quality_placement.copy()
    elif not quality_reviews.empty:
        quality_df = quality_reviews.copy()
    else:
        quality_df = pd.DataFrame()

    return quality_df


def build_training_df():
    """
    Final training frame:
    rank data + quality metrics, with Closing Rank as target.
    """
    rank_df = load_rank_data()
    quality_df = load_quality_data()

    # Merge on Institute + Program when available
    merge_cols = ["Institute"]
    if "Program" in quality_df.columns:
        merge_cols.append("Program")

    training_df = rank_df.merge(
        quality_df,
        on=[c for c in merge_cols if c in quality_df.columns],
        how="left",
    )

    # Keep only rows with valid Closing Rank
    training_df = training_df[training_df["Closing Rank"].notna()]
    training_df["Closing Rank"] = pd.to_numeric(
        training_df["Closing Rank"], errors="coerce"
    )
    training_df = training_df[training_df["Closing Rank"].notna()]

    # Ensure District at least exists as a string column
    if "District" not in training_df.columns:
        training_df["District"] = ""

    # Clean District just in case
    training_df["District"] = _clean_str_col(training_df["District"])

    return training_df


def prepare_X_y(df: pd.DataFrame):
    """
    Split DataFrame into (X, y) using CATEGORICAL_COLS and NUMERIC_COLS
    from config.py, with safe fallbacks if any are missing.
    """
    # Ensure numeric columns exist
    for col in NUMERIC_COLS:
        if col not in df.columns:
            df[col] = df[col].median()
    # Ensure categorical columns exist
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = "unknown"

    X = df[CATEGORICAL_COLS + NUMERIC_COLS].copy()
    y = df["Closing Rank"].astype(float)
    return X, y
