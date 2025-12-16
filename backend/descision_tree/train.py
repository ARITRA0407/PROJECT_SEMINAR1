# backend/decision_tree/train.py
import os
import json  # NEW
import joblib
import numpy as np  # NEW
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,  # NEW
    r2_score,            # NEW
)
import matplotlib.pyplot as plt

from .config import MODEL_PATH, CATEGORICAL_COLS, NUMERIC_COLS, RESULTS_DIR
from .data import build_training_df, prepare_X_y


def train_decision_tree():
    df = build_training_df()
    X, y = prepare_X_y(df)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", "passthrough", NUMERIC_COLS),
        ]
    )

    regressor = DecisionTreeRegressor(
        max_depth=10,
        min_samples_leaf=20,
        random_state=42,
    )

    model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("regressor", regressor),
    ])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)

    # =========================
    # PREDICTIONS & METRICS
    # =========================
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)

    # Train metrics
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_rmse = np.sqrt(train_mse)
    train_r2 = r2_score(y_train, y_train_pred)

    # Validation metrics
    val_mae = mean_absolute_error(y_val, y_val_pred)
    val_mse = mean_squared_error(y_val, y_val_pred)
    val_rmse = np.sqrt(val_mse)
    val_r2 = r2_score(y_val, y_val_pred)

    print("=== Decision Tree Regression Metrics ===")
    print("Train:")
    print(f"  MAE : {train_mae:.4f}")
    print(f"  MSE : {train_mse:.4f}")
    print(f"  RMSE: {train_rmse:.4f}")
    print(f"  R²  : {train_r2:.4f}")
    print("Validation:")
    print(f"  MAE : {val_mae:.4f}")
    print(f"  MSE : {val_mse:.4f}")
    print(f"  RMSE: {val_rmse:.4f}")
    print(f"  R²  : {val_r2:.4f}")

    # Make sure results directory exists
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Save metrics to JSON for later inspection
    metrics = {
        "train": {
            "mae": float(train_mae),
            "mse": float(train_mse),
            "rmse": float(train_rmse),
            "r2": float(train_r2),
        },
        "validation": {
            "mae": float(val_mae),
            "mse": float(val_mse),
            "rmse": float(val_rmse),
            "r2": float(val_r2),
        },
    }
    metrics_path = os.path.join(RESULTS_DIR, "decision_tree_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print("Metrics saved to:", metrics_path)

    # === Save decision tree image ===
    # Get the fitted preprocessor and regressor from the pipeline
    fitted_preprocessor = model.named_steps["preprocess"]
    fitted_regressor = model.named_steps["regressor"]

    # Get feature names after one-hot + numeric passthrough
    try:
        feature_names = fitted_preprocessor.get_feature_names_out()
    except AttributeError:
        # Fallback: no feature names (older sklearn) – use indices
        n_features = fitted_regressor.n_features_in_
        feature_names = [f"f{i}" for i in range(n_features)]

    # Plot a limited-depth version of the tree for readability
    plt.figure(figsize=(24, 12))
    plot_tree(
        fitted_regressor,
        feature_names=feature_names,
        filled=True,
        max_depth=3,           # show top levels only so the image is readable
        rounded=True,
        fontsize=8,
    )
    tree_img_path = os.path.join(RESULTS_DIR, "decision_tree_depth3.png")
    plt.tight_layout()
    plt.savefig(tree_img_path, dpi=150)
    plt.close()
    print("Decision Tree image saved to:", tree_img_path)

    # === Save model ===
    joblib.dump(model, MODEL_PATH)
    print("Decision Tree model saved to:", MODEL_PATH)


if __name__ == "__main__":
    train_decision_tree()
