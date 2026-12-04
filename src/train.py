"""
Smartphone App Success Prediction
Run:
    python src/train.py train --train-data data/train.csv
    python src/train.py evaluate --test-data data/test.csv
    python src/train.py predict
"""
from pathlib import Path
import argparse
import json
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.base import clone
import joblib
from metrics import display

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_STATE = 42
TARGET_THRESHOLD = 1_000_000

def parse_installs(value):
    """Convert values such as '1,000,000+' to integers."""
    if pd.isna(value):
        return np.nan
    cleaned = re.sub(r"[^0-9]", "", str(value))
    return float(cleaned) if cleaned else np.nan

def parse_size_mb(value):
    """Convert Play Store sizes to MB; 'Varies with device' becomes missing."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    if s in ("Varies with device", ""):
        return np.nan
    try:
        if s.endswith("M"):
            return float(s[:-1])
        if s.endswith("k"):
            return float(s[:-1]) / 1024
        return float(s)
    except ValueError:
        return np.nan

def parse_price(value):
    if pd.isna(value):
        return np.nan
    return parse_installs(value)

def clean_android_version(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    if s in ("Varies with device", ""):
        return np.nan
    match = re.search(r"\d+(?:\.\d+)?", s)
    return float(match.group()) if match else np.nan


def load_and_prepare(path, threshold, feature_engineering=True):
    df = pd.read_csv(path)
    required = {"App", "Installs"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    # Keep one record per app to reduce duplicate-app leakage.
    df = df.drop_duplicates(subset=["App"], keep="last").copy()
    df["installs_numeric"] = df["Installs"].apply(parse_installs)
    df = df.dropna(subset=["installs_numeric"])
    df["success"] = (
        df["installs_numeric"] >= threshold
    ).astype(int)

    # Original input features
    feature_cols = [
        "Category", "Type", "Price", "Size", "Content Rating",
        "Genres", "Android Ver"
    ]

    absent = [c for c in feature_cols if c not in df.columns]
    if absent:
        raise ValueError(
            f"Dataset is missing expected feature columns: {absent}"
        )

    X = df[feature_cols].copy()

    # Existing preprocessing
    X["Price"] = X["Price"].apply(parse_price)
    X["Android Ver"] = X["Android Ver"].apply(clean_android_version)

    if feature_engineering:
        # Convert app size to MB, then add size bands as a categorical feature.
        X["Size_MB"] = X["Size"].apply(convert_size_to_mb)
        X["Size_Category"] = pd.cut(
            X["Size_MB"],
            bins=[-np.inf, 10, 50, np.inf],
            labels=["Small", "Medium", "Large"]
        )
        X = X.drop(columns=["Size"])
    else:
        # Keep a numeric Size column in the before-engineering feature set.
        X["Size"] = X["Size"].apply(parse_size_mb)

    # Clean categorical columns
    categorical_cols = ["Category", "Type", "Content Rating", "Genres"]
    if feature_engineering:
        categorical_cols.append("Size_Category")

    for c in categorical_cols:
        X[c] = (
            X[c]
            .astype(object)
            .replace({
                "nan": np.nan,
                "NaN": np.nan,
                "": np.nan
            })
        )

    y = df["success"].astype(int)

    return X, y, df


def make_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    positive_scores = None
    if hasattr(model, "predict_proba") and len(np.unique(y_test)) == 2:
        positive_scores = model.predict_proba(X_test)[:, 1]
    scores = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
    }
    if positive_scores is not None:
        scores["roc_auc"] = roc_auc_score(y_test, positive_scores)
    else:
        scores["roc_auc"] = np.nan
    return scores, pred, positive_scores

'''------------------ Feature Engineering (convert size to MB)--------------------'''

def convert_size_to_mb(value):
    """
    Convert app size into MB.
    Handles MB, KB and missing/invalid values.
    """
    if pd.isna(value):
        return np.nan

    value = str(value).strip()

    if value in ["Varies with device", ""]:
        return np.nan

    try:
        if value.endswith("M"):
            return float(value[:-1])

        elif value.endswith("k"):
            return float(value[:-1]) / 1024

        else:
            return np.nan

    except ValueError:
        return np.nan

def main():
    parser = argparse.ArgumentParser(description="Train or evaluate the app success model.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Select and fit a model using training data only.")
    train_parser.add_argument("--train-data", required=True, help="CSV used for training and cross-validation")
    train_parser.add_argument("--threshold", type=int, default=TARGET_THRESHOLD)
    train_parser.add_argument("--tune", action="store_true", help="Tune Random Forest using training data only")
    train_parser.add_argument("--output-dir", default="outputs")

    evaluate_parser = commands.add_parser("evaluate", help="Evaluate a saved model on a separate test CSV.")
    evaluate_parser.add_argument("--test-data", required=True, help="Separate CSV reserved for final evaluation")
    evaluate_parser.add_argument("--model", default="outputs/best_app_success_model.joblib")
    evaluate_parser.add_argument("--output-dir", help="Defaults to the model's directory")

    predict_parser = commands.add_parser("predict", help="Enter one app's attributes and predict its success class.")
    predict_parser.add_argument("--model", default="outputs/best_app_success_model.joblib")

    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate_saved_model(args)
        return
    if args.command == "predict":
        predict_interactive(args)
        return

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X_before, y, raw = load_and_prepare(
        args.train_data, args.threshold, feature_engineering=False
    )
    X, y_after, _ = load_and_prepare(
        args.train_data, args.threshold, feature_engineering=True
    )
    if not y.equals(y_after):
        raise ValueError("Before/after datasets do not have matching target rows.")

    print("\nDATASET OVERVIEW")
    print(f"Rows: {len(X):,} | Features: {X.shape[1]} | Successful class: {y.mean():.1%}")
    print("\nClass counts:\n", y.value_counts().rename(index={0: "Below threshold", 1: "At/above threshold"}))

    # EDA plots
    plt.figure(figsize=(7, 4))
    sns.countplot(x=y.map({0: "Below 1M", 1: "At least 1M"}))
    plt.title("Target class distribution")
    plt.xlabel("Download popularity class")
    plt.ylabel("Number of apps")
    plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=150)
    plt.close()

    if "Category" in raw.columns:
        category_plot = raw.assign(success=y.values).groupby("Category")["success"].mean().sort_values(ascending=False).head(15)
        plt.figure(figsize=(10, 6))
        category_plot.sort_values().plot(kind="barh")
        plt.title("Share of apps reaching the install threshold by category (top 15)")
        plt.xlabel("Share at/above threshold")
        plt.tight_layout()
        plt.savefig(out / "success_by_category.png", dpi=150)
        plt.close()

    y_train = y

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
        # "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, random_state=RANDOM_STATE)
    }

    # Select the feature set and model using cross-validation on training data only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison_results = []
    candidates_by_cv = []
    for feature_set, variant_X in [
        ("Before feature engineering", X_before),
        ("After feature engineering", X),
    ]:
        X_train_variant = variant_X
        preprocessor = make_preprocessor(X_train_variant)

        for name, estimator in candidates.items():
            pipe = Pipeline([("prep", clone(preprocessor)), ("model", clone(estimator))])
            cv_f1 = cross_val_score(
                pipe, X_train_variant, y_train, cv=cv, scoring="f1", n_jobs=-1
            )
            mean_cv_f1 = float(cv_f1.mean())
            comparison_results.append({
                "feature_set": feature_set,
                "model": name,
                "cv_f1_mean": mean_cv_f1,
                "cv_f1_std": float(cv_f1.std()),
            })
            candidates_by_cv.append({
                "feature_set": feature_set,
                "model": name,
                "cv_f1_mean": mean_cv_f1,
                "estimator": estimator,
            })

    # Optional hyperparameter tuning also uses training data only.
    if args.tune:
        print("\nTuning Random Forest with training data only (this may take several minutes)...")
        X_train_engineered = X
        preprocessor = make_preprocessor(X_train_engineered)
        rf_pipe = Pipeline([
            ("prep", clone(preprocessor)),
            ("model", RandomForestClassifier(
                class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
            ))
        ])
        param_grid = {
            "model__n_estimators": [200, 350, 500],
            "model__max_depth": [None, 8, 12, 18],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.7]
        }
        search = RandomizedSearchCV(
            rf_pipe, param_grid, n_iter=12, scoring="f1",
            cv=cv, random_state=RANDOM_STATE, n_jobs=-1, verbose=1,
            refit=False
        )
        search.fit(X_train_engineered, y_train)
        candidates_by_cv.append({
            "feature_set": "After feature engineering",
            "model": "Tuned Random Forest",
            "cv_f1_mean": float(search.best_score_),
            "estimator": clone(rf_pipe).set_params(**search.best_params_).named_steps["model"],
        })
        comparison_results.append({
            "feature_set": "After feature engineering",
            "model": "Tuned Random Forest",
            "cv_f1_mean": float(search.best_score_),
            "cv_f1_std": np.nan,
        })
        print("Best parameters:", search.best_params_)
        print("Best cross-validation F1:", search.best_score_)

    comparison_df = pd.DataFrame(comparison_results).sort_values(
        "cv_f1_mean", ascending=False
    )
    comparison_df.to_csv(out / "feature_engineering_comparison.csv", index=False)
    print("\nCROSS-VALIDATION MODEL / FEATURE SET COMPARISON\n", comparison_df.to_string(index=False))

    best_choice = max(candidates_by_cv, key=lambda item: item["cv_f1_mean"])
    best_name = best_choice["model"]
    best_feature_set = best_choice["feature_set"]
    best_X = X_before if best_feature_set == "Before feature engineering" else X
    X_train = best_X
    final_preprocessor = make_preprocessor(X_train)
    best_model = Pipeline([
        ("prep", final_preprocessor),
        ("model", clone(best_choice["estimator"]))
    ])
    best_model.fit(X_train, y_train)

    # Permutation importance is computed on training rows, never on the test split.
    try:
        perm = permutation_importance(
            best_model, X_train, y_train, n_repeats=8,
            random_state=RANDOM_STATE, scoring="f1", n_jobs=-1
        )
        importance = pd.DataFrame({
            "feature": X_train.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std
        }).sort_values("importance_mean", ascending=False)
        # importance.to_csv(out / "permutation_importance.csv", index=False)
        # Plot original input attributes so the chart can guide feature selection.
        # Training-set importance is descriptive and should not drive final test evaluation.
        chart_data = importance.sort_values("importance_mean", ascending=True)
        plt.figure(figsize=(9, max(4, 0.55 * len(chart_data))))
        plt.barh(
            chart_data["feature"],
            chart_data["importance_mean"],
            xerr=chart_data["importance_std"],
            color="#4C78A8",
            capsize=3,
        )
        plt.axvline(0, color="black", linewidth=0.8)
        plt.xlabel("Decrease in training F1 after shuffling attribute")
        plt.ylabel("Attribute")
        plt.title(f"Attribute contribution for feature selection ({best_name})")
        plt.tight_layout()
        plt.savefig(out / "attribute_contribution.png", dpi=200, bbox_inches="tight")
        plt.close()
    except Exception as exc:
        print("Could not calculate permutation importance:", exc)

    joblib.dump(best_model, out / "best_app_success_model.joblib")
    metadata = {
        "target_definition": f"1 if installs >= {args.threshold:,}; otherwise 0",
        "threshold": args.threshold,
        "best_model": best_name,
        "selected_feature_set": best_feature_set,
        "feature_columns": list(best_X.columns),
        "excluded_columns": ["App", "Rating", "Reviews", "Installs"],
        "random_state": RANDOM_STATE
    }
    (out / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nTrained model and saved training artifacts in: {out.resolve()}")


def predict_interactive(args):
    model_path = Path(args.model)
    metadata_path = model_path.parent / "model_metadata.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    prompts = [
        ("Category", "e.g. GAME"),
        ("Type", "Free or Paid"),
        ("Price", "e.g. 0 or $2.99"),
        ("Size", "e.g. 19M or 512k"),
        ("Content Rating", "e.g. Everyone"),
        ("Genres", "e.g. Action"),
        ("Android Ver", "e.g. 4.0.3 and up"),
    ]
    values = {}
    print("Enter app attributes (copy values from a dataset row; leave unknown values blank).")
    for column, example in prompts:
        value = input(f"{column} ({example}): ").strip()
        values[column] = value if value else np.nan

    row = pd.DataFrame([values])
    row["Price"] = row["Price"].apply(parse_price)
    row["Android Ver"] = row["Android Ver"].apply(clean_android_version)
    feature_engineering = metadata["selected_feature_set"] == "After feature engineering"
    if feature_engineering:
        row["Size_MB"] = row["Size"].apply(convert_size_to_mb)
        row["Size_Category"] = pd.cut(
            row["Size_MB"],
            bins=[-np.inf, 10, 50, np.inf],
            labels=["Small", "Medium", "Large"]
        )
        row = row.drop(columns=["Size"])
    else:
        row["Size"] = row["Size"].apply(parse_size_mb)

    for column in ["Category", "Type", "Content Rating", "Genres", "Size_Category"]:
        if column in row.columns:
            row[column] = row[column].astype(object).replace({"": np.nan, "nan": np.nan, "NaN": np.nan})

    feature_columns = metadata["feature_columns"]
    row = row[feature_columns]
    model = joblib.load(model_path)
    prediction = int(model.predict(row)[0])
    label = "Successful" if prediction == 1 else "Unsuccessful"
    print(f"\nPrediction: {label}")
    print(f"Success means installs >= {metadata['threshold']:,}.")
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(row)[0, 1])
        print(f"Estimated probability of success: {probability:.1%}")


def evaluate_saved_model(args):
    model_path = Path(args.model)
    metadata_path = model_path.parent / "model_metadata.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    threshold = int(metadata["threshold"])
    feature_engineering = metadata["selected_feature_set"] == "After feature engineering"
    X_test, y_test, _ = load_and_prepare(
        args.test_data, threshold, feature_engineering=feature_engineering
    )
    feature_columns = metadata["feature_columns"]
    missing = set(feature_columns) - set(X_test.columns)
    if missing:
        raise ValueError(f"Test dataset is missing model features: {sorted(missing)}")
    X_test = X_test[feature_columns]

    best_model = joblib.load(model_path)
    scores, predictions, positive_scores = evaluate(
        metadata["best_model"], best_model, X_test, y_test
    )
    out = Path(args.output_dir) if args.output_dir else model_path.parent
    out.mkdir(parents=True, exist_ok=True)
    print("\nFinal held-out test results:\n", pd.Series(scores).to_string())
    pd.DataFrame([scores]).to_csv(out / "final_test_results.csv", index=False)
    display(y_test, predictions, out)

    cm = confusion_matrix(y_test, predictions)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Below threshold", "At/above threshold"]
    )
    disp.plot(cmap="Blues", values_format="d")
    labels = [
        ["True Negative", "False Positive"],
        ["False Negative", "True Positive"]
    ]
    for i in range(2):
        for j in range(2):
            disp.ax_.text(
                j, i, f"\n{labels[i][j]}", ha="center", va="top",
                color="black", fontsize=11, fontweight="bold"
            )
    plt.title(f"Confusion matrix — {metadata['best_model']}")
    plt.tight_layout()
    plt.savefig(out / "best_model_confusion_matrix.png", dpi=150)
    plt.close()

    if positive_scores is not None:
        RocCurveDisplay.from_predictions(y_test, positive_scores)
        plt.title(f"ROC curve — {metadata['best_model']}")
        plt.tight_layout()
        plt.savefig(out / "best_model_roc_curve.png", dpi=150)
        plt.close()
        PrecisionRecallDisplay.from_predictions(y_test, positive_scores)
        plt.title(f"Precision-recall curve — {metadata['best_model']}")
        plt.tight_layout()
        plt.savefig(out / "best_model_precision_recall_curve.png", dpi=150)
        plt.close()

    print(f"\nPredicted successful apps: {int((predictions == 1).sum())}")
    print(f"Predicted unsuccessful apps: {int((predictions == 0).sum())}")
    print(f"\nSaved final test evaluation in: {out.resolve()}")


if __name__ == "__main__":
    main()
