"""
Smartphone App Success Prediction
Run:
    python src/train.py --data data/googleplaystore.csv --threshold 1000000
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
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.base import clone
import joblib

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

def load_and_prepare(path, threshold):
    df = pd.read_csv(path)
    required = {"App", "Installs"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # Keep one record per app to reduce duplicate-app leakage.
    df = df.drop_duplicates(subset=["App"], keep="last").copy()
    df["installs_numeric"] = df["Installs"].apply(parse_installs)
    df = df.dropna(subset=["installs_numeric"])
    df["success"] = (df["installs_numeric"] >= threshold).astype(int)

    # Deliberately exclude post-launch signals (Rating, Reviews, Installs),
    # app name, and other identifiers from predictors.
    feature_cols = [
        "Category", "Type", "Price", "Size", "Content Rating",
        "Genres", "Android Ver"
    ]
    absent = [c for c in feature_cols if c not in df.columns]
    if absent:
        raise ValueError(f"Dataset is missing expected feature columns: {absent}")

    X = df[feature_cols].copy()
    X["Price"] = X["Price"].apply(parse_price)
    X["Size"] = X["Size"].apply(parse_size_mb)
    X["Android Ver"] = X["Android Ver"].apply(clean_android_version)

    for c in ["Category", "Type", "Content Rating", "Genres"]:
        X[c] = (
            X[c]
            .astype(object)
            .replace({"nan": np.nan, "NaN": np.nan, "": np.nan})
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
    scores = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
    }
    if hasattr(model, "predict_proba") and len(np.unique(y_test)) == 2:
        scores["roc_auc"] = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    else:
        scores["roc_auc"] = np.nan
    return scores, pred

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/googleplaystore.csv")
    parser.add_argument("--threshold", type=int, default=TARGET_THRESHOLD)
    parser.add_argument("--tune", action="store_true", help="Run RandomizedSearchCV for Random Forest")
    args = parser.parse_args()

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    X, y, raw = load_and_prepare(args.data, args.threshold)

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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    preprocessor = make_preprocessor(X_train)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
        # "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, random_state=RANDOM_STATE)
    }

    fitted = {}
    results = []
    predictions = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", clone(preprocessor)), ("model", estimator)])
        pipe.fit(X_train, y_train)
        score, pred = evaluate(name, pipe, X_test, y_test)
        fitted[name] = pipe
        results.append(score)
        predictions[name] = pred
        print(f"\n{name}\n", classification_report(y_test, pred, zero_division=0))

    if args.tune:
        print("\nTuning Random Forest (this may take several minutes)...")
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
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        search = RandomizedSearchCV(
            rf_pipe, param_grid, n_iter=12, scoring="f1",
            cv=cv, random_state=RANDOM_STATE, n_jobs=-1, verbose=1
        )
        search.fit(X_train, y_train)
        tuned_score, tuned_pred = evaluate("Tuned Random Forest", search.best_estimator_, X_test, y_test)
        fitted["Tuned Random Forest"] = search.best_estimator_
        results.append(tuned_score)
        predictions["Tuned Random Forest"] = tuned_pred
        print("Best parameters:", search.best_params_)
        print("Best cross-validation F1:", search.best_score_)

    results_df = pd.DataFrame(results).sort_values("f1", ascending=False)
    results_df.to_csv(out / "model_comparison.csv", index=False)
    print("\nMODEL COMPARISON\n", results_df.to_string(index=False))

    # Select best model by F1, not accuracy alone.
    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]
    best_pred = predictions[best_name]
    print(f"\nBest model by F1: {best_name}")
    print("\nFinal classification report:\n", classification_report(y_test, best_pred, zero_division=0))

    cm = confusion_matrix(y_test, best_pred)

    disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Below threshold", "At/above threshold"]
    )

    disp.plot(cmap="Blues", values_format="d")

    # Add TP, TN, FP, FN labels inside the cells
    labels = [
        ["True Negative", "False Positive"],
        ["False Negative", "True Positive"]
    ]

    for i in range(2):
        for j in range(2):
            disp.ax_.text(
                j, i,
                f"\n{labels[i][j]}",
                ha="center",
                va="top",
                color="black",
                fontsize=11,
                fontweight="bold"
            )

    plt.title(f"Confusion matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(out / "best_model_confusion_matrix.png", dpi=150)
    plt.close()

    if hasattr(best_model, "predict_proba"):
        RocCurveDisplay.from_estimator(best_model, X_test, y_test)
        plt.title(f"ROC curve — {best_name}")
        plt.tight_layout()
        plt.savefig(out / "best_model_roc_curve.png", dpi=150)
        plt.close()
        PrecisionRecallDisplay.from_estimator(best_model, X_test, y_test)
        plt.title(f"Precision-recall curve — {best_name}")
        plt.tight_layout()
        plt.savefig(out / "best_model_precision_recall_curve.png", dpi=150)
        plt.close()

    # Error analysis: inspect false positives and false negatives.
    error_df = X_test.copy()
    error_df["actual"] = y_test
    error_df["predicted"] = best_pred
    error_df["error_type"] = np.select(
        [(y_test.values == 0) & (best_pred == 1), (y_test.values == 1) & (best_pred == 0)],
        ["False Positive", "False Negative"], default="Correct"
    )
    error_df[error_df["error_type"] != "Correct"].to_csv(out / "misclassified_examples.csv", index=True)

    # Permutation importance evaluated on held-out rows.
    try:
        perm = permutation_importance(
            best_model, X_test, y_test, n_repeats=8,
            random_state=RANDOM_STATE, scoring="f1", n_jobs=-1
        )
        importance = pd.DataFrame({
            "feature": X_test.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std
        }).sort_values("importance_mean", ascending=False)
        importance.to_csv(out / "permutation_importance.csv", index=False)
        plt.figure(figsize=(8, 5))
        sns.barplot(data=importance, x="importance_mean", y="feature")
        plt.title("Permutation feature importance (F1 decrease)")
        plt.tight_layout()
        plt.savefig(out / "feature_importance.png", dpi=150)
        plt.close()
    except Exception as exc:
        print("Could not calculate permutation importance:", exc)

    joblib.dump(best_model, out / "best_app_success_model.joblib")
    metadata = {
        "target_definition": f"1 if installs >= {args.threshold:,}; otherwise 0",
        "best_model": best_name,
        "feature_columns": list(X.columns),
        "excluded_columns": ["App", "Rating", "Reviews", "Installs"],
        "random_state": RANDOM_STATE
    }
    (out / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    # Display successful and unsuccessful predictions

    predictions = best_model.predict(X_test)

    successful_apps = X_test[predictions == 1].copy()
    unsuccessful_apps = X_test[predictions == 0].copy()

    print("\n========== SUCCESSFUL APP PREDICTIONS ==========")
    print(f"Total predicted successful apps: {len(successful_apps)}")
    # print(successful_apps.head(20).to_string())

    print("\n========== UNSUCCESSFUL APP PREDICTIONS ==========")
    print(f"Total predicted unsuccessful apps: {len(unsuccessful_apps)}")
    # print(unsuccessful_apps.head(20).to_string())

    # successful_apps.to_csv(
    #     out / "predicted_successful_apps.csv",
    #     index=False
    # )

    # unsuccessful_apps.to_csv(
    #     out / "predicted_unsuccessful_apps.csv",
    #     index=False
    # )
    
    print(f"\nSaved model, metrics, plots and error analysis in: {out.resolve()}")

if __name__ == "__main__":
    main()