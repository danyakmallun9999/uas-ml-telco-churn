"""Training and evaluation pipeline for Telco Customer Churn (Stage 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

TARGET_COL = "Churn"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
RANDOM_STATE = 42


def load_splits(
    data_dir: Path = DATA_PROCESSED,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load train and test splits created in Stage 2."""
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL].astype(int)
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].astype(int)
    return X_train, y_train, X_test, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build leak-free preprocessing transformer (fit only on train folds)."""
    cat_cols = [c for c in X.columns if c not in NUMERIC_COLS]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_COLS),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def get_candidate_models(X_train: pd.DataFrame) -> dict[str, Pipeline]:
    """Return baseline and candidate classification pipelines."""
    classifiers = {
        "Logistic Regression (Baseline)": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Logistic Regression (Balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),
    }
    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("classifier", clf),
            ]
        )
        for name, clf in classifiers.items()
    }


def evaluate_models_cv(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Run Stratified K-Fold CV on train set only."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    rows = []
    for name, pipe in models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "Model": name,
                "CV ROC-AUC": float(res["test_roc_auc"].mean()),
                "CV ROC-AUC Std": float(res["test_roc_auc"].std()),
                "CV PR-AUC": float(res["test_pr_auc"].mean()),
                "CV F1": float(res["test_f1"].mean()),
                "CV Recall": float(res["test_recall"].mean()),
                "CV Precision": float(res["test_precision"].mean()),
                "CV Accuracy": float(res["test_accuracy"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False).reset_index(drop=True)


def find_best_threshold_cv(
    pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, n_splits: int = 5
) -> tuple[float, float]:
    """Find probability threshold maximizing F1 using out-of-fold CV predictions."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    thresholds = np.arange(0.20, 0.71, 0.01)
    best_thresh = 0.50
    best_f1 = -1.0
    for th in thresholds:
        score = f1_score(y_train, (oof_probs >= th).astype(int))
        if score > best_f1:
            best_f1 = float(score)
            best_thresh = float(round(th, 2))
    return best_thresh, best_f1


def compute_metrics(
    y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.50
) -> dict[str, float]:
    """Compute classification metrics at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def extract_top_features(fitted_pipeline: Pipeline, top_n: int = 12) -> pd.DataFrame:
    """Extract top feature importances or absolute coefficients from a fitted pipeline."""
    pre = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]
    feature_names = pre.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]

    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
        kind = "importance"
    elif hasattr(clf, "coef_"):
        values = clf.coef_[0]
        kind = "coefficient"
    else:
        return pd.DataFrame(columns=["feature", "value", "abs_value", "kind"])

    df = pd.DataFrame(
        {
            "feature": clean_names,
            "value": values,
            "abs_value": np.abs(values),
            "kind": kind,
        }
    )
    return df.sort_values("abs_value", ascending=False).head(top_n).reset_index(drop=True)


def save_plots(
    cv_df: pd.DataFrame,
    fitted_models: dict[str, Pipeline],
    best_model_name: str,
    best_threshold: float,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    top_features_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save evaluation figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. CV Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5.2))
    plot_df = cv_df.melt(
        id_vars="Model",
        value_vars=["CV ROC-AUC", "CV PR-AUC", "CV F1", "CV Recall"],
        var_name="Metrik",
        value_name="Skor",
    )
    sns.barplot(data=plot_df, x="Model", y="Skor", hue="Metrik", ax=ax, palette="Set2")
    ax.set_title("Perbandingan Model (5-Fold Cross-Validation pada Train Set)", fontweight="bold", pad=24)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("")
    ax.set_ylabel("Skor")
    ax.tick_params(axis="x", rotation=12)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False)
    plt.tight_layout()
    p1 = figures_dir / "model_comparison_cv.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. ROC & PR Curves on Test Set
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, pipe in fitted_models.items():
        probs = pipe.predict_proba(X_test)[:, 1]
        RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_test, probs, name=name, ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Acak (AUC = 0.50)")
    axes[0].set_title("ROC Curve (Test Set)", fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].set_title("Precision-Recall Curve (Test Set)", fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    p2 = figures_dir / "test_roc_pr_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Confusion Matrix + Top Features for Best Model
    best_pipe = fitted_models[best_model_name]
    best_probs = best_pipe.predict_proba(X_test)[:, 1]
    best_preds = (best_probs >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, best_preds)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: Bertahan (0)", "Pred: Cabut (1)"],
        yticklabels=["Asli: Bertahan (0)", "Asli: Cabut (1)"],
        ax=axes[0],
        annot_kws={"size": 12, "weight": "bold"},
    )
    axes[0].set_title(
        f"Confusion Matrix Test Set\n{best_model_name} (Threshold = {best_threshold:.2f})",
        fontweight="bold",
    )

    tf = top_features_df.sort_values("abs_value", ascending=True)
    colors = ["#d9534f" if v >= 0 else "#337ab7" for v in tf["value"]]
    axes[1].barh(tf["feature"], tf["abs_value"], color=colors)
    xlabel = (
        "Feature Importance"
        if tf["kind"].iloc[0] == "importance"
        else "|Koefisien| (Merah: naikkan risiko, Biru: turunkan risiko)"
    )
    axes[1].set_xlabel(xlabel)
    axes[1].set_title(f"Top {len(tf)} Fitur Paling Berpengaruh ({best_model_name})", fontweight="bold")
    plt.tight_layout()
    p3 = figures_dir / "best_model_confusion_and_importance.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved


def run_training() -> dict[str, Any]:
    """Run full Stage 3 experiment, save best model, metadata, and plots."""
    X_train, y_train, X_test, y_test = load_splits()
    models = get_candidate_models(X_train)

    cv_df = evaluate_models_cv(models, X_train, y_train)
    best_model_name = str(cv_df.iloc[0]["Model"])

    # Tune threshold on train CV out-of-fold probabilities for the best model
    best_threshold, oof_f1 = find_best_threshold_cv(models[best_model_name], X_train, y_train)

    # Fit all candidate models on full train set for final test comparison
    fitted_models: dict[str, Pipeline] = {}
    test_rows = []
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
        probs = pipe.predict_proba(X_test)[:, 1]
        m = compute_metrics(y_test, probs, threshold=0.50)
        test_rows.append({"Model": name, **m})

    test_df = pd.DataFrame(test_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)

    # Evaluate best model at both default 0.50 and CV-tuned threshold on test set
    best_pipe = fitted_models[best_model_name]
    best_test_probs = best_pipe.predict_proba(X_test)[:, 1]
    best_test_default = compute_metrics(y_test, best_test_probs, threshold=0.50)
    best_test_tuned = compute_metrics(y_test, best_test_probs, threshold=best_threshold)

    top_features_df = extract_top_features(best_pipe, top_n=12)

    # Save model artifact and metadata
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "best_churn_model.joblib"
    joblib.dump(best_pipe, model_path)

    saved_plots = save_plots(
        cv_df=cv_df,
        fitted_models=fitted_models,
        best_model_name=best_model_name,
        best_threshold=best_threshold,
        X_test=X_test,
        y_test=y_test,
        top_features_df=top_features_df,
    )

    metadata = {
        "best_model_name": best_model_name,
        "recommended_threshold": best_threshold,
        "oof_f1_at_threshold": oof_f1,
        "cv_results": cv_df.to_dict(orient="records"),
        "test_results_default_050": test_df.to_dict(orient="records"),
        "best_model_test_default_050": best_test_default,
        "best_model_test_tuned": best_test_tuned,
        "top_features": top_features_df.to_dict(orient="records"),
        "feature_columns": list(X_train.columns),
        "model_path": str(model_path),
        "plots": [str(p) for p in saved_plots],
    }
    meta_path = MODELS_DIR / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


if __name__ == "__main__":
    result = run_training()
    print("=== CV Results (5-Fold Train) ===")
    print(pd.DataFrame(result["cv_results"]).to_string(index=False))
    print("\n=== Test Results (Threshold 0.50) ===")
    print(pd.DataFrame(result["test_results_default_050"]).to_string(index=False))
    print(f"\nBest Model (by CV ROC-AUC): {result['best_model_name']}")
    print(f"CV-Tuned Threshold: {result['recommended_threshold']:.2f} (OOF F1={result['oof_f1_at_threshold']:.4f})")
    print("Best Model Test (0.50):", result["best_model_test_default_050"])
    print("Best Model Test (Tuned):", result["best_model_test_tuned"])
    print("\nTop 10 Features:")
    print(pd.DataFrame(result["top_features"]).head(10).to_string(index=False))
