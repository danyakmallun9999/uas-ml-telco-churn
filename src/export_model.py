"""Export the trained scikit-learn GradientBoosting Pipeline to compact JSON for Next.js."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"
META_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
OUT_PATH = PROJECT_ROOT / "app" / "src" / "lib" / "churn_model.json"


def export_model() -> None:
    pipe = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    pre = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]

    num_pipe = pre.named_transformers_["num"]
    cat_pipe = pre.named_transformers_["cat"]

    num_cols = list(pre.transformers_[0][2])
    cat_cols = list(pre.transformers_[1][2])

    num_imputer = num_pipe.named_steps["imputer"]
    num_scaler = num_pipe.named_steps["scaler"]
    cat_imputer = cat_pipe.named_steps["imputer"]
    cat_encoder = cat_pipe.named_steps["encoder"]

    # Initial prior log-odds from GradientBoostingClassifier
    init_pred = float(clf._raw_predict_init(np.zeros((1, len(pre.get_feature_names_out())))).ravel()[0])

    trees = []
    for est in clf.estimators_.ravel():
        t = est.tree_
        trees.append(
            {
                "f": [int(x) for x in t.feature.tolist()],
                "t": [float(x) for x in t.threshold.tolist()],
                "l": [int(x) for x in t.children_left.tolist()],
                "r": [int(x) for x in t.children_right.tolist()],
                "v": [float(x) for x in t.value.ravel().tolist()],
            }
        )

    payload = {
        "model_name": meta["best_model_name"],
        "threshold": float(meta["recommended_threshold"]),
        "learning_rate": float(clf.learning_rate),
        "init_score": float(init_pred),
        "numeric": {
            "cols": num_cols,
            "medians": [float(x) for x in num_imputer.statistics_.tolist()],
            "means": [float(x) for x in num_scaler.mean_.tolist()],
            "scales": [float(x) for x in num_scaler.scale_.tolist()],
        },
        "categorical": {
            "cols": cat_cols,
            "most_frequent": [str(x) for x in cat_imputer.statistics_.tolist()],
            "categories": [[str(v) for v in cats.tolist()] for cats in cat_encoder.categories_],
        },
        "metrics": {
            "test_roc_auc": round(float(meta["best_model_test_tuned"]["roc_auc"]), 4),
            "test_pr_auc": round(float(meta["best_model_test_tuned"]["pr_auc"]), 4),
            "test_f1": round(float(meta["best_model_test_tuned"]["f1"]), 4),
            "test_recall": round(float(meta["best_model_test_tuned"]["recall"]), 4),
            "test_precision": round(float(meta["best_model_test_tuned"]["precision"]), 4),
            "test_accuracy": round(float(meta["best_model_test_tuned"]["accuracy"]), 4),
        },
        "top_features": [
            {"feature": item["feature"], "importance": round(float(item["abs_value"]), 4)}
            for item in meta["top_features"][:8]
        ],
        "trees": trees,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported model to {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, {len(trees)} trees)")

    # Cross-check exported JSON math against sklearn on full test set
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")
    X_test = test_df.drop(columns=["Churn"])
    sk_probs = pipe.predict_proba(X_test)[:, 1]

    js_probs = []
    for _, row in X_test.iterrows():
        vec = []
        for i, col in enumerate(payload["numeric"]["cols"]):
            val = row[col]
            if pd.isna(val):
                val = payload["numeric"]["medians"][i]
            vec.append((float(val) - payload["numeric"]["means"][i]) / payload["numeric"]["scales"][i])
        for i, col in enumerate(payload["categorical"]["cols"]):
            val = row[col]
            if pd.isna(val):
                val = payload["categorical"]["most_frequent"][i]
            val = str(val)
            for cat in payload["categorical"]["categories"][i]:
                vec.append(1.0 if val == cat else 0.0)

        score = payload["init_score"]
        lr = payload["learning_rate"]
        for tr in payload["trees"]:
            node = 0
            while tr["l"][node] != -1:
                if float(np.float32(vec[tr["f"][node]])) <= tr["t"][node]:
                    node = tr["l"][node]
                else:
                    node = tr["r"][node]
            score += lr * tr["v"][node]
        js_probs.append(1.0 / (1.0 + np.exp(-score)))

    max_diff = float(np.max(np.abs(sk_probs - np.array(js_probs))))
    print(f"Verification on {len(X_test)} test rows: max |sklearn - exported| = {max_diff:.8f}")
    assert max_diff < 1e-4, f"Mismatch too large: {max_diff}"


if __name__ == "__main__":
    export_model()
