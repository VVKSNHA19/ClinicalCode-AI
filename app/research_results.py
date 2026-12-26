from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]

RESEARCH_DIR = ROOT / "artifacts" / "research"
METRICS_DIR = ROOT / "artifacts" / "metrics"

DATASET_PATH = (
    ROOT / "data" / "processed"
    / "patient_disjoint_10000.csv"
)

LABEL_PATH = ROOT / "configs" / "label_mapping.csv"


def load_research_table(filename):

    files = list(RESEARCH_DIR.rglob(filename))

    if not files:
        raise FileNotFoundError(filename)

    if len(files) != 1:
        raise RuntimeError(
            f"Ambiguous research file: {files}"
        )

    return pd.read_csv(files[0])


def get_model_comparison():

    return load_research_table(
        "model_comparison.csv"
    )


def get_independent_results():

    return load_research_table(
        "independent_40_case_metrics.csv"
    )


def get_ablation_results():

    return load_research_table(
        "ablation_model_comparison.csv"
    )


def get_cross_validation_results():

    return load_research_table(
        "five_fold_cv_results.csv"
    )


def get_confidence_results():

    return load_research_table(
        "rq5_assessment_threshold_curve.csv"
    )


def get_shap_results():

    return load_research_table(
        "shap_explanations.csv"
    )


def get_lime_results():

    return load_research_table(
        "lime_explanations.csv"
    )


def get_final_predictions():

    return load_research_table(
        "final_test_predictions.csv"
    )


def calculate_final_metrics():

    predictions = get_final_predictions()

    dataset = pd.read_csv(DATASET_PATH)

    labels = pd.read_csv(LABEL_PATH)

    codes = labels["icd_code"].tolist()

    frozen_test = dataset.loc[
        dataset["safe_split"] == "test",
        [
            "record_id",
            "patient_id",
            "primary_icd10_code",
        ],
    ]

    if len(predictions) != 1054:
        raise ValueError(
            "Expected 1054 test predictions"
        )

    if len(codes) != 20 or len(set(codes)) != 20:
        raise ValueError("Expected 20 unique labels")

    if predictions["record_id"].duplicated().any():
        raise ValueError("Duplicate predictions")

    if frozen_test["record_id"].duplicated().any():
        raise ValueError("Duplicate test records")

    if set(predictions["record_id"]) != set(
        frozen_test["record_id"]
    ):
        raise ValueError("Frozen test IDs mismatch")

    merged = predictions.merge(
        frozen_test,
        on="record_id",
        suffixes=("_prediction", "_dataset"),
        validate="one_to_one",
    )

    if not (
        merged["true_code"]
        == merged["primary_icd10_code"]
    ).all():
        raise ValueError("True labels mismatch")

    if not (
        merged["patient_id_prediction"]
        == merged["patient_id_dataset"]
    ).all():
        raise ValueError("Patient IDs mismatch")

    y_true = merged["true_code"]
    y_pred = merged["pred_code"]

    if not set(y_pred).issubset(set(codes)):
        raise ValueError("Unknown predicted code")

    if not set(y_true).issubset(set(codes)):
        raise ValueError("Unknown true code")

    return {
        "model": "PubMedBERT",
        "evaluation_source": "saved_test_predictions",
        "new_live_inference": False,
        "test_records": int(len(merged)),
        "correct_predictions": int(
            (y_true == y_pred).sum()
        ),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=codes,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=codes,
                average="weighted",
                zero_division=0,
            )
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=codes,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=codes,
                average="macro",
                zero_division=0,
            )
        ),
        "research_use_only": True,
        "clinically_validated": False,
    }


def get_dataset_summary():

    df = pd.read_csv(DATASET_PATH)

    if len(df) != 10000:
        raise ValueError("Dataset size mismatch")

    splits = {
        name: set(group["patient_id"])
        for name, group in df.groupby("safe_split")
    }

    counts = {
        str(k): int(v)
        for k, v in df["safe_split"]
        .value_counts().items()
    }

    expected = {
        "train": 7965,
        "validation": 981,
        "test": 1054,
    }

    if counts != expected:
        raise ValueError("Dataset split mismatch")

    overlap = {
        "train_validation": len(
            splits["train"] & splits["validation"]
        ),
        "train_test": len(
            splits["train"] & splits["test"]
        ),
        "validation_test": len(
            splits["validation"] & splits["test"]
        ),
    }

    if any(overlap.values()):
        raise ValueError("Patient leakage detected")

    return {
        "records": int(len(df)),
        "patients": int(
            df["patient_id"].nunique()
        ),
        "icd_classes": int(
            df["primary_icd10_code"].nunique()
        ),
        "split_counts": counts,
        "patient_overlap": overlap,
        "synthetic_dataset": True,
    }


def main():

    print("=" * 60)
    print("CLINICALCODE AI")
    print("PHASE 4C - RESEARCH RESULTS")
    print("=" * 60)

    dataset = get_dataset_summary()

    metrics = calculate_final_metrics()

    tables = {
        "model_comparison": get_model_comparison(),
        "independent_results": get_independent_results(),
        "ablation_results": get_ablation_results(),
        "cross_validation": get_cross_validation_results(),
        "confidence_results": get_confidence_results(),
        "shap_results": get_shap_results(),
        "lime_results": get_lime_results(),
    }

    for name, table in tables.items():

        if table.empty:
            raise ValueError(f"Empty table: {name}")

        print(
            f"{name}: PASS "
            f"({len(table)} rows)"
        )

    summary = {
        "dataset": dataset,
        "final_test_metrics": metrics,
        "table_rows": {
            name: int(len(table))
            for name, table in tables.items()
        },
        "limitations": [
            "Synthetic clinical records only.",
            "No clinical deployment validation.",
            "Confidence scores are uncalibrated.",
            "Saved predictions are not new inference.",
            "Diagnosis wording may create shortcuts.",
            "One exact note crosses train and test.",
        ],
    }

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = METRICS_DIR / (
        f"research_results_{stamp}.json"
    )

    with output.open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nDATASET SUMMARY")

    print(json.dumps(dataset, indent=4))

    print("\nFINAL TEST METRICS")

    print(json.dumps(metrics, indent=4))

    print(f"\nReport saved: {output}")

    print("\nPHASE 4C VALIDATION: PASS")


if __name__ == "__main__":

    main()