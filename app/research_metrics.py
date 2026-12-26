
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

MODEL_CONFIG_PATH = (
    ROOT / "models" / "pubmedbert" / "config.json"
)

METRICS_DIR.mkdir(parents=True, exist_ok=True)


def find_file(filename):
    matches = sorted(RESEARCH_DIR.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"Required evidence missing: {filename}"
        )

    if len(matches) > 1:
        contents = {p.read_bytes() for p in matches}
        if len(contents) > 1:
            raise ValueError(
                f"Conflicting copies of {filename}: {matches}"
            )

    return matches[0]


def read_csv(filename):
    path = find_file(filename)
    print(f"Reading: {filename}")
    return pd.read_csv(path)


def records(df):
    return json.loads(df.to_json(orient="records"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def get_dataset_summary():
    df = pd.read_csv(DATASET_PATH)

    split_counts = df["safe_split"].value_counts().to_dict()

    expected = {
        "train": 7965,
        "validation": 981,
        "test": 1054,
    }

    require(len(df) == 10000, "Unexpected dataset size")
    require(split_counts == expected, "Split mismatch")
    require(df["record_id"].is_unique, "Duplicate record IDs")

    require(
        not df[
            ["patient_id", "clinical_note", "primary_icd10_code"]
        ].isna().any().any(),
        "Missing required dataset values",
    )

    train = df[df["safe_split"] == "train"]
    val = df[df["safe_split"] == "validation"]
    test = df[df["safe_split"] == "test"]

    train_patients = set(train["patient_id"])
    val_patients = set(val["patient_id"])
    test_patients = set(test["patient_id"])

    overlaps = {
        "train_validation": len(train_patients & val_patients),
        "train_test": len(train_patients & test_patients),
        "validation_test": len(val_patients & test_patients),
    }

    require(
        all(v == 0 for v in overlaps.values()),
        "Patient leakage detected",
    )

    text_overlaps = {
        "train_validation": len(
            set(train["clinical_note"]) & set(val["clinical_note"])
        ),
        "train_test": len(
            set(train["clinical_note"]) & set(test["clinical_note"])
        ),
        "validation_test": len(
            set(val["clinical_note"]) & set(test["clinical_note"])
        ),
    }

    classes = sorted(df["primary_icd10_code"].unique().tolist())

    require(len(classes) == 20, "Unexpected class count")

    return {
        "records": len(df),
        "columns": len(df.columns),
        "unique_patients": df["patient_id"].nunique(),
        "number_of_classes": len(classes),
        "classes": classes,
        "split_counts": split_counts,
        "patient_overlap": overlaps,
        "exact_text_overlap": text_overlaps,
        "dataset_type": "synthetic",
    }


def get_model_comparison():
    df = read_csv("model_comparison.csv")
    return records(df)


def get_independent_evaluation():
    df = read_csv("independent_40_case_metrics.csv")
    return records(df)


def get_ablation_results():
    df = read_csv("ablation_model_comparison.csv")

    df["trainable_percentage"] = (
        df["trainable_parameters"]
        / df["total_parameters"] * 100
    )

    return records(df)


def get_cross_validation():
    df = read_csv("five_fold_cv_results.csv")
    audit = read_csv("fold_integrity_audit.csv")
    oof = read_csv("five_fold_oof_predictions.csv")

    require(len(df) == 5, "Expected five CV folds")
    require(len(audit) == 5, "Incomplete fold audit")
    require(len(oof) == 8946, "Unexpected OOF size")

    require(
        (audit["patient_overlap"] == 0).all(),
        "CV patient leakage detected",
    )

    dataset = pd.read_csv(DATASET_PATH)

    test_patients = set(
        dataset.loc[
            dataset["safe_split"] == "test", "patient_id"
        ]
    )

    require(
        not (set(oof["patient_id"]) & test_patients),
        "Held-out test patients found in CV",
    )

    return {
        "number_of_folds": len(df),
        "oof_records": len(oof),
        "mean_accuracy": float(df["accuracy"].mean()),
        "mean_macro_f1": float(df["macro_f1"].mean()),
        "std_macro_f1": float(df["macro_f1"].std()),
        "oof_accuracy": float(
            accuracy_score(oof["true_code"], oof["pred_code"])
        ),
        "oof_macro_f1": float(
            f1_score(
                oof["true_code"],
                oof["pred_code"],
                average="macro",
                zero_division=0,
            )
        ),
        "fold_results": records(df),
        "fold_integrity": records(audit),
    }


def get_final_test_metrics():
    df = read_csv("final_test_predictions.csv")
    dataset = pd.read_csv(DATASET_PATH)

    test = dataset[dataset["safe_split"] == "test"]

    require(len(df) == 1054, "Unexpected test prediction count")
    require(df["record_id"].is_unique, "Duplicate predictions")

    require(
        set(df["record_id"]) == set(test["record_id"]),
        "Frozen test record IDs do not match",
    )

    merged = df.merge(
        test[["record_id", "patient_id", "primary_icd10_code"]],
        on="record_id",
        suffixes=("_prediction", "_dataset"),
        validate="one_to_one",
    )

    require(
        (
            merged["true_code"]
            == merged["primary_icd10_code"]
        ).all(),
        "Ground-truth labels do not match",
    )

    require(
        (
            merged["patient_id_prediction"]
            == merged["patient_id_dataset"]
        ).all(),
        "Test patient IDs do not match",
    )

    y_true = df["true_code"]
    y_pred = df["pred_code"]

    return {
        "model": "PubMedBERT",
        "evaluation_type": "archived_frozen_test_predictions",
        "test_records": len(df),
        "correct_predictions": int((y_true == y_pred).sum()),
        "incorrect_predictions": int((y_true != y_pred).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "micro_f1": float(
            f1_score(
                y_true, y_pred,
                average="micro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true, y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
        "macro_precision": float(
            precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "mean_confidence": float(
            df["prediction_confidence"].mean()
        ),
        "confidence_type": "uncalibrated_softmax",
        "clinical_validation": False,
    }


def get_robustness_results():
    baseline = read_csv("robustness_results.csv")
    stress = read_csv("shortcut_stress_metrics.csv")

    return {
        "robustness_results": records(baseline),
        "shortcut_stress_results": records(stress),
    }


def get_confidence_results():
    assessment = read_csv("rq5_assessment_metrics.csv")
    curve = read_csv("rq5_assessment_threshold_curve.csv")
    selection = read_csv("rq5_selection_threshold_grid.csv")

    return {
        "confidence_type": "uncalibrated_softmax",
        "assessment_metrics": records(assessment),
        "assessment_threshold_curve": records(curve),
        "selection_threshold_grid": records(selection),
    }


def get_xai_summary():
    shap = read_csv("shap_explanations.csv")
    lime = read_csv("lime_explanations.csv")

    return {
        "shap_rows": len(shap),
        "shap_cases": shap["record_id"].nunique(),
        "lime_rows": len(lime),
        "lime_cases": lime["record_id"].nunique(),
        "source": "archived_dissertation_explanations",
        "clinical_validation": False,
    }


def get_model_config():
    with MODEL_CONFIG_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        config = json.load(file)

    mapping = config.get("id2label", {})

    require(len(mapping) == 20, "Model label count mismatch")

    dataset = pd.read_csv(DATASET_PATH)

    require(
        set(mapping.values())
        == set(dataset["primary_icd10_code"]),
        "Model and dataset labels do not match",
    )

    return {
        "model_type": config.get("model_type"),
        "number_of_labels": len(mapping),
        "id2label": mapping,
    }


def get_live_smoke_test():
    path = METRICS_DIR / "live_smoke_test_results.csv"

    if not path.exists():
        return {"available": False}

    df = pd.read_csv(path)

    result = {
        "available": True,
        "cases": len(df),
        "evaluation_type": "local_smoke_test",
    }

    if "correct" in df.columns:
        correct = (
            df["correct"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"true": 1, "false": 0, "1": 1, "0": 0})
        )

        require(
            correct.notna().all(),
            "Invalid smoke-test correctness values",
        )

        result["accuracy"] = float(correct.mean())

    if "inference_latency_ms" in df.columns:
        result["mean_latency_ms"] = float(
            df["inference_latency_ms"].mean()
        )

        result["median_latency_ms"] = float(
            df["inference_latency_ms"].median()
        )

    return result


def create_table_catalog(timestamp):
    rows = []

    for path in sorted(RESEARCH_DIR.rglob("*.csv")):
        if METRICS_DIR in path.parents:
            continue

        df = pd.read_csv(path)

        rows.append({
            "filename": path.name,
            "relative_path": str(path.relative_to(ROOT)),
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": ", ".join(df.columns),
        })

    output = (
        METRICS_DIR
        / f"research_table_catalog_{timestamp}.csv"
    )

    pd.DataFrame(rows).to_csv(
        output, index=False, mode="x"
    )

    return output


def main():
    print("=" * 65)
    print("CLINICALCODE AI")
    print("PHASE 4B - RESEARCH METRICS VALIDATION")
    print("=" * 65)

    try:
        summary = {
            "project": "ClinicalCode AI",
            "research_use_only": True,
            "dataset": get_dataset_summary(),
            "model_config": get_model_config(),
            "transformer_comparison": get_model_comparison(),
            "independent_evaluation": get_independent_evaluation(),
            "ablation": get_ablation_results(),
            "cross_validation": get_cross_validation(),
            "final_test": get_final_test_metrics(),
            "robustness": get_robustness_results(),
            "confidence": get_confidence_results(),
            "xai": get_xai_summary(),
            "live_smoke_test": get_live_smoke_test(),
            "limitations": [
                "Synthetic clinical records only.",
                "Diagnosis wording may provide shortcut signals.",
                "Exact note overlap exists across train and test.",
                "Confidence scores are not clinically calibrated.",
                "No prospective clinical validation.",
                "Archived metrics are not fresh model inference.",
            ],
        }

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        summary_path = (
            METRICS_DIR
            / f"research_summary_{timestamp}.json"
        )

        with summary_path.open(
            "x", encoding="utf-8"
        ) as file:
            json.dump(
                summary,
                file,
                indent=4,
                allow_nan=False,
            )

        catalog_path = create_table_catalog(timestamp)

        phase_rows = [
            {
                "phase": "Dataset",
                "metric": "Records",
                "value": summary["dataset"]["records"],
            },
            {
                "phase": "Dataset",
                "metric": "Unique patients",
                "value": summary["dataset"]["unique_patients"],
            },
            {
                "phase": "Cross-validation",
                "metric": "Mean macro F1",
                "value": summary["cross_validation"]["mean_macro_f1"],
            },
            {
                "phase": "Final test",
                "metric": "Accuracy",
                "value": summary["final_test"]["accuracy"],
            },
            {
                "phase": "Final test",
                "metric": "Macro F1",
                "value": summary["final_test"]["macro_f1"],
            },
        ]

        phase_path = (
            METRICS_DIR
            / f"research_phase_summary_{timestamp}.csv"
        )

        pd.DataFrame(phase_rows).to_csv(
            phase_path, index=False, mode="x"
        )

        print("\n" + "=" * 65)
        print("RESEARCH VALIDATION RESULTS")
        print("=" * 65)

        print("Dataset records:", summary["dataset"]["records"])
        print("Patients:", summary["dataset"]["unique_patients"])
        print("ICD classes:", summary["dataset"]["number_of_classes"])
        print("Patient overlap:", summary["dataset"]["patient_overlap"])
        print("Text overlap:", summary["dataset"]["exact_text_overlap"])
        print("CV folds:", summary["cross_validation"]["number_of_folds"])
        print("CV macro F1:", summary["cross_validation"]["mean_macro_f1"])
        print("Final test records:", summary["final_test"]["test_records"])
        print("Final accuracy:", summary["final_test"]["accuracy"])
        print("Final macro F1:", summary["final_test"]["macro_f1"])
        print("SHAP cases:", summary["xai"]["shap_cases"])
        print("LIME cases:", summary["xai"]["lime_cases"])

        print("\nSummary:", summary_path)
        print("Catalog:", catalog_path)
        print("Phase summary:", phase_path)

        print("\nPHASE 4B VALIDATION: PASS")

    except Exception as error:
        print("\nERROR:", error)
        print("PHASE 4B VALIDATION: FAIL")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
