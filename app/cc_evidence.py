"""Read only explicitly allowed research tables; never return the raw dataset."""
from pathlib import Path
import json
import os
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = Path(os.environ.get("CC_RESEARCH_DIR", ROOT / "artifacts" / "research"))
DATASET = ROOT / "data" / "processed" / "patient_disjoint_10000.csv"
LABELS = ROOT / "configs" / "label_mapping.csv"

TABLES = {
    "baselines": "validation_baselines.csv",
    "model_comparison": "model_comparison.csv",
    "epochs": "epoch_history.csv",
    "independent": "independent_40_case_metrics.csv",
    "ablation": "ablation_model_comparison.csv",
    "cv": "five_fold_cv_results.csv",
    "fold_integrity": "fold_integrity_audit.csv",
    "per_class": "final_per_class_report.csv",
    "confusion": "final_confusion_matrix.csv",
    "robustness": "robustness_results.csv",
    "shortcut": "shortcut_stress_metrics.csv",
    "threshold_curve": "rq5_assessment_threshold_curve.csv",
    "threshold_selection": "rq5_selection_threshold_grid.csv",
    "rare_class_ap": "rq5_assessment_average_precision.csv",
    "reliability": "confidence_reliability_bins.csv",
    "confidence_summary": "confidence_summary.csv",
    "shap": "shap_explanations.csv",
    "lime": "lime_explanations.csv",
    "class_distribution": "icd_distribution.csv",
    "template_diversity": "class_template_diversity_proxy.csv",
}
JSONS = {"final": "final_test_metrics.json",
         "rq5_policy": "rq5_chosen_threshold.json",
         "provenance": "dataset_integrity_summary.json",
         "cv_summary": "five_fold_cv_summary.json"}

def find_artifact(filename):
    files = sorted(p for p in RESEARCH.rglob(filename) if p.is_file())
    if len(files) != 1:
        raise ValueError(f"Expected one {filename} in research directory, found {len(files)}")
    return files[0]

def table(key):
    path = find_artifact(TABLES[key])
    df = pd.read_csv(path)
    if key in ("confusion", "per_class"):
        df = df.rename(columns={df.columns[0]: "true_code" if key == "confusion" else "class"})
    # JSON nulls instead of NaN, use JSON-compatible numeric types.
    return json.loads(df.to_json(orient="records"))

def metadata(key):
    return json.loads(find_artifact(JSONS[key]).read_text(encoding="utf-8-sig"))

def labels():
    df = pd.read_csv(LABELS, dtype={"icd_code": str})
    df = df.sort_values("label_id")
    if df.icd_code.nunique() != 20 or df.label_id.tolist() != list(range(20)):
        raise ValueError("Expected the verified 20-class label mapping (IDs 0–19)")
    return json.loads(df.to_json(orient="records"))

def dataset_summary():
    path = DATASET if DATASET.is_file() else find_artifact(DATASET.name)
    needed = ["record_id", "patient_id", "primary_icd10_code", "safe_split", "synthetic_flag"]
    df = pd.read_csv(path, usecols=needed, dtype=str)
    split_patients = {str(k): set(v.patient_id) for k, v in df.groupby("safe_split")}
    overlap = {f"{a}__{b}": len(split_patients[a] & split_patients[b])
               for i, a in enumerate(sorted(split_patients)) for b in sorted(split_patients)[i+1:]}
    return {"records": len(df), "unique_records": df.record_id.nunique(),
            "patients": df.patient_id.nunique(), "classes": df.primary_icd10_code.nunique(),
            "split_counts": df.safe_split.value_counts().to_dict(),
            "patient_overlap_pairs": overlap,
            "synthetic_flag_counts": df.synthetic_flag.value_counts().to_dict(),
            "class_counts": df.primary_icd10_code.value_counts().to_dict(),
            "target": "Single-label primary ICD-10-CM code",
            "research_use_only": True}

def audit():
    d = dataset_summary()
    if (d["records"], d["unique_records"], d["classes"]) != (10000, 10000, 20):
        raise ValueError("Dataset is not the expected final 10,000-record cohort")
    if d["split_counts"] != {"train": 7965, "validation": 981, "test": 1054} or any(d["patient_overlap_pairs"].values()):
        raise ValueError("Unexpected split counts or patient overlap")
    if d["synthetic_flag_counts"] != {"1": 10000}:
        raise ValueError("Expected all records to be synthetic")
    labels()
    for key in TABLES:
        if not table(key):
            raise ValueError(f"Empty archive table: {key}")
    for key in JSONS:
        metadata(key)
    return d
