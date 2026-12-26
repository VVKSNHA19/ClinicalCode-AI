from pathlib import Path
from datetime import datetime, timezone
import json
import math

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESEARCH_DIR = ROOT / "artifacts" / "research"
METRICS_DIR = ROOT / "artifacts" / "metrics"

DEFAULT_THRESHOLD = 0.95


def validate_probability(value):

    value = float(value)

    if not math.isfinite(value):
        raise ValueError("Confidence must be finite")

    if not 0.0 <= value <= 1.0:
        raise ValueError(
            "Confidence must be between 0 and 1"
        )

    return value


def apply_confidence_policy(
    confidence,
    threshold=DEFAULT_THRESHOLD,
):

    confidence = validate_probability(confidence)
    threshold = validate_probability(threshold)

    accepted = confidence >= threshold

    return {
        "confidence": confidence,
        "confidence_percent": round(
            confidence * 100, 2
        ),
        "threshold": threshold,
        "accepted": accepted,
        "abstained": not accepted,
        "decision": (
            "ACCEPTED_FOR_DEMO"
            if accepted
            else "REFER_FOR_REVIEW"
        ),
        "confidence_type": (
            "uncalibrated_softmax"
        ),
        "threshold_type": (
            "configurable_demo_threshold"
        ),
        "research_use_only": True,
        "clinically_validated": False,
    }


def find_research_file(filename):

    matches = list(
        RESEARCH_DIR.rglob(filename)
    )

    if not matches:
        raise FileNotFoundError(filename)

    if len(matches) != 1:
        raise RuntimeError(
            f"Ambiguous file: {matches}"
        )

    return matches[0]


def get_threshold_curve():

    path = find_research_file(
        "rq5_assessment_threshold_curve.csv"
    )

    return pd.read_csv(path)


def get_reliability_bins():

    path = find_research_file(
        "confidence_reliability_bins.csv"
    )

    return pd.read_csv(path)


def get_confidence_summary():

    path = find_research_file(
        "confidence_summary.csv"
    )

    return pd.read_csv(path)


def get_archived_threshold_metrics():

    path = find_research_file(
        "rq5_assessment_metrics.csv"
    )

    return pd.read_csv(path)


def calculate_risk_coverage():

    df = get_threshold_curve().copy()

    required = {
        "threshold",
        "coverage",
        "accepted_accuracy",
    }

    if not required.issubset(df.columns):
        raise ValueError(
            "Required confidence columns missing"
        )

    df["selective_risk"] = (
        1.0 - df["accepted_accuracy"]
    )

    return df


def run_policy_tests():

    cases = [
        (0.99, 0.95, True),
        (0.95, 0.95, True),
        (0.94, 0.95, False),
        (0.50, 0.95, False),
        (0.00, 0.95, False),
        (1.00, 0.95, True),
    ]

    results = []

    for confidence, threshold, expected in cases:

        result = apply_confidence_policy(
            confidence,
            threshold,
        )

        passed = (
            result["accepted"] == expected
        )

        results.append({
            "confidence": confidence,
            "threshold": threshold,
            "expected": expected,
            "actual": result["accepted"],
            "passed": passed,
        })

        print(
            f"Confidence={confidence:.2f} | "
            f"Threshold={threshold:.2f} | "
            f"{result['decision']} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if not all(
        item["passed"] for item in results
    ):
        raise AssertionError(
            "Confidence policy test failed"
        )

    for invalid in [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ]:

        try:
            apply_confidence_policy(invalid)

        except ValueError:
            continue

        raise AssertionError(
            "Invalid confidence was accepted"
        )

    return results


def main():

    print("=" * 60)
    print("CLINICALCODE AI")
    print("PHASE 5A - CONFIDENCE ANALYSIS")
    print("=" * 60)

    print("\nCONFIDENCE POLICY TESTS")

    tests = run_policy_tests()

    curve = get_threshold_curve()
    reliability = get_reliability_bins()
    confidence = get_confidence_summary()
    archived = get_archived_threshold_metrics()
    risk = calculate_risk_coverage()

    tables = {
        "threshold_curve": curve,
        "reliability_bins": reliability,
        "confidence_summary": confidence,
        "archived_threshold_metrics": archived,
        "risk_coverage": risk,
    }

    print("\nRESEARCH EVIDENCE")

    for name, table in tables.items():

        if table.empty:
            raise ValueError(
                f"Empty research table: {name}"
            )

        print(
            f"{name}: PASS "
            f"({len(table)} rows)"
        )

    print("\nARCHIVED RISK-COVERAGE RESULTS")

    print(
        risk[
            [
                "threshold",
                "coverage",
                "accepted_accuracy",
                "selective_risk",
            ]
        ].to_string(index=False)
    )

    report = {
        "phase": "5A",
        "model": "PubMedBERT",
        "demo_threshold": DEFAULT_THRESHOLD,
        "confidence_type": (
            "uncalibrated_softmax"
        ),
        "policy_tests_passed": len(tests),
        "invalid_input_tests_passed": 4,
        "policy_tests": tests,
        "research_tables": {
            name: len(table)
            for name, table in tables.items()
        },
        "research_use_only": True,
        "clinically_validated": False,
        "limitations": [
            "Synthetic dataset only.",
            "Demo threshold is not clinically validated.",
            "Softmax confidence is not calibrated.",
            "Archived RQ5 results are separate from live inference.",
            "High confidence does not guarantee correctness.",
        ],
    }

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    report_path = METRICS_DIR / (
        f"confidence_report_{stamp}.json"
    )

    risk_path = METRICS_DIR / (
        f"risk_coverage_{stamp}.csv"
    )

    with report_path.open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    risk.to_csv(
        risk_path,
        index=False,
        mode="x",
    )

    print(f"\nReport saved: {report_path}")
    print(f"Risk coverage saved: {risk_path}")

    print("\nPHASE 5A VALIDATION: PASS")


if __name__ == "__main__":

    main()