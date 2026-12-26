
import csv
import hashlib
import json
import shutil
import zipfile

from pathlib import Path
from datetime import datetime, timezone


# ClinicalCode AI - Research Evidence Integration

ROOT = Path(__file__).resolve().parents[1]

ARCHIVE_DIR = ROOT / "artifacts" / "archives"
RESEARCH_DIR = ROOT / "artifacts" / "research"
METRICS_DIR = ROOT / "artifacts" / "metrics"

ARCHIVES = {
    "ljmu_phase1_outputs.zip": "phase1",
    "LJMU_Phase2_Results.zip": "phase2",
    "LJMU_Phase2B_Independent_Validation.zip": "phase2b",
    "LJMU_Phase3A_Evidence.zip": "phase3a",
    "LJMU_Phase3B_Independent_40_Case_Results.zip": "phase3b",
    "LJMU_Phase3C_Evidence.zip": "phase3c",
    "LJMU_Phase3D_Evidence.zip": "phase3d",
    "LJMU_Phase3E_Evidence.zip": "phase3e",
    "LJMU_RQ5_Evidence.zip": "rq5",
    "LJMU_RQ5_Confidence_Provenance_Audit.zip": "rq5_provenance",
}


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def safe_extract(archive_path, destination):

    destination.mkdir(parents=True, exist_ok=True)

    extracted = 0
    skipped = 0
    inventory = []

    with zipfile.ZipFile(archive_path, "r") as archive:

        corrupted = archive.testzip()

        if corrupted is not None:
            raise RuntimeError(
                f"Corrupted ZIP entry: {corrupted}"
            )

        # Validate extraction paths
        for member in archive.infolist():

            target = (
                destination / member.filename
            ).resolve()

            if not target.is_relative_to(
                destination.resolve()
            ):
                raise RuntimeError(
                    f"Unsafe ZIP path: {member.filename}"
                )

        # Extract files without overwriting
        for member in archive.infolist():

            target = (
                destination / member.filename
            ).resolve()

            if member.is_dir():
                target.mkdir(
                    parents=True,
                    exist_ok=True
                )
                continue

            target.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            if target.exists():

                digest = hashlib.sha256()

                with archive.open(member) as source:
                    for block in iter(
                        lambda: source.read(1024 * 1024),
                        b""
                    ):
                        digest.update(block)

                if sha256_file(target) != digest.hexdigest():
                    raise RuntimeError(
                        f"Existing file differs: {target}"
                    )

                skipped += 1
                status = "verified_existing"

            else:

                with archive.open(member) as source:
                    with target.open("xb") as output:
                        shutil.copyfileobj(source, output)

                extracted += 1
                status = "extracted"

            inventory.append({
                "archive": archive_path.name,
                "research_phase": destination.name,
                "file_name": target.name,
                "file_type": target.suffix.lower(),
                "size_bytes": target.stat().st_size,
                "sha256": sha256_file(target),
                "relative_path": target.relative_to(
                    ROOT
                ).as_posix(),
                "status": status,
            })

    return extracted, skipped, inventory


def main():

    print("=" * 65)
    print("CLINICALCODE AI")
    print("PHASE 4 - RESEARCH EVIDENCE IMPORT")
    print("=" * 65)

    RESEARCH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    missing = [
        name for name in ARCHIVES
        if not (ARCHIVE_DIR / name).is_file()
    ]

    if missing:

        print("\nMISSING ARCHIVES:")

        for name in missing:
            print(" -", name)

        raise SystemExit(1)

    print("\nAll 10 required archives found.")

    inventory = []
    archive_records = []

    total_extracted = 0
    total_skipped = 0

    for archive_name, phase in ARCHIVES.items():

        archive_path = ARCHIVE_DIR / archive_name
        destination = RESEARCH_DIR / phase

        print(f"\nProcessing: {archive_name}")

        extracted, skipped, records = safe_extract(
            archive_path,
            destination
        )

        inventory.extend(records)

        total_extracted += extracted
        total_skipped += skipped

        archive_records.append({
            "archive": archive_name,
            "phase": phase,
            "sha256": sha256_file(archive_path),
            "size_bytes": archive_path.stat().st_size,
            "integrity": "PASS",
            "extracted": extracted,
            "verified_existing": skipped,
        })

        print("Integrity: PASS")
        print("Extracted:", extracted)
        print("Verified existing:", skipped)

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    inventory_path = (
        METRICS_DIR /
        f"research_inventory_{timestamp}.csv"
    )

    fields = [
        "archive",
        "research_phase",
        "file_name",
        "file_type",
        "size_bytes",
        "sha256",
        "relative_path",
        "status",
    ]

    with inventory_path.open(
        "x",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(inventory)

    summary = {
        "project": "ClinicalCode AI",
        "source": "LJMU dissertation evidence",
        "dataset_records": 10000,
        "icd_classes": 20,
        "archives_verified": len(archive_records),
        "files_extracted": total_extracted,
        "existing_files_verified": total_skipped,
        "total_evidence_files": len(inventory),
        "archive_details": archive_records,
        "research_use_only": True,
        "clinical_validation": False,
        "import_timestamp_utc": timestamp,
    }

    summary_path = (
        METRICS_DIR /
        f"research_import_summary_{timestamp}.json"
    )

    with summary_path.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("RESEARCH IMPORT COMPLETED")
    print("=" * 65)

    print("Archives verified:", len(archive_records))
    print("Files extracted:", total_extracted)
    print("Existing files verified:", total_skipped)
    print("Total evidence files:", len(inventory))

    print("\nInventory:", inventory_path)
    print("Summary:", summary_path)

    print("\nPHASE 4 IMPORT: PASS")


if __name__ == "__main__":
    main()
