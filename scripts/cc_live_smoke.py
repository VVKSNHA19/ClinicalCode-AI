"""Actual checkpoint smoke test, via the running local API. No note text in output."""
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import requests

URL=os.environ.get("CC_API_URL","http://127.0.0.1:8001").rstrip("/")
CASES=[
 ("diabetes","Synthetic adult presents with polyuria, elevated glucose and documented type 2 diabetes mellitus.","E11.9"),
 ("hypertension","Synthetic follow-up visit: repeated elevated blood pressure and documented essential hypertension.","I10"),
 ("uti","Synthetic outpatient note: dysuria and urinary frequency; assessment is urinary tract infection, site unspecified.","N39.0"),
]
def main():
    r=requests.get(URL+"/api/health",timeout=15)
    r.raise_for_status()
    if not r.json()["model_files_available"]:
        raise RuntimeError("Checkpoint files not detected")
    rows=[]
    for case,note,expected in CASES:
        response=requests.post(URL+"/api/predict",json={"clinical_text":note,
            "synthetic_only":True,"threshold":.95,"top_k":3},timeout=120)
        response.raise_for_status()
        out=response.json()
        row={"case":case,"expected_code":expected,"predicted_code":out["predicted_icd_code"],
             "confidence":out["confidence"],"decision":out["decision"],
             "latency_ms":out.get("inference_latency_ms"),
             "matched_expected_code":out["predicted_icd_code"]==expected}
        rows.append(row)
        print(json.dumps(row))
    r=requests.get(URL+"/api/history?limit=10",timeout=15)
    r.raise_for_status()
    if not r.json():
        raise RuntimeError("No metadata history returned")
    report={"scope":"Three synthetic smoke examples only; not a validation cohort",
            "matched":sum(row["matched_expected_code"] for row in rows),"total":len(rows),
            "rows":rows}
    directory=Path(__file__).resolve().parents[1]/"artifacts"/"metrics"
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/("cc_api_smoke_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")+".json")
    path.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(f"Saved {path}")
    print("LIVE API CONNECTIVITY & HISTORY: PASS")
    print(f"Example code matches: {report['matched']}/{report['total']} (not clinical accuracy)")
if __name__=="__main__":
    main()
