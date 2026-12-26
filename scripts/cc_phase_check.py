"""Verify an installation phase locally. Run from project root."""
import sys
from pathlib import Path
import json
import py_compile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    phase = sys.argv[1].lower() if len(sys.argv) > 1 else "5b"
    if phase == "5b":
        from app.cc_evidence import audit, table, metadata
        d = audit()
        print(json.dumps(d, indent=2))
        for x in ("shap","lime"):
            rows = table(x)
            print(f"Archived {x.upper()}: {len(rows)} rows, {len({r['record_id'] for r in rows})} cases")
        print("Archived final metrics:",metadata("final"))
        print("PHASE 5B VALIDATION: PASS")
    elif phase == "6":
        from fastapi.testclient import TestClient
        from app.cc_api import app
        client = TestClient(app)
        for path in ("/api/health","/api/labels","/api/models","/api/compare","/api/metrics",
                     "/api/dataset/summary","/api/explain?method=shap"):
            r = client.get(path)
            print(r.status_code,path)
            r.raise_for_status()
        if not client.get("/api/health").json()["model_files_available"]:
            raise RuntimeError("Final checkpoint files not found. Check models/pubmedbert.")
        print("PHASE 6 API READINESS: PASS (live test follows)")
    elif phase == "7":
        import streamlit, requests
        py_compile.compile(str(ROOT/"dashboard"/"clinicalcode_dashboard.py"),doraise=True)
        print("PHASE 7 DASHBOARD IMPORT/SYNTAX: PASS; open browser to verify UI")
    elif phase == "8":
        from app import cc_history
        cc_history.initialize()
        print("History rows available:",len(cc_history.recent(10)))
        print("PHASE 8 DATABASE CONNECTIVITY: PASS")
    elif phase == "11":
        for name in ("docs/CLINICALCODE_GUIDE.md","docs/CLINICALCODE_PORTFOLIO.md",
                     "compose.clinicalcode.yml","clinicalcode.Dockerfile"):
            if not (ROOT/name).is_file():
                raise FileNotFoundError(name)
        print("PHASE 11 DOCUMENTATION: PASS")
    else:
        raise SystemExit("Usage: python -m scripts.cc_phase_check 5b|6|7|8|11")

if __name__ == "__main__":
    main()
