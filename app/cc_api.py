"""FastAPI research demo. Bind to loopback, never to a public interface."""
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Literal
from . import cc_evidence as evidence, cc_runtime as runtime, cc_history as history

app = FastAPI(title="ClinicalCode AI", version="1.0.0",
              description=runtime.NOTICE)

@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(status_code=422, content={"detail": "Invalid input. Check text length, synthetic confirmation, threshold and batch size."})

class PredictionRequest(BaseModel):
    clinical_text: str = Field(min_length=5, max_length=runtime.MAX_CHARS)
    threshold: float = Field(default=runtime.THRESHOLD, ge=0, le=1)
    top_k: int = Field(default=3, ge=1, le=20)
    synthetic_only: Literal[True]

class BatchRequest(BaseModel):
    notes: list[str] = Field(min_length=1, max_length=runtime.MAX_BATCH)
    threshold: float = Field(default=runtime.THRESHOLD, ge=0, le=1)
    synthetic_only: Literal[True]

class ExplainRequest(BaseModel):
    clinical_text: str = Field(min_length=5, max_length=runtime.MAX_CHARS)
    synthetic_only: Literal[True]

def safe(fn, *args):
    try:
        return fn(*args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        raise HTTPException(400, "Invalid input or required artifact missing/ambiguous. Check local files.") from exc
    except Exception as exc:
        # Do not expose internal filenames, credentials or note contents in error messages.
        raise HTTPException(503, "Local service unavailable. Check model, database and dependencies.") from exc

@app.get("/api/health")
def health():
    safe(history.initialize)
    return {"status": "ok", "model_files_available": runtime.model_status()["available"],
            "notice": runtime.NOTICE, "model_loaded": runtime.get_predictor.cache_info().currsize > 0}

@app.get("/api/models")
def models():
    return [dict(runtime.model_status(), mode="live"),
            {"model": "BioBERT", "mode": "archived evaluation only", "available": False},
            {"model": "ClinicalBERT", "mode": "archived evaluation only", "available": False}]

@app.get("/api/labels")
def labels():
    return safe(evidence.labels)

@app.post("/api/predict")
def predict(body: PredictionRequest):
    result = safe(runtime.predict, body.clinical_text, body.threshold, body.top_k)
    safe(history.save, result)
    return result

@app.post("/api/predict/batch")
def batch(body: BatchRequest):
    for note in body.notes:
        safe(runtime.validate_text, note)
    results = []
    for note in body.notes:
        result = safe(runtime.predict, note, body.threshold, 3)
        safe(history.save, result)
        results.append(result)
    return {"count": len(results), "results": results}

@app.post("/api/explain")
def explain(body: ExplainRequest):
    return safe(runtime.occlusion, body.clinical_text)

@app.get("/api/explain")
def archive_explain(method: Literal["shap", "lime"], record_id: str | None = None):
    data = safe(evidence.table, method)
    if record_id is not None:
        data = [r for r in data if str(r["record_id"]) == record_id]
    return {"method": method, "source": "Archived synthetic dissertation cases", "rows": data}

@app.get("/api/compare")
def compare():
    return {key: safe(evidence.table, key) for key in ("model_comparison", "independent", "ablation")}

@app.get("/api/metrics")
def metrics(section: str = "final"):
    if section in evidence.JSONS:
        return {"section": section, "source": "Archived dissertation evidence",
                "data": safe(evidence.metadata, section)}
    if section not in evidence.TABLES:
        raise HTTPException(404, "Unknown evidence section.")
    return {"section": section, "source": "Archived dissertation evidence", "data": safe(evidence.table, section)}

@app.get("/api/history")
def recent(limit: int = Query(50, ge=1, le=200)):
    return safe(history.recent, limit)

@app.get("/api/dataset/summary")
def dataset():
    return safe(evidence.dataset_summary)
