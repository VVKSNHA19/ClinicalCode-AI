"""Lazy local CPU inference; only the recovered checkpoint is served."""
from functools import lru_cache
from threading import RLock
from math import isfinite
import re
from . import cc_evidence
from .cc_evidence import ROOT

LOCK = RLock()
MODEL_DIR = ROOT / "models" / "pubmedbert"
THRESHOLD = 0.95
NOTICE = ("Research prototype for synthetic notes only. Not clinical advice or a "
          "validated medical coding system. Scores are uncalibrated model probabilities.")
MAX_CHARS = 4000
MAX_BATCH = 10
MAX_OCCLUSION_WORDS = 12

@lru_cache(maxsize=1)
def get_predictor():
    from .inference import ClinicalCodePredictor
    return ClinicalCodePredictor()

def validate_text(text):
    text = text.strip()
    if not 5 <= len(text) <= MAX_CHARS:
        raise ValueError(f"Text must contain 5–{MAX_CHARS} characters.")
    return text

def predict(text, threshold=THRESHOLD, top_k=3):
    text = validate_text(text)
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")
    with LOCK:
        out = get_predictor().predict(text, top_k=top_k)
    confidence = float(out["confidence"])
    if not isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid model confidence.")
    known = {x["icd_code"] for x in cc_evidence.labels()}
    if str(out["predicted_icd_code"]) not in known:
        raise ValueError("Model emitted an unknown code.")
    return {**out, "threshold": threshold, "accepted": confidence >= threshold,
            "decision": "accepted_for_research" if confidence >= threshold else "refer_for_manual_review",
            "research_use_only": True, "notice": NOTICE,
            "threshold_provenance": "Interactive demonstration; not a clinically validated cutoff."}

def occlusion(text):
    """Bounded live perturbation; NOT SHAP, LIME or causal reasoning."""
    text = validate_text(text)
    parts = list(re.finditer(r"\b[\w'-]+\b", text))
    if not parts:
        raise ValueError("Text must contain at least one word.")
    original = predict(text, top_k=20)
    code = original["predicted_icd_code"]
    base = float(original["confidence"])
    changes = []
    for match in parts[:MAX_OCCLUSION_WORDS]:
        modified = (text[:match.start()] + " " + text[match.end():]).strip()
        if len(modified) < 5:
            continue
        result = predict(modified, top_k=20)
        scores = {p["icd_code"]: float(p["confidence"]) for p in result["top_predictions"]}
        if code not in scores:
            raise ValueError("Predictor must return all 20 scores for live occlusion.")
        changes.append({"word": match.group(), "start": match.start(),
                        "score_drop": round(base - scores[code], 6)})
    return {"method": "word_deletion_sensitivity", "code": code, "original_score": base,
            "features": sorted(changes, key=lambda x: abs(x["score_drop"]), reverse=True),
            "words_examined": len(changes), "word_limit": MAX_OCCLUSION_WORDS,
            "notice": "First 12 words only. Effects are associations and may be affected by truncation. Not SHAP or LIME."}

def model_status():
    return {"model": "PubMedBERT", "source": "Final full-unweighted checkpoint",
            "available": MODEL_DIR.is_dir() and (MODEL_DIR/"config.json").is_file() and
            any((MODEL_DIR/x).is_file() for x in ("model.safetensors", "pytorch_model.bin")),
            "device": "cpu"}
