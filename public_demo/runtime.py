"""Public inference runtime: fixed synthetic cases; no free text, history or remote code."""
import hashlib
import json
from pathlib import Path
from threading import Lock

import numpy as np

CASES = {
    "diabetes": ("Type 2 diabetes", "Synthetic adult presents with polyuria, elevated glucose and documented type 2 diabetes mellitus.", "E11.9"),
    "hypertension": ("Essential hypertension", "Synthetic follow-up visit: repeated elevated blood pressure and documented essential hypertension.", "I10"),
    "uti": ("Urinary tract infection", "Synthetic outpatient note: dysuria and urinary frequency; assessment is urinary tract infection, site unspecified.", "N39.0"),
}
CODES = {"D50.9","E03.9","E11.9","E78.5","F32.9","F41.1","G43.009","I10","I48.91","J06.9","J18.9","J45.909","K21.9","K35.80","L03.90","M17.9","M54.50","N18.30","N39.0","U07.1"}
MODEL_FILES = ("model.int8.onnx", "tokenizer.json", "manifest.json")
MAX_LENGTH = 128

def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verify_bundle(path):
    path = Path(path)
    m = json.loads((path/"manifest.json").read_text(encoding="utf8"))
    if m.get("format") != "clinicalcode-int8-v1" or m.get("max_length") != MAX_LENGTH:
        raise ValueError("Unsupported manifest")
    if len(m["labels"]) != 20 or set(m["labels"]) != CODES:
        raise ValueError("Invalid labels")
    for name in MODEL_FILES[:2]:
        if sha256(path/name) != m["sha256"][name]:
            raise ValueError("Bundle hash mismatch")
    return m

def softmax(logits):
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if len(arr) != 20 or not np.isfinite(arr).all():
        raise ValueError("Invalid logits")
    exp = np.exp(arr - arr.max())
    return exp / exp.sum()

def encode_case(tokenizer, case_id):
    # Server selects text from a constant case ID. Never accepts visitor text.
    if case_id not in CASES:
        raise ValueError("Unknown synthetic case")
    encoded = tokenizer.encode(CASES[case_id][1])
    return {k: np.asarray([v], dtype=np.int64) for k,v in
            (("input_ids",encoded.ids),("attention_mask",encoded.attention_mask),
             ("token_type_ids",encoded.type_ids))}

class Predictor:
    def __init__(self, bundle):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        bundle=Path(bundle)
        self.manifest=verify_bundle(bundle)
        self.labels=self.manifest["labels"]
        self.tokenizer=Tokenizer.from_file(str(bundle/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        self.tokenizer.no_padding()
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=2
        opt.inter_op_num_threads=1
        opt.enable_cpu_mem_arena=False
        opt.enable_mem_pattern=False
        self.session=ort.InferenceSession(str(bundle/"model.int8.onnx"),sess_options=opt,
                                           providers=["CPUExecutionProvider"])
        self.inputs={x.name for x in self.session.get_inputs()}
        if self.inputs != {"input_ids","attention_mask","token_type_ids"}:
            raise ValueError("Unexpected model inputs")
        self.lock=Lock()

    def predict(self, case_id):
        from time import perf_counter
        with self.lock:
            start=perf_counter()
            inputs=encode_case(self.tokenizer,case_id)
            scores=softmax(self.session.run(["logits"],inputs)[0])
            latency=(perf_counter()-start)*1000
        top=np.argsort(-scores)[:3]
        return {"code":self.labels[int(top[0])],"score":float(scores[top[0]]),
                "latency_ms":latency,"top":[{"ICD code":self.labels[int(i)],"Model score":float(scores[i])} for i in top]}

def accepted(score, threshold):
    if not np.isfinite(score) or not np.isfinite(threshold) or not 0<=score<=1 or not 0<=threshold<=1:
        raise ValueError("Invalid score or threshold")
    return score>=threshold
