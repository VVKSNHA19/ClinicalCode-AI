"""Export the user's local checkpoint to INT8 ONNX; never upload anything."""
import argparse
import csv
import gc
import inspect
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from tokenizers import Tokenizer
from runtime import CASES, CODES, MAX_LENGTH, MODEL_FILES, Predictor, encode_case, sha256, softmax, accepted

ROOT=Path(__file__).resolve().parents[1]

class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model=model
    def forward(self,input_ids,attention_mask,token_type_ids):
        return self.model(input_ids=input_ids,attention_mask=attention_mask,token_type_ids=token_type_ids).logits

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=ROOT/"models"/"pubmedbert")
    p.add_argument("--labels",type=Path,default=ROOT/"configs"/"label_mapping.csv")
    p.add_argument("--out",type=Path,default=ROOT/"models"/"cloud_public_demo")
    args=p.parse_args()
    if args.out.exists():
        raise SystemExit("Output folder already exists. Choose a different --out or inspect the existing bundle.")
    if not (args.model/"model.safetensors").is_file():
        raise SystemExit("Expected local model.safetensors; stop and inspect the checkpoint folder.")
    rows=sorted(csv.DictReader(args.labels.open(encoding="utf-8-sig",newline="")),key=lambda r:int(r["label_id"]))
    labels=[r["icd_code"] for r in rows]
    assert [int(r["label_id"]) for r in rows]==list(range(20)) and set(labels)==CODES, "Incorrect label mapping"
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True,use_fast=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(args.model,local_files_only=True,
        trust_remote_code=False,use_safetensors=True,attn_implementation="eager").cpu().eval()
    assert model.config.num_labels==20 and model.config.model_type=="bert"
    config_labels=[str(model.config.id2label[i]) for i in range(20)]
    assert config_labels==labels or config_labels==[f"LABEL_{i}" for i in range(20)], "Model label mapping disagrees with CSV"
    print("Original parameters:",sum(p.numel() for p in model.parameters()),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cc_export_",dir=args.out.parent) as td:
        work=Path(td)
        bundle=work/"bundle"
        bundle.mkdir()
        tokenizer.backend_tokenizer.save(str(bundle/"tokenizer.json"))
        backend=Tokenizer.from_file(str(bundle/"tokenizer.json"))
        backend.enable_truncation(max_length=MAX_LENGTH)
        backend.no_padding()
        reference={}
        for case_id, (_, note, expected) in CASES.items():
            inputs=tokenizer(note,truncation=True,max_length=MAX_LENGTH,return_tensors="pt")
            np_inputs=encode_case(backend,case_id)
            for k, v in np_inputs.items():
                assert np.array_equal(v,inputs[k].numpy()), f"Tokenizer mismatch: {case_id}/{k}"
            with torch.inference_mode():
                scores=softmax(model(**inputs).logits.detach().cpu().numpy())
            assert labels[int(scores.argmax())]==expected, f"Original checkpoint did not match {case_id}"
            reference[case_id]=scores
        inputs=tokenizer(CASES["diabetes"][1],truncation=True,max_length=MAX_LENGTH,return_tensors="pt")
        names=["input_ids","attention_mask","token_type_ids"]
        fp32=work/"original.onnx"
        export_options=dict(input_names=names,output_names=["logits"],opset_version=17,
            dynamic_axes={x:{1:"sequence"} for x in names},do_constant_folding=True)
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_options["dynamo"]=False
        print("Exporting original model on CPU...",flush=True)
        torch.onnx.export(Logits(model).eval(),tuple(inputs[x] for x in names),str(fp32),**export_options)
        del model,inputs
        gc.collect()
        onnx.checker.check_model(str(fp32))
        print("Compressing linear weights to INT8...",flush=True)
        quantize_dynamic(str(fp32),str(bundle/"model.int8.onnx"),weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul","Gemm"])
        onnx.checker.check_model(str(bundle/"model.int8.onnx"))
        m={"format":"clinicalcode-int8-v1","max_length":MAX_LENGTH,"labels":labels,
           "sha256":{x:sha256(bundle/x) for x in MODEL_FILES[:2]}}
        (bundle/"manifest.json").write_text(json.dumps(m,indent=2),encoding="utf8")
        predictor=Predictor(bundle)
        for case_id, (_, _, expected) in CASES.items():
            result=predictor.predict(case_id)
            reference_score=float(reference[case_id].max())
            drift=abs(result["score"]-reference_score)
            print(f"{case_id}: expected {expected}; ONNX {result['code']}; original {reference_score:.4f}; ONNX {result['score']:.4f}; drift {drift:.4f}; {result['latency_ms']:.1f}ms")
            assert result["code"]==expected, "INT8 code mismatch; do not deploy"
            assert drift<=.05, "Score drift exceeds 5 percentage points; do not deploy"
            assert accepted(reference_score,.95)==accepted(result["score"],.95), "Referral behaviour changed at .95; do not deploy"
        del predictor
        gc.collect()
        if set(x.name for x in bundle.iterdir())!=set(MODEL_FILES):
            raise RuntimeError("Unexpected external weights; do not upload incomplete bundle")
        shutil.copytree(bundle,args.out)
    for f in sorted(args.out.iterdir()):
        print(f"{f.name}: {f.stat().st_size/1024**2:.2f} MiB")
    print("EXPORT & SYNTHETIC PARITY: PASS (3 examples only)")
    print("Upload ONLY the three files from:",args.out)

if __name__=="__main__":
    main()
