
from pathlib import Path
from time import perf_counter
import json

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "pubmedbert"

MAX_LENGTH = 192
DEVICE = torch.device("cpu")


class ClinicalCodePredictor:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        torch.set_num_threads(2)

        print("Loading original PubMedBERT model...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            local_files_only=True,
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                MODEL_PATH,
                local_files_only=True,
            )
        )

        self.model.to(DEVICE)
        self.model.eval()

        self.id2label = self.model.config.id2label

        if self.model.config.num_labels != 20:
            raise ValueError("Expected 20 ICD classes")

        print("Model loaded successfully.")

    @torch.inference_mode()
    def predict(self, clinical_text, top_k=3):

        if not isinstance(clinical_text, str):
            raise TypeError("Clinical text must be a string")

        if not clinical_text.strip():
            raise ValueError("Clinical text cannot be empty")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")

        start = perf_counter()

        inputs = self.tokenizer(
            clinical_text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        outputs = self.model(**inputs)

        probabilities = torch.softmax(
            outputs.logits, dim=-1
        )[0]

        scores, indices = torch.topk(
            probabilities, k=top_k
        )

        predictions = []

        for score, index in zip(scores, indices):

            label_id = int(index.item())

            predictions.append({
                "icd_code": self.id2label[label_id],
                "label_id": label_id,
                "confidence": round(
                    float(score.item()), 6
                ),
            })

        latency = (perf_counter() - start) * 1000

        return {
            "model": "PubMedBERT",
            "device": str(DEVICE),
            "predicted_icd_code": predictions[0]["icd_code"],
            "confidence": predictions[0]["confidence"],
            "top_predictions": predictions,
            "inference_latency_ms": round(latency, 2),
            "confidence_type": "uncalibrated_softmax",
            "research_use_only": True,
        }


if __name__ == "__main__":

    predictor = ClinicalCodePredictor()

    sample_note = (
        "Synthetic demonstration case. "
        "Patient has a documented diagnosis of "
        "type 2 diabetes mellitus without complications. "
        "Elevated fasting blood glucose and HbA1c."
    )

    result = predictor.predict(
        sample_note,
        top_k=3,
    )

    print("\nCLINICALCODE AI - PREDICTION RESULT\n")

    print(json.dumps(result, indent=4))
