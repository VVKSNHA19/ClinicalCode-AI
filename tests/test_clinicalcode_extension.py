"""Unit/API tests isolate the database and use an explicitly fake predictor."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from functools import lru_cache
from fastapi.testclient import TestClient
from app import cc_api, cc_runtime, cc_history, cc_evidence

CODES = ["D50.9","E03.9","E11.9","E78.5","F32.9","F41.1","G43.009","I10",
         "I48.91","J06.9","J18.9","J45.909","K21.9","K35.80","L03.90",
         "M17.9","M54.50","N18.30","N39.0","U07.1"]

class FakePredictor:
    def predict(self, text, top_k=3):
        winner = "E11.9"
        scores = [dict(icd_code=winner, label_id=2, confidence=.92)]
        scores += [dict(icd_code=c, label_id=i, confidence=.08/19)
                   for i,c in enumerate(CODES) if c != winner]
        return {"model":"test fixture only", "device":"cpu", "predicted_icd_code":winner,
                "confidence":.92, "top_predictions":scores[:top_k], "inference_latency_ms":1.0}

class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.db_patch = patch.object(cc_history, "SQLITE_PATH", Path(self.temp.name)/"test.sqlite3")
        self.env_patch = patch.dict("os.environ", {"CC_DATABASE_URL":""})
        self.predict_patch = patch.object(cc_runtime, "get_predictor", lru_cache(maxsize=1)(FakePredictor))
        self.labels_patch = patch.object(cc_evidence, "labels", return_value=[{"icd_code":v,"label_id":i} for i,v in enumerate(CODES)])
        for p in (self.db_patch,self.env_patch,self.predict_patch,self.labels_patch):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.temp.cleanup)
        self.client = TestClient(cc_api.app)
        self.note = "Synthetic adult clinical note with documented type 2 diabetes mellitus."
    def request(self, **extra):
        return self.client.post("/api/predict",json=dict(clinical_text=self.note,synthetic_only=True,**extra))
    def test_health(self):
        self.assertEqual(self.client.get("/api/health").status_code,200)
    def test_labels(self):
        self.assertEqual(len(self.client.get("/api/labels").json()),20)
    def test_referral(self):
        r = self.request(threshold=.95)
        self.assertEqual(r.status_code,200)
        self.assertFalse(r.json()["accepted"])
        self.assertEqual(r.json()["decision"],"refer_for_manual_review")
    def test_acceptance(self):
        self.assertTrue(self.request(threshold=.9).json()["accepted"])
    def test_threshold_boundary(self):
        self.assertTrue(self.request(threshold=.92).json()["accepted"])
    def test_requires_synthetic_confirmation(self):
        self.assertEqual(self.client.post("/api/predict",json={"clinical_text":self.note,"synthetic_only":False}).status_code,422)
    def test_invalid_threshold(self):
        self.assertEqual(self.request(threshold=1.1).status_code,422)
    def test_batch_size(self):
        r = self.client.post("/api/predict/batch",json={"notes":[self.note]*11,"synthetic_only":True})
        self.assertEqual(r.status_code,422)
    def test_batch(self):
        r = self.client.post("/api/predict/batch",json={"notes":[self.note,self.note],"synthetic_only":True})
        self.assertEqual(r.json()["count"],2)
    def test_history_excludes_raw_text(self):
        self.request()
        rows=self.client.get("/api/history").json()
        self.assertEqual(len(rows),1)
        self.assertEqual(set(rows[0]),{"created_utc","code","confidence","threshold","decision","latency_ms"})
        self.assertNotIn(self.note,str(rows))
    def test_explanation(self):
        r=self.client.post("/api/explain",json={"clinical_text":self.note,"synthetic_only":True})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["method"],"word_deletion_sensitivity")
        self.assertLessEqual(r.json()["words_examined"],12)
    def test_archive_unknown_section(self):
        self.assertEqual(self.client.get("/api/metrics?section=../../secrets").status_code,404)
    def test_no_real_note_storage_in_sqlite(self):
        self.request()
        self.assertNotIn(self.note.encode(),cc_history.SQLITE_PATH.read_bytes())
    def test_dataset_summary_endpoint(self):
        with patch.object(cc_evidence,"dataset_summary",return_value={"records":10000}):
            self.assertEqual(self.client.get("/api/dataset/summary").json()["records"],10000)

if __name__ == "__main__":
    unittest.main()
