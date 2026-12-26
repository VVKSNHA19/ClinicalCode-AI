# ClinicalCode AI — Final demonstration and portfolio

Prepare these only after your local verification:
- Screenshot: FastAPI /docs and /api/health.
- Screenshot: dashboard Overview with 10,000 synthetic records and 20 classes.
- Screenshot: live Prediction workspace with a synthetic note, result, confidence and latency.
- Screenshot: archived model comparison and robustness.
- Screenshot: archived SHAP/LIME or live word-deletion sensitivity (clearly label which).
- Screenshot: SQLite or PostgreSQL metadata-only history.
- Screenshot: unit test results and live smoke report; Docker status only if actually working.

## Suggested 3-minute demo

0:00–0:25 — Introduce the research problem: primary ICD-10-CM code classification of synthetic clinical notes. Mention the project scope and limitations.

0:25–0:55 — Explain dataset: 10,000 synthetic records, 20 primary ICD-10-CM classes, 3,295 synthetic patient identifiers; 7,965 training, 981 validation, 1,054 held-out test records; zero patient overlap on the corrected splits.

0:55–1:25 — Run a synthetic prediction in Streamlit. Show the predicted code, top three alternatives and uncalibrated confidence. Change the demonstration threshold to demonstrate policy behavior only if a result is below the new cutoff.

1:25–1:55 — Show the archived model comparison, fine-tuning vs LoRA/weighted loss and patient-separated CV. The 40-vignette study produced 37/40 ClinicalBERT, 39/40 BioBERT and 40/40 PubMedBERT; archived test results on 1,054 synthetic notes were perfect. Explain that synthetic shortcuts and limited external evidence prevent clinical claims.

1:55–2:25 — Show archived LIME/SHAP and live bounded word-deletion sensitivity. These explain model behavior, not verified diagnostic reasoning.

2:25–2:45 — Show FastAPI endpoints and metadata-only history. Describe SQLite native / PostgreSQL Docker if verified.

2:45–3:00 — Summarise engineering skills and limitations. No real notes or clinical deployment.

## LinkedIn draft (verify completed features and edit before posting)

Completed a dissertation-based portfolio project: **ClinicalCode AI | Transformer-Based Medical NLP**.

The project investigates automated primary ICD-10-CM classification using 10,000 synthetic clinical records across 20 code classes. I compared ClinicalBERT, BioBERT and PubMedBERT, evaluated fine-tuning, LoRA and weighted-loss configurations, and analysed patient-separated validation, confidence thresholds and explainability.

The portfolio implementation serves the recovered final PubMedBERT checkpoint through a FastAPI backend and a Streamlit dashboard with research evidence, top-code scores, referral policy and metadata-only prediction history. The results are based on synthetic data and are not evidence of clinical readiness.

Key technologies: Python, PyTorch, Hugging Face Transformers, FastAPI, Streamlit, pandas, scikit-learn, SQLite. Add Docker/PostgreSQL only after the Docker verification succeeds.

#DataScience #NLP #MachineLearning #Transformers #FastAPI #ExplainableAI #Portfolio

## CV bullets (after verification)

- Investigated transformer-based primary ICD-10-CM classification on 10,000 synthetic notes across 20 classes, comparing ClinicalBERT, BioBERT and PubMedBERT using patient-disjoint evaluation.
- Evaluated full fine-tuning, LoRA, class-weighted loss, confidence thresholds, diagnosis-masking robustness and archived SHAP/LIME explanations.
- Built a local FastAPI inference service and Streamlit research dashboard, with constrained single/batch inference, confidence-based referral and metadata-only prediction history.
- Implemented mock-isolated API tests and real-checkpoint synthetic smoke tests; if successful, containerised the local demonstration with Docker Compose and PostgreSQL.

## Questions to practise

1. Why patient-disjoint splits? Records from one patient can have correlated context; splitting patients reduces that leakage pathway.
2. Why macro F1? It gives each class equal weight instead of allowing frequent classes to dominate.
3. Why PubMedBERT? Biomedical pretraining and supplementary archived evidence motivated the selected final configuration; tied validation scores alone do not prove superiority.
4. What does LoRA do? Adds trainable low-rank updates to selected weights; avoids updating every model parameter.
5. Why weighted loss? It changes the cost of errors across labels, but empirical benefit must be tested.
6. Why not claim real-world 100% accuracy? Synthetic notes and explicit diagnostic cues can make tasks unrealistically easy; external real-world evidence is missing.
7. What was RQ5? Confidence threshold assessment on a supplementary split; the archived selected value was 0.0. Interactive 0.95 is just a demonstration.
8. Does confidence imply correctness? No; softmax scores are not calibrated probabilities of correctness.
9. Why abstain? Referral of low-score cases lets a research workflow simulate human review, but the appropriate cutoff requires independent validation.
10. SHAP vs LIME? Different attribution frameworks; their archived results are case-specific approximations, not proof of causal clinical reasoning.
11. What is deletion sensitivity? Remove a bounded number of words, compare the original target-class score, and report changes. It is not SHAP or LIME.
12. Why SQLite and PostgreSQL? SQLite is simple for local demonstrations; PostgreSQL is an isolated persistent service for Docker.
13. Why not store clinical notes? The portfolio can demonstrate functionality using only result metadata; real patient information must not be entered.
14. Why FastAPI plus Streamlit? Separation of backend and presentation enables testing the inference service independently.
15. Why CPU? Local reproducibility without dedicated GPU hardware, at the cost of slower inference.
16. How is model selection distinguished from testing? Model selection relies on development evidence; the held-out test is reserved for final evaluation.
17. How are other checkpoints shown? Archived results only; live inference is restricted to the verified recovered PubMedBERT.
18. Is it multilabel? This version predicts one primary code; secondary codes are outside scope.
19. How do you prevent accidental data publication? Do not push data, checkpoints, archives, notes, history or credentials; review Git tracking and prior commits.
20. Next work? External validation, expert coding review, stronger shift/shortcut audits, probabilistic calibration, access controls and deployment evaluation.
