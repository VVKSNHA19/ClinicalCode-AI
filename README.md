# ClinicalCode AI

## Transformer-Based Medical NLP for Automated ICD Coding

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-red)](https://clinicalcode-ai-vivek.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![ONNX](https://img.shields.io/badge/ONNX-INT8-purple)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Docker](https://img.shields.io/badge/Docker-Containerised-blue)
![Tests](https://img.shields.io/badge/Tests-14%20Passed-brightgreen)

ClinicalCode AI is an end-to-end medical NLP research application developed from my MSc Data Science dissertation at Liverpool John Moores University (LJMU).

## Live Demonstration

**Public application:** https://clinicalcode-ai-vivek.streamlit.app

The public application uses an optimised INT8 ONNX export of the fine-tuned PubMedBERT model for CPU-based inference using predefined synthetic clinical cases.

## Research Highlights

- 10,000 synthetic clinical records
- 20 ICD-10-CM diagnostic classes
- 3,295 synthetic patient identifiers
- Patient-disjoint dataset partitioning
- ClinicalBERT, BioBERT and PubMedBERT comparison
- Full fine-tuning, LoRA and class-weighted loss experiments
- Five-fold patient-separated cross-validation
- Confidence-threshold and robustness analysis
- SHAP and LIME research explanations

## AI Engineering Highlights

- Live transformer-based ICD classification
- Top-3 ICD predictions
- Confidence-based referral mechanism
- Nine-page local Streamlit dashboard
- FastAPI REST API and Swagger documentation
- PostgreSQL and SQLite integration
- Metadata-only prediction history
- Docker containerisation
- 14 automated tests passed
- Three local API smoke-test examples matched their expected codes
- INT8 ONNX model optimisation
- Public Streamlit Cloud deployment
- Private Hugging Face model hosting with pinned model revision

## System Architecture

### Full Local Application

Streamlit Dashboard → FastAPI → PubMedBERT Inference → PostgreSQL / SQLite

### Public Cloud Application

Streamlit Cloud → ONNX Runtime → INT8 PubMedBERT Model

The public application is a lightweight inference demonstration. The complete research dashboard and backend are available through the local application.

## Dataset Distribution

| Split | Records |
|---|---:|
| Training | 7,965 |
| Validation | 981 |
| Held-out testing | 1,054 |
| Total | 10,000 |

## Technology Stack

Python, PyTorch, Hugging Face Transformers, PubMedBERT, LoRA, ONNX Runtime, SHAP, LIME, FastAPI, Streamlit, PostgreSQL, SQLite, Docker and Git.

## Local Application

- Dashboard: http://localhost:8502
- API documentation: http://localhost:8001/docs
- API health: http://localhost:8001/api/health

## Setup

See [ClinicalCode AI Setup Guide](docs/CLINICALCODE_GUIDE.md) for instructions.

Trained model weights, datasets, credentials and private research artifacts are not included in this repository and must be provisioned separately.

## Research Limitations

The research uses synthetic clinical records. Explicit diagnostic terminology in the dataset may make classification easier than real-world clinical coding.

Model scores are uncalibrated probabilities and should not be interpreted as clinical accuracy.

This application is intended exclusively for research and educational demonstration. It is not clinically validated and must not be used for patient diagnosis or clinical decision-making.

## Author

**Vivek Sinha**

MSc Data Science — Liverpool John Moores University

Interests: NLP Engineering, Generative AI, Machine Learning, Data Science and AI Application Development.