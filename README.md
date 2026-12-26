# ClinicalCode AI

## Transformer-Based Medical NLP for Automated ICD Coding

A research-oriented medical NLP platform developed
from my MSc Data Science dissertation at Liverpool
John Moores University (LJMU).

## Project Highlights

- 10,000 synthetic clinical records
- 20 ICD-10-CM diagnostic classes
- Patient-disjoint dataset partitioning
- ClinicalBERT, BioBERT and PubMedBERT comparison
- Full fine-tuning and LoRA experiments
- Five-fold cross-validation
- Confidence-based referral mechanism
- SHAP and LIME research explanations
- FastAPI backend
- Streamlit interactive dashboard
- Docker containerisation
- 14 automated tests passed

## Technology Stack

Python | PyTorch | Hugging Face Transformers |
FastAPI | Streamlit | PostgreSQL | SQLite |
Docker | Git

## Dataset Distribution

| Split | Records |
|---|---:|
| Training | 7965 |
| Validation | 981 |
| Testing | 1054 |
| Total | 10000 |

## Local Application

- Dashboard: http://localhost:8502
- API documentation: http://localhost:8001/docs

## Setup

See docs/CLINICALCODE_GUIDE.md for instructions.

Trained model weights, datasets and private research
artifacts are not included in this repository.
They must be provisioned separately.

## Research Disclaimer

This project uses synthetic clinical data and is
intended exclusively for research and educational
demonstration.

It is not clinically validated and must not be used
for patient diagnosis or clinical decision-making.

## Author

Vivek Sinha
MSc Data Science - Liverpool John Moores University