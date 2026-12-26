# Public demo
A restricted public Streamlit demo using a locally exported, INT8 ONNX version of the existing final PubMedBERT checkpoint. It presents three fixed synthetic cases and no arbitrary text inputs, database, or research-file browser. It does not replace the original local Docker project.

Export using Python 3.12 in a separate environment with CPU torch, the existing project's Transformers version, onnx, onnxruntime, streamlit and the dependencies in requirements.txt. From the existing project root run:
```
python public_demo/export_model.py
python -m streamlit run public_demo/app.py --server.address 127.0.0.1 --server.port 8503
```
Export requires models/pubmedbert/model.safetensors and configs/label_mapping.csv. It verifies the original checkpoint and INT8 results for three synthetic cases, checks relative score drift (absolute difference <=0.05) and referral decisions at 0.95, and refuses to overwrite a bundle. This is smoke parity, not a full evaluation.

Only models/cloud_public_demo/model.int8.onnx, tokenizer.json and manifest.json belong in a private Hugging Face model repository if sharing rights allow. Never commit those files or credentials to GitHub. Streamlit Community Cloud entrypoint: public_demo/app.py, Python 3.12. Secrets: HF_MODEL_REPO, HF_MODEL_REVISION (40-character commit SHA), HF_TOKEN (read-only repo-scoped token).
