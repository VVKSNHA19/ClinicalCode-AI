"""Safe public CPU demo. Full research dashboard remains the local Docker project."""
import os
import re
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import CASES, MODEL_FILES, Predictor, accepted

st.set_page_config(page_title="ClinicalCode AI | Public demo", layout="wide",page_icon="🧬")
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/"models"/"cloud_public_demo"

@st.cache_resource(show_spinner=False)
def get_predictor():
    if all((LOCAL/x).is_file() for x in MODEL_FILES):
        return Predictor(LOCAL)
    from huggingface_hub import snapshot_download
    repo=st.secrets["HF_MODEL_REPO"]
    revision=str(st.secrets["HF_MODEL_REVISION"])
    if not re.fullmatch(r"[0-9a-f]{40}",revision):
        raise ValueError("Set the immutable model commit SHA in secrets")
    path=snapshot_download(repo_id=repo,repo_type="model",revision=revision,
        token=st.secrets["HF_TOKEN"],allow_patterns=list(MODEL_FILES),max_workers=1)
    return Predictor(path)

st.title("ClinicalCode AI")
st.caption("Transformer-based medical NLP · Vivek Sinha · MSc Data Science, LJMU")
st.warning("Research and educational use only. No real patient text can be submitted. This is not a clinically validated coding or diagnostic system.")
a,b,c=st.columns(3)
a.metric("Synthetic research records","10,000")
b.metric("ICD-10-CM classes","20")
c.metric("Inference","CPU · INT8 ONNX")
st.markdown("### Live ICD classification")
st.caption("This public demo uses a compressed export of the final fine-tuned PubMedBERT. Predictions are computed on demand, not pre-recorded.")
case_id=st.selectbox("Choose a predefined synthetic case",list(CASES),format_func=lambda k: CASES[k][0])
st.write(CASES[case_id][1])
threshold=st.slider("Demonstration referral threshold",0.0,1.0,.95,.01)
st.caption("Interactive threshold only. Scores are uncalibrated and are not clinical accuracy.")
if st.button("Run live inference",type="primary"):
    try:
        with st.spinner("Loading the CPU model and running inference..."):
            p=get_predictor()
            result=p.predict(case_id)
        a,b,c=st.columns(3)
        a.metric("Predicted code",result["code"])
        b.metric("Model score",f'{result["score"]:.2%}')
        c.metric("Inference latency",f'{result["latency_ms"]:.1f} ms')
        st.write("Expected code for fixed synthetic example:",CASES[case_id][2])
        if accepted(result["score"],threshold):
            st.success("Passed the research demonstration threshold (not clinical approval).")
        else:
            st.warning("Below threshold — refer for manual review in the simulated workflow.")
        st.dataframe(result["top"],hide_index=True,use_container_width=True)
    except Exception:
        # Never print credential-bearing exception messages to public viewers.
        st.error("The model is currently unavailable. Please try again later or view the GitHub documentation.")

st.divider()
st.subheader("Research and full application")
st.write("Patient-disjoint splits: 7,965 train / 981 validation / 1,054 held-out test. The dissertation compared ClinicalBERT, BioBERT, PubMedBERT, full fine-tuning, LoRA and weighted loss.")
st.write("The complete local Docker application includes FastAPI, Streamlit, archived SHAP/LIME, robustness and a metadata-only history. These are intentionally not exposed in this public demo.")
st.markdown("[Source code and local setup](https://github.com/VVKSNHA19/ClinicalCode-AI)")
st.caption("No raw visitor clinical text, prediction history, database or public inference API is provided. Synthetic examples and model scores do not establish clinical generalisation.")
