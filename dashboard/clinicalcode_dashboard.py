"""Local Streamlit client for ClinicalCode AI."""
import os
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("CC_API_URL", "http://127.0.0.1:8001").rstrip("/")
st.set_page_config(page_title="ClinicalCode AI", page_icon="🧬", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] {border-right:1px solid #64748b33}
[data-testid="stMetric"] {border:1px solid #64748b33;border-radius:12px;padding:14px}
</style>""", unsafe_allow_html=True)

def call(path, payload=None, timeout=20):
    try:
        response = (requests.get(API+path, timeout=timeout) if payload is None else
                    requests.post(API+path, json=payload, timeout=timeout))
        if not response.ok:
            st.error(f"API returned {response.status_code}. Check the API terminal and inputs.")
            return None
        return response.json()
    except requests.RequestException:
        st.error("Cannot reach ClinicalCode API. Start the API on port 8001 first.")
        return None

def evidence(name):
    result = call("/api/metrics", timeout=20) if name == "final" else call("/api/metrics?section="+name)
    return result["data"] if result else None

def data_table(name, title=None):
    if title:
        st.subheader(title)
    data = evidence(name)
    if data:
        df = pd.DataFrame(data)
        st.dataframe(df, hide_index=True, use_container_width=True)
        return df
    return pd.DataFrame()

def score_chart(df, x, y):
    if not df.empty and {x, y}.issubset(df.columns):
        st.bar_chart(df.set_index(x)[y])

def display_prediction(result):
    if not result:
        return
    a, b, c = st.columns(3)
    a.metric("Predicted ICD code", result["predicted_icd_code"])
    b.metric("Model score", f'{result["confidence"]:.2%}')
    c.metric("Latency", f'{result.get("inference_latency_ms", 0):.0f} ms')
    if result["accepted"]:
        st.success("Passed the selected research threshold; not clinical approval.")
    else:
        st.warning("Below threshold — manual review required.")
    top = pd.DataFrame(result["top_predictions"])
    st.dataframe(top, hide_index=True, use_container_width=True)
    score_chart(top, "icd_code", "confidence")

with st.sidebar:
    st.title("ClinicalCode AI")
    st.caption("Transformer-based medical NLP")
    page = st.radio("Navigation", [
        "Overview", "Prediction workspace", "Explainability", "Model comparison",
        "Evaluation analytics", "Dataset", "Robustness & confidence", "History", "About"])
    st.divider()
    st.caption("Research only • synthetic records")
    if st.button("Check API connection"):
        status = call("/api/health")
        if status:
            st.success("API connected")
            st.write("Checkpoint files:", status["model_files_available"])

st.title(page)
st.warning("Research demonstration only. Use synthetic text; never enter real patient information. "
           "Predictions are not clinical recommendations or validated coding decisions.")

if page == "Overview":
    st.markdown("### Dissertation-powered ICD classification")
    d = call("/api/dataset/summary")
    if d:
        cols = st.columns(4)
        for col, title, value in zip(cols, ["Synthetic records", "ICD classes", "Synthetic patients", "Held-out test"],
                                     [d["records"],d["classes"],d["patients"],d["split_counts"].get("test",0)]):
            col.metric(title, f"{value:,}")
    final = evidence("final")
    if final:
        st.subheader("Archived held-out evaluation")
        a,b,c = st.columns(3)
        a.metric("Accuracy", f'{final["accuracy"]:.2%}')
        b.metric("Macro F1", f'{final["macro_f1"]:.4f}')
        c.metric("Test cases", final["n_test"])
        st.caption("Synthetic held-out data; diagnosis cues and template similarity limit real-world generalisation.")
    st.markdown("**Flow:** synthetic note → local tokenizer → PubMedBERT → top codes → confidence policy → research review")
    st.markdown("Use the Prediction workspace for a live result and Model comparison for the saved experimental results.")

elif page == "Prediction workspace":
    threshold = st.slider("Research referral threshold", 0.0, 1.0, 0.95, 0.01)
    st.caption("0.95 is a demonstration cutoff, not the archived RQ5 selected threshold (0.0).")
    mode = st.radio("Input mode", ["Single note", "Batch (one synthetic note per line)"], horizontal=True)
    example = "Synthetic example: adult with polyuria and elevated glucose; documented type 2 diabetes mellitus."
    if mode == "Single note":
        note = st.text_area("Synthetic clinical note", value=example, max_chars=4000, height=150)
        agree = st.checkbox("I confirm this is synthetic text, not real patient data.")
        if st.button("Predict ICD code", type="primary", disabled=not agree):
            with st.spinner("Running local checkpoint..."):
                result = call("/api/predict", {"clinical_text": note, "threshold": threshold,
                              "top_k": 3, "synthetic_only": True}, timeout=120)
            display_prediction(result)
    else:
        notes = st.text_area("Synthetic notes, one per line", max_chars=40000, height=180)
        agree = st.checkbox("I confirm every note is synthetic.")
        if st.button("Run batch", type="primary", disabled=not agree):
            rows = [n.strip() for n in notes.splitlines() if n.strip()]
            if not 1 <= len(rows) <= 10:
                st.error("Provide 1–10 synthetic notes.")
            else:
                with st.spinner("Running predictions..."):
                    result = call("/api/predict/batch", {"notes": rows, "threshold": threshold,
                                  "synthetic_only": True}, timeout=180)
                if result:
                    st.dataframe(pd.DataFrame([{k:v for k,v in r.items() if k in
                        ("predicted_icd_code","confidence","decision","inference_latency_ms")}
                        for r in result["results"]]), hide_index=True, use_container_width=True)

elif page == "Explainability":
    mode = st.radio("Explanation method", ["Archived SHAP", "Archived LIME", "Live word deletion"], horizontal=True)
    if mode.startswith("Archived"):
        method = mode.split()[-1].lower()
        result = call("/api/explain?method="+method)
        if result and result["rows"]:
            df = pd.DataFrame(result["rows"])
            rid = st.selectbox("Archived synthetic record", df.record_id.unique())
            df = df.loc[df.record_id == rid].copy()
            x,y = ("token","shap_value") if method=="shap" else ("feature","lime_weight")
            df[x] = df[x].fillna("[blank]").astype(str)
            df["magnitude"] = df[y].abs()
            top = df.nlargest(15, "magnitude")
            st.caption("Archived explanations from the final dissertation; not explanations of new input.")
            st.dataframe(top, hide_index=True, use_container_width=True)
            st.bar_chart(top.groupby(x)[y].sum())
    else:
        st.caption("Live sensitivity of the predicted class to deleting each of the first 12 words. This is not SHAP or LIME.")
        note = st.text_area("Synthetic note", max_chars=4000)
        agree = st.checkbox("I confirm this note is synthetic.")
        if st.button("Run live sensitivity", disabled=not agree):
            with st.spinner("Computing bounded word perturbations on CPU..."):
                result = call("/api/explain", {"clinical_text":note,"synthetic_only":True}, timeout=180)
            if result:
                st.write("Predicted code:", result["code"], "• Words examined:", result["words_examined"])
                st.caption(result["notice"])
                df = pd.DataFrame(result["features"])
                if not df.empty:
                    st.dataframe(df, hide_index=True, use_container_width=True)
                    st.bar_chart(df.assign(label=df.word+" @"+df.start.astype(str)).set_index("label")["score_drop"])

elif page == "Model comparison":
    result = call("/api/compare")
    if result:
        for key,title,x,y in [
            ("model_comparison","Archived validation comparison","model","best_validation_macro_f1"),
            ("independent","Independent synthetic 40-case comparison","model","macro_f1"),
            ("ablation","Full fine-tuning vs LoRA / weighted loss","tag","best_validation_macro_f1")]:
            st.subheader(title)
            df = pd.DataFrame(result[key])
            st.dataframe(df,hide_index=True,use_container_width=True)
            score_chart(df,x,y)
        st.caption("Only the recovered final PubMedBERT checkpoint runs live. Independent vignettes are not clinically expert-verified.")

elif page == "Evaluation analytics":
    data = evidence("final")
    if data:
        st.json(data)
    cv = data_table("cv","Five-fold patient-separated cross-validation")
    score_chart(cv,"fold","macro_f1")
    data_table("fold_integrity","Fold integrity audit")
    data_table("per_class","Final test per-class metrics")
    cm = data_table("confusion","Final confusion matrix")
    if not cm.empty:
        st.caption("Rows represent true classes; columns represent predictions.")
    st.caption("All figures are archived experimental results, not performance on real clinical records.")

elif page == "Dataset":
    d = call("/api/dataset/summary")
    if d:
        a,b,c = st.columns(3)
        a.metric("Records",d["records"])
        b.metric("Unique patients",d["patients"])
        c.metric("Primary code classes",d["classes"])
        st.subheader("Patient-separated splits")
        st.bar_chart(pd.Series(d["split_counts"],name="Records"))
        st.write("Patient overlap by split:",d["patient_overlap_pairs"])
        st.subheader("Class distribution")
        st.bar_chart(pd.Series(d["class_counts"],name="Records"))
    data_table("template_diversity","Template diversity audit")
    st.caption("Synthetic, single primary-code target. Secondary codes are not predicted.")

elif page == "Robustness & confidence":
    data_table("robustness","Robustness results")
    data_table("shortcut","Diagnosis masking and shortcut stress test")
    curve = data_table("threshold_curve","Archived RQ5 assessment: risk–coverage evidence")
    if not curve.empty:
        curve = curve.sort_values("threshold").copy()
        curve["accepted_risk"] = 1-curve["accepted_accuracy"]
        st.line_chart(curve.set_index("threshold")[["coverage","accepted_risk"]])
    data_table("rare_class_ap","Average precision by ICD class")
    policy = evidence("rq5_policy")
    if policy:
        st.json(policy)
    data_table("reliability","Archived confidence reliability bins")
    data_table("confidence_summary","Confidence summary")
    st.caption("RQ5 used a separate supplementary fit. High confidence is not calibration or proof of safety.")

elif page == "History":
    rows = call("/api/history?limit=100")
    if rows is not None:
        if rows:
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        else:
            st.info("No predictions yet. Run a synthetic example in Prediction workspace.")
    st.caption("Only metadata is persisted: code, score, threshold, decision, UTC timestamp and latency. Raw notes are not stored.")

else:
    st.markdown("""
**ClinicalCode AI — Vivek Sinha**

MSc Data Science, Liverpool John Moores University (via upGrad).

Research: Predictive Clinical Data Analytics and Medical Data Standardisation for Automated ICD Coding using Transformer-Based Clinical Document Analysis.

- Full fine-tuning, LoRA and class-weighted loss comparisons
- Patient-separated evaluation and final held-out test
- Archived SHAP and LIME; live bounded deletion sensitivity
- Confidence-based referral, robustness and dataset audit

**Limitations:** Synthetic data, 20 primary-code classes, uncalibrated model scores, potential diagnosis shortcuts, no clinical external validation. This is a local research demonstration, not a production clinical system.
""")
