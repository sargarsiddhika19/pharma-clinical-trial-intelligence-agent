import sys
from pathlib import Path
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.data import build_patient_features, create_sqlite_db
from src.agents import protocol_agent, patient_screening_agent, evidence_explanation_agent
from src.rag import LocalEvidenceRetriever, optional_llm_answer

st.set_page_config(page_title="Clinical Trial Intelligence", page_icon="🧬", layout="wide")
st.title("🧬 Pharma Clinical Trial Intelligence & Patient Matching")
st.caption("Educational prototype • Synthetic data only • Human review required")

st.warning(
    "Not for clinical use. All records are synthetic. Outputs are rule-based research "
    "screening signals, not medical advice, recruitment decisions, or confirmed eligibility."
)

protocol = protocol_agent()
features = build_patient_features()
screened = patient_screening_agent(features, protocol)

with st.sidebar:
    st.header("Trial protocol")
    st.write(protocol["trial_id"])
    st.write(protocol["title"])
    st.write("Protocol version:", protocol["version"])
    st.divider()
    st.write("**Inclusion criteria**")
    for c in protocol["inclusion_criteria"]:
        st.write(f"- {c['description']}")
    st.write("**Exclusion criteria**")
    for c in protocol["exclusion_criteria"]:
        st.write(f"- {c['description']}")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Patient screening", "Patient explanation", "Protocol Q&A"])

with tab1:
    st.subheader("Screening overview")
    counts = screened["SCREENING_STATUS"].value_counts()
    a,b,c,d = st.columns(4)
    a.metric("Synthetic patients", f"{len(features):,}")
    b.metric("Potentially eligible", f"{int(counts.get('Potentially eligible',0)):,}")
    c.metric("Needs review", f"{int(counts.get('Needs review',0)):,}")
    d.metric("Not matched", f"{int(counts.get('Not matched',0)):,}")
    st.bar_chart(counts)
    st.subheader("Age distribution")
    st.bar_chart(features["AGE"].value_counts().sort_index())
    st.subheader("HbA1c distribution")
    st.line_chart(features["HBA1C"].dropna().sort_values().reset_index(drop=True))

with tab2:
    st.subheader("Patient screening results")
    status_filter = st.multiselect(
        "Filter by screening status",
        ["Potentially eligible","Needs review","Not matched"],
        default=["Potentially eligible","Needs review","Not matched"]
    )
    view = screened[screened["SCREENING_STATUS"].isin(status_filter)]
    st.dataframe(view[["PATIENT","AGE","TYPE2_DIABETES","HBA1C",
                       "SEVERE_RENAL_IMPAIRMENT","SCREENING_STATUS"]],
                 use_container_width=True, hide_index=True)
    st.download_button("Download screening CSV", view.to_csv(index=False),
                       "synthetic_patient_screening_results.csv", "text/csv")

with tab3:
    st.subheader("Explain an individual screening result")
    selected = st.selectbox("Select synthetic patient", screened["PATIENT"].tolist())
    row = screened.loc[screened["PATIENT"] == selected].iloc[0]
    st.metric("Screening status", row["SCREENING_STATUS"])
    st.write(evidence_explanation_agent(row))
    st.json({
        "patient_id": row["PATIENT"],
        "age": None if pd.isna(row["AGE"]) else int(row["AGE"]),
        "type2_diabetes": bool(row["TYPE2_DIABETES"]),
        "hba1c_percent": None if pd.isna(row["HBA1C"]) else float(row["HBA1C"]),
        "severe_renal_impairment_flag": bool(row["SEVERE_RENAL_IMPAIRMENT"])
    })
    st.caption("The explanation reflects only the simplified synthetic rules in this demo.")

with tab4:
    st.subheader("Ask questions about the project protocol")
    question = st.text_input("Example: How are missing HbA1c values handled?")
    if question:
        retriever = LocalEvidenceRetriever()
        results = retriever.search(question)
        context = [r["text"] for r in results]
        st.write(optional_llm_answer(question, context))
        with st.expander("Retrieved context"):
            for r in results:
                st.write(f"Score: {r['score']:.3f}")
                st.write(r["text"])

with st.sidebar:
    st.divider()
    if st.button("Create / refresh SQLite database"):
        db = create_sqlite_db()
        st.success(f"SQLite database created: {db.name}")
    st.caption("Demo records are generated for learning and must never be confused with real patient data.")
