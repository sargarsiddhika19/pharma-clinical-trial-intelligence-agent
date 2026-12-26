# Pharma Clinical Trial Intelligence & Patient Matching Agent

An educational portfolio prototype that screens **synthetic** patient records against a simplified, fictional Type 2 Diabetes trial protocol.

## Features
- Synthetic patient, condition and observation CSVs.
- Patient feature engineering (age, Type 2 Diabetes flag, latest HbA1c, example exclusion flag).
- Deterministic, auditable eligibility-rule screening.
- PASS / FAIL / UNKNOWN outcomes per criterion.
- Explainable screening output and CSV export.
- Streamlit dashboard with overview, screening, explanation and protocol Q&A tabs.
- Local TF-IDF retrieval over project evidence notes.
- Optional OpenAI-powered Q&A over those notes only.
- Optional SQLite export of source tables.

## Important safety boundary
This is **not a clinical decision support system** and must not be used for patient care, recruitment, diagnosis or treatment. All records are synthetic and the protocol is fictional. The example exclusion flag and thresholds are illustrative only. Real trial screening requires the complete approved protocol, validated source data, defined data recency and missingness rules, clinical adjudication, privacy/security review and qualified human oversight.

## Quick start (VS Code)

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit.

## Optional LLM Q&A
The app works without an API key. To enable optional LLM Q&A:
1. Copy `.env.example` to `.env`.
2. Add your API key to `OPENAI_API_KEY`.
3. Optionally set `OPENAI_MODEL`.

The LLM receives only the local educational evidence notes and user question. It is not given patient records. Do not send real patient data to an external model without appropriate authorization, contractual controls and privacy review.

## Data layout
- `data/raw/patients.csv`: synthetic demographics
- `data/raw/conditions.csv`: synthetic diagnosis / condition records
- `data/raw/observations.csv`: synthetic HbA1c observations
- `documents/trial_protocol.json`: fictional structured protocol
- `documents/evidence_notes.txt`: project notes used for local retrieval

The CSV files are small, generated demonstration data and are included so the app runs immediately. They are not the full Synthea dataset.

## Architecture
1. Protocol Agent loads a structured JSON protocol.
2. Patient Screening Agent applies deterministic rules to engineered patient features.
3. Evidence Explanation Agent turns the rule results into transparent explanations.
4. Local retrieval searches project notes for protocol Q&A.
5. Streamlit presents results and allows CSV export.

The use of deterministic rules for screening is intentional: an LLM should not independently decide trial eligibility. The AI component assists with document understanding and explanations while rule execution remains explicit and reviewable.

## Next improvements
- Replace the fictional JSON protocol with a reviewed protocol ingestion pipeline.
- Add PDF parsing and LLM-assisted criteria extraction with schema validation.
- Add proper vector embeddings / vector database and source-level citations.
- Add LangGraph orchestration with human approval checkpoints.
- Add unit tests, evaluation datasets, audit logs and role-based access.
- Validate age calculations and observation recency using protocol-specific rules.
