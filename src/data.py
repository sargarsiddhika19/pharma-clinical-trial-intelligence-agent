from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

def load_data():
    patients = pd.read_csv(RAW / "patients.csv")
    conditions = pd.read_csv(RAW / "conditions.csv")
    observations = pd.read_csv(RAW / "observations.csv")
    patients["BIRTHDATE"] = pd.to_datetime(patients["BIRTHDATE"], errors="coerce")
    # Fixed reference date makes the demo reproducible. Change this for a real analysis.
    reference_date = pd.Timestamp("2026-12-26")
    patients["AGE"] = ((reference_date - patients["BIRTHDATE"]).dt.days / 365.2425).apply(
        lambda x: int(x) if pd.notna(x) else None
    )
    return patients, conditions, observations

def build_patient_features():
    patients, conditions, observations = load_data()
    t2d_ids = set(conditions.loc[
        conditions["DESCRIPTION"].str.contains("Type 2 diabetes", case=False, na=False), "PATIENT"
    ])
    renal_ids = set(conditions.loc[
        conditions["DESCRIPTION"].str.contains("Severe renal impairment", case=False, na=False), "PATIENT"
    ])
    obs = observations.copy()
    obs["DATE"] = pd.to_datetime(obs["DATE"], errors="coerce")
    hba1c = (obs.loc[obs["CODE"].astype(str) == "4548-4"]
             .sort_values("DATE")
             .groupby("PATIENT", as_index=False).tail(1)
             .set_index("PATIENT")["VALUE"])
    out = patients.copy()
    out["TYPE2_DIABETES"] = out["PATIENT"].isin(t2d_ids)
    out["SEVERE_RENAL_IMPAIRMENT"] = out["PATIENT"].isin(renal_ids)
    out["HBA1C"] = out["PATIENT"].map(hba1c)
    return out

def create_sqlite_db():
    patients, conditions, observations = load_data()
    db_path = ROOT / "data" / "processed" / "clinical_demo.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        patients.to_sql("patients", con, if_exists="replace", index=False)
        conditions.to_sql("conditions", con, if_exists="replace", index=False)
        observations.to_sql("observations", con, if_exists="replace", index=False)
    return db_path
