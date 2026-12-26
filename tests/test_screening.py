import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents import patient_screening_agent, protocol_agent

def test_patient_screening_returns_expected_columns():
    sample = pd.DataFrame([{
        "PATIENT":"TEST01","AGE":45,"TYPE2_DIABETES":True,
        "HBA1C":8.1,"SEVERE_RENAL_IMPAIRMENT":False
    }])
    result = patient_screening_agent(sample, protocol_agent())
    assert result.iloc[0]["SCREENING_STATUS"] == "Potentially eligible"
    assert "INC-04" in result.columns

def test_missing_hba1c_needs_review_if_other_rules_pass():
    sample = pd.DataFrame([{
        "PATIENT":"TEST02","AGE":45,"TYPE2_DIABETES":True,
        "HBA1C":float("nan"),"SEVERE_RENAL_IMPAIRMENT":False
    }])
    result = patient_screening_agent(sample, protocol_agent())
    assert result.iloc[0]["SCREENING_STATUS"] == "Needs review"
