import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "documents" / "trial_protocol.json"

def protocol_agent(protocol_path=PROTOCOL_PATH):
    """Loads the structured protocol. This is deliberately deterministic and auditable."""
    with open(protocol_path, encoding="utf-8") as f:
        protocol = json.load(f)
    return protocol

def _criterion_result(row, criterion):
    field = criterion["field"]
    value = row.get(field)
    expected = criterion["value"]
    op = criterion["operator"]
    if pd.isna(value) if not isinstance(value, (bool, str)) else False:
        return "UNKNOWN"
    if op == ">=": passed = value >= expected
    elif op == "<=": passed = value <= expected
    elif op == ">": passed = value > expected
    elif op == "<": passed = value < expected
    elif op == "==": passed = value == expected
    else: raise ValueError(f"Unsupported operator: {op}")
    return "PASS" if passed else "FAIL"

def patient_screening_agent(features, protocol=None):
    """Applies explicit protocol rules; does not ask an LLM to decide eligibility."""
    protocol = protocol or protocol_agent()
    rows = []
    for _, p in features.iterrows():
        row = {
            "PATIENT": p["PATIENT"], "AGE": p["AGE"],
            "TYPE2_DIABETES": p["TYPE2_DIABETES"],
            "HBA1C": p["HBA1C"],
            "SEVERE_RENAL_IMPAIRMENT": p["SEVERE_RENAL_IMPAIRMENT"]
        }
        # Map protocol field names to feature names.
        row["age"] = row["AGE"]
        row["type2_diabetes"] = row["TYPE2_DIABETES"]
        row["hba1c"] = row["HBA1C"]
        row["severe_renal_impairment"] = row["SEVERE_RENAL_IMPAIRMENT"]
        results = {}
        for c in protocol["inclusion_criteria"]:
            results[c["id"]] = _criterion_result(row, c)
        for c in protocol["exclusion_criteria"]:
            # An exclusion rule passing means the exclusion is present.
            results[c["id"]] = _criterion_result(row, c)
        inclusion = [results[c["id"]] for c in protocol["inclusion_criteria"]]
        exclusions = [results[c["id"]] for c in protocol["exclusion_criteria"]]
        if "FAIL" in inclusion or "PASS" in exclusions:
            status = "Not matched"
        elif "UNKNOWN" in inclusion or "UNKNOWN" in exclusions:
            status = "Needs review"
        else:
            status = "Potentially eligible"
        reasons = []
        for c in protocol["inclusion_criteria"]:
            reasons.append(f'{c["id"]}: {c["description"]} — {results[c["id"]]}')
        for c in protocol["exclusion_criteria"]:
            state = results[c["id"]]
            reasons.append(f'{c["id"]}: {c["description"]} — ' +
                           ("EXCLUSION PRESENT" if state == "PASS" else
                            "No exclusion flag recorded" if state == "FAIL" else "UNKNOWN"))
        rows.append({**row, **results, "SCREENING_STATUS": status,
                     "EXPLANATION": " | ".join(reasons)})
    return pd.DataFrame(rows)

def evidence_explanation_agent(screened_row):
    """Produces a transparent, template-based explanation from deterministic rule results."""
    status = screened_row["SCREENING_STATUS"]
    if status == "Potentially eligible":
        intro = "All encoded demonstration rules passed and no encoded exclusion flag was found."
    elif status == "Needs review":
        intro = "One or more required data points are missing or unknown; human review is required."
    else:
        intro = "At least one encoded inclusion rule failed or an encoded exclusion flag was found."
    return intro + " " + screened_row["EXPLANATION"]
