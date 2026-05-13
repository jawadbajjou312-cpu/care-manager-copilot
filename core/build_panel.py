"""
Care Manager Co-Pilot — Panel construction.

Takes the raw Synthea CSV dump in data/raw/csv/ and produces a clean
per-patient feature table for the panel-risk-triage tool.

Output:
  data/build/patients_master.csv   one row per active patient with:
    - demographics (age, sex, race, geo)
    - chronic condition flags (active as of FREEZE_DATE)
    - prior 12-month utilization (admits, ED, OP, wellness, urgent care)
    - medication count
    - PCP attribution
    - last contact dates (acute, primary care)
    - 90-day forward outcomes (admit_90d, ed_90d) — the prediction targets

  data/build/conditions_long.csv    patient × condition long-form for filters
  data/build/encounters_long.csv    patient × encounter for drill-down
  data/build/providers.csv          provider directory

Design choice — point-in-time freezing:
  FREEZE_DATE simulates "today." Features use the trailing 12 months
  ending on FREEZE_DATE; outcomes use the following 90 days. The model
  trains as if it's predicting forward from FREEZE_DATE.

Picking FREEZE_DATE = 2021-07-01 gives:
  - 12-month lookback: 2020-07-01 to 2021-07-01
  - 90-day forward:    2021-07-01 to 2021-09-29
  - Synthea data ends 2021-11-19 — full forward window available.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
PROJECT = HERE.parent
RAW = PROJECT / "data" / "raw" / "csv"
BUILD = PROJECT / "data" / "build"
BUILD.mkdir(parents=True, exist_ok=True)

FREEZE_DATE = pd.Timestamp("2021-07-01", tz="UTC")
LOOKBACK_DAYS = 365
FORWARD_DAYS = 90

LOOKBACK_START = FREEZE_DATE - pd.Timedelta(days=LOOKBACK_DAYS)
FORWARD_END = FREEZE_DATE + pd.Timedelta(days=FORWARD_DAYS)


# ---------------------------------------------------------------------------
# Chronic condition mapping — keyed on substring matches against Synthea's
# DESCRIPTION text. Each maps a clean flag name to the strings we accept.
# ---------------------------------------------------------------------------
CHRONIC_CONDITIONS = {
    "diabetes":         ["diabetes"],
    "prediabetes":      ["prediabetes"],
    "hypertension":     ["hypertension"],
    "hyperlipidemia":   ["hyperlipidemia"],
    "heart_failure":    ["heart failure"],
    "coronary_disease": ["coronary heart disease"],
    "atrial_fib":       ["atrial fibrillation"],
    "stroke":           ["stroke"],
    "copd":             ["copd"],
    "asthma":           ["asthma"],
    "ckd":              ["chronic kidney"],
    "esrd":             ["end stage renal", "esrd"],
    "anemia":           ["anemia"],
    "depression":       ["depression"],
    "anxiety":          ["anxiety"],
    "obesity":          ["obesity"],
    "osteoporosis":     ["osteoporosis"],
    "osteoarthritis":   ["osteoarthritis"],
    "cancer":           ["cancer", "carcinoma in situ", "malignant neoplasm"],
    "dementia":         ["dementia", "alzheimer"],
    "covid_history":    ["covid-19"],
}


def load_synthea():
    print("Loading Synthea CSVs...")
    pat = pd.read_csv(RAW / "patients.csv", parse_dates=["BIRTHDATE", "DEATHDATE"])
    enc = pd.read_csv(RAW / "encounters.csv",
                       parse_dates=["START", "STOP"], low_memory=False)
    cond = pd.read_csv(RAW / "conditions.csv",
                        parse_dates=["START", "STOP"], low_memory=False)
    med = pd.read_csv(RAW / "medications.csv",
                       parse_dates=["START", "STOP"], low_memory=False)
    prov = pd.read_csv(RAW / "providers.csv", low_memory=False)
    print(f"  Patients: {len(pat):,}  Encounters: {len(enc):,}  "
          f"Conditions: {len(cond):,}  Meds: {len(med):,}  Providers: {len(prov):,}")
    return pat, enc, cond, med, prov


def build_patient_base(pat: pd.DataFrame) -> pd.DataFrame:
    """Filter to alive adults at FREEZE_DATE; compute age, geo."""
    pat = pat.copy()
    # Convert dates to UTC for consistent comparison with FREEZE_DATE
    pat["BIRTHDATE"] = pd.to_datetime(pat["BIRTHDATE"], utc=True)
    pat["DEATHDATE"] = pd.to_datetime(pat["DEATHDATE"], utc=True, errors="coerce")

    # Alive at FREEZE_DATE
    alive = pat[pat["DEATHDATE"].isna() | (pat["DEATHDATE"] > FREEZE_DATE)].copy()
    alive["age"] = ((FREEZE_DATE - alive["BIRTHDATE"]).dt.days / 365.25).astype(int)
    # Adult panel — exclude pediatric for the care manager use case
    adult = alive[alive["age"] >= 18].copy()
    print(f"  Filtered to {len(adult):,} alive adults (>=18) at {FREEZE_DATE.date()}")

    # Build a clean display name and slim profile
    adult["patient_id"] = adult["Id"]
    adult["full_name"] = adult["FIRST"].fillna("") + " " + adult["LAST"].fillna("")
    adult["full_name"] = adult["full_name"].str.replace(r"\d+", "", regex=True).str.strip()
    adult = adult.rename(columns={
        "GENDER": "sex", "RACE": "race", "ETHNICITY": "ethnicity",
        "MARITAL": "marital", "CITY": "city", "STATE": "state", "ZIP": "zip",
        "HEALTHCARE_EXPENSES": "lifetime_expenses",
        "HEALTHCARE_COVERAGE": "lifetime_coverage",
    })
    keep = ["patient_id", "full_name", "age", "sex", "race", "ethnicity",
            "marital", "city", "state", "zip",
            "lifetime_expenses", "lifetime_coverage", "BIRTHDATE"]
    return adult[keep]


def add_chronic_conditions(panel: pd.DataFrame, cond: pd.DataFrame) -> pd.DataFrame:
    """One column per chronic condition — 1 if active at FREEZE_DATE."""
    print("  Mapping chronic conditions...")
    cond = cond.copy()
    cond["START"] = pd.to_datetime(cond["START"], utc=True)
    cond["STOP"] = pd.to_datetime(cond["STOP"], utc=True, errors="coerce")
    # Active = started before FREEZE_DATE and (not stopped OR stopped after FREEZE_DATE)
    active = cond[
        (cond["START"] <= FREEZE_DATE)
        & (cond["STOP"].isna() | (cond["STOP"] > FREEZE_DATE))
    ].copy()
    active["desc_l"] = active["DESCRIPTION"].str.lower().fillna("")

    flags = pd.DataFrame({"patient_id": panel["patient_id"]})
    for flag_name, substrings in CHRONIC_CONDITIONS.items():
        mask = pd.Series(False, index=active.index)
        for s in substrings:
            mask = mask | active["desc_l"].str.contains(s, na=False)
        patients_with = active.loc[mask, "PATIENT"].unique()
        flags[f"has_{flag_name}"] = flags["patient_id"].isin(patients_with).astype(int)

    flags["chronic_count"] = flags.filter(like="has_").sum(axis=1)
    return panel.merge(flags, on="patient_id", how="left")


def add_utilization_features(panel: pd.DataFrame, enc: pd.DataFrame) -> pd.DataFrame:
    """Trailing-12-month encounter counts by class."""
    print("  Computing 12-month utilization features...")
    enc = enc.copy()
    enc["START"] = pd.to_datetime(enc["START"], utc=True)

    window = enc[(enc["START"] >= LOOKBACK_START) & (enc["START"] < FREEZE_DATE)]

    # Per-patient counts by encounter class
    counts = (window.groupby(["PATIENT", "ENCOUNTERCLASS"])
                    .size().unstack(fill_value=0).reset_index())
    rename = {
        "PATIENT": "patient_id",
        "inpatient": "ip_admits_12mo",
        "emergency": "ed_visits_12mo",
        "ambulatory": "ambulatory_12mo",
        "outpatient": "outpatient_12mo",
        "wellness": "wellness_12mo",
        "urgentcare": "urgent_12mo",
    }
    counts = counts.rename(columns=rename)
    for col in ["ip_admits_12mo", "ed_visits_12mo", "ambulatory_12mo",
                "outpatient_12mo", "wellness_12mo", "urgent_12mo"]:
        if col not in counts.columns:
            counts[col] = 0

    # Days since last acute event — strictly before FREEZE_DATE to avoid leakage
    acute = enc[
        (enc["ENCOUNTERCLASS"].isin(["inpatient", "emergency", "urgentcare"]))
        & (enc["START"] < FREEZE_DATE)
    ]
    last_acute = acute.groupby("PATIENT")["START"].max().reset_index()
    last_acute.columns = ["patient_id", "last_acute_date"]
    last_acute["days_since_acute"] = (
        (FREEZE_DATE - last_acute["last_acute_date"]).dt.days
    )

    # Days since last PCP / wellness visit — strictly before FREEZE_DATE
    pcp_classes = ["ambulatory", "wellness"]
    pcp = enc[
        (enc["ENCOUNTERCLASS"].isin(pcp_classes))
        & (enc["START"] < FREEZE_DATE)
    ]
    last_pcp = pcp.groupby("PATIENT")["START"].max().reset_index()
    last_pcp.columns = ["patient_id", "last_pcp_date"]
    last_pcp["days_since_pcp"] = (
        (FREEZE_DATE - last_pcp["last_pcp_date"]).dt.days
    )

    panel = panel.merge(counts, on="patient_id", how="left")
    panel = panel.merge(last_acute[["patient_id", "days_since_acute"]],
                        on="patient_id", how="left")
    panel = panel.merge(last_pcp[["patient_id", "days_since_pcp"]],
                        on="patient_id", how="left")

    # Fill — patients with zero history haven't had visits, so leave as NaN
    # but for utilization counts fill with 0
    for col in ["ip_admits_12mo", "ed_visits_12mo", "ambulatory_12mo",
                "outpatient_12mo", "wellness_12mo", "urgent_12mo"]:
        panel[col] = panel[col].fillna(0).astype(int)
    return panel


def add_medication_features(panel: pd.DataFrame, med: pd.DataFrame) -> pd.DataFrame:
    """Active medication count at FREEZE_DATE."""
    print("  Computing active medication count...")
    med = med.copy()
    med["START"] = pd.to_datetime(med["START"], utc=True)
    med["STOP"] = pd.to_datetime(med["STOP"], utc=True, errors="coerce")
    active_med = med[(med["START"] <= FREEZE_DATE)
                     & (med["STOP"].isna() | (med["STOP"] > FREEZE_DATE))]
    counts = active_med.groupby("PATIENT").size().reset_index(name="active_med_count")
    counts.columns = ["patient_id", "active_med_count"]
    panel = panel.merge(counts, on="patient_id", how="left")
    panel["active_med_count"] = panel["active_med_count"].fillna(0).astype(int)
    return panel


def add_pcp_attribution(panel: pd.DataFrame, enc: pd.DataFrame,
                         prov: pd.DataFrame) -> pd.DataFrame:
    """Attribute each patient to their most-frequent PCP in the lookback year."""
    print("  Attributing PCPs...")
    enc = enc.copy()
    enc["START"] = pd.to_datetime(enc["START"], utc=True)
    pcp_classes = ["ambulatory", "wellness"]
    window = enc[(enc["START"] >= LOOKBACK_START) & (enc["START"] < FREEZE_DATE)
                  & (enc["ENCOUNTERCLASS"].isin(pcp_classes))]
    # Most-frequent provider per patient
    top_prov = (window.groupby(["PATIENT", "PROVIDER"])
                       .size().reset_index(name="visits")
                       .sort_values(["PATIENT", "visits"], ascending=[True, False])
                       .drop_duplicates("PATIENT", keep="first"))
    top_prov.columns = ["patient_id", "pcp_id", "pcp_visits"]
    panel = panel.merge(top_prov[["patient_id", "pcp_id", "pcp_visits"]],
                        on="patient_id", how="left")

    # Add PCP names from provider directory
    prov_slim = prov.rename(columns={"Id": "pcp_id"})[["pcp_id", "NAME"]]
    prov_slim.columns = ["pcp_id", "pcp_name"]
    panel = panel.merge(prov_slim, on="pcp_id", how="left")
    return panel


def add_forward_outcomes(panel: pd.DataFrame, enc: pd.DataFrame) -> pd.DataFrame:
    """The 90-day forward outcome — what the risk model is predicting."""
    print("  Computing 90-day forward outcomes (training labels)...")
    enc = enc.copy()
    enc["START"] = pd.to_datetime(enc["START"], utc=True)
    forward = enc[(enc["START"] >= FREEZE_DATE) & (enc["START"] < FORWARD_END)]

    ip = forward[forward["ENCOUNTERCLASS"] == "inpatient"].groupby("PATIENT").size()
    ed = forward[forward["ENCOUNTERCLASS"] == "emergency"].groupby("PATIENT").size()

    panel["outcome_admit_90d"] = panel["patient_id"].map(ip).fillna(0).astype(int)
    panel["outcome_ed_90d"] = panel["patient_id"].map(ed).fillna(0).astype(int)
    panel["had_admit_90d"] = (panel["outcome_admit_90d"] > 0).astype(int)
    panel["had_ed_90d"] = (panel["outcome_ed_90d"] > 0).astype(int)
    panel["had_any_acute_90d"] = (
        (panel["outcome_admit_90d"] + panel["outcome_ed_90d"]) > 0
    ).astype(int)
    return panel


def main():
    pat, enc, cond, med, prov = load_synthea()

    panel = build_patient_base(pat)
    panel = add_chronic_conditions(panel, cond)
    panel = add_utilization_features(panel, enc)
    panel = add_medication_features(panel, med)
    panel = add_pcp_attribution(panel, enc, prov)
    panel = add_forward_outcomes(panel, enc)

    # Sort by chronic count descending so the demo shows interesting patients first
    panel = panel.sort_values("chronic_count", ascending=False).reset_index(drop=True)

    # Save outputs
    panel.to_csv(BUILD / "patients_master.csv", index=False)

    # Also save a long-form conditions table for the UI (for filter / drill-down)
    cond_long = cond.copy()
    cond_long["START"] = pd.to_datetime(cond_long["START"], utc=True)
    cond_long["STOP"] = pd.to_datetime(cond_long["STOP"], utc=True, errors="coerce")
    cond_long = cond_long[
        (cond_long["START"] <= FREEZE_DATE)
        & (cond_long["STOP"].isna() | (cond_long["STOP"] > FREEZE_DATE))
    ][["PATIENT", "DESCRIPTION", "START"]]
    cond_long.columns = ["patient_id", "condition", "onset_date"]
    cond_long.to_csv(BUILD / "conditions_long.csv", index=False)

    # Encounters in past 24 months for drill-downs
    enc["START"] = pd.to_datetime(enc["START"], utc=True)
    enc_recent = enc[enc["START"] >= FREEZE_DATE - pd.Timedelta(days=730)][
        ["PATIENT", "START", "ENCOUNTERCLASS", "DESCRIPTION"]
    ].rename(columns={"PATIENT": "patient_id", "START": "encounter_date",
                      "ENCOUNTERCLASS": "encounter_class", "DESCRIPTION": "description"})
    enc_recent.to_csv(BUILD / "encounters_long.csv", index=False)

    # Provider directory
    prov_out = prov.rename(columns={"Id": "pcp_id", "NAME": "pcp_name"})[
        ["pcp_id", "pcp_name", "SPECIALITY", "ORGANIZATION", "STATE", "CITY", "ZIP"]
    ].rename(columns={"SPECIALITY": "specialty", "ORGANIZATION": "organization_id",
                       "STATE": "state", "CITY": "city", "ZIP": "zip"})
    prov_out.to_csv(BUILD / "providers.csv", index=False)

    # Metadata
    meta = {
        "freeze_date": str(FREEZE_DATE.date()),
        "lookback_days": LOOKBACK_DAYS,
        "forward_days": FORWARD_DAYS,
        "n_patients": len(panel),
        "n_with_admit_90d": int(panel["had_admit_90d"].sum()),
        "n_with_ed_90d": int(panel["had_ed_90d"].sum()),
        "n_with_any_acute_90d": int(panel["had_any_acute_90d"].sum()),
        "feature_cols": [c for c in panel.columns if c.startswith(("has_", "ip_", "ed_", "ambulatory_", "outpatient_", "wellness_", "urgent_", "days_", "active_med", "chronic_count"))],
    }
    with open(BUILD / "panel_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print()
    print("=" * 65)
    print(f"patients_master.csv:  {len(panel):,} rows, {len(panel.columns)} cols")
    print(f"conditions_long.csv:  {len(cond_long):,} rows")
    print(f"encounters_long.csv:  {len(enc_recent):,} rows")
    print(f"providers.csv:        {len(prov_out):,} rows")
    print()
    print(f"Forward outcomes (the prediction targets):")
    print(f"  Had admission in 90d:  {meta['n_with_admit_90d']:>4} "
          f"({meta['n_with_admit_90d']/len(panel)*100:.1f}%)")
    print(f"  Had ED visit in 90d:   {meta['n_with_ed_90d']:>4} "
          f"({meta['n_with_ed_90d']/len(panel)*100:.1f}%)")
    print(f"  Any acute event:       {meta['n_with_any_acute_90d']:>4} "
          f"({meta['n_with_any_acute_90d']/len(panel)*100:.1f}%)")
    print()
    print("Top patients by chronic count (preview):")
    print(panel[["full_name", "age", "sex", "chronic_count",
                 "ip_admits_12mo", "ed_visits_12mo", "days_since_pcp",
                 "active_med_count", "had_admit_90d", "had_ed_90d"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
