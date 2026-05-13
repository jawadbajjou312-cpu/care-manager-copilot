"""
Care Manager Co-Pilot — Recommendation engine.

Two layers:

  1. RULES (deterministic).
     Each rule pattern-matches a patient profile and produces a structured
     "trigger" with a clinical recommendation. Rules ensure clinical
     consistency: same patient profile always produces the same action.

  2. NARRATIVE (LLM-personalized).
     Given a patient profile + risk score + SHAP top factors + triggered
     rules, the LLM produces:
        - a 2-3 sentence "why flagged" narrative
        - a 4-6 sentence personalized outreach script
     The LLM never fabricates clinical recommendations; it only translates
     the deterministic rule output into natural language.

Public API:
    triggered_recommendations(patient_row) -> list[dict]
    narrate_patient(patient_row, top_factors, triggers) -> dict
        Requires ANTHROPIC_API_KEY in env.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable


# ---------------------------------------------------------------------------
# RULE LIBRARY
# Each rule:
#   - name: short identifier
#   - urgency: "24h" / "7d" / "30d" / "90d"
#   - persona: who's the doer ("care_manager", "pcp", "pharmacist",
#              "social_work", "specialty")
#   - condition: function(patient_dict) -> bool
#   - recommendation: short imperative action text
#   - rationale: 1-sentence clinical justification
# ---------------------------------------------------------------------------
@dataclass
class Rule:
    name: str
    urgency: str
    persona: str
    condition: Callable[[dict], bool]
    recommendation: str
    rationale: str


def _get(p: dict, k: str, default=0):
    """Tolerant getter — works on dict or pd.Series rows."""
    v = p.get(k, default) if hasattr(p, "get") else getattr(p, k, default)
    if v is None:
        return default
    return v


RULES: list[Rule] = [
    # --- High-acuity / immediate ----------------------------------------
    Rule(
        name="recent_admit_followup",
        urgency="24h",
        persona="care_manager",
        condition=lambda p: _get(p, "ip_admits_12mo") > 0
                            and _get(p, "days_since_acute", 999) < 30,
        recommendation="Post-discharge transitional outreach call within 24-48 hours: "
                       "med rec, symptom check, confirm follow-up appointment scheduled.",
        rationale="Recent inpatient stay within last 30 days; 30-day readmission risk window.",
    ),
    Rule(
        name="recurrent_ed",
        urgency="7d",
        persona="care_manager",
        condition=lambda p: _get(p, "ed_visits_12mo") >= 2,
        recommendation="ED-diversion outreach: review precipitating triggers, schedule "
                       "PCP or telehealth visit, share after-hours nurse-line resources.",
        rationale="≥2 ED visits in the past 12 months — pattern suggests gaps in "
                  "ambulatory access or symptom self-management.",
    ),

    # --- Diabetes-centered ----------------------------------------------
    Rule(
        name="diabetes_overdue_pcp",
        urgency="30d",
        persona="care_manager",
        condition=lambda p: (_get(p, "has_diabetes") == 1
                              and _get(p, "days_since_pcp", 999) > 180),
        recommendation="Schedule comprehensive diabetes PCP visit: HbA1c, lipid panel, "
                       "foot exam, eye exam referral if overdue.",
        rationale="Active diabetes with no PCP visit in 6+ months — at risk for "
                  "uncontrolled HbA1c and missed preventive care.",
    ),
    Rule(
        name="diabetes_plus_ckd",
        urgency="30d",
        persona="pcp",
        condition=lambda p: (_get(p, "has_diabetes") == 1
                              and _get(p, "has_ckd") == 1),
        recommendation="Diabetic kidney disease management: eGFR + urine albumin/creatinine "
                       "ratio; review ACEI/ARB and SGLT2 inhibitor therapy.",
        rationale="Diabetes + CKD — strong evidence for renoprotective therapy "
                  "(KDIGO 2022 / ADA Standards of Care).",
    ),

    # --- CHF -------------------------------------------------------------
    Rule(
        name="chf_with_recent_acute",
        urgency="7d",
        persona="care_manager",
        condition=lambda p: (_get(p, "has_heart_failure") == 1
                              and (_get(p, "ip_admits_12mo") > 0
                                   or _get(p, "ed_visits_12mo") > 0)),
        recommendation="CHF post-acute outreach: daily weight check, fluid intake review, "
                       "diuretic adherence; consider telehealth follow-up.",
        rationale="Heart failure with recent acute event — high 30-day readmit risk; "
                  "structured outreach reduces it (GUIDED-HF, BEAT-HF).",
    ),

    # --- COPD / Asthma --------------------------------------------------
    Rule(
        name="copd_recurrent",
        urgency="7d",
        persona="care_manager",
        condition=lambda p: (_get(p, "has_copd") == 1
                              and (_get(p, "ed_visits_12mo") >= 1
                                   or _get(p, "ip_admits_12mo") >= 1)),
        recommendation="COPD exacerbation review: inhaler technique, action plan, "
                       "smoking cessation referral, consider pulm rehab referral.",
        rationale="COPD with recent ED/admit — step-up therapy and pulmonary rehab "
                  "reduce future exacerbations.",
    ),

    # --- Anticoagulation safety ------------------------------------------
    Rule(
        name="afib_recent_acute",
        urgency="30d",
        persona="pharmacist",
        condition=lambda p: (_get(p, "has_atrial_fib") == 1
                              and (_get(p, "ip_admits_12mo") > 0
                                   or _get(p, "ed_visits_12mo") > 0)),
        recommendation="Anticoagulation review: confirm DOAC dosing for renal function; "
                       "screen for bleeding events at the recent encounter.",
        rationale="Atrial fibrillation + recent acute event — high risk of either "
                  "thrombosis or bleeding-related complications.",
    ),

    # --- Polypharmacy ----------------------------------------------------
    Rule(
        name="polypharmacy_elderly",
        urgency="30d",
        persona="pharmacist",
        condition=lambda p: (_get(p, "age") >= 75
                              and _get(p, "active_med_count") >= 10),
        recommendation="Comprehensive medication review: Beers Criteria for potentially "
                       "inappropriate medications, deprescribing opportunities.",
        rationale="Age 75+ with 10+ active medications — Beers Criteria warns of "
                  "high anticholinergic and fall-risk burden.",
    ),

    # --- Access / prevention --------------------------------------------
    Rule(
        name="chronic_no_pcp",
        urgency="30d",
        persona="care_manager",
        condition=lambda p: (_get(p, "chronic_count") >= 3
                              and _get(p, "days_since_pcp", 999) > 180),
        recommendation="Re-engagement outreach: warm call to re-establish PCP rhythm, "
                       "schedule longer-visit appointment for chronic care.",
        rationale="Multiple chronic conditions but no PCP visit in 6+ months — "
                  "highest-leverage intervention is restoring the primary-care relationship.",
    ),
    Rule(
        name="missing_wellness",
        urgency="90d",
        persona="care_manager",
        condition=lambda p: (_get(p, "age") >= 50
                              and _get(p, "wellness_12mo") == 0),
        recommendation="Schedule Annual Wellness Visit (AWV) — opportunity for risk "
                       "stratification, advance care planning, preventive screening.",
        rationale="Age 50+ with no AWV in past year — captures HCC accuracy and quality "
                  "measure compliance.",
    ),

    # --- Behavioral health integration ----------------------------------
    Rule(
        name="bh_plus_chronic",
        urgency="30d",
        persona="care_manager",
        condition=lambda p: ((_get(p, "has_depression") == 1
                               or _get(p, "has_anxiety") == 1)
                              and _get(p, "chronic_count") >= 3),
        recommendation="Behavioral-medical integration: screen PHQ-9 / GAD-7, "
                       "consider collaborative-care referral, address medical-BH interactions.",
        rationale="Comorbid behavioral health + medical conditions — integrated care "
                  "improves adherence and reduces total cost.",
    ),

    # --- Cancer history --------------------------------------------------
    Rule(
        name="cancer_surveillance",
        urgency="90d",
        persona="specialty",
        condition=lambda p: _get(p, "has_cancer") == 1,
        recommendation="Confirm oncology surveillance plan is current; coordinate "
                       "imaging or lab follow-up.",
        rationale="Active cancer history requires coordinated surveillance to detect "
                  "recurrence or secondary malignancy.",
    ),

    # --- Risk-decile catch-all ------------------------------------------
    Rule(
        name="top_decile_general",
        urgency="7d",
        persona="care_manager",
        condition=lambda p: (_get(p, "risk_decile") == 10
                              and _get(p, "chronic_count") >= 2),
        recommendation="Top-decile composite risk: schedule a 20-minute case-management "
                       "outreach call this week to triage acute needs and reinforce care plan.",
        rationale="Patient is in the top 10% predicted-risk band — high expected "
                  "value of proactive engagement.",
    ),
]


def triggered_recommendations(patient: dict) -> list[dict]:
    """Run all rules against a patient profile; return triggered ones."""
    out = []
    for rule in RULES:
        try:
            if rule.condition(patient):
                out.append({
                    "name": rule.name,
                    "urgency": rule.urgency,
                    "persona": rule.persona,
                    "recommendation": rule.recommendation,
                    "rationale": rule.rationale,
                })
        except Exception:
            # Defensive — never fail on a malformed feature
            continue
    return out


# ---------------------------------------------------------------------------
# LLM NARRATIVE / SCRIPT
# ---------------------------------------------------------------------------
SYSTEM_NARRATE = """You are a clinical narrative generator for a panel-risk
triage tool used by care managers and population-health analysts.

You will be given:
  - A patient's redacted profile (synthetic data — Synthea generator)
  - The model's predicted 90-day risk score and the top contributing features
  - A list of clinically-validated recommendations that the rule engine
    has already produced

Your job:
  1. WHY flagged — Write 2-3 plain-English sentences explaining why this
     patient surfaced this week. Reference the model's top factors AND
     the active rules. Do not invent clinical details that aren't in the
     profile.
  2. ACTIONS — Restate the rule-engine recommendations in priority order.
     Do not invent new clinical recommendations — you may only rephrase
     what the rules produced.
  3. OUTREACH SCRIPT — Write a 4-6 sentence warm, professional outreach
     opener that a care manager could read or adapt. First person, second
     person ("Hi [name], I'm calling from the care team..."). Reference
     the patient's specific clinical situation. Do not promise outcomes;
     do not give medical advice; do not name medications or doses unless
     they are in the recommendation text.

Output ONLY JSON with keys: why_flagged, actions, outreach_script.

Never name any specific company, vendor, or product unless the user
already named it. Use generic terms like "the care team" or "your practice."
"""

SYSTEM_NL_COHORT = """You are a clinical analytics query translator. The
user will ask, in natural language, for a cohort of patients from a panel.
You will be given the list of available columns and their meaning.

Your job: produce a pandas .query() expression that filters the patient
DataFrame. The DataFrame is named 'df'.

Rules:
  - Use only columns in the AVAILABLE_COLUMNS list.
  - Return ONLY the query string, no markdown, no explanation.
  - For boolean columns prefixed with 'has_', use == 1 or == 0.
  - Common ranges: risk_any_90d > 0.2 (high risk), days_since_pcp > 180
    (overdue), ip_admits_12mo > 0 (recent admit).
  - If the user mentions a condition not in the AVAILABLE_COLUMNS list,
    return the special string 'UNSUPPORTED: <reason>'.
"""


def _client():
    import anthropic
    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def narrate_patient(patient: dict, top_factors: list[dict],
                     triggers: list[dict], model: str | None = None) -> dict:
    """Generate narrative + outreach script for one patient."""
    user = json.dumps({
        "patient_profile": {
            k: patient.get(k) for k in (
                "full_name", "age", "sex", "city", "state",
                "chronic_count", "ip_admits_12mo", "ed_visits_12mo",
                "wellness_12mo", "days_since_pcp", "days_since_acute",
                "active_med_count", "risk_any_90d", "risk_decile",
                "has_diabetes", "has_hypertension", "has_heart_failure",
                "has_copd", "has_ckd", "has_atrial_fib", "has_stroke",
                "has_coronary_disease", "has_dementia", "has_obesity",
                "has_depression", "has_anxiety", "has_cancer",
            ) if k in patient
        },
        "top_model_factors": top_factors,
        "triggered_rules": triggers,
    }, default=str)

    msg = _client().messages.create(
        model=model or os.environ.get("CMC_MODEL", "claude-sonnet-4-6"),
        max_tokens=900,
        system=SYSTEM_NARRATE,
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(b.text for b in msg.content if hasattr(b, "text")).strip()

    # Try to parse JSON — the model is instructed to return JSON only,
    # but be tolerant of trailing prose / markdown fences.
    try:
        # Strip markdown fences if present
        if text.startswith("```"):
            text = text.strip("`").lstrip("json").strip()
        return json.loads(text)
    except json.JSONDecodeError:
        return {"why_flagged": text, "actions": [], "outreach_script": ""}


def nl_to_query(query_text: str, available_columns: list[str],
                 model: str | None = None) -> str:
    """Translate a natural-language cohort request to a pandas query."""
    user = json.dumps({
        "available_columns": available_columns,
        "user_query": query_text,
    })
    msg = _client().messages.create(
        model=model or os.environ.get("CMC_MODEL", "claude-sonnet-4-6"),
        max_tokens=300,
        system=SYSTEM_NL_COHORT,
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(b.text for b in msg.content if hasattr(b, "text")).strip()
    # Strip code fences if present
    if text.startswith("```"):
        text = text.strip("`").lstrip("python").lstrip("pandas").strip()
    return text


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd
    from pathlib import Path
    BUILD = Path(__file__).parent.parent / "data" / "build"
    df = pd.read_csv(BUILD / "patients_with_risk.csv")

    # Take the top-risk patient
    top = df.sort_values("risk_any_90d", ascending=False).iloc[0]
    pdict = top.to_dict()
    triggers = triggered_recommendations(pdict)
    print(f"Patient: {pdict['full_name']} (age {pdict['age']}, "
          f"risk {pdict['risk_any_90d']:.2f})")
    print(f"Chronic conditions: {pdict['chronic_count']}; "
          f"IP/12mo: {pdict['ip_admits_12mo']}; ED/12mo: {pdict['ed_visits_12mo']}")
    print(f"Days since PCP: {pdict['days_since_pcp']:.0f}")
    print()
    print(f"Triggered rules ({len(triggers)}):")
    for t in triggers:
        print(f"  [{t['urgency']:>3}] {t['name']:25} ({t['persona']:14}) — {t['recommendation']}")

    if os.environ.get("ANTHROPIC_API_KEY"):
        print()
        print("=== LLM narrative ===")
        top_factors = json.loads(pdict.get("top_risk_factors_json", "[]"))
        result = narrate_patient(pdict, top_factors, triggers)
        print(json.dumps(result, indent=2))
    else:
        print()
        print("(Set ANTHROPIC_API_KEY to test the LLM narrative layer.)")
