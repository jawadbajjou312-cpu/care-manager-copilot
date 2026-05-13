"""
Care Manager Co-Pilot — multi-persona Streamlit app.

Three role-based views over a single underlying panel:
  - Care Manager: worklist of top-risk patients with per-patient action
    cards (narrative + recommended actions + outreach script)
  - Analyst: natural-language cohort builder + drill-down
  - Ops Lead: provider-level panel performance

Run:
    streamlit run app.py

Required env (or .streamlit/secrets.toml):
    ANTHROPIC_API_KEY = "sk-ant-..."
    APP_PASSWORD       = "..."    # optional password gate
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ---- Path setup --------------------------------------------------------
# Support both layouts:
#   - dev:    app.py lives in <project>/app/, core/ and data/ are at <project>/
#   - deploy: app.py lives at <repo-root>/, core/ and data/ are siblings
HERE = Path(__file__).resolve().parent
if (HERE / "core" / "recommendations.py").exists():
    # Deploy layout — core/ and data/ are siblings of app.py
    CORE = HERE / "core"
    BUILD = HERE / "data" / "build"
else:
    # Dev layout — go up one level
    CORE = HERE.parent / "core"
    BUILD = HERE.parent / "data" / "build"
sys.path.insert(0, str(CORE))

# ---- Secrets ----------------------------------------------------------
try:
    _secrets = dict(st.secrets)
except Exception:
    _secrets = {}
for k in ("ANTHROPIC_API_KEY", "APP_PASSWORD", "CMC_MODEL"):
    if k in _secrets and not os.environ.get(k):
        os.environ[k] = _secrets[k]

# ---- Import core modules using importlib (Streamlit-safe) ----
import importlib.util

def _load(name: str):
    path = CORE / f"{name}.py"
    if not path.exists():
        st.error(f"Could not find {path}.")
        st.stop()
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

rec = _load("recommendations")


# ---- Page setup --------------------------------------------------------
st.set_page_config(
    page_title="Care Manager Co-Pilot",
    page_icon="🩺",
    layout="wide",
)

st.markdown("""
<style>
    .big-num    { font-size: 2.4rem; font-weight: 800; line-height: 1.0; }
    .label      { font-size: 0.74rem; color: #64748b; text-transform: uppercase;
                  letter-spacing: 0.06em; font-weight: 600; }
    .pill       { display: inline-block; padding: 2px 10px; border-radius: 999px;
                  font-size: 0.74rem; font-weight: 600; }
    .pill-red    { background: #fee2e2; color: #991b1b; }
    .pill-amber  { background: #fef3c7; color: #92400e; }
    .pill-green  { background: #d1fae5; color: #065f46; }
    .pill-blue   { background: #dbeafe; color: #1e40af; }
    .pill-violet { background: #ede9fe; color: #6d28d9; }
    .pill-gray   { background: #e5e7eb; color: #374151; }
    .card        { background: white; border: 1px solid #e2e8f0;
                   border-radius: 12px; padding: 18px 20px; margin: 12px 0;
                   box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
    .patient-name { font-size: 1.15rem; font-weight: 700; color: #0f172a; }
    .meta-small  { color: #64748b; font-size: 0.84rem; }
    .footer-source { color: #94a3b8; font-size: 0.74rem; padding-top: 8px;
                     border-top: 1px solid #e2e8f0; margin-top: 24px; }
</style>
""", unsafe_allow_html=True)


# ---- Password gate -----------------------------------------------------
if os.environ.get("APP_PASSWORD"):
    if not st.session_state.get("_authed"):
        st.title("Care Manager Co-Pilot")
        st.write("Enter the access passphrase to continue.")
        with st.form("login"):
            pw = st.text_input("Passphrase", type="password")
            ok = st.form_submit_button("Enter")
        if ok:
            if pw == os.environ["APP_PASSWORD"]:
                st.session_state["_authed"] = True
                st.rerun()
            else:
                st.error("Incorrect passphrase.")
        st.stop()


# ---- Data loading ------------------------------------------------------
@st.cache_data
def load_panel():
    df = pd.read_csv(BUILD / "patients_with_risk.csv")
    # parse top_risk_factors_json
    df["top_factors"] = df["top_risk_factors_json"].apply(
        lambda s: json.loads(s) if isinstance(s, str) else []
    )
    return df

@st.cache_data
def load_metrics():
    with open(BUILD / "model_metrics.json") as f:
        return json.load(f)

@st.cache_data
def load_conditions():
    return pd.read_csv(BUILD / "conditions_long.csv")

@st.cache_data
def load_encounters():
    return pd.read_csv(BUILD / "encounters_long.csv", parse_dates=["encounter_date"])

panel = load_panel()
metrics = load_metrics()
conditions = load_conditions()
encounters = load_encounters()


# ---- Session state for outreach tracking -------------------------------
if "outreached" not in st.session_state:
    st.session_state["outreached"] = set()


# ---- Helpers -----------------------------------------------------------
def risk_pill(decile: int) -> str:
    if decile >= 9:
        cls = "pill-red"; label = f"Top decile (D{decile})"
    elif decile >= 7:
        cls = "pill-amber"; label = f"High risk (D{decile})"
    elif decile >= 4:
        cls = "pill-blue"; label = f"Moderate (D{decile})"
    else:
        cls = "pill-green"; label = f"Low (D{decile})"
    return f'<span class="pill {cls}">{label}</span>'

def urgency_pill(urg: str) -> str:
    cls = {"24h": "pill-red", "7d": "pill-amber",
           "30d": "pill-blue", "90d": "pill-gray"}.get(urg, "pill-gray")
    return f'<span class="pill {cls}">{urg}</span>'

def persona_pill(p: str) -> str:
    label = {"care_manager": "Care Manager", "pcp": "PCP",
             "pharmacist": "Pharmacist", "social_work": "Social Work",
             "specialty": "Specialty"}.get(p, p)
    return f'<span class="pill pill-violet">{label}</span>'

def feature_label(feat: str) -> str:
    """Pretty-print model feature names for display."""
    return (feat.replace("_", " ")
                 .replace("has ", "")
                 .replace("12mo", "(12mo)")
                 .title())

@st.cache_data(ttl=3600, show_spinner=False)
def cached_narrate(patient_id: str, patient_blob: str,
                    factors_blob: str, triggers_blob: str) -> dict:
    """Cache the LLM call keyed by patient state so reruns don't re-query."""
    patient = json.loads(patient_blob)
    factors = json.loads(factors_blob)
    triggers = json.loads(triggers_blob)
    return rec.narrate_patient(patient, factors, triggers)


# ---- Header -----------------------------------------------------------
st.title("🩺 Care Manager Co-Pilot")
st.caption(
    "Predictive risk triage + rule-based recommendations + LLM-personalized "
    "outreach scripts for clinical operations teams. Built on synthetic Synthea "
    "patient data — illustrates a pattern that productizes directly on "
    "internal claims with stronger signal."
)

# Top-line headline numbers
m_any = metrics["models"]["any_acute_90d"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Active panel", f"{len(panel):,}")
c2.metric("Top-decile high-risk", f"{(panel['risk_decile']==10).sum():,}",
          "10% by definition")
c3.metric("Model AUC (CV)", f"{m_any['auc_cv_oof']:.2f}",
          help="Cross-validated out-of-fold AUC on the 'any acute event in 90 days' target.")
c4.metric("Precision@10", f"{m_any['precision_at_10']:.0%}",
          help=f"{int(m_any['precision_at_10']*10)} of the top 10 predicted patients "
               f"had an acute event in the next 90 days (vs. base rate "
               f"{m_any['base_rate']:.1%}).")


# ---- Role selector -----------------------------------------------------
role = st.radio(
    "View",
    ["Care Manager", "Population Analyst", "Operations Lead"],
    horizontal=True,
)


# =======================================================================
# CARE MANAGER VIEW
# =======================================================================
if role == "Care Manager":
    st.markdown("### My panel — prioritized for outreach this week")

    # Filters
    with st.expander("Filters & options", expanded=False):
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            n_show = st.slider("Show top N patients", 5, 50, 20)
        with col_b:
            min_risk = st.slider("Minimum risk score", 0.0, 1.0, 0.0, 0.05)
        with col_c:
            pcp_filter = st.selectbox(
                "Filter to PCP",
                options=["(all PCPs)"] + sorted(panel["pcp_name"].dropna().unique().tolist()),
            )
        with col_d:
            hide_outreached = st.checkbox("Hide outreached", value=False)

    # Worklist
    work = panel.sort_values("risk_any_90d", ascending=False).copy()
    if min_risk > 0:
        work = work[work["risk_any_90d"] >= min_risk]
    if pcp_filter != "(all PCPs)":
        work = work[work["pcp_name"] == pcp_filter]
    if hide_outreached:
        work = work[~work["patient_id"].isin(st.session_state["outreached"])]
    work = work.head(n_show)

    if work.empty:
        st.info("No patients match the current filters. Try widening them.")
    else:
        st.caption(f"Showing {len(work)} of {len(panel):,} patients. Click a name to expand.")

        for _, row in work.iterrows():
            pid = row["patient_id"]
            is_done = pid in st.session_state["outreached"]

            # Per-patient expander
            with st.expander(
                label=f"{'✓ ' if is_done else ''}{row['full_name']} · age {row['age']} {row['sex']} · "
                      f"risk {row['risk_any_90d']:.2f} · D{int(row['risk_decile'])} · "
                      f"{int(row['chronic_count'])} chronic conditions · "
                      f"{int(row['ip_admits_12mo'])} IP/{int(row['ed_visits_12mo'])} ED last 12mo",
                expanded=False,
            ):
                # Header row
                hc1, hc2, hc3, hc4 = st.columns([2, 1, 1, 1])
                with hc1:
                    st.markdown(f"**{row['full_name']}**  ·  {int(row['age'])} {row['sex']}  ·  "
                                f"{row.get('city','')}, {row.get('state','')}")
                    st.markdown(risk_pill(int(row["risk_decile"])), unsafe_allow_html=True)
                with hc2:
                    st.metric("Risk score", f"{row['risk_any_90d']:.2f}")
                with hc3:
                    st.metric("IP / ED 12mo",
                              f"{int(row['ip_admits_12mo'])} / {int(row['ed_visits_12mo'])}")
                with hc4:
                    days_pcp = row['days_since_pcp']
                    st.metric("Days since PCP",
                              f"{int(days_pcp) if pd.notna(days_pcp) else '—'}")

                # Active conditions
                cond_cols = [c for c in panel.columns
                             if c.startswith("has_") and row[c] == 1]
                if cond_cols:
                    st.markdown(
                        "**Active conditions:** " +
                        ", ".join(c.replace("has_", "").replace("_", " ").title()
                                  for c in cond_cols)
                    )

                # Trigger rules
                triggers = rec.triggered_recommendations(row.to_dict())
                if triggers:
                    st.markdown("**Triggered care interventions**")
                    for t in triggers:
                        st.markdown(
                            f"{urgency_pill(t['urgency'])} {persona_pill(t['persona'])} "
                            f"**{t['recommendation']}**  \n"
                            f"<span class='meta-small'>{t['rationale']}</span>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No specific care interventions triggered by rules. "
                            "Patient is in below-threshold risk range.")

                # Top model factors (SHAP)
                factors = row["top_factors"]
                if factors:
                    st.markdown("**Top risk factors (from model)**")
                    for f in factors:
                        feat = feature_label(f["feature"])
                        direction_emoji = "↑" if f["log_odds_delta"] > 0 else "↓"
                        st.markdown(
                            f"- {direction_emoji} **{feat}** "
                            f"({f['direction']}, weight {abs(f['log_odds_delta']):.2f})"
                        )

                # LLM narrative + script
                st.markdown("**Patient narrative & outreach script**")
                if not os.environ.get("ANTHROPIC_API_KEY"):
                    st.warning("Set `ANTHROPIC_API_KEY` to generate narrative + outreach script.")
                else:
                    if st.button("Generate narrative & outreach", key=f"narrate_{pid}"):
                        with st.spinner("Generating..."):
                            try:
                                # Skip columns the LLM doesn't need + the columns whose
                                # values are lists/dicts (top_factors, top_risk_factors_json
                                # — already passed via 'factors' below).
                                SKIP_COLS = {"top_factors", "top_risk_factors_json"}
                                patient_dict = {k: row[k] for k in row.index
                                                if not k.startswith("outcome_")
                                                and k not in SKIP_COLS}
                                # Convert any non-JSON-serializable scalar values
                                for k, v in list(patient_dict.items()):
                                    if isinstance(v, (list, dict, tuple)):
                                        # Defensive — shouldn't happen after SKIP_COLS but be safe
                                        patient_dict[k] = None
                                    elif isinstance(v, pd.Timestamp):
                                        patient_dict[k] = str(v)
                                    else:
                                        try:
                                            if pd.isna(v):
                                                patient_dict[k] = None
                                        except (TypeError, ValueError):
                                            # pd.isna can choke on weird types — leave value as-is
                                            pass
                                result = cached_narrate(
                                    pid,
                                    json.dumps(patient_dict, default=str),
                                    json.dumps(factors, default=str),
                                    json.dumps(triggers, default=str),
                                )
                                if "why_flagged" in result:
                                    st.markdown(f"_{result['why_flagged']}_")
                                if "actions" in result and result["actions"]:
                                    st.markdown("**Prioritized actions:**")
                                    for a in result["actions"]:
                                        if isinstance(a, dict):
                                            st.markdown(f"- {a.get('action', a)}")
                                        else:
                                            st.markdown(f"- {a}")
                                if "outreach_script" in result and result["outreach_script"]:
                                    st.text_area(
                                        "Outreach script (copy & adapt)",
                                        value=result["outreach_script"],
                                        height=140,
                                        key=f"script_{pid}",
                                    )
                            except Exception as e:
                                st.error(f"Narrative generation failed: {e}")

                # Outreach tracking
                col_a, col_b = st.columns([1, 4])
                with col_a:
                    if is_done:
                        if st.button("Mark as not done", key=f"undo_{pid}"):
                            st.session_state["outreached"].discard(pid)
                            st.rerun()
                    else:
                        if st.button("✓ Mark outreached", key=f"done_{pid}"):
                            st.session_state["outreached"].add(pid)
                            st.rerun()


# =======================================================================
# POPULATION ANALYST VIEW
# =======================================================================
elif role == "Population Analyst":
    st.markdown("### Natural-language cohort builder")
    st.caption(
        "Describe the cohort you want. The model translates your request into a "
        "pandas filter against the panel. Useful columns include: "
        "**has_diabetes, has_heart_failure, has_copd, ip_admits_12mo, ed_visits_12mo, "
        "days_since_pcp, risk_any_90d, chronic_count, age.**"
    )

    nl_query = st.text_input(
        "Cohort query",
        placeholder="e.g. diabetics over 65 with no PCP visit in 6 months and risk above 0.2",
    )

    df = panel.copy()
    n_total = len(df)

    if nl_query.strip():
        if not os.environ.get("ANTHROPIC_API_KEY"):
            st.warning("Set ANTHROPIC_API_KEY to enable natural-language filtering. "
                       "Falling back to the full panel.")
            filter_expr = None
        else:
            cols_avail = [c for c in panel.columns
                          if not c.startswith("outcome_")
                          and c not in ("top_risk_factors_json", "top_factors")]
            try:
                filter_expr = rec.nl_to_query(nl_query, cols_avail)
            except Exception as e:
                st.error(f"NL translation failed: {e}")
                filter_expr = None

        if filter_expr:
            if filter_expr.startswith("UNSUPPORTED"):
                st.warning(filter_expr)
            else:
                st.code(filter_expr, language="text")
                try:
                    df = df.query(filter_expr)
                except Exception as e:
                    st.error(f"Filter execution failed: {e}")
                    df = panel.copy()

    # Cohort metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Cohort size", f"{len(df):,}", f"of {n_total:,}")
    m2.metric("Mean risk", f"{df['risk_any_90d'].mean():.2f}" if not df.empty else "—")
    m3.metric("Top-decile members", f"{(df['risk_decile'] == 10).sum():,}" if not df.empty else "—")
    m4.metric("Mean chronic count", f"{df['chronic_count'].mean():.1f}" if not df.empty else "—")
    m5.metric("Mean age", f"{df['age'].mean():.0f}" if not df.empty else "—")

    # Cohort table
    st.markdown("#### Cohort members")
    if df.empty:
        st.info("Cohort is empty.")
    else:
        show_cols = ["full_name", "age", "sex", "city", "state",
                     "chronic_count", "ip_admits_12mo", "ed_visits_12mo",
                     "days_since_pcp", "risk_any_90d", "risk_decile", "pcp_name"]
        avail = [c for c in show_cols if c in df.columns]
        st.dataframe(
            df[avail].sort_values("risk_any_90d", ascending=False),
            use_container_width=True, hide_index=True,
        )
        st.download_button(
            "Download cohort as CSV",
            data=df.to_csv(index=False),
            file_name="cohort.csv", mime="text/csv",
        )


# =======================================================================
# OPERATIONS LEAD VIEW
# =======================================================================
else:  # Operations Lead
    st.markdown("### Provider panel performance")
    st.caption(
        "Per-PCP rollup of panel composition, risk distribution, and access metrics. "
        "Use to identify which providers have the highest-leverage opportunities for "
        "supportive intervention or workflow change."
    )

    # Aggregate by pcp_name
    by_pcp = panel.groupby("pcp_name").agg(
        panel_size=("patient_id", "count"),
        mean_risk=("risk_any_90d", "mean"),
        top_decile_count=("risk_decile", lambda s: (s == 10).sum()),
        pct_with_recent_admit=("ip_admits_12mo", lambda s: (s > 0).mean()),
        median_days_since_pcp=("days_since_pcp", "median"),
        mean_chronic_count=("chronic_count", "mean"),
    ).reset_index()
    by_pcp = by_pcp[by_pcp["panel_size"] >= 3]  # filter trivially small panels
    by_pcp["pct_top_decile"] = by_pcp["top_decile_count"] / by_pcp["panel_size"]
    by_pcp = by_pcp.sort_values("mean_risk", ascending=False)

    # Headline
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Providers (panel ≥3)", f"{len(by_pcp):,}")
    h2.metric("Median panel size", f"{by_pcp['panel_size'].median():.0f}")
    h3.metric("Mean panel risk (across providers)",
              f"{by_pcp['mean_risk'].mean():.2f}")
    h4.metric("Outreach completed (session)",
              f"{len(st.session_state['outreached']):,}")

    st.markdown("#### Provider performance (top 25 by mean panel risk)")
    show = by_pcp.head(25).copy()
    show["mean_risk"] = show["mean_risk"].round(3)
    show["pct_top_decile"] = (show["pct_top_decile"] * 100).round(1).astype(str) + "%"
    show["pct_with_recent_admit"] = (show["pct_with_recent_admit"] * 100).round(1).astype(str) + "%"
    show["median_days_since_pcp"] = show["median_days_since_pcp"].round(0)
    show["mean_chronic_count"] = show["mean_chronic_count"].round(2)
    show.columns = ["PCP", "Panel size", "Mean risk", "Top-decile (n)",
                    "% recent admit", "Median days since PCP",
                    "Mean chronic count", "% top-decile"]
    st.dataframe(show, use_container_width=True, hide_index=True)

    st.markdown("#### Risk distribution across providers")
    try:
        import plotly.express as px
        fig = px.scatter(
            by_pcp, x="panel_size", y="mean_risk",
            size="top_decile_count", hover_name="pcp_name",
            color="pct_top_decile",
            color_continuous_scale="Reds",
            labels={"panel_size": "Panel size", "mean_risk": "Mean risk score",
                    "pct_top_decile": "% top-decile"},
            title=None,
        )
        fig.update_layout(margin=dict(l=20, r=20, t=10, b=20), height=420)
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.info("Install plotly to see the risk distribution chart.")


# ---- Footer -----------------------------------------------------------
st.markdown(
    '<div class="footer-source">'
    "Sources: synthetic patient data from "
    "<a href='https://synthea.mitre.org/' target='_blank'>Synthea</a> (MITRE). "
    "Risk model: LightGBM, 5-fold cross-validated. "
    "Public data + synthetic data only. No PHI, no claims-level real data."
    "</div>",
    unsafe_allow_html=True,
)
