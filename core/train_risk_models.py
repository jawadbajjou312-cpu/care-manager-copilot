"""
Care Manager Co-Pilot — Risk model training.

Reads patients_master.csv produced by build_panel.py.
Trains three LightGBM classifiers:
  - admit_90d:     P(any inpatient admission in next 90 days)
  - ed_90d:        P(any ED visit in next 90 days)
  - any_acute_90d: P(admit OR ED in next 90 days) — the headline risk score

Approach:
  - 5-fold stratified CV → out-of-fold predicted probabilities for every
    patient (honest, no leakage)
  - Final model fit on all data → used for TreeSHAP feature contributions
    on those same patients (slight optimism is acceptable since we only
    use this for narrative explanations, not for held-out evaluation)
  - Class imbalance handled with scale_pos_weight

Outputs (in data/build/):
  - patients_with_risk.csv     patient rows + risk_admit_90d, risk_ed_90d,
                                risk_any_90d, risk_decile, plus top-5
                                contributing features per patient
  - model_metrics.json         AUC, precision@10, precision@25, base rates,
                                feature importances
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).parent
PROJECT = HERE.parent
BUILD = PROJECT / "data" / "build"

# Reproducibility
SEED = 7

# ---------------------------------------------------------------------------
# Features the model is allowed to see. Deliberately curated — no ID, no
# name, no outcome column, no encounter-class columns ABOUT the prediction
# window. Order roughly: clinical → utilization → access → comorbidity.
# ---------------------------------------------------------------------------
FEATURES = [
    # Demographics
    "age",
    "sex_M",          # one-hot from sex
    # Chronic conditions (Synthea-mapped flags from build_panel.py)
    "has_diabetes", "has_prediabetes", "has_hypertension", "has_hyperlipidemia",
    "has_heart_failure", "has_coronary_disease", "has_atrial_fib", "has_stroke",
    "has_copd", "has_asthma", "has_ckd", "has_esrd", "has_anemia",
    "has_depression", "has_anxiety", "has_obesity",
    "has_osteoporosis", "has_osteoarthritis", "has_cancer", "has_dementia",
    "has_covid_history",
    "chronic_count",
    # Prior 12-month utilization
    "ip_admits_12mo", "ed_visits_12mo", "ambulatory_12mo", "outpatient_12mo",
    "wellness_12mo", "urgent_12mo",
    # Access / engagement
    "days_since_acute", "days_since_pcp",
    # Polypharmacy
    "active_med_count",
]

TARGETS = {
    "admit_90d":     "had_admit_90d",
    "ed_90d":        "had_ed_90d",
    "any_acute_90d": "had_any_acute_90d",
}


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce features to numeric; one-hot sex; impute days-since-X as a
    large number ('a long time ago') when missing."""
    df = df.copy()
    df["sex_M"] = (df["sex"] == "M").astype(int)
    # Missing days_since_X means no prior event in the data window → treat as
    # ~lookback window length (1 year) so the model sees "it's been a while"
    for col in ["days_since_acute", "days_since_pcp"]:
        df[col] = df[col].fillna(365).astype(float)
    # All other features are already int / clean
    return df


def train_one_target(name: str, y_col: str, panel: pd.DataFrame) -> dict:
    """Train one LightGBM model with 5-fold CV → OOF probabilities + a final
    model on all data for SHAP contributions."""
    X = panel[FEATURES].values
    y = panel[y_col].values
    n_pos = int(y.sum())
    base_rate = float(y.mean())
    print(f"\n--- {name}: {n_pos} positives / {len(y)} = {base_rate:.1%} base rate")

    # Class imbalance handling
    scale_pos_weight = max(1.0, (len(y) - n_pos) / max(n_pos, 1))

    params = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.05,
        num_leaves=15,
        min_data_in_leaf=10,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=3,
        scale_pos_weight=scale_pos_weight,
        verbose=-1,
        seed=SEED,
    )

    # OOF predictions
    oof = np.zeros(len(y), dtype=float)
    fold_aucs = []
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold_i, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
        train_data = lgb.Dataset(X[tr_idx], label=y[tr_idx], feature_name=FEATURES)
        valid_data = lgb.Dataset(X[va_idx], label=y[va_idx], feature_name=FEATURES,
                                  reference=train_data)
        model = lgb.train(
            params, train_data, num_boost_round=400,
            valid_sets=[valid_data],
            callbacks=[lgb.early_stopping(30, verbose=False),
                       lgb.log_evaluation(0)],
        )
        oof[va_idx] = model.predict(X[va_idx], num_iteration=model.best_iteration)
        fold_auc = roc_auc_score(y[va_idx], oof[va_idx]) if y[va_idx].sum() > 0 else float("nan")
        fold_aucs.append(fold_auc)
        print(f"  Fold {fold_i+1}/5  AUC = {fold_auc:.3f}")

    overall_auc = roc_auc_score(y, oof) if n_pos > 0 else float("nan")
    pr_auc = average_precision_score(y, oof) if n_pos > 0 else float("nan")
    print(f"  CV OOF AUC: {overall_auc:.3f}   PR-AUC: {pr_auc:.3f}")

    # Precision@K — how many of the top-K predicted are actually positive?
    def precision_at_k(k):
        idx = np.argsort(-oof)[:k]
        return float(y[idx].sum() / k)
    p10 = precision_at_k(10)
    p25 = precision_at_k(25)
    p50 = precision_at_k(50)
    print(f"  Precision@10: {p10:.2f}   @25: {p25:.2f}   @50: {p50:.2f}")

    # Final model on all data — for SHAP feature contributions
    full_data = lgb.Dataset(X, label=y, feature_name=FEATURES)
    final_model = lgb.train(
        params, full_data,
        num_boost_round=int(np.median([m.best_iteration if hasattr(m, 'best_iteration') else 200
                                        for m in [model]])) or 200,
    )

    # Feature importances
    importances = pd.DataFrame({
        "feature": FEATURES,
        "gain": final_model.feature_importance(importance_type="gain"),
        "split": final_model.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)

    # TreeSHAP per-row contributions — lightgbm built-in, no shap dep
    # Output shape: (n_samples, n_features + 1) where last col is the bias
    contribs = final_model.predict(X, pred_contrib=True)
    contribs_df = pd.DataFrame(contribs[:, :-1], columns=FEATURES)
    # Bias term (intercept on log-odds)
    bias = contribs[:, -1]

    return {
        "name": name,
        "y_col": y_col,
        "oof_pred": oof,
        "fold_aucs": fold_aucs,
        "auc": overall_auc,
        "pr_auc": pr_auc,
        "p10": p10, "p25": p25, "p50": p50,
        "base_rate": base_rate,
        "n_pos": n_pos,
        "importances": importances,
        "contribs_df": contribs_df,
        "bias": bias,
        "model": final_model,
    }


def top_contributors(contrib_row: pd.Series, k: int = 5) -> list[dict]:
    """For a single patient's feature contributions, return the top-k by
    absolute magnitude, with direction (positive = pushes risk UP)."""
    s = contrib_row.copy()
    s_abs = s.abs().sort_values(ascending=False)
    out = []
    for feat in s_abs.head(k).index:
        v = s[feat]
        out.append({
            "feature": feat,
            "log_odds_delta": round(float(v), 3),
            "direction": "increases risk" if v > 0 else "decreases risk",
        })
    return out


def main():
    panel = pd.read_csv(BUILD / "patients_master.csv")
    panel = prepare_features(panel)
    print(f"Loaded panel: {len(panel)} patients, {len(FEATURES)} features.")

    results = {}
    for name, y_col in TARGETS.items():
        results[name] = train_one_target(name, y_col, panel)

    # Attach risk scores back to the panel
    panel["risk_admit_90d"] = results["admit_90d"]["oof_pred"]
    panel["risk_ed_90d"]    = results["ed_90d"]["oof_pred"]
    panel["risk_any_90d"]   = results["any_acute_90d"]["oof_pred"]

    # Risk decile (1 = lowest risk, 10 = highest) — based on any-acute score
    panel["risk_decile"] = pd.qcut(panel["risk_any_90d"], q=10, labels=False,
                                    duplicates="drop") + 1

    # Top-5 contributing features per patient (based on any-acute model)
    contribs = results["any_acute_90d"]["contribs_df"]
    top_per_patient = []
    for i in range(len(panel)):
        top_per_patient.append(json.dumps(top_contributors(contribs.iloc[i], k=5)))
    panel["top_risk_factors_json"] = top_per_patient

    # Save patient table with risk
    panel.to_csv(BUILD / "patients_with_risk.csv", index=False)

    # Save metrics
    metrics = {
        "n_patients": len(panel),
        "features": FEATURES,
        "models": {},
    }
    for name, r in results.items():
        metrics["models"][name] = {
            "y_col": r["y_col"],
            "n_pos": r["n_pos"],
            "base_rate": round(r["base_rate"], 4),
            "auc_cv_oof": round(r["auc"], 3),
            "pr_auc_cv_oof": round(r["pr_auc"], 3),
            "fold_aucs": [round(float(a), 3) for a in r["fold_aucs"]],
            "precision_at_10": round(r["p10"], 3),
            "precision_at_25": round(r["p25"], 3),
            "precision_at_50": round(r["p50"], 3),
            "top_features_by_gain": r["importances"].head(15).to_dict(orient="records"),
        }
    with open(BUILD / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save feature importance tables for downstream UI
    for name, r in results.items():
        r["importances"].to_csv(BUILD / f"importances_{name}.csv", index=False)

    # Final report
    print()
    print("=" * 70)
    print("Risk model summary")
    print("=" * 70)
    for name, r in results.items():
        print(f"  {name:15} AUC={r['auc']:.3f}  PR-AUC={r['pr_auc']:.3f}  "
              f"P@10={r['p10']:.2f}  P@25={r['p25']:.2f}  base={r['base_rate']:.1%}")
    print()
    print("Top 10 highest-risk patients (any-acute 90d):")
    top = panel.sort_values("risk_any_90d", ascending=False).head(10)
    cols = ["full_name", "age", "sex", "chronic_count",
            "ip_admits_12mo", "ed_visits_12mo", "days_since_pcp",
            "risk_any_90d", "had_any_acute_90d"]
    print(top[cols].to_string(index=False))


if __name__ == "__main__":
    main()
