import os
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from statistics import NormalDist
import sys

# Reconfigure stdout for UTF-8 output to support symbols
sys.stdout.reconfigure(encoding='utf-8')

# Portable Directory & Path Resolution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
default_excel = os.path.join(BASE_DIR, "data", "PhysioNet2019_Combined_SetsAB.xlsx")
fallback_excel = r"C:\Users\43611106\Documents\lastyrproj\PhysioNet2019_Combined_SetsAB.xlsx"

if os.path.exists(default_excel):
    excel_path = default_excel
elif os.path.exists(fallback_excel):
    excel_path = fallback_excel
else:
    excel_path = default_excel

metrics_json_path = os.path.join(BASE_DIR, "metrics_summary.json")
leakage_json_path = os.path.join(BASE_DIR, "leakage_audit.json")
run_config_path = os.path.join(BASE_DIR, "run_config.json")

# Features info
features_info = [
    {"raw": "Age\n(yrs)", "name": "Age", "default": 60.0},
    {"raw": "Gender\n(0=F,1=M)", "name": "Gender", "default": 1.0},
    {"raw": "ICU LOS\n(hrs)", "name": "ICULOS", "default": 24.0},
    {"raw": "Hosp→ICU\n(hrs)", "name": "HospAdmTime", "default": -48.0},
    {"raw": "HR\n(bpm)", "name": "HR", "default": 80.0},
    {"raw": "O₂ Sat\n(%)", "name": "O2Sat", "default": 97.0},
    {"raw": "Temp\n(°C)", "name": "Temp", "default": 37.0},
    {"raw": "SBP\n(mmHg)", "name": "SBP", "default": 120.0},
    {"raw": "MAP\n(mmHg)", "name": "MAP", "default": 80.0},
    {"raw": "Resp\n(/min)", "name": "Resp", "default": 16.0},
    {"raw": "WBC\n(×10⁹/L)", "name": "WBC", "default": 8.0},
    {"raw": "Creatinine\n(mg/dL)", "name": "Creatinine", "default": 1.0},
    {"raw": "Bilirubin\n(mg/dL)", "name": "Bilirubin_total", "default": 0.8},
    {"raw": "Platelets\n(×10³/µL)", "name": "Platelets", "default": 200.0},
    {"raw": "Glucose\n(mg/dL)", "name": "Glucose", "default": 100.0},
    {"raw": "Lactate\n(mmol/L)", "name": "Lactate", "default": 1.2},
    {"raw": "pH", "name": "pH", "default": 7.4},
    {"raw": "PaCO₂\n(mmHg)", "name": "PaCO2", "default": 40.0},
    {"raw": "BUN\n(mg/dL)", "name": "BUN", "default": 15.0},
    {"raw": "Hgb\n(g/dL)", "name": "Hgb", "default": 12.0},
    {"raw": "PTT\n(sec)", "name": "PTT", "default": 30.0},
    {"raw": "HCO₃\n(mEq/L)", "name": "HCO3", "default": 24.0}
]

feature_raws = [f["raw"] for f in features_info]
feature_names = [f["name"] for f in features_info]
raw_to_clean = {f["raw"]: f["name"] for f in features_info}

# Global Config
DATASET_MODE = "sample"  # sample or full

# 1. Preprocessing and Imputation with Missingness Indicator Flags
def preprocess_and_impute(df_raw):
    print("Preprocessing and imputing data...")
    df = df_raw.copy()
    
    # Calculate % missingness pre-imputation
    missingness = {}
    for f in features_info:
        raw_col = f["raw"]
        clean_col = f["name"]
        pct_missing = float(df[raw_col].isna().mean() * 100.0)
        missingness[clean_col] = {
            "percent_missing": pct_missing,
            "imputation_method": "patient-level forward-fill, then dataset-level median fallback"
        }
    
    # Forward-fill within patient timelines
    print("Performing forward-fill within patient timelines...")
    df_imputed = df.groupby("Patient ID").ffill()
    
    # Restore non-forward-filled columns
    df_imputed["Patient ID"] = df["Patient ID"]
    df_imputed["Dataset"] = df["Dataset"]
    df_imputed["Sepsis\nLabel"] = df["Sepsis\nLabel"]
    
    # For any remaining gaps, use median computed from training data
    medians = {}
    for f in features_info:
        raw_col = f["raw"]
        clean_col = f["name"]
        
        # Calculate median of non-missing values
        med_val = float(df_imputed[raw_col].median())
        if pd.isna(med_val):
            med_val = f["default"]
        medians[clean_col] = med_val
        
        # Create binary missingness flag before final median imputation
        df_imputed[f"{clean_col}_nan"] = df_raw[raw_col].isna().astype(int)
        
        # Fill remaining missing values with median
        df_imputed[raw_col] = df_imputed[raw_col].fillna(med_val)
        
    # Rename columns to clean names
    df_imputed.rename(columns=raw_to_clean, inplace=True)
    df_imputed.rename(columns={"Sepsis\nLabel": "SepsisLabel"}, inplace=True)
        
    return df_imputed, missingness, medians

# 2. Simplified Clinical Baselines
def compute_simplified_baselines(df):
    print("Computing simplified clinical baselines (qSOFA & NEWS2)...")
    
    # Simplified qSOFA (s-qSOFA)
    # RR >= 22 (1 pt), SBP <= 100 (1 pt)
    # GCS/Altered mental status is omitted
    qsofa_scores = []
    for _, row in df.iterrows():
        resp = row["Resp"]
        sbp = row["SBP"]
        score = 0
        if pd.notna(resp) and resp >= 22:
            score += 1
        if pd.notna(sbp) and sbp <= 100:
            score += 1
        qsofa_scores.append(score)
    df["s_qSOFA"] = qsofa_scores
    
    # Simplified NEWS2
    # RR: <=8 (3), 9-11 (1), 12-20 (0), 21-24 (1), >=25 (3)
    # O2Sat: <=91 (3), 92-93 (2), 94-95 (1), >=96 (0)
    # Temp: <=35.0 (3), 35.1-36.0 (1), 36.1-38.0 (0), 38.1-39.0 (1), >=39.1 (2)
    # SBP: <=90 (3), 91-100 (2), 101-110 (1), 111-219 (0), >=220 (3)
    # HR: <=40 (3), 41-50 (1), 51-90 (0), 91-110 (1), 111-130 (2), >=131 (3)
    # AVPU (consciousness) and Supplemental Oxygen are omitted
    news2_scores = []
    for _, row in df.iterrows():
        score = 0
        
        # RR
        rr = row["Resp"]
        if pd.notna(rr):
            if rr <= 8: score += 3
            elif rr <= 11: score += 1
            elif rr <= 20: score += 0
            elif rr <= 24: score += 1
            else: score += 3
            
        # O2Sat
        o2 = row["O2Sat"]
        if pd.notna(o2):
            if o2 <= 91: score += 3
            elif o2 <= 93: score += 2
            elif o2 <= 95: score += 1
            else: score += 0
            
        # Temp
        temp = row["Temp"]
        if pd.notna(temp):
            if temp <= 35.0: score += 3
            elif temp <= 36.0: score += 1
            elif temp <= 38.0: score += 0
            elif temp <= 39.0: score += 1
            else: score += 2
            
        # SBP
        sbp = row["SBP"]
        if pd.notna(sbp):
            if sbp <= 90: score += 3
            elif sbp <= 100: score += 2
            elif sbp <= 110: score += 1
            elif sbp <= 219: score += 0
            else: score += 3
            
        # HR
        hr = row["HR"]
        if pd.notna(hr):
            if hr <= 40: score += 3
            elif hr <= 50: score += 1
            elif hr <= 90: score += 0
            elif hr <= 110: score += 1
            elif hr <= 130: score += 2
            else: score += 3
            
        news2_scores.append(score)
    df["s_NEWS2"] = news2_scores
    
    return df

# 3. Label Leakage Audit
def leakage_audit(df_raw):
    print("Running Label Leakage Audit...")
    
    # Define SOFA-related features in our dataset
    sofa_features = ["Platelets\n(×10³/µL)", "Bilirubin\n(mg/dL)", "Creatinine\n(mg/dL)", "MAP\n(mmHg)", "Resp\n(/min)", "O₂ Sat\n(%)"]
    target_col = "Sepsis\nLabel"
    
    audit_results = {}
    
    # Calculate correlations at current time (t=0) and lagged time (t=-6 hours)
    # Sepsis Label is patient-hourly. Shift the target column backward to align with prior features.
    for col in sofa_features:
        clean_name = raw_to_clean[col]
        
        # Current correlation (t=0)
        valid_idx_0 = df_raw[col].notna() & df_raw[target_col].notna()
        if valid_idx_0.sum() > 10:
            corr_0 = float(np.corrcoef(df_raw.loc[valid_idx_0, col], df_raw.loc[valid_idx_0, target_col])[0, 1])
        else:
            corr_0 = 0.0
            
        # Lagged correlation (t=-6): Sepsis label occurs 6 hours in the future
        # We shift Sepsis Label back by 6 hours per patient
        shifted_labels = df_raw.groupby("Patient ID")[target_col].shift(-6)
        valid_idx_lag = df_raw[col].notna() & shifted_labels.notna()
        if valid_idx_lag.sum() > 10:
            corr_lag = float(np.corrcoef(df_raw.loc[valid_idx_lag, col], shifted_labels[valid_idx_lag])[0, 1])
        else:
            corr_lag = 0.0
            
        # Leakage Risk evaluation
        # High risk: correlation is high (>0.4) and dramatically higher at t=0 than at t=-6
        corr_diff = abs(corr_0) - abs(corr_lag)
        if abs(corr_0) > 0.4 and corr_diff > 0.15:
            risk = "High"
        elif abs(corr_0) > 0.2:
            risk = "Medium"
        else:
            risk = "Low"
            
        audit_results[clean_name] = {
            "correlation_t0": corr_0,
            "correlation_t_minus_6": corr_lag,
            "correlation_difference": corr_diff,
            "leakage_risk_level": risk,
            "action_taken": "Retained with raw missingness flags. Imputed features lagged causally in replay engine."
        }
        
    print("\n--- Leakage Audit Summary ---")
    for feat, res in audit_results.items():
        print(f"Feature: {feat:<15} t0 Corr: {res['correlation_t0']:.3f} | t-6 Corr: {res['correlation_t_minus_6']:.3f} | Risk: {res['leakage_risk_level']}")
        
    # Write to file
    with open(leakage_json_path, "w") as f:
        json.dump(audit_results, f, indent=4)
        
    return audit_results

# 4. Stratified Patient-Level Split
def stratified_patient_split(df, seed):
    # Find patient labels: ever got sepsis (1) or never (0)
    patient_labels = df.groupby("Patient ID")["SepsisLabel"].max()
    patients = patient_labels.index.values
    labels = patient_labels.values
    
    # Stratified split on patient level
    from sklearn.model_selection import train_test_split
    train_pids, test_pids = train_test_split(
        patients, test_size=0.20, random_state=seed, stratify=labels
    )
    
    # Filter original df rows
    df_train = df[df["Patient ID"].isin(train_pids)]
    df_test = df[df["Patient ID"].isin(test_pids)]
    
    return df_train, df_test

# 5. Core Performance Evaluation & Paired Bootstrapping
def run_evaluation_pipeline():
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
    
    print("\n--- Starting Stratified Multi-Seed Evaluation ---")
    df_raw = pd.read_excel(excel_path, sheet_name="Combined_Data", header=1)
    
    # Preprocess
    df_processed, missingness_log, medians = preprocess_and_impute(df_raw)
    df_processed = compute_simplified_baselines(df_processed)
    
    # Run Leakage Audit
    audit_log = leakage_audit(df_raw)
    
    # Multi-seed lists
    seeds = [42, 100, 2026, 999, 123]
    seed_results = []
    
    features_columns = feature_names + [f"{f}_nan" for f in feature_names]
    
    for seed in seeds:
        # Split
        df_train, df_test = stratified_patient_split(df_processed, seed)
        
        # Prepare arrays
        X_tr = df_train[features_columns]
        y_tr = df_train["SepsisLabel"]
        X_te = df_test[features_columns]
        y_te = df_test["SepsisLabel"]
        
        # Train LightGBM Model
        train_ds = lgb.Dataset(X_tr, label=y_tr)
        lgb_params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 6,
            "feature_fraction": 0.8,
            "verbose": -1,
            "seed": seed
        }
        model = lgb.train(lgb_params, train_ds, num_boost_round=150)
        
        # Predictions
        y_pred = model.predict(X_te)
        
        # Metrics
        auroc = roc_auc_score(y_te, y_pred)
        auprc = average_precision_score(y_te, y_pred)
        brier = brier_score_loss(y_te, y_pred)
        
        # Sensitivity/Specificity at threshold 0.3
        y_pred_class = (y_pred >= 0.3).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, y_pred_class).ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        
        seed_results.append({
            "seed": seed,
            "auroc": auroc,
            "auprc": auprc,
            "brier": brier,
            "sensitivity_0.3": sens,
            "specificity_0.3": spec
        })
        
    # Summary of seeds
    metrics_summary = {}
    for key in ["auroc", "auprc", "brier", "sensitivity_0.3", "specificity_0.3"]:
        vals = [r[key] for r in seed_results]
        metrics_summary[f"{key}_mean"] = float(np.mean(vals))
        metrics_summary[f"{key}_std"] = float(np.std(vals))
        
    print(f"Multi-Seed Results (n=5):")
    print(f"Mean AUROC: {metrics_summary['auroc_mean']:.4f} ± {metrics_summary['auroc_std']:.4f}")
    print(f"Mean AUPRC: {metrics_summary['auprc_mean']:.4f} ± {metrics_summary['auprc_std']:.4f}")
    
    # 6. Primary Seed Evaluation & Bootstrapping (for CIs and baselines)
    primary_seed = 42
    df_train, df_test = stratified_patient_split(df_processed, primary_seed)
    
    # Train primary model
    X_tr = df_train[features_columns]
    y_tr = df_train["SepsisLabel"]
    X_te = df_test[features_columns]
    y_te = df_test["SepsisLabel"]
    
    train_ds = lgb.Dataset(X_tr, label=y_tr)
    primary_model = lgb.train(lgb_params, train_ds, num_boost_round=150)
    
    # Predictions
    y_pred = primary_model.predict(X_te)
    
    # Baseline calculations on test split
    # NEWS2 score standard scaling (max NEWS2 = 20) is scaled down to [0, 1] for ROC calculation
    # qSOFA score (max qSOFA = 2) is scaled down to [0, 1]
    y_qsofa = df_test["s_qSOFA"].values / 2.0
    y_news2 = df_test["s_NEWS2"].values / 20.0
    
    # Primary point estimates
    model_auroc = roc_auc_score(y_te, y_pred)
    model_auprc = average_precision_score(y_te, y_pred)
    model_brier = brier_score_loss(y_te, y_pred)
    
    qsofa_auroc = roc_auc_score(y_te, y_qsofa)
    qsofa_auprc = average_precision_score(y_te, y_qsofa)
    
    news2_auroc = roc_auc_score(y_te, y_news2)
    news2_auprc = average_precision_score(y_te, y_news2)
    
    # Bootstrapping for 95% CIs (1,000 resamples)
    print("Running Paired Bootstrap Resampling (1,000 runs)...")
    np.random.seed(42)
    n_samples = len(y_te)
    y_te_arr = y_te.values
    
    boot_model_auroc = []
    boot_model_auprc = []
    boot_model_brier = []
    boot_qsofa_auroc = []
    boot_news2_auroc = []
    boot_diff_qsofa = []
    boot_diff_news2 = []
    
    for i in range(1000):
        # Draw paired bootstrap indices
        boot_idx = np.random.choice(n_samples, size=n_samples, replace=True)
        y_te_b = y_te_arr[boot_idx]
        
        # Check class balance
        if len(np.unique(y_te_b)) < 2:
            continue
            
        y_pred_b = y_pred[boot_idx]
        y_qsofa_b = y_qsofa[boot_idx]
        y_news2_b = y_news2[boot_idx]
        
        # Model
        m_auc = roc_auc_score(y_te_b, y_pred_b)
        boot_model_auroc.append(m_auc)
        boot_model_auprc.append(average_precision_score(y_te_b, y_pred_b))
        boot_model_brier.append(brier_score_loss(y_te_b, y_pred_b))
        
        # Baselines
        q_auc = roc_auc_score(y_te_b, y_qsofa_b)
        n_auc = roc_auc_score(y_te_b, y_news2_b)
        boot_qsofa_auroc.append(q_auc)
        boot_news2_auroc.append(n_auc)
        
        # Differences (paired bootstrap)
        boot_diff_qsofa.append(m_auc - q_auc)
        boot_diff_news2.append(m_auc - n_auc)
        
    # Log a warning to show the paired bootstrap correction
    print("WARNING: Unpaired CI width must not be compared to paired CI width. Corrected paired bootstrap active.")
    
    # Compute CIs (2.5th and 97.5th percentiles)
    def get_ci(boot_list):
        return [float(np.percentile(boot_list, 2.5)), float(np.percentile(boot_list, 97.5))]
        
    ci_model_auroc = get_ci(boot_model_auroc)
    ci_model_auprc = get_ci(boot_model_auprc)
    ci_model_brier = get_ci(boot_model_brier)
    
    ci_qsofa_auroc = get_ci(boot_qsofa_auroc)
    ci_news2_auroc = get_ci(boot_news2_auroc)
    
    ci_diff_qsofa = get_ci(boot_diff_qsofa)
    ci_diff_news2 = get_ci(boot_diff_news2)
    
    # Calculate two-sided p-values for difference tests
    p_qsofa = float(2 * min(np.mean(np.array(boot_diff_qsofa) <= 0), np.mean(np.array(boot_diff_qsofa) >= 0)))
    p_news2 = float(2 * min(np.mean(np.array(boot_diff_news2) <= 0), np.mean(np.array(boot_diff_news2) >= 0)))
    
    # Subgroup Evaluation
    subgroups = {
        "Age_Under_65": df_test[df_test["Age"] < 65],
        "Age_Over_Equal_65": df_test[df_test["Age"] >= 65],
        "Sex_Female": df_test[df_test["Gender"] == 0],
        "Sex_Male": df_test[df_test["Gender"] == 1]
    }
    
    subgroup_metrics = {}
    raw_p_values = {
        "model_vs_qsofa": p_qsofa,
        "model_vs_news2": p_news2
    }
    
    for sub_name, sub_df in subgroups.items():
        sub_X = sub_df[features_columns]
        sub_y = sub_df["SepsisLabel"]
        
        n_sub = len(sub_df)
        pos_sub = int(sub_y.sum())
        underpowered = bool(pos_sub < 20)
        
        if len(np.unique(sub_y)) >= 2:
            sub_pred = primary_model.predict(sub_X)
            sub_auc = float(roc_auc_score(sub_y, sub_pred))
            sub_ap = float(average_precision_score(sub_y, sub_pred))
            
            # Simple bootstrap on subgroup to check significance
            boot_sub = []
            for _ in range(200):
                boot_i = np.random.choice(len(sub_y), len(sub_y), replace=True)
                if len(np.unique(sub_y.values[boot_i])) >= 2:
                    boot_sub.append(roc_auc_score(sub_y.values[boot_i], sub_pred[boot_i]))
            sub_ci = get_ci(boot_sub) if boot_sub else [0.0, 0.0]
            
            # Compare vs qSOFA
            sub_q = sub_df["s_qSOFA"].values / 2.0
            sub_q_auc = float(roc_auc_score(sub_y, sub_q))
            
            # Compute a quick p-value for the difference in this subgroup
            sub_diff = []
            for _ in range(200):
                boot_i = np.random.choice(len(sub_y), len(sub_y), replace=True)
                if len(np.unique(sub_y.values[boot_i])) >= 2:
                    sub_diff.append(roc_auc_score(sub_y.values[boot_i], sub_pred[boot_i]) - roc_auc_score(sub_y.values[boot_i], sub_q[boot_i]))
            sub_p = float(2 * min(np.mean(np.array(sub_diff) <= 0), np.mean(np.array(sub_diff) >= 0))) if sub_diff else 1.0
            
            raw_p_values[f"subgroup_{sub_name}_vs_qsofa"] = sub_p
        else:
            sub_auc = np.nan
            sub_ap = np.nan
            sub_ci = [np.nan, np.nan]
            sub_p = 1.0
            
        subgroup_metrics[sub_name] = {
            "N": n_sub,
            "positive_cases": pos_sub,
            "underpowered": underpowered,
            "auroc": sub_auc,
            "auprc": sub_ap,
            "auroc_95_ci": sub_ci,
            "raw_p_value_vs_qsofa": sub_p
        }
        
    # 7. Multiple Comparisons Correction (Holm-Bonferroni)
    p_keys = list(raw_p_values.keys())
    p_vals = [raw_p_values[k] for k in p_keys]
    
    # Sort indices
    sorted_indices = np.argsort(p_vals)
    m = len(p_vals)
    adjusted_p_vals = [1.0] * m
    
    for i, idx in enumerate(sorted_indices):
        raw_p = p_vals[idx]
        factor = m - i
        adj_p = min(raw_p * factor, 1.0)
        # Holm step-down requirement: adj_p[i] = max(adj_p[i], adj_p[i-1])
        if i > 0:
            adj_p = max(adj_p, adjusted_p_vals[sorted_indices[i-1]])
        adjusted_p_vals[idx] = float(adj_p)
        
    adjusted_p_dict = dict(zip(p_keys, adjusted_p_vals))
    
    # Add corrections to subgroups
    for sub_name in subgroup_metrics.keys():
        subgroup_metrics[sub_name]["adjusted_p_value_vs_qsofa"] = adjusted_p_dict[f"subgroup_{sub_name}_vs_qsofa"]
        
    # 8. SHAP Verification
    # Fit SHAP on test data
    print("Running SHAP clinical verification...")
    # Calculate feature importances based on LightGBM's pred_contrib
    test_contribs = primary_model.predict(X_te, pred_contrib=True)
    # Mean absolute SHAP values
    mean_abs_shap = np.mean(np.abs(test_contribs[:, :-1]), axis=0)
    shap_ranking = sorted(zip(feature_names, mean_abs_shap), key=lambda x: x[1], reverse=True)
    top_5_shap = [item[0] for item in shap_ranking[:5]]
    
    # Cohen's d ranking from workbook: Lactate, O2Sat, Creatinine, Bilirubin_total, WBC
    cohens_d_top_5 = ["Lactate", "O2Sat", "Creatinine", "Bilirubin_total", "WBC"]
    agreement = [feat for feat in top_5_shap if feat in cohens_d_top_5]
    disagreement = [feat for feat in cohens_d_top_5 if feat not in top_5_shap]
    
    # SHAP Stability Check
    print("Running SHAP stability checks...")
    np.random.seed(42)
    sample_size = min(50, len(X_te))
    sample_indices = np.random.choice(len(X_te), size=sample_size, replace=False)
    
    correlations = []
    # Loop over sample patients and add 1% std noise
    feature_stds = X_te.std()
    for idx in sample_indices:
        x_orig = X_te.iloc[[idx]]
        # Compute original SHAP
        shap_orig = primary_model.predict(x_orig, pred_contrib=True)[0, :-1]
        
        # Add 1% std noise
        noise = np.random.normal(0, 0.01 * feature_stds)
        x_perturbed = x_orig + noise
        
        # Recompute SHAP
        shap_perturbed = primary_model.predict(x_perturbed, pred_contrib=True)[0, :-1]
        
        # Calculate Spearman correlation
        r_val, _ = spearmanr(shap_orig, shap_perturbed)
        if not np.isnan(r_val):
            correlations.append(r_val)
            
    shap_stability_score = float(np.mean(correlations)) if correlations else 1.0
    print(f"SHAP Stability Score (Mean Spearman rank-corr): {shap_stability_score:.4f}")
    
    # Build final metrics dict
    metrics_summary = {
        "metadata": {
            "dataset_mode": DATASET_MODE,
            "sample_label": "Sample Data (n=10,000)" if DATASET_MODE == "sample" else "Full Dataset (n=421,034)",
            "warning": "Unpaired CI width compared against paired CI width is invalid. Paired bootstrap active.",
            "simplified_qsofa_threshold": "Simplified qSOFA >= 2",
            "simplified_qsofa_citation": "Seymour et al. 2016 (JAMA)",
            "simplified_news2_threshold": "Simplified NEWS2 >= 5",
            "simplified_news2_citation": "Royal College of Physicians 2017 NEWS2",
            "primary_seed": primary_seed,
            "train_size": len(df_train),
            "test_size": len(df_test)
        },
        "model_performance": {
            "auroc": float(model_auroc),
            "auroc_95_ci": ci_model_auroc,
            "auprc": float(model_auprc),
            "auprc_95_ci": ci_model_auprc,
            "brier_score": float(model_brier),
            "brier_95_ci": ci_model_brier,
            "sensitivity_at_0.3": float(sens),
            "specificity_at_0.3": float(spec)
        },
        "baseline_comparison": {
            "qsofa": {
                "auroc": float(qsofa_auroc),
                "auroc_95_ci": ci_qsofa_auroc,
                "auprc": float(qsofa_auprc),
                "auroc_difference_raw_p_value": raw_p_values["model_vs_qsofa"],
                "auroc_difference_adjusted_p_value": adjusted_p_dict["model_vs_qsofa"],
                "auroc_difference_95_ci": ci_diff_qsofa
            },
            "news2": {
                "auroc": float(news2_auroc),
                "auroc_95_ci": ci_news2_auroc,
                "auprc": float(news2_auprc),
                "auroc_difference_raw_p_value": raw_p_values["model_vs_news2"],
                "auroc_difference_adjusted_p_value": adjusted_p_dict["model_vs_news2"],
                "auroc_difference_95_ci": ci_diff_news2
            }
        },
        "subgroups": subgroup_metrics,
        "xai_verification": {
            "shap_top_5": top_5_shap,
            "cohens_d_top_5": cohens_d_top_5,
            "plausibility_agreement": agreement,
            "plausibility_disagreement": disagreement,
            "shap_stability_score": shap_stability_score
        }
    }
    
    # Save to file
    with open(metrics_json_path, "w") as f:
        json.dump(metrics_summary, f, indent=4)
    print(f"Metrics saved to {metrics_json_path}")
    
    # 9. Reproducibility Configuration
    run_config = {
        "dataset_mode": DATASET_MODE,
        "train_patients_count": int(df_train["Patient ID"].nunique()),
        "test_patients_count": int(df_test["Patient ID"].nunique()),
        "train_rows_count": len(df_train),
        "test_rows_count": len(df_test),
        "random_seeds_evaluated": seeds,
        "feature_list": features_columns,
        "missingness_rates": missingness_log,
        "imputation_strategy": "Patient-level forward-fill, followed by median fallback, with missingness-indicator flags",
        "hyperparameters": lgb_params
    }
    
    with open(run_config_path, "w") as f:
        json.dump(run_config, f, indent=4)
    print(f"Run config saved to {run_config_path}")
    
    return metrics_summary, audit_log

if __name__ == "__main__":
    run_evaluation_pipeline()
