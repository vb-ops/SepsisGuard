import time
import os
import json
import numpy as np
import pandas as pd
import lightgbm as lgb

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

latency_log_path = os.path.join(BASE_DIR, "latency_log.jsonl")

# Clean/raw features mapping
from evaluation import features_info, feature_names, raw_to_clean

class ReplayEngine:
    def __init__(self, patient_id, playback_speed=10, model=None, train_medians=None):
        self.patient_id = patient_id
        self.playback_speed = playback_speed
        self.model = model
        self.train_medians = train_medians or {f["name"]: f["default"] for f in features_info}
        
        # Load patient records from Excel
        print(f"ReplayEngine: Loading history for patient {patient_id}...")
        df_raw = pd.read_excel(excel_path, sheet_name="Combined_Data", header=1)
        self.patient_rows = df_raw[df_raw["Patient ID"] == patient_id].sort_values(by="ICU LOS\n(hrs)")
        
        if len(self.patient_rows) == 0:
            raise ValueError(f"Patient ID {patient_id} not found in the dataset.")
            
        self.total_hours = len(self.patient_rows)
        self.current_step = 0
        
        # Causal State
        self.max_timestamp_seen = -1.0
        
        # Rolling Imputation State
        self.rolling_values = {}  # Holds last known values (forward-fill)
        
        # Rolling Alert Window: store recent predictions
        # Buffer of dictionaries: { "hour": h, "risk": r }
        self.risk_history = []
        
        # Feature columns matching evaluation.py
        self.feature_columns = feature_names + [f"{f}_nan" for f in feature_names]
        
    def get_interval(self):
        # 1x = 5s, 10x = 1s, 60x = 0.1s
        if self.playback_speed == 1:
            return 5.0
        elif self.playback_speed == 10:
            return 1.0
        elif self.playback_speed == 60:
            return 0.1
        else:
            return max(0.01, 5.0 / self.playback_speed)
            
    def step(self):
        if self.current_step >= self.total_hours:
            return None  # Finished
            
        start_time_ms = time.perf_counter()
        
        # Extract row
        row = self.patient_rows.iloc[self.current_step]
        row_hour = float(row["ICU LOS\n(hrs)"])
        
        # Causal-only assertion check: ensure no future timestamps are seen
        if self.max_timestamp_seen >= 0 and row_hour < self.max_timestamp_seen:
            raise RuntimeError(f"Causal Violation: Replay hour {row_hour} is before max seen hour {self.max_timestamp_seen}")
        self.max_timestamp_seen = row_hour
        
        # Incremental Rolling Imputation
        imputed_features = {}
        missing_flags = {}
        
        for f in features_info:
            raw_col = f["raw"]
            clean_name = f["name"]
            raw_val = row[raw_col]
            
            if pd.notna(raw_val):
                # Update rolling value (forward-fill)
                self.rolling_values[clean_name] = float(raw_val)
                imputed_features[clean_name] = float(raw_val)
                missing_flags[f"{clean_name}_nan"] = 0
            else:
                # Value is missing in current hour's reading
                missing_flags[f"{clean_name}_nan"] = 1
                if clean_name in self.rolling_values:
                    # Forward-fill from previous hours
                    imputed_features[clean_name] = self.rolling_values[clean_name]
                else:
                    # Fallback to train median
                    imputed_features[clean_name] = self.train_medians[clean_name]
                    
        # Package feature vector
        feature_vector = {}
        for col in feature_names:
            feature_vector[col] = imputed_features[col]
            feature_vector[f"{col}_nan"] = missing_flags[f"{col}_nan"]
            
        # Run Model Inference
        df_pred = pd.DataFrame([feature_vector])
        prob = float(self.model.predict(df_pred)[0])
        
        # Run SHAP attribution
        contrib = self.model.predict(df_pred, pred_contrib=True)[0]
        shap_attribs = {}
        for name, val in zip(feature_names, contrib[:-1]):
            shap_attribs[name] = float(val)
            
        # Decision Certainty: measures how far the risk probability is from the 0.5 decision boundary
        # (0% = coin-flip, 100% = fully decisive). This is NOT a statistical confidence interval
        # and is unrelated to the bootstrapped 95% CIs reported in evaluation.py.
        decision_certainty = 2.0 * abs(prob - 0.5)
        
        # Data Completeness: percentage of features with raw measurements (missing flag == 0)
        data_completeness = float(sum(1 for val in missing_flags.values() if val == 0) / len(missing_flags)) if missing_flags else 1.0
        
        if prob >= 0.7:
            risk_level = "High"
        elif prob >= 0.3:
            risk_level = "Medium"
        else:
            risk_level = "Low"
            
        # Alarm Fatigue & Alert Suppression Logic
        # Alert is triggered if risk >= 0.3.
        # It is suppressed (non-audible) unless:
        # 1. Sustained: risk >= 0.3 for at least 2 consecutive hours
        # 2. Or multiple organ failure markers are severe: Lactate > 2.0 AND O2Sat < 90%
        raw_alert = bool(prob >= 0.3)
        
        # Add to history
        self.risk_history.append({"hour": row_hour, "risk": prob})
        if len(self.risk_history) > 4:
            self.risk_history.pop(0)  # Keep 4-hour window
            
        is_sustained = False
        if len(self.risk_history) >= 2:
            prev_step = self.risk_history[-2]
            if prev_step["risk"] >= 0.3 and prob >= 0.3:
                is_sustained = True
                
        # Organ failure check
        lac = imputed_features.get("Lactate", 0)
        o2 = imputed_features.get("O2Sat", 100)
        severe_organ = bool(lac > 2.0 and o2 < 90.0)
        
        alert_status = "NORMAL"
        if prob >= 0.3:
            if is_sustained or severe_organ:
                alert_status = "CRITICAL_ALARM" if prob >= 0.7 else "WARNING_ALARM"
            else:
                alert_status = "SUPPRESSED_WARNING"  # Filtered transient noise
                
        # Calculate latency
        end_time_ms = time.perf_counter()
        latency_ms = (end_time_ms - start_time_ms) * 1000.0
        
        # Log latency
        log_entry = {
            "timestamp": time.time(),
            "patient_id": self.patient_id,
            "hour": row_hour,
            "latency_ms": latency_ms
        }
        with open(latency_log_path, "a") as lf:
            lf.write(json.dumps(log_entry) + "\n")
            
        # Increment step
        self.current_step += 1
        
        # Construct message payload
        return {
            "type": "live_reading",
            "hour": row_hour,
            "step": self.current_step - 1,
            "total_steps": self.total_hours,
            "features": imputed_features,
            "missing_flags": missing_flags,
            "probability": prob,
            "decision_certainty": decision_certainty,
            "data_completeness": data_completeness,
            "risk_level": risk_level,
            "feature_contribs": shap_attribs,
            "alert_status": alert_status,
            "sepsis_label": int(row["Sepsis\nLabel"]),
            "latency_ms": latency_ms
        }
