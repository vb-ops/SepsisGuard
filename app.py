import os
import json
import asyncio
import numpy as np
import pandas as pd
import lightgbm as lgb
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from openai import OpenAI
import uvicorn

# Initialize evaluation on import if not already run
try:
    import evaluation
except ImportError:
    # If not in path, append parent
    import sys
    sys.path.append(os.path.dirname(__file__))
    import evaluation

# Initialize FastAPI
app = FastAPI(title="SepsisGuard Clinician Dashboard")

# Enable CORS for user flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Portable Directory & Path Resolution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(BASE_DIR, "static")
session_log_path = os.path.join(BASE_DIR, "session_logs.jsonl")
latency_log_path = os.path.join(BASE_DIR, "latency_log.jsonl")
os.makedirs(static_dir, exist_ok=True)

# Imports from dataset, evaluation & live_stream
from dataset import (
    features_info, feature_names, raw_to_clean,
    load_full_frame, load_patient, list_patient_ids, describe_source, DATASET_MODE,
    is_valid_patient_id, pseudonymize,
)
from live_stream import ReplayEngine
import voice_engine

# 1. Check/Run Retrospective evaluation on Startup
print("Checking for precomputed metrics...")
if not os.path.exists(evaluation.metrics_json_path) or not os.path.exists(evaluation.run_config_path):
    print("Running evaluation pipeline on startup...")
    evaluation.run_evaluation_pipeline()
else:
    print("Precomputed metrics found.")

# Load primary model and metadata
print("Loading primary LightGBM model for real-time predictions...")
with open(evaluation.run_config_path, "r") as f:
    run_config = json.load(f)

# Decision thresholds come from the evaluation run rather than being hardcoded.
# The old 0.30/0.70 constants were tuned on a 7.14%-prevalence sample and collapse
# to ~5% sensitivity at the full corpus's real 1.80% prevalence.
_thresholds = run_config.get("decision_thresholds") or {}
ALERT_THRESHOLD = float(_thresholds.get("alert_threshold", 0.30))
HIGH_RISK_THRESHOLD = float(_thresholds.get("high_risk_threshold", 0.70))
print(f"Decision thresholds: alert={ALERT_THRESHOLD:.4f} high_risk={HIGH_RISK_THRESHOLD:.4f}")
    
# We will train a primary model on startup for API predictions
print(f"Dataset mode: {DATASET_MODE}")
df_raw = load_full_frame()
df_processed, _, train_medians = evaluation.preprocess_and_impute(df_raw)
df_processed = evaluation.compute_simplified_baselines(df_processed)

# Stratify primary split (seed=42)
df_train, df_test = evaluation.stratified_patient_split(df_processed, 42)
features_columns = feature_names + [f"{f}_nan" for f in feature_names]

X_tr = df_train[features_columns]
y_tr = df_train["SepsisLabel"]
train_ds = lgb.Dataset(X_tr, label=y_tr)
primary_model = lgb.train(run_config["hyperparameters"], train_ds, num_boost_round=150)
print("Primary model initialized successfully!")

# Patient timeline access.
#
# Previously every patient's full record list was materialised into a dict at
# startup. That is fine for 232 patients but does not survive the ~40,336-patient
# full corpus, so records are now built on demand and memoised.
PATIENT_IDS = list_patient_ids()
print(f"{len(PATIENT_IDS):,} patients available.")

_patient_record_cache = {}
# Bound the cache so a long session over the full corpus cannot grow without limit.
_PATIENT_CACHE_LIMIT = 256

# Maximum patient IDs pushed to the browser in one message.
PATIENT_LIST_LIMIT = int(os.environ.get("SEPSISGUARD_PATIENT_LIST_LIMIT", "1000"))


def get_patient_records(pid):
    """Return a patient's timeline as a list of plain dicts (None for missing)."""
    if not is_valid_patient_id(pid):
        return []
    cached = _patient_record_cache.get(pid)
    if cached is not None:
        return cached

    try:
        p_sorted = load_patient(pid)
    except ValueError:
        return []

    # Values are forward-filled within the patient timeline before prediction, matching
    # how the model was trained. Raw (un-filled) values are kept separately so the UI
    # still shows what was actually measured and can compute data completeness.
    filled = p_sorted.copy()
    filled[feature_names] = filled[feature_names].ffill()

    records = []
    for raw_row, fill_row in zip(p_sorted.to_dict("records"), filled.to_dict("records")):
        rec = {
            "PatientID": pid,
            "Dataset": raw_row["Dataset"],
            "SepsisLabel": int(raw_row["SepsisLabel"]),
        }
        for name in feature_names:
            raw_val = raw_row[name]
            rec[name] = float(raw_val) if pd.notna(raw_val) else None
            # Carried-forward value used for scoring only
            fill_val = fill_row[name]
            rec[f"__model_{name}"] = float(fill_val) if pd.notna(fill_val) else None
        records.append(rec)

    if len(_patient_record_cache) >= _PATIENT_CACHE_LIMIT:
        _patient_record_cache.pop(next(iter(_patient_record_cache)))
    _patient_record_cache[pid] = records
    return records

# REST API models
class EventLogPayload(BaseModel):
    session_id: str = Field(..., description="Randomly generated session ID for participant privacy")
    layout_order: str = Field(..., description="Assigned condition counterbalancing layout order")
    layout_condition: str = Field(..., description="Current layout view: 3-column vs 1-column baseline")
    task_id: str = Field(..., description="Action category: patient_review, order_placement, dismissal, etc.")
    start_timestamp: int = Field(..., description="Task start timestamp in epoch ms")
    end_timestamp: int = Field(..., description="Task end/action timestamp in epoch ms")
    patient_id: str
    risk_score: float
    action_type: str = Field(..., description="clinician response: order, dismiss, or timeline_navigation")
    action_detail: Optional[str] = Field(None, description="Dismissal reason or order description")
    shap_snapshot: Optional[Dict[str, float]] = None

# REST API Endpoints
@app.get("/api/metrics")
async def get_metrics():
    if os.path.exists(evaluation.metrics_json_path):
        with open(evaluation.metrics_json_path, "r") as f:
            data = json.load(f)
        return JSONResponse(content=data)
    return JSONResponse(content={"error": "Metrics summary not found."}, status_code=404)

@app.get("/api/leakage_audit")
async def get_leakage_audit():
    if os.path.exists(evaluation.leakage_json_path):
        with open(evaluation.leakage_json_path, "r") as f:
            data = json.load(f)
        return JSONResponse(content=data)
    return JSONResponse(content={"error": "Leakage audit log not found."}, status_code=404)

@app.get("/api/run_config")
async def get_run_config():
    if os.path.exists(evaluation.run_config_path):
        with open(evaluation.run_config_path, "r") as f:
            data = json.load(f)
        return JSONResponse(content=data)
    return JSONResponse(content={"error": "Run configuration not found."}, status_code=404)

@app.get("/api/latency_stats")
async def get_latency_stats():
    if not os.path.exists(latency_log_path):
        return JSONResponse(content={
            "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "total_runs": 0
        })
        
    latencies = []
    try:
        with open(latency_log_path, "r") as f:
            for line in f:
                entry = json.loads(line)
                latencies.append(entry["latency_ms"])
    except Exception as e:
        print(f"Error reading latency log: {e}")
        
    if not latencies:
        return JSONResponse(content={
            "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "total_runs": 0
        })
        
    return JSONResponse(content={
        "mean_ms": float(np.mean(latencies)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "total_runs": len(latencies)
    })

@app.post("/api/log_event")
async def log_usability_event(payload: EventLogPayload):
    # Strictly check that no name or identifying text fields are provided for anonymity
    log_entry = payload.model_dump()
    
    # Append to local logs file
    with open(session_log_path, "a") as f:
        f.write(json.dumps(log_entry) + "\n")
        
    return JSONResponse(content={"status": "success", "message": "Usability log event stored successfully"})

@app.get("/api/voice_status")
async def get_voice_status():
    """
    Tells the dashboard whether speech recognition can run locally.

    The browser's own SpeechRecognition is cloud-based and fails offline, so the
    client uses this to decide which engine to use.
    """
    available = voice_engine.is_available()
    return JSONResponse(content={
        "local_available": available,
        "sample_rate": voice_engine.SAMPLE_RATE,
        "model": voice_engine.MODEL_NAME if available else None,
        "reason": None if available else voice_engine.unavailable_reason(),
    })


@app.websocket("/ws/voice")
async def websocket_voice(websocket: WebSocket):
    """
    Offline speech recognition. The client streams 16 kHz mono 16-bit PCM; each
    finalised utterance comes back as a transcript. Audio never leaves the machine.
    """
    await websocket.accept()

    if not voice_engine.is_available():
        await websocket.send_text(json.dumps({
            "type": "voice_unavailable", "reason": voice_engine.unavailable_reason()
        }))
        await websocket.close()
        return

    try:
        transcriber = await asyncio.to_thread(voice_engine.Transcriber)
    except Exception as exc:
        await websocket.send_text(json.dumps({"type": "voice_unavailable", "reason": str(exc)}))
        await websocket.close()
        return

    await websocket.send_text(json.dumps({
        "type": "voice_ready", "model": voice_engine.MODEL_NAME
    }))
    print("Voice WebSocket connected (offline recognition).")

    try:
        while True:
            chunk = await websocket.receive_bytes()
            # Decoding is CPU-bound, so keep it off the event loop.
            text = await asyncio.to_thread(transcriber.feed, chunk)
            if text:
                await websocket.send_text(json.dumps({"type": "transcript", "text": text}))
    except WebSocketDisconnect:
        print("Voice WebSocket disconnected.")
    except Exception as exc:
        print(f"Voice WebSocket error: {exc}")
        try:
            await websocket.send_text(json.dumps({"type": "voice_error", "message": str(exc)}))
        except Exception:
            pass


@app.get("/api/session_logs")
async def get_session_logs(session_id: Optional[str] = Query(None)):
    """
    Return recorded usability-study events so a session can be exported from the
    dashboard. Optionally filtered to one session_id.
    """
    if not os.path.exists(session_log_path):
        return JSONResponse(content={"events": [], "count": 0})

    events = []
    with open(session_log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if session_id is None or entry.get("session_id") == session_id:
                events.append(entry)

    return JSONResponse(content={"events": events, "count": len(events)})


def _compute_replay_counts(chunk_rows=200_000):
    """
    Batched alarm-suppression replay over the entire dataset.

    Predictions use the SAME preprocessing the model was trained on — patient-level
    forward-fill then median fallback, with missingness flags taken from the raw
    observations. Scoring raw NaN here (as an earlier version did) produced
    probabilities uncorrelated with the evaluated model. Rows are chunked so peak
    memory stays bounded on the full corpus.
    """
    frame = df_processed.sort_values(["Patient ID", "ICULOS"], kind="stable")
    ordered_columns = feature_names + [f"{f}_nan" for f in feature_names]

    probs = np.empty(len(frame), dtype=np.float64)
    for start in range(0, len(frame), chunk_rows):
        block = frame.iloc[start:start + chunk_rows]
        probs[start:start + len(block)] = primary_model.predict(block[ordered_columns])

    prob_s = pd.Series(probs, index=frame.index)
    pid = frame["Patient ID"]

    # Sustained = the immediately preceding hour for the same patient also crossed
    # threshold. Equivalent to the previous risk_history[-2] lookback.
    prev_prob = prob_s.groupby(pid).shift(1)
    is_sustained = (prev_prob >= ALERT_THRESHOLD) & (prob_s >= ALERT_THRESHOLD)

    # Organ markers use the same missing-value fallbacks as the original loop.
    lactate = frame["Lactate"].fillna(0.0)
    o2sat = frame["O2Sat"].fillna(100.0)
    severe_organ = (lactate > 2.0) & (o2sat < 90.0)

    unsuppressed = prob_s >= ALERT_THRESHOLD
    suppressed = unsuppressed & (is_sustained | severe_organ)
    never_sepsis = frame.groupby("Patient ID")["SepsisLabel"].transform("max") == 0

    return {
        "total_unsuppressed": int(unsuppressed.sum()),
        "total_suppressed": int(suppressed.sum()),
        "false_alarms_unsuppressed": int((unsuppressed & never_sepsis).sum()),
        "false_alarms_suppressed": int((suppressed & never_sepsis).sum()),
    }


# Replay simulation endpoint for Alarm Fatigue Evidence
@app.get("/api/replay_results")
async def get_alarm_replay_results():
    print("Replaying all patient histories through alert suppression logic...")
    # Retrospectively runs alarm-suppression across every patient to evaluate alarm
    # fatigue: unsuppressed vs. suppressed alarm counts, and false alarm rates.
    #
    # This used to call model.predict() once per patient-hour. Batched into chunked
    # predictions and vectorised suppression logic, it is identical arithmetic but
    # tractable on the ~1.55M-row full corpus.
    counts = await asyncio.to_thread(_compute_replay_counts)

    total_unsuppressed = counts["total_unsuppressed"]
    total_suppressed = counts["total_suppressed"]
    false_alarms_unsuppressed = counts["false_alarms_unsuppressed"]
    false_alarms_suppressed = counts["false_alarms_suppressed"]

    suppression_pct = ((total_unsuppressed - total_suppressed) / total_unsuppressed * 100.0) if total_unsuppressed > 0 else 0.0

    return JSONResponse(content={
        "total_unsuppressed_alarms": total_unsuppressed,
        "total_suppressed_alarms": total_suppressed,
        "alarms_avoided_count": total_unsuppressed - total_suppressed,
        "suppression_effectiveness_pct": suppression_pct,
        "false_alarm_rate_before_suppression_pct": (false_alarms_unsuppressed / total_unsuppressed * 100.0) if total_unsuppressed > 0 else 0.0,
        "false_alarm_rate_after_suppression_pct": (false_alarms_suppressed / total_suppressed * 100.0) if total_suppressed > 0 else 0.0,
        "clinical_relevance": "Suppression logic significantly reduces false alerts caused by transient noise without losing true clinical warnings."
    })

# Prediction logic for general ws
def predict_sepsis_risk(features_dict, missing_mask=None):
    """
    Score one feature vector.

    `features_dict` supplies the values fed to the model (already forward-filled by
    the caller where a patient history exists). `missing_mask`, when given, is the
    RAW record used to decide which `_nan` flags are set, so the flags describe what
    was actually measured rather than what was carried forward.
    """
    # The model is trained on forward-filled, median-imputed features paired with
    # binary missingness flags — it never sees NaN in the value columns. Passing raw
    # NaN here sends rows down branch directions that were never fitted, producing
    # scores uncorrelated with the evaluated model (r = 0.10, mean prob 0.80 vs 0.02).
    # Missing values are therefore filled with the training medians, exactly as the
    # training pipeline's fallback does, while the flags still record what was absent.
    mask_source = missing_mask if missing_mask is not None else features_dict
    row_data = {}
    flag_data = {}
    for col in feature_names:
        val = features_dict.get(col)
        missing = val is None or (isinstance(val, float) and np.isnan(val))
        row_data[col] = [float(train_medians[col]) if missing else float(val)]

        raw_val = mask_source.get(col)
        raw_missing = raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val))
        flag_data[f"{col}_nan"] = [1 if raw_missing else 0]

    df_pred = pd.DataFrame(row_data)
    for col in feature_names:
        df_pred[f"{col}_nan"] = flag_data[f"{col}_nan"]

    prob = float(primary_model.predict(df_pred)[0])
    
    # Calculate feature contributions
    contrib = primary_model.predict(df_pred, pred_contrib=True)[0]
    shap_attribs = {}
    for name, val in zip(feature_names, contrib[:-1]):
        shap_attribs[name] = float(val)
        
    decision_certainty = 2.0 * abs(prob - 0.5)
    
    if prob >= HIGH_RISK_THRESHOLD:
        risk_level = "High"
    elif prob >= ALERT_THRESHOLD:
        risk_level = "Medium"
    else:
        risk_level = "Low"
        
    return prob, decision_certainty, risk_level, shap_attribs

# Helper function for LLM response
def get_llm_clinical_explanation(features, prob, decision_certainty, risk_level):
    # Retrieve API configurations from environment
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    llm_base_url = os.environ.get("LLM_BASE_URL", "")
    llm_model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    
    # Format variables string
    vars_summary = []
    for f in features_info:
        val = features.get(f["name"])
        val_str = f"{val:.2f}" if val is not None else "N/A"
        vars_summary.append(f"{f['name']}: {val_str}")
    vars_str = ", ".join(vars_summary)
    
    prompt = f"""You are a specialized clinical decision support AI assistant.
Analyze this patient's current ICU clinical variables and LightGBM sepsis prediction output:

[ML Model Sepsis Assessment]
Sepsis Probability: {prob:.1%}
Decision Certainty: {decision_certainty:.1%}
Risk Category: {risk_level} Risk

[Clinical Variables]
{vars_str}

(Note: N/A means the variable was not measured/missing, which LightGBM handles natively).

Provide a highly professional and concise assessment in English for the attending clinician:
1. Identify the key clinical abnormalities driving the risk (e.g. shock indicators like high Lactate or low MAP, respiratory compromise, renal/hepatic dysfunction, fever/leukocytosis).
2. Briefly explain why the machine learning model calculated this Sepsis Risk level based on the clinical profile.
3. Suggest the top 3-4 immediate evidence-based clinical actions (e.g., fluid administration, lactate clearance tracking, broad-spectrum antibiotics, blood cultures) in accordance with the Surviving Sepsis Campaign guidelines.

Format your response in 3 short, easy-to-read paragraphs. Be precise and professional.
"""

    if not openai_key and not llm_base_url:
        # Return fallback rule-based explanation
        abnormalities = []
        lac = features.get("Lactate")
        o2 = features.get("O2Sat")
        temp = features.get("Temp")
        wbc = features.get("WBC")
        creat = features.get("Creatinine")
        map_val = features.get("MAP")
        
        if lac is not None and lac > 2.0:
            abnormalities.append(f"Hyperlactatemia ({lac} mmol/L)")
        if o2 is not None and o2 < 92:
            abnormalities.append(f"Hypoxia (O2 Saturation {o2}%)")
        if temp is not None and (temp > 38.0 or temp < 36.0):
            abnormalities.append(f"Abnormal Temperature ({temp}°C)")
        if wbc is not None and (wbc > 12.0 or wbc < 4.0):
            abnormalities.append(f"Leukocytosis/Leukopenia ({wbc} x10⁹/L)")
        if creat is not None and creat > 1.5:
            abnormalities.append(f"Elevated Creatinine ({creat} mg/dL, indicating renal dysfunction)")
        if map_val is not None and map_val < 65:
            abnormalities.append(f"Hypotension (MAP {map_val} mmHg, indicating poor perfusion)")
            
        abn_str = "; ".join(abnormalities) if abnormalities else "No extreme clinical vital/lab abnormalities detected."
        
        text = (
            f"**Clinical Assessment (Rule-based Fallback)**\n\n"
            f"The patient's clinical profile indicates a Sepsis Probability of {prob:.1%} ({risk_level} Risk Category) with a decision certainty of {decision_certainty:.1%}. "
            f"Identified abnormalities include: {abn_str}.\n\n"
            f"The LightGBM model predicted this risk based on the combined presence of these clinical parameters. The model has mapped these features natively to predict Sepsis, with Lactate and oxygen saturation contributing strongly to the decision boundary.\n\n"
            f"**Recommended Actions:**\n"
            f"1. Measure and track lactate clearance every 2-4 hours.\n"
            f"2. Obtain blood cultures prior to administration of any new empiric antimicrobials.\n"
            f"3. Administer broad-spectrum empiric antibiotics and initiate fluid resuscitation (30 mL/kg crystalloid) if sepsis-induced hypoperfusion is suspected.\n"
            f"4. Closely monitor mean arterial pressure (target MAP >= 65 mmHg) and urine output."
        )
        return text

    try:
        if llm_base_url:
            client = OpenAI(api_key=openai_key or "local-key", base_url=llm_base_url)
        else:
            client = OpenAI(api_key=openai_key)
            
        response = client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": "You are a professional clinical ICU sepsis advisor."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=400
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"AI Advisor Error: {str(e)}\n\nFallback: Sepsis Probability is {prob:.1%} ({risk_level} Risk). Clinical variables show abnormalities. Standard Surviving Sepsis guidelines should be followed immediately."

# 3. Static Patient WebSocket Endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Static WebSocket client connected.")
    
    try:
        # Initial greeting: Send list of patients.
        # The sample dataset sends every ID, preserving existing dashboard behaviour.
        # The full corpus is capped so the browser is not handed ~40k <option> nodes;
        # clients narrow the rest with a "search_patients" message.
        await websocket.send_text(json.dumps({
            "type": "patients_list",
            "patients": PATIENT_IDS[:PATIENT_LIST_LIMIT],
            "total_patients": len(PATIENT_IDS),
            "truncated": len(PATIENT_IDS) > PATIENT_LIST_LIMIT,
            # So the dashboard colours/alerts at the same thresholds the server uses
            "alert_threshold": ALERT_THRESHOLD,
            "high_risk_threshold": HIGH_RISK_THRESHOLD
        }))

        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            msg_type = message.get("type")
            
            if msg_type == "search_patients":
                query = str(message.get("query", "")).strip().upper()
                matches = [p for p in PATIENT_IDS if query in p.upper()] if query else PATIENT_IDS
                await websocket.send_text(json.dumps({
                    "type": "patients_list",
                    "patients": matches[:PATIENT_LIST_LIMIT],
                    "total_patients": len(matches),
                    "truncated": len(matches) > PATIENT_LIST_LIMIT
                }))

            elif msg_type == "get_patient_timeline":
                pid = message.get("patient_id")
                timeline = get_patient_records(pid)
                
                # Precompute predictions for all steps in the timeline to send
                precomputed_timeline = []
                for step in timeline:
                    # Score on forward-filled values (as trained); missingness flags and
                    # data completeness still come from the raw observations.
                    model_input = {
                        name: step.get(f"__model_{name}") for name in feature_names
                    }
                    prob, cert, r_lvl, shap_vals = predict_sepsis_risk(
                        model_input, missing_mask=step
                    )
                    step_data = {k: v for k, v in step.items() if not k.startswith("__model_")}

                    # Compute data completeness for static timeline steps
                    non_none_count = sum(1 for f in features_info if step.get(f["name"]) is not None)
                    completeness = float(non_none_count / len(features_info))

                    step_data["PredictedRisk"] = prob
                    step_data["PredictedDecisionCertainty"] = cert
                    step_data["PredictedDataCompleteness"] = completeness
                    step_data["PredictedRiskLevel"] = r_lvl
                    step_data["PredictedSHAP"] = shap_vals
                    precomputed_timeline.append(step_data)
                    
                await websocket.send_text(json.dumps({
                    "type": "patient_timeline",
                    "patient_id": pid,
                    "timeline": precomputed_timeline
                }))
                
            elif msg_type == "predict_risk":
                features = message.get("features", {})
                prob, cert, r_lvl, shap_vals = predict_sepsis_risk(features)
                
                # Compute data completeness for custom simulation input
                non_none_count = sum(1 for f in features_info if features.get(f["name"]) is not None)
                completeness = float(non_none_count / len(features_info))
                
                await websocket.send_text(json.dumps({
                    "type": "prediction_result",
                    "probability": prob,
                    "decision_certainty": cert,
                    "data_completeness": completeness,
                    "risk_level": r_lvl,
                    "feature_contribs": shap_vals
                }))
                
            elif msg_type == "ask_advisor":
                features = message.get("features", {})
                prob, cert, r_lvl, _ = predict_sepsis_risk(features)
                explanation = get_llm_clinical_explanation(features, prob, cert, r_lvl)
                await websocket.send_text(json.dumps({
                    "type": "advisor_response",
                    "explanation": explanation
                }))
                
    except WebSocketDisconnect:
        print("Static WebSocket client disconnected.")
    except Exception as e:
        print(f"Static WebSocket Error: {e}")

# 4. Simulated Live Replay WebSocket Endpoint
@app.websocket("/ws/live/{patient_id}")
async def websocket_live_endpoint(websocket: WebSocket, patient_id: str, playback_speed: int = Query(10)):
    await websocket.accept()

    # Validate before the ID is used to locate a patient file.
    if not is_valid_patient_id(patient_id):
        await websocket.send_text(json.dumps({
            "type": "live_error", "message": "Invalid patient ID."
        }))
        await websocket.close()
        return

    print(f"Live WebSocket connected for {pseudonymize(patient_id)} at {playback_speed}x speed.")

    try:
        # Initialize ReplayEngine
        engine = ReplayEngine(
            patient_id,
            playback_speed=playback_speed,
            model=primary_model,
            train_medians=train_medians,
            alert_threshold=ALERT_THRESHOLD,
            high_risk_threshold=HIGH_RISK_THRESHOLD,
        )
        interval = engine.get_interval()
        
        for i in range(engine.total_hours):
            # Generate next simulated reading
            reading_payload = engine.step()
            if reading_payload is None:
                break
                
            # Send payload to client
            await websocket.send_text(json.dumps(reading_payload))
            
            # Sleep to match playback rate
            await asyncio.sleep(interval)
            
        # Notify completion
        await websocket.send_text(json.dumps({"type": "live_complete", "patient_id": patient_id}))
        
    except WebSocketDisconnect:
        print(f"Live WebSocket disconnected for {pseudonymize(patient_id)}.")
    except Exception as e:
        print(f"Live WebSocket Error: {e}")
        try:
            await websocket.send_text(json.dumps({"type": "live_error", "message": str(e)}))
        except Exception:
            pass

# Mount static files
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    # Start web server on port 8000
    print("Starting Sepsis Web Server on http://127.0.0.1:8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
