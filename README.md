# SepsisGuard

**SepsisGuard** is an offline clinical decision support prototype for early sepsis detection in
ICU patients. It pairs a LightGBM classifier trained on the PhysioNet/CinC Challenge 2019 data
with a browser dashboard offering live patient replay, SHAP explanations, alarm-fatigue
suppression, hands-free voice control and a usability-study harness.

> **Fully offline at runtime by design.** Nothing in this codebase makes an outbound network
> call while running. The LLM advisor path has been removed and the browser's cloud-based speech
> recognition fallback has been removed — the advisor and voice input only ever run locally.

> **Research prototype.** Trained on retrospective data. **Not cleared for live diagnostic
> deployment or unmonitored clinical use.** See [Limitations](#limitations).

---

## Architecture

| Component | Role |
|---|---|
| `app.py` | FastAPI server: REST endpoints, WebSockets, model loading, auth, lifecycle |
| `dataset.py` | Single source of truth for data loading; switches between sample and full corpus |
| `evaluation.py` | Retrospective metrics, bootstrap CIs, threshold selection, calibration, external validation |
| `live_stream.py` | `ReplayEngine` — streams a patient timeline hour by hour with causal-only imputation |
| `alerting.py` | The alarm-suppression rule, defined once and shared by batch and streaming paths |
| `voice_engine.py` | Offline speech recognition via Vosk |
| `static/` | Dashboard: HTML, CSS, client JS, voice modules, locally vendored fonts and icons |

**Model.** LightGBM over 22 ICU vitals and labs, each paired with a binary missingness flag
(44 inputs). Missingness is signal — which labs a clinician ordered carries information — so
it is modelled explicitly rather than imputed away.

**Dataset modes.** `sample` (default) uses the bundled 232-patient Excel extract for fast setup.
`full` uses the complete ~40,336-patient PhysioNet corpus from per-patient `.psv` files. Results
are written to separate files per mode so they can never be confused.

**Live replay.** Streams a retrospective timeline at 1x/10x/60x over a WebSocket, forward-filling
only from past observations so no future information leaks into a prediction.

**Voice.** Recognition runs locally with Vosk. Audio never leaves the machine.

---

## Prerequisites

- **Python 3.10+** (developed against 3.13)
- ~2 GB free disk for dependencies, plus ~39 MB for the voice model and ~322 MB if you use the
  full PhysioNet corpus

---

## Installation

### Standard (machine with internet)

```bash
python -m venv .venv
```
```bash
# Windows
.venv\Scripts\Activate.ps1
```
```bash
# Linux / macOS
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```

### Air-gapped install

`pip` itself needs to reach PyPI, so **running `pip install -r requirements.txt` directly on the
air-gapped machine will fail.** Build a wheelhouse on a networked machine first and carry it
across.

On a machine **with** internet access:

```bash
pip download -r requirements.txt -d wheelhouse/
```

Transfer `wheelhouse/` and `requirements.txt` to the air-gapped machine, then:

```bash
pip install --no-index --find-links=wheelhouse -r requirements.txt
```

Every dependency is pinned to an exact version so the wheelhouse and the offline install cannot
drift apart.

### Fetch model files before going offline

Two artefacts are downloaded once, ahead of time, and must be present on disk before the machine
is disconnected — same principle as the pip wheelhouse:

```bash
python scripts/fetch_voice_model.py
```
Downloads the ~39 MB Vosk speech model to `models/`. Without it, voice input is disabled (the app
still runs normally).

For the full corpus, download `training_setA` and `training_setB` from
[physionet.org/content/challenge-2019](https://physionet.org/content/challenge-2019/) into
`data/physionet2019/`. Without it, the app uses the bundled sample.

---

## Running

```bash
python app.py
```

or

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

The server trains the primary model in memory on startup (~15 s on the sample, a few minutes on
the full corpus), then serves the dashboard at **http://127.0.0.1:8000**.

### Auto-open browser

On startup the dashboard opens in your default browser automatically. This fires from the
FastAPI startup event — when the server is actually accepting connections, not after a guessed
delay. It is wrapped so a headless machine with no browser to launch logs a message instead of
failing. Disable with `SEPSISGUARD_AUTO_OPEN_BROWSER=false`.

### Auto-shutdown when the tab closes

The page holds a WebSocket (`/ws/heartbeat`) open for its lifetime. When it closes, the server
waits out a short grace period and then shuts down cleanly, clearing in-memory caches.

- A **page refresh** reconnects within the grace period, so it does not shut down.
- With **multiple tabs open**, closing one does not shut down — only the last one does.
- Shutdown is graceful (`should_exit`), so `session_logs.jsonl` and `latency_log.jsonl` are
  flushed and closed rather than truncated.
- The listening socket sets `SO_REUSEADDR` on POSIX, so the port is immediately reusable by a
  fresh run rather than being held in `TIME_WAIT`.
- The on-disk Parquet corpus cache is **retained** — it is expensive to rebuild and is not
  per-session state.

> ⚠️ **Intended for single-user local sessions only.** This is inappropriate for a shared
> multi-user server: one person closing their last tab would kill the process for everyone.
> Disable with `SEPSISGUARD_AUTO_SHUTDOWN_ON_CLOSE=false`.

---

## Environment variables

All optional — the app runs with none of them set.

| Variable | Default | Purpose |
|---|---|---|
| `SEPSISGUARD_DATASET_MODE` | `sample` | `sample` (bundled extract) or `full` (PhysioNet corpus) |
| `SEPSISGUARD_PSV_ROOT` | `data/physionet2019` | Where the extracted PSV set directories live |
| `SEPSISGUARD_VOICE_MODEL` | `models/vosk-model-small-en-us-0.15` | Offline speech model directory |
| `SEPSISGUARD_API_KEY` | *(unset)* | When set, required on `/api/*` and every WebSocket handshake. Unset means no auth |
| `SEPSISGUARD_CORS_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated allowed origins; `*` allows all |
| `SEPSISGUARD_PATIENT_LIST_LIMIT` | `1000` | Max patient IDs pushed to the browser at once |
| `SEPSISGUARD_AUTO_OPEN_BROWSER` | `true` | Open the dashboard in the default browser on startup |
| `SEPSISGUARD_AUTO_SHUTDOWN_ON_CLOSE` | `true` | Shut down when the last dashboard tab closes |
| `SEPSISGUARD_SHUTDOWN_GRACE_SECONDS` | `5` | Grace period before shutdown, so a refresh does not trigger it |
| `SEPSISGUARD_HOST` / `SEPSISGUARD_PORT` | `127.0.0.1` / `8000` | Bind address |
| `SEPSISGUARD_COHORT_CACHE_TTL` | `60` | Seconds to cache cohort-risk results |
| `SEPSISGUARD_COHORT_MAX_PATIENTS` | `500` | Cap on patients scored per cohort request |

---

## API

| Endpoint | Description |
|---|---|
| `GET /api/health` | Model loaded, dataset mode, patient count, thresholds, uptime, voice availability |
| `GET /api/metrics` | Full metrics summary: AUROC/AUPRC/CIs, subgroups, calibration, XAI |
| `GET /api/metrics_history` | Timestamped snapshots of previous evaluation runs (`?limit=N`) |
| `GET /api/cohort_risk` | Patients ranked by current risk for triage (`?limit=N`) |
| `GET /api/run_config` | Split sizes, feature list, hyperparameters, selected thresholds |
| `GET /api/leakage_audit` | SOFA-feature label-leakage correlations |
| `GET /api/latency_stats` | Inference latency mean/p50/p95/p99 |
| `GET /api/replay_results` | Alarm-suppression effectiveness across all patients |
| `GET /api/voice_status` | Whether local speech recognition is available, and why not if it isn't |
| `GET /api/session_logs` | Recorded usability-study events (`?session_id=` to filter) |
| `POST /api/log_event` | Append an anonymized usability-study event |
| `WS /ws` | Patient timelines, what-if prediction, advisor, patient search |
| `WS /ws/live/{patient_id}` | Simulated live replay stream (`?playback_speed=N`) |
| `WS /ws/voice` | Offline speech recognition: send 16 kHz mono PCM16, receive transcripts |
| `WS /ws/heartbeat` | Tab-lifetime signal used for auto-shutdown |

---

## Evaluation

```bash
python evaluation.py
```

Writes `metrics_summary.json`, `run_config.json`, `leakage_audit.json` and appends a snapshot to
`metrics_history.jsonl`. In `full` mode these carry a `_full` suffix so sample results are never
overwritten.

Includes patient-level stratified splits, 1,000 paired bootstrap resamples, Holm-Bonferroni
corrected baseline comparisons, multi-seed stability, decision-threshold selection on a held-out
validation split, calibration deciles, and cross-hospital external validation.

---

## Limitations

- **Alarm burden.** At the sensitivity-optimised threshold the model flags a large share of
  patient-hours with low positive predictive value. Suppression reduces this only modestly. Any
  real use must choose an operating point deliberately.
- **Site transfer.** Cross-hospital AUROC is materially lower than the within-corpus figure, and
  thresholds selected at one site need local recalibration at another.
- **Voice recognition** is English-only and depends on a small acoustic model; expect errors in
  noisy environments. Ordering commands always require spoken confirmation.

---

## License

MIT. See `LICENSE`.
