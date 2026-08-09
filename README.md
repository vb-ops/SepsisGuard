# SepsisGuard: Real-Time Early Sepsis Prediction & Clinician Decision Support System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green.svg)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-orange.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**SepsisGuard** is an AI-driven clinical decision support system (CDSS) prototype for early sepsis detection in intensive care unit (ICU) patients. Built on a sample of the **PhysioNet/CinC Challenge 2019 dataset**, it combines a native missing-value LightGBM classifier with an interactive Human-Computer Interaction (HCI) optimized web dashboard, real-time WebSocket streaming, local SHAP explainability, alarm fatigue suppression, and automated clinical usability logging.

---

## 🌟 Key Features

- **Native LightGBM Classifier**: Trained on 22 ICU vitals and lab measurements, each paired with a binary missingness-indicator flag (44 model inputs total). Handles sparse clinical data without discarding the information carried by *which* labs were ordered.
- **HCI Progressive Disclosure Interface**:
  - **Left Column**: At-a-glance patient identity, bedside vitals overview with abnormal alerts, and ICU stay timeline slider.
  - **Center Column**: Sepsis Risk radial gauge, decision certainty meter, data completeness indicator, interactive "What-If" clinical simulation panel, and 12-hour risk trajectory canvas.
  - **Right Column**: Real-time SHAP feature attribution bar chart, active expandable clinical alert cards, AI Clinical Advisor (LLM with rule-based offline fallback), and immediate protocol ordering buttons (blood cultures, fluids, empiric antibiotics, dismissal).
- **Simulated Live Replay Engine**: Chronologically streams retrospective patient timelines at 1x, 10x, or 60x speed over WebSockets using **causal-only rolling state imputation** to prevent target leakage, while logging end-to-end inference latency.
- **Alarm Fatigue Suppression**: Filters out transient vital sign spikes. Alarms fire only if sepsis risk ($\ge 0.3$) is sustained for 2+ consecutive hours, or is accompanied by severe organ dysfunction indicators (Lactate $> 2.0$ mmol/L **and** $\text{O}_2\text{Sat} < 90\%$).
- **Usability & Rigor Study Framework**:
  - **Study Mode Toggle**: Switch between the 3-column HCI layout and a flat 1-column baseline layout for counterbalanced same-task usability testing.
  - **Anonymized Usability Logging**: Records session events, layout conditions, task categories, and millisecond timestamps to `session_logs.jsonl`, exportable as JSON from the Study Info panel.
  - **In-app evidence panels**: Alarm-suppression replay, label-leakage audit, and inference-latency percentiles are rendered live from their API endpoints rather than quoted from a static document.
- **Fully Offline-Capable Front-End**: Fonts (Outfit) and icons (Font Awesome 6.4.0 Solid) are vendored into `static/vendor/` — the dashboard contacts **no external hosts at runtime** and renders correctly on an air-gapped ICU machine. Total vendored payload ~289 KB.
- **Accessibility & Interaction**:
  - Risk/alert status is an ARIA live region, so changes are announced rather than only shown.
  - Full keyboard operation: `/` focus patient filter, `Space` play/pause replay, `←`/`→` step the timeline, `L` toggle layout, `M` mute voice, `?` open study info, `Esc` close dialogs.
  - Dialogs trap Tab focus and restore focus to their trigger on close; `prefers-reduced-motion` is respected.
  - Non-blocking toast notifications replace `window.alert()`, which previously froze an in-flight replay stream.
- **VS Code & GitHub Ready**: Pre-configured with `.vscode` launch configurations, task runners, relative pathing, and standard dependency files.

---

## 📦 Dataset Scope — Read This Before Citing Results

The model is trained on **`data/PhysioNet2019_Combined_SetsAB.xlsx`**, sheet `Combined_Data`. The source is the PhysioNet/CinC Challenge 2019 (Training Sets A + B), but the shipped workbook is a **sample extract, not the full challenge corpus**:

| Property | Value |
|---|---|
| Rows in `Combined_Data` | **10,000** hourly observations |
| Unique patients | **232** (116 Set A, 116 Set B) |
| Sepsis-positive rows | **714** (7.1%) |
| Patients who ever develop sepsis | **30** of 232 |
| Clinical variables used | 22 (+22 missingness flags) |

The workbook's own `Overview` sheet describes a larger source of 421,034 rows; that description refers to the upstream dataset, **not** to the 10,000 rows actually present in the file. The active mode is recorded in `metrics_summary.json` and `run_config.json`.

**Implication:** with only 30 ever-sepsis patients — roughly 6 of which land in any given 20% test split — all confidence intervals below are wide and the subgroup analyses are fragile. Treat these numbers as a working pipeline demonstration, not as a validated performance claim.

### Scaling up to the full corpus

`dataset.py` is the single source of truth for loading, and switches between two sources without any other code change:

| Mode | Source | Scale |
|---|---|---|
| `sample` (default) | `data/PhysioNet2019_Combined_SetsAB.xlsx` | 10,000 rows / 232 patients |
| `full` | Per-patient `.psv` files under `data/physionet2019/` | ~1.55M rows / ~40,336 patients |

To use the complete challenge data:

1. Download `training_setA.zip` and `training_setB.zip` from
   [physionet.org/content/challenge-2019](https://physionet.org/content/challenge-2019/).
2. Extract both into `data/physionet2019/`, giving `training/` (Set A) and `training_setB/` (Set B).
3. Run with the mode switched on:

```bash
SEPSISGUARD_DATASET_MODE=full python evaluation.py
```

On Windows PowerShell:

```powershell
$env:SEPSISGUARD_DATASET_MODE = "full"; python evaluation.py
```

The first full-mode run reads ~40k `.psv` files and caches the assembled corpus to
`data/_full_corpus_cache.parquet`; subsequent runs load that directly. Both modes are
normalised to one canonical schema, and the 22 feature names are deliberately identical
to the PhysioNet PSV column names, so no renaming is needed in `full` mode.

**Switching modes does not change `sample` results.** The refactor was verified to
reproduce all 65 numeric fields in `metrics_summary.json` bit-for-bit.

| Environment variable | Default | Purpose |
|---|---|---|
| `SEPSISGUARD_DATASET_MODE` | `sample` | `sample` or `full` |
| `SEPSISGUARD_PSV_ROOT` | `data/physionet2019` | Where the extracted PSV set directories live |
| `SEPSISGUARD_PATIENT_LIST_LIMIT` | `1000` | Max patient IDs pushed to the browser at once |

### Expected result when you scale up

AUROC will very likely **drop** from `0.943` into roughly the `0.75–0.85` range. High
discrimination measured over 30 ever-sepsis patients is optimistic; a lower number on
~40,000 patients is the more trustworthy result. Two things become possible only at
full scale:

- **External validation** — train on Set A (Hospital A), test on Set B (Hospital B), rather than a random split within one pooled sample.
- **A decisive NEWS2 comparison** — the current `p = 0.160` reflects a test split containing roughly 6 septic patients, not genuine equivalence.

---

## 📊 Model & Evaluation Results

Primary run: patient-level stratified 80/20 split (split seed 42, model seed 42; 185 train / 47 test patients; 8,018 / 1,982 rows), 1,000 paired bootstrap resamples. Regenerate with `python evaluation.py`; all values below are read directly from `metrics_summary.json`.

### Discrimination

| Metric | LightGBM (SepsisGuard) | Simplified NEWS2 | Simplified qSOFA |
|---|---|---|---|
| **AUROC (95% CI)** | **`0.943 (0.915–0.965)`** | `0.928 (0.901–0.952)` | `0.831 (0.794–0.863)` |
| **AUPRC (95% CI)** | **`0.870 (0.824–0.912)`** | `0.778` | `0.430` |
| **Brier Score** | **`0.018 (0.014–0.024)`** | — | — |

Across the 5 evaluation seeds `[42, 100, 2026, 999, 123]`, mean AUROC is `0.931 ± 0.010` and mean AUPRC is `0.849 ± 0.011`.

### Comparison Against Clinical Baselines

| Comparison | AUROC Difference (95% CI) | Adjusted p-value | Conclusion |
|---|---|---|---|
| SepsisGuard vs. Simplified qSOFA | `+0.111 (0.081 – 0.144)` | `< 0.001` | **Significant improvement** |
| SepsisGuard vs. Simplified NEWS2 | `+0.014 (−0.007 – 0.038)` | `0.160` | **No significant difference** |

> **Honest reading of this result:** SepsisGuard clearly outperforms simplified qSOFA. It does **not** outperform simplified NEWS2 on this sample — the difference CI straddles zero and the p-value is nowhere near significance. Any writeup should state this plainly rather than claiming superiority over both baselines.

*p-values use two-sided paired bootstrap with Holm-Bonferroni correction across 6 comparisons. With 1,000 resamples the smallest resolvable p-value is `0.001`; comparisons reported as `< 0.001` hit that floor and cannot be quoted more precisely (e.g. as `1e-12`).*

### Operating Point (threshold = 0.30)

| Sensitivity | Specificity |
|---|---|
| `77.4%` | `99.9%` |

### Subgroup Performance (AUROC)

| Subgroup | N rows | Positive cases | AUROC (95% CI) |
|---|---|---|---|
| Age < 65 | 1,019 | 85 | `0.931 (0.888–0.967)` |
| Age ≥ 65 | 963 | 74 | `0.952 (0.916–0.986)` |
| Female | 1,318 | 57 | `0.950 (0.909–0.984)` |
| Male | 664 | 102 | `0.936 (0.899–0.966)` |

### Explainability Verification

- **SHAP top-5 features**: Lactate, ICULOS, WBC, O₂Sat, Glucose
- **Cohen's *d* top-5 (from workbook)**: Lactate, O₂Sat, Creatinine, Bilirubin_total, WBC
- **Agreement**: 3 of 5 (Lactate, WBC, O₂Sat). Creatinine and Bilirubin_total rank highly by effect size but not by SHAP.
- **SHAP stability** (mean Spearman rank-correlation under 1% σ input noise): `0.887`

### Seeding & Reproducibility

Both the train/test split and the LightGBM model use **seed 42** for the primary run; `metrics_summary.json` and `run_config.json` record `split_seed` and `model_seed` separately so the two are never conflated. The multi-seed sweep builds its hyperparameters per iteration, so no seed leaks between runs.

---

## 📁 Repository Structure

```
SepsisGuard/
├── .vscode/
│   ├── launch.json          # VS Code F5 debug configurations
│   ├── settings.json        # Python settings and file filters
│   └── tasks.json           # VS Code task runners
├── data/
│   ├── PhysioNet2019_Combined_SetsAB.xlsx  # Dataset workbook (sample extract)
│   └── physionet2019/       # Optional: extracted full PSV corpus (git-ignored)
├── static/
│   ├── index.html           # Clinician Dashboard HTML structure
│   ├── style.css            # Dark glassmorphism theme CSS
│   ├── client.js            # WebSockets client & rendering engine
│   └── vendor/              # Locally vendored fonts & icons (see vendor/README.md)
├── dataset.py               # Data loading, feature schema & sample/full mode switch
├── app.py                   # FastAPI server & REST/WebSocket routes
├── evaluation.py            # Retrospective metrics & bootstrap pipeline
├── live_stream.py           # ReplayEngine for streaming live patient timelines
├── metrics_summary.json     # Generated: performance metrics, CIs, subgroups, XAI
├── run_config.json          # Generated: split sizes, features, hyperparameters
├── leakage_audit.json       # Generated: SOFA-feature label leakage audit
├── session_logs.jsonl       # Generated: anonymized usability study events
├── latency_log.jsonl        # Generated: end-to-end inference latency samples
├── requirements.txt         # Project Python dependencies
├── .gitignore               # Git ignore rules for logs and cache
└── README.md                # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- Python 3.10 or higher installed.
- Git installed.

### 2. Installation
```bash
git clone https://github.com/vb-ops/SepsisGuard.git
cd SepsisGuard

# Create and activate virtual environment (optional but recommended)
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 3. Running in VS Code
1. Open the repository folder in **VS Code**: `code .`
2. Press **`F5`** and select **`Python: SepsisGuard Server (FastAPI)`**.
3. Navigate to **`http://127.0.0.1:8000`**.

### 4. Running from Command Line
```bash
python app.py
```

The server trains the primary LightGBM model in memory on startup (~15 s), then serves the dashboard. To regenerate the statistical JSON summaries:

```bash
python evaluation.py
```

### 5. API Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/metrics` | Full metrics summary (AUROC/AUPRC/CIs/subgroups/XAI) |
| `GET /api/run_config` | Split sizes, feature list, missingness rates, hyperparameters |
| `GET /api/leakage_audit` | SOFA-feature label leakage correlations |
| `GET /api/latency_stats` | Inference latency mean/p50/p95/p99 |
| `GET /api/replay_results` | Alarm suppression effectiveness across all patients |
| `POST /api/log_event` | Append an anonymized usability study event |
| `GET /api/session_logs` | Recorded study events for export (`?session_id=` to filter) |
| `WS /ws` | Static patient review: timelines, what-if prediction, advisor, patient search |
| `WS /ws/live/{patient_id}?playback_speed=N` | Simulated live replay stream |

---

## 🔑 Environment Variables (Optional)

SepsisGuard ships with an offline rule-based advisor fallback that works with no configuration. To enable generative AI consultation via OpenAI or a local LLM (e.g. Ollama):

```bash
# For OpenAI API:
set OPENAI_API_KEY=your_openai_api_key_here

# For Local Ollama / Custom Endpoint:
set LLM_BASE_URL=http://localhost:11434/v1
set LLM_MODEL=qwen2.5
```

---

## 🛡️ Disclaimer & Research Notice

> **IMPORTANT**: SepsisGuard is a research prototype developed for algorithm validation, XAI evaluation, and human-factors clinical simulation. It is trained on a retrospective data sample of 232 patients and is **not cleared for live diagnostic deployment or unmonitored clinical usage**.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
