# SepsisGuard: Real-Time Early Sepsis Prediction & Clinician Decision Support System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green.svg)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-orange.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**SepsisGuard** is an AI-driven clinical decision support system (CDSS) prototype for early sepsis detection in intensive care unit (ICU) patients. Built on the **PhysioNet/CinC Challenge 2019 dataset**, it combines a native missing-value LightGBM classifier with an interactive Human-Computer Interaction (HCI) optimized web dashboard, real-time WebSocket streaming, local SHAP explainability, alarm fatigue suppression, and automated clinical usability logging.

It runs against either a bundled 232-patient sample (default, for fast setup) or the
complete 40,336-patient corpus. **Headline results below are from the full corpus:
AUROC `0.814`, significantly ahead of both simplified NEWS2 and qSOFA.**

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

Both `SEPSISGUARD_DATASET_MODE` and `SEPSISGUARD_PSV_ROOT` are listed with every other
setting under [Environment Variables](#-environment-variables-all-optional).

### What actually happened when we scaled up

This has now been run. The full corpus (1,552,210 rows / 40,336 patients) gives
**AUROC `0.814`**, down from `0.943` on the sample — as expected, and the more
trustworthy figure. See [Model & Evaluation Results](#-model--evaluation-results)
for the full numbers, including two findings the sample got wrong:

- The model **does** significantly outperform NEWS2 (`p < 0.001`), reversing the
  sample's `p = 0.160`.
- The inherited **0.30 decision threshold collapses to 5.1% sensitivity** at real
  prevalence and must be re-selected.

Results for both modes are kept side by side — `metrics_summary.json` (sample) and
`metrics_summary_full.json` (full corpus) — so neither overwrites the other, and the
dashboard always serves the set matching the mode it is running in.

Still outstanding at full scale:

- **External validation** — train on Set A (Hospital A), test on Set B (Hospital B), rather than a random split within one pooled corpus. The data now supports this; the pipeline does not implement it yet.

---

## 📊 Model & Evaluation Results

**Headline results are from the full PhysioNet/CinC 2019 corpus** — 1,552,210 rows across
40,336 patients, 2,932 of whom develop sepsis. Patient-level stratified 80/20 split
(split seed 42, model seed 42; 32,268 train / 8,068 test patients; 1,240,596 / 311,614 rows),
1,000 paired bootstrap resamples.

Reproduce with:

```bash
SEPSISGUARD_DATASET_MODE=full python evaluation.py
```

All values below are read directly from `metrics_summary_full.json`. The sample-mode
equivalents live in `metrics_summary.json` and are shown alongside for comparison,
because the difference between them is itself one of this project's findings.

### Discrimination

| Metric | LightGBM (SepsisGuard) | Simplified NEWS2 | Simplified qSOFA |
|---|---|---|---|
| **AUROC (95% CI)** | **`0.814 (0.808–0.820)`** | `0.624 (0.617–0.632)` | `0.579 (0.572–0.586)` |
| **AUPRC (95% CI)** | **`0.099 (0.094–0.105)`** | `0.029` | `0.022` |
| **Brier Score** | **`0.017 (0.017–0.018)`** | — | — |

Across the 5 evaluation seeds `[42, 100, 2026, 999, 123]`, mean AUROC is
`0.821 ± 0.006` and mean AUPRC is `0.098 ± 0.002`.

> **Reading AUPRC correctly.** AUPRC is prevalence-dependent and is *not* comparable
> across the two datasets. Sepsis prevalence is **1.80%** in the full corpus versus
> **7.14%** in the sample, so the random-chance AUPRC baseline differs accordingly:
>
> | | Prevalence (chance AUPRC) | Model AUPRC | Lift over chance |
> |---|---|---|---|
> | Full corpus | `0.018` | `0.099` | **5.5×** |
> | Sample | `0.071` | `0.870` | 12.2× |
>
> Quoting `0.870 → 0.099` as a tenfold collapse would be wrong. Real discrimination
> roughly halved; the rest of the change is the shift in class balance.

### Comparison Against Clinical Baselines

| Comparison | AUROC Difference (95% CI) | Adjusted p-value | Conclusion |
|---|---|---|---|
| SepsisGuard vs. Simplified qSOFA | `+0.235 (0.227 – 0.242)` | `< 0.001` | **Significant improvement** |
| SepsisGuard vs. Simplified NEWS2 | `+0.190 (0.182 – 0.198)` | `< 0.001` | **Significant improvement** |

> **This reverses the sample-mode conclusion.** On the 232-patient sample, SepsisGuard
> showed *no significant difference* from simplified NEWS2 (`+0.014`, CI `−0.007 – 0.038`,
> `p = 0.160`). On the full corpus it beats NEWS2 by `+0.190` with a CI nowhere near zero.
>
> The cause is that **the sample flattered the baselines far more than it flattered the
> model.** Moving to the full corpus, NEWS2's AUROC fell from `0.928` to `0.624` and
> qSOFA's from `0.831` to `0.579`, while the model fell only from `0.943` to `0.814`.
> A 232-patient sample was not remotely enough to rank these three predictors.

*p-values use two-sided paired bootstrap with Holm-Bonferroni correction across 6 comparisons. With 1,000 resamples the smallest resolvable p-value is `0.001`; comparisons reported as `< 0.001` hit that floor and cannot be quoted more precisely (e.g. as `1e-12`).*

### ⚠️ Operating Point — the 0.30 threshold does not transfer

| Threshold 0.30 | Full corpus | Sample |
|---|---|---|
| **Sensitivity** | **`5.1%`** | `77.4%` |
| **Specificity** | `99.6%` | `99.9%` |

**At the inherited 0.30 threshold the model detects only 5% of septic patient-hours on
real-world prevalence.** This is not a modelling failure — AUROC of `0.814` shows the
ranking is sound — it is a **calibration/threshold failure**. The threshold was chosen
against a sample with 7.14% prevalence; at the true 1.80% the model's probabilities sit
far lower, so a fixed 0.30 cut-off almost never fires.

Any deployment or write-up must **re-select the operating threshold on the full corpus**
against an explicit sensitivity target (sepsis screening normally prioritises
sensitivity over specificity). The alarm-suppression logic inherits the same 0.30
constant and needs re-tuning with it.

### Subgroup Performance (AUROC)

Every subgroup is now well-powered — 2,226–3,327 positive cases each, versus 57–102 on
the sample — so these are the first subgroup numbers worth interpreting.

| Subgroup | N rows | Positive cases | AUROC (95% CI) |
|---|---|---|---|
| Age < 65 | 159,716 | 2,861 | `0.814 (0.807–0.823)` |
| Age ≥ 65 | 151,898 | 2,692 | `0.813 (0.806–0.821)` |
| Female | 137,052 | 2,226 | `0.819 (0.810–0.827)` |
| Male | 174,562 | 3,327 | `0.810 (0.802–0.817)` |

Performance is essentially uniform across age and sex (spread of `0.009` AUROC, with
overlapping CIs) — no evidence of subgroup disparity at this scale.

### Explainability Verification

- **SHAP top-5 features**: ICULOS, HospAdmTime, Temp, HR, WBC
- **Cohen's *d* top-5 (from workbook)**: Lactate, O₂Sat, Creatinine, Bilirubin_total, WBC
- **Agreement**: 1 of 5 (WBC only)
- **SHAP stability** (mean Spearman rank-correlation under 1% σ input noise): `0.802`

> **Worth investigating:** the two strongest attributions on the full corpus are
> **ICULOS** (hours since ICU admission) and **HospAdmTime** (hospital→ICU delay) —
> both *timing* variables rather than physiology. On the sample, Lactate led instead.
> A model leaning primarily on how long a patient has been in the ICU is capturing a
> real epidemiological signal, but it is much weaker clinical justification than
> lactate or oxygenation, and it is worth confirming it is not a dataset artefact.

### Sample vs. Full Corpus — why the difference matters

| | Sample (232 patients) | Full corpus (40,336 patients) |
|---|---|---|
| Ever-sepsis patients | 30 | 2,932 |
| Model AUROC | `0.943 (0.915–0.965)` | `0.814 (0.808–0.820)` |
| CI width | `0.050` | `0.012` |
| Seed spread (AUROC std) | `± 0.010` | `± 0.006` |
| NEWS2 verdict | no significant difference | **model wins, `p < 0.001`** |
| Leakage audit | all six features **Medium** risk | all six features **Low** risk |

The sample did not merely produce noisier numbers — it produced **different conclusions**.
It overstated performance, understated the model's advantage over NEWS2, and flagged
label-leakage risk that disappears entirely at scale (e.g. O₂Sat's t=0 correlation with
the label falls from `−0.555` to `−0.009`). This is the clearest argument in the project
for evaluating on the full corpus.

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
├── metrics_summary.json     # Generated (sample mode): metrics, CIs, subgroups, XAI
├── metrics_summary_full.json# Generated (full mode): same, on all 40,336 patients
├── run_config.json          # Generated: split sizes, features, hyperparameters
├── run_config_full.json     # Generated: full-mode equivalent
├── leakage_audit.json       # Generated: SOFA-feature label leakage audit
├── leakage_audit_full.json  # Generated: full-mode equivalent
├── session_logs.jsonl       # Generated: anonymized usability study events
├── latency_log.jsonl        # Generated: end-to-end inference latency samples
├── requirements.txt         # Project Python dependencies
├── .gitignore               # Git ignore rules for venvs, logs and caches
├── .gitattributes           # Line-ending normalisation & binary/vendored asset rules
└── README.md                # Project documentation
```

Generated files (`*.json`, `*.jsonl`, `data/_full_corpus_cache.parquet`) are produced
by running the pipeline. The JSON summaries are committed so the dashboard has metrics
to display on a fresh clone without a full evaluation run first; the `.jsonl` logs and
the Parquet cache are git-ignored.

**Result files are per-mode.** A `full` run writes `*_full.json` and never overwrites
the sample results, and `app.py` serves whichever set matches the mode it is running
in — so the dashboard can never display full-corpus metrics beside a sample-trained
model.

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- **Python 3.10 or higher** (developed against 3.13).
- **Git**.
- No internet connection is required after install — fonts and icons are vendored locally.

### 2. Installation
```bash
git clone https://github.com/vb-ops/SepsisGuard.git
cd SepsisGuard
```

Create and activate a virtual environment (recommended — the app pins several
scientific packages):

```bash
python -m venv .venv
```

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

> **Install into the virtual environment, not your system Python.** A package
> installed globally will not be visible to the app. If in doubt, use
> `python -m pip install -r requirements.txt` with the venv active, and confirm with
> the verification step below.

### 3. Verify the install

```bash
python -c "import fastapi, uvicorn, lightgbm, pandas, numpy, scipy, sklearn, openpyxl, pyarrow, openai, pydantic; print('all dependencies OK')"
```

Then confirm the dataset loads and reports the expected shape:

```bash
python dataset.py
```

Expected output for the bundled sample:

```
rows      : 10,000
patients  : 232
positives : 714 rows
ever-sepsis patients: 30
```

### 4. Running in VS Code
1. Open the repository folder in **VS Code**: `code .`
2. Press **`F5`** and select **`Python: SepsisGuard Server (FastAPI)`**.
3. Navigate to **`http://127.0.0.1:8000`**.

### 5. Running from Command Line
```bash
python app.py
```

On startup the server trains the primary LightGBM model in memory (**~15 seconds** —
the dashboard is not reachable until this finishes). Watch for:

```
Primary model initialized successfully!
232 patients available.
Starting Sepsis Web Server on http://127.0.0.1:8000...
```

If `metrics_summary.json` or `run_config.json` are missing, the full evaluation
pipeline runs first, which takes considerably longer. To regenerate the statistical
summaries deliberately:

```bash
python evaluation.py
```

### 6. Troubleshooting

| Symptom | Cause & fix |
|---|---|
| `Address already in use` / port 8000 busy | A previous server is still running. `app.py` hardcodes port 8000 — stop the old process, or edit the `uvicorn.run(...)` call at the bottom of `app.py`. |
| CSS or JS changes don't appear in the browser | The browser cached the old file. Bump the `?v=` version tag on the `style.css` / `client.js` `<link>`/`<script>` tags in `static/index.html`, or hard-reload (`Ctrl+Shift+R`). |
| Icons render as blank boxes | An icon class was used that isn't in the vendored **solid** family. See `static/vendor/README.md` — adding a `fa-regular` or `fa-brands` icon requires vendoring that family too. |
| `TypeError: only integer scalar arrays can be converted to a scalar index` | A pandas/pyarrow interaction. Ensure you are on the pinned dependency set; `evaluation.py` already forces plain NumPy arrays in the patient splitter. |
| `FileNotFoundError` mentioning PSV set directories | `SEPSISGUARD_DATASET_MODE=full` is set but the corpus isn't extracted. See *Scaling up to the full corpus* above, or unset the variable to fall back to the sample. |
| Dashboard loads but the patient dropdown is empty | The WebSocket didn't connect. Check the footer status indicator and the server log for `Static WebSocket client connected.` |
| `warning: in the working copy of '<file>', LF will be replaced by CRLF the next time Git touches it` | **Harmless and expected on Windows.** Git stores text files with LF (enforced by `.gitattributes`) and checks them out with CRLF. The warning reports that conversion, not a problem. Nothing to fix. |
| A file shows as *entirely* rewritten in `git diff` when you changed one line | Line endings got mixed in the working copy — usually a tool that wrote the file in text mode (`evaluation.py`'s `json.dump` does this to the JSON summaries on Windows). `.gitattributes` normalises on commit so the pushed content stays clean; to fix the local copy run `git add --renormalize .`. |

### 7. API Endpoints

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

## 🖥️ Using the Dashboard

### Selecting a patient

Type into **Find Patient** to filter by ID (e.g. `B_p0002`) and the list narrows as
you type; press `Enter` to select when one match remains. Filtering happens
**server-side**, so it works unchanged against the ~40,336-patient full corpus, where
sending every ID to the browser would stall it. The hint below the field shows the
match count, and warns when results are capped (`Showing 1,000 of 40,336 — refine the
filter`).

Selecting a patient loads their full ICU timeline with a risk prediction precomputed
for every hour. Drag the **ICU Stay Timeline** slider (or use `←`/`→`) to scrub
through the stay.

### Reading the risk panel

| Element | Meaning |
|---|---|
| **Sepsis Risk gauge** | Model probability for the currently displayed hour. |
| **Decision Certainty** | How far the score sits from a 50/50 call. **Not** a statistical confidence interval, and unrelated to the bootstrapped CIs in the metrics table. |
| **Data Completeness** | Share of this hour's 22 features that are real measurements rather than forward-filled or median-imputed. Low completeness means the prediction rests on carried-forward values. |
| **Clinical Scoring Comparisons** | Simplified qSOFA and NEWS2 for the same hour, plus the ground-truth label, so the model can be judged against bedside scores directly. |
| **SHAP Feature Attributions** | Per-prediction attribution — red drives risk up, blue/green drives it down. Recomputed for every hour and every What-If change. |

### What-If simulation

Edit any value in the centre column's clinical variable form and the risk, certainty,
completeness, SHAP attributions and alerts all recompute against the modified vector.
This is a counterfactual probe of the model, not a record edit — nothing is written
back to the dataset.

### Simulated live replay

Pick a **Playback Rate** (1x / 10x / 60x) and press **Start Replay** (or `Space`).
The server streams the patient's timeline hour by hour, imputing **causally only** —
each hour sees carried-forward past observations and never future ones. Alarm state
appears in the left banner, and end-to-end inference latency is logged per step.

### Study Info panel

Opened with the header button or `?`. Everything in it is rendered live from the API
rather than transcribed, so it can never drift from the model actually running:

- **Metrics table** — AUROC/AUPRC/Brier with CIs, and for each baseline the AUROC
  difference CI plus an explicit *significant* / *no significant difference* verdict.
- **Subgroup disclosures** — any group with fewer than 20 positive cases is flagged underpowered.
- **Alarm fatigue evidence** — one click replays every patient-hour through the
  suppression logic and reports raw vs. suppressed alarm counts and false-alarm rates.
- **Label leakage audit** — SOFA-component correlations at t=0 vs. t−6 with a risk rating.
- **Inference latency** — mean / p50 / p95 / p99 over all recorded runs.
- **Session export** — download this session's anonymized interaction events (or all
  sessions) as JSON for usability analysis.

### Usability study mode

The **Interface Layout Mode** toggle switches between the 3-column HCI layout and a
flat 1-column baseline for counterbalanced same-task testing. Assignment order is
randomised per session, and every interaction — layout switches, timeline navigation,
protocol orders, dismissals with justification — is timestamped to `session_logs.jsonl`
with no participant-identifying fields.

### Keyboard shortcuts

| Key | Action |
|---|---|
| `/` | Focus the patient filter |
| `Space` | Start / pause replay |
| `←` `→` | Step the timeline back / forward |
| `L` | Toggle 3-column / 1-column layout |
| `M` | Mute / unmute voice readback |
| `?` | Open the Study Info panel |
| `Esc` | Close any open dialog |

Shortcuts are suppressed while typing in a field, so they never interfere with data
entry. Dialogs trap `Tab` focus and return focus to their trigger on close, alert
status is exposed as an ARIA live region, and `prefers-reduced-motion` is honoured.

---

## 🔑 Environment Variables (all optional)

Every variable has a working default — SepsisGuard runs with none of them set.

| Variable | Default | Purpose |
|---|---|---|
| `SEPSISGUARD_DATASET_MODE` | `sample` | `sample` (bundled Excel extract) or `full` (PhysioNet PSV corpus) |
| `SEPSISGUARD_PSV_ROOT` | `data/physionet2019` | Where the extracted PSV set directories live |
| `SEPSISGUARD_PATIENT_LIST_LIMIT` | `1000` | Max patient IDs pushed to the browser in one message |
| `OPENAI_API_KEY` | *(unset)* | Enables the generative AI advisor via the OpenAI API |
| `LLM_BASE_URL` | *(unset)* | Point the advisor at a local/OpenAI-compatible endpoint instead |
| `LLM_MODEL` | `gpt-4o-mini` | Model name passed to whichever endpoint is configured |

### AI Clinical Advisor

The advisor ships with a **rule-based offline fallback** that needs no key and no
network — it inspects lactate, oxygenation, temperature, white cells, creatinine and
MAP, and returns a Surviving Sepsis-aligned assessment. Set credentials only if you
want generative output instead:

```bash
# OpenAI API
export OPENAI_API_KEY=your_openai_api_key_here

# Or a local endpoint (e.g. Ollama)
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=qwen2.5
```

On Windows PowerShell use `$env:OPENAI_API_KEY = "..."` instead of `export`.

---

## 🛠️ Front-End Development Notes

- **Cache busting**: `static/index.html` references `style.css?v=N` and `client.js?v=N`.
  **Bump `N` whenever you edit either file** — browsers otherwise serve the stale copy,
  which looks exactly like your change silently failing.
- **Vendored assets**: `static/vendor/` holds Outfit and Font Awesome Solid. Do not edit
  those files by hand; `static/vendor/README.md` documents provenance, licences and
  refresh commands. Only the **solid** icon family is bundled — using a `fa-regular` or
  `fa-brands` class will render blank until that family is vendored too.
- **No external hosts**: the dashboard must keep working air-gapped. Avoid adding CDN
  `<link>`/`<script>` tags; vendor the asset instead.
- **Line endings**: `.gitattributes` pins text files to LF in the repository, keeps
  `*.bat`/`*.cmd`/`*.ps1` as CRLF, and marks fonts, the dataset workbook and Parquet
  caches as binary. Windows checkouts still get CRLF in the working tree. See the
  [troubleshooting table](#6-troubleshooting) for the two symptoms this produces.

---

## 🛡️ Disclaimer & Research Notice

> **IMPORTANT**: SepsisGuard is a research prototype developed for algorithm validation, XAI evaluation, and human-factors clinical simulation. It is trained on retrospective data and is **not cleared for live diagnostic deployment or unmonitored clinical usage**.
>
> Two specific limitations bear repeating: the default 0.30 decision threshold yields
> only **5.1% sensitivity** at real-world sepsis prevalence and must be re-selected
> before any use, and the model has **not been externally validated** — all reported
> results come from random patient-level splits within one pooled corpus, not from
> hold-out on an unseen hospital.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
