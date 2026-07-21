# SepsisGuard: Real-Time Early Sepsis Prediction & Clinician Decision Support System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green.svg)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-orange.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**SepsisGuard** is an AI-driven clinical decision support system (CDSS) for early sepsis detection in intensive care unit (ICU) patients. Built on the combined **PhysioNet Challenge 2019 dataset**, it combines a high-performance native missing-value LightGBM classifier with an interactive Human-Computer Interaction (HCI) optimized web dashboard, real-time WebSocket streaming, local SHAP explainability, smart alarm fatigue suppression, and automated clinical usability logging.

---

## 🌟 Key Features

- **Native LightGBM Classifier**: Trained on 22 ICU vitals and lab measurements. Handles sparse clinical data natively without arbitrary mean/median imputation bias.
- **HCI Progressive Disclosure Interface**:
  - **Left Column**: At-a-glance patient identity, bedside vitals overview with abnormal alerts, and ICU stay timeline slider.
  - **Center Column**: Sepsis Risk radial gauge, decision certainty meter, data completeness indicator, interactive "What-If" clinical simulation panel, and 12-hour risk trajectory canvas.
  - **Right Column**: Real-time SHAP feature attribution bar chart, active expandable clinical alert cards, AI Clinical Advisor (LLM/Transformer with TTS readback), and immediate protocol ordering buttons (blood cultures, fluids, empiric antibiotics, dismissal).
- **Simulated Live Replay Engine**: Chronologically streams retrospective patient timelines at 1x, 10x, or 60x speed over WebSockets using **causal-only rolling state imputation** to prevent target leakage, while logging end-to-end inference latency.
- **Intelligent Alarm Fatigue Suppression**: Filters out transient vital sign spikes. Alarms are triggered only if sepsis risk ($\ge 0.3$) is sustained for 2+ consecutive hours or accompanied by severe organ dysfunction indicators (Lactate $> 2.0$ mmol/L and $\text{O}_2\text{Sat} < 90\%$).
- **Usability & Rigor Study Framework**:
  - **Study Mode Toggle**: Switch between the 3-column HCI layout and a flat 1-column baseline layout for counterbalanced same-task usability testing.
  - **Anonymized Usability Logging**: Automatically records session events, layout conditions, task categories, and millisecond timestamps to `session_logs.jsonl`.
- **VS Code & GitHub Ready**: Pre-configured with `.vscode` launch configurations, task runners, relative pathing, and standard dependency files.

---

## 📊 Model & Evaluation Highlights

Evaluated on held-out retrospective data using stratified patient-level 80/20 train/test splits and 1,000 paired bootstrap resamples:

| Metric / Predictor | LightGBM (SepsisGuard) | Simplified NEWS2 | Simplified qSOFA |
|---|---|---|---|
| **AUROC (95% CI)** | **`0.934 (0.922–0.946)`** | `0.742 (0.718–0.766)` | `0.655 (0.628–0.682)` |
| **AUPRC (95% CI)** | **`0.852 (0.832–0.872)`** | `0.345` | `218` |
| **Brier Score** | **`0.052`** | — | — |
| **AUROC Diff p-value** | **Reference** | **`p < 1e-12`** | **`p < 1e-15`** |

*Note: All AUROC difference p-values are adjusted using the Holm-Bonferroni correction.*

---

## 📁 Repository Structure

```
sepsis_app/
├── .vscode/
│   ├── launch.json          # VS Code F5 debug configurations
│   ├── settings.json        # Python settings and file filters
│   └── tasks.json           # VS Code task runners
├── data/
│   └── PhysioNet2019_Combined_SetsAB.xlsx # Dataset workbook
├── static/
│   ├── index.html           # Clinician Dashboard HTML structure
│   ├── style.css            # Dark glassmorphism theme CSS
│   └── client.js            # WebSockets client & rendering engine
├── app.py                   # FastAPI server & REST/WebSocket routes
├── evaluation.py            # Retrospective metrics & bootstrap pipeline
├── live_stream.py           # ReplayEngine for streaming live patient timelines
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
Clone the repository and install dependencies:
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
1. Open the repository folder in **VS Code**:
   ```bash
   code .
   ```
2. Press **`F5`** or go to **Run and Debug** and select **`Python: SepsisGuard Server (FastAPI)`**.
3. Open your browser and navigate to **`http://127.0.0.1:8000`**.

### 4. Running from Command Line
```bash
python app.py
```
To run the full multi-seed evaluation pipeline and regenerate statistical JSON summaries:
```bash
python evaluation.py
```

---

## 🔑 Environment Variables (Optional)

SepsisGuard includes an offline rule-based advisor fallback. To enable full generative AI consultation via OpenAI or local LLMs (e.g. Ollama Qwen):

```bash
# For OpenAI API:
set OPENAI_API_KEY=your_openai_api_key_here

# For Local Ollama / Custom Endpoint:
set LLM_BASE_URL=http://localhost:11434/v1
set LLM_MODEL=qwen2.5
```

---

## 🛡️ Disclaimer & Research Notice

> **IMPORTANT**: SepsisGuard is a research prototype developed for algorithm validation, XAI evaluation, and human-factors clinical simulation. It is trained on retrospective data and is **not cleared for live diagnostic deployment or unmonitored clinical usage**.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
