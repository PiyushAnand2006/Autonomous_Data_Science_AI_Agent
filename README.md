# 🧠 Autonomous AI Data Scientist (AUDAS)

<div align="center">

[![Vite App](https://img.shields.io/badge/🚀%20Live%20App-Vercel%20%7C%20React%2018-7928CA?style=for-the-badge&logo=vercel&logoColor=white)](https://autonomous-data-science-ai-agent.vercel.app/)
[![FastAPI Backend](https://img.shields.io/badge/⚡%20API%20Backend-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://audas-backend.onrender.com)
[![Streamlit Demo](https://img.shields.io/badge/📊%20Classic%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://autonomous-data-science-ai-agent.streamlit.app/)
[![Demo Video](https://img.shields.io/badge/🎬%20Demo%20Video-1080p%20HD-E53E3E?style=for-the-badge&logo=youtube&logoColor=white)](#-video-walkthrough--feature-demo)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**An Agentic AI Data Scientist (AUDAS) that autonomously transforms raw tabular datasets and natural-language objectives into full-lifecycle, production-ready, reproducible Machine Learning projects.**

### 🌟 **[Launch Live Web Application (Vercel)](https://autonomous-data-science-ai-agent.vercel.app/)**
*✨ Deep Black & Radiant Royal Purple UI · Frontier Model Search · Real-Time Agentic Pipeline*

🔗 **API Server (Render)**: [https://audas-backend.onrender.com](https://audas-backend.onrender.com) &nbsp;|&nbsp; 📊 **Streamlit Alternative**: [https://autonomous-data-science-ai-agent.streamlit.app/](https://autonomous-data-science-ai-agent.streamlit.app/) &nbsp;|&nbsp; 🎬 **Product Demo Video**: [Watch Walkthrough](#-video-walkthrough--feature-demo)

</div>

---

## 🎬 Video Walkthrough & Feature Demo

https://github.com/user-attachments/assets/19909ecb-c12d-4c46-b9bd-69c37d27e0df

> 🎙️ **Full Product Demo Walkthrough (1m 38s / 1080p HD):** Complete autonomous machine learning lifecycle tour—profiling, data quality scoring, leakage protection, automated feature engineering, multi-algorithm candidate benchmarking, interactive EDA visuals, executive reports, and 10-folder project export. Local video copy: [`docs/demo/audas-demo.mp4`](docs/demo/audas-demo.mp4)

---

## 📌 Table of Contents


- [🎬 Video Walkthrough & Feature Demo](#-video-walkthrough--feature-demo)
- [✨ Key Features](#-key-features)
- [🤖 Agentic Multi-Agent Architecture](#-agentic-multi-agent-architecture)
- [🛠️ Tech Stack](#️-tech-stack)
- [🎨 Modern UI & Experience](#-modern-ui--experience)
- [🚀 Live Demo & How to Use](#-live-demo--how-to-use)
- [📦 Standardized 10-Folder Artifact Contract](#-standardized-10-folder-artifact-contract)
- [⚙️ Local Installation & Quickstart](#️-local-installation--quickstart)
- [🛡️ Guardrails & Core Principles](#️-guardrails--core-principles)
- [📄 License](#-license)

---

## ✨ Key Features

- 🧠 **Autonomous Decision-Making**: Coordinates 14+ specialist agents to profile, clean, engineer features, benchmark ML models, and generate analytical executive reports without manual intervention.
- 🌐 **Multi-Provider LLM Intelligence**: Pluggable agent reasoning powered by **OpenRouter, Google Gemini, Anthropic Claude, OpenAI, Groq, or Ollama (Local)** with dynamic searchable model discovery.
- ⚡ **Dual Execution Engines (AI vs Local)**:
  - **✨ AI-Powered Agentic Mode**: Uses LLM cognition to reason over edge cases, formulate strategic analytical plans, and write custom diagnostic interpretations.
  - **💻 Local (Deterministic) Mode**: Fully offline, rule-based, deterministic pipeline without external API keys.
- 🛡️ **Leakage checks** — Statistical cleaning, scaling and encoding use training rows. Review flagged proxies for availability at prediction time.
- 🏆 **Comprehensive Model Leaderboard**: Evaluates 10+ candidate algorithms (RandomForest, ExtraTrees, GradientBoosting, XGBoost, CatBoost, LightGBM, Linear/Logistic models) with multi-metric ranking and download capabilities.
- 🔍 **Interactive Dataset Exploration**: Instant dataset previews with collapsible accordion viewers and authentic raw feature casing preservation.
- 📦 **1-Click Full Project Export**: Exports a self-contained `.ZIP` bundle containing cleaned CSVs, serialized model weights (`.pkl`), an interactive validated Jupyter Notebook (`.ipynb`), high-res EDA charts (`.png`), and executive markdown reports (`.md`).
- 📁 **High-Capacity Dataset Uploads**: General AutoML accepts CSV, Parquet and XLSX uploads up to 2 GiB. Large inputs use a full scan and a bounded working set. See the [benchmark](docs/load-test.md) for coverage and limits.

---

## 🤖 Agentic Multi-Agent Architecture

AUDAS is built on a **Supervisor–Specialist Agentic Pattern**, where a central Orchestrator manages specialized autonomous workers through every phase of the data science lifecycle:

```mermaid
flowchart TB
    %% Inputs
    subgraph Inputs ["📥 1. Input & Objective Ingestion"]
        direction TB
        RawData["📁 Raw Tabular Dataset<br/><i>(CSV, XLSX, Parquet · up to 2 GiB)</i>"]
        UserGoal["🎯 Natural Language Objective<br/><i>(e.g., 'Predict churn & find drivers')</i>"]
    end

    %% Supervisor
    subgraph Supervisor ["🧠 Master Supervisor Layer"]
        direction TB
        Orchestrator["⚡ AUDAS Master Orchestrator<br/><i>(Lifecycle Coordination & Event Routing)</i>"]
        LLM["🤖 Multi-LLM Reasoning Engine<br/><i>(Claude 3.7 / GPT-4.5 / Gemini 2.0 / DeepSeek / Groq / Ollama)</i>"]
        RunState["🗄️ Immutable Run State & Audit Trail<br/><i>(Decisions, Lineage & Metrics)</i>"]
    end

    %% Phase 1: Understanding & Planning
    subgraph Discovery ["🔍 Phase 1: Profiling & Planning"]
        direction TB
        Profiler["📊 Profiler Agent<br/><i>Schema, Statistical Skew, Card</i>"]
        Planner["📋 Goal Planner Agent<br/><i>Hypotheses & Task Strategy Plan</i>"]
        DQ["🛡️ Data Quality Agent<br/><i>Health Scoring (0-100) & Anomalies</i>"]
        EDA["📈 EDA & Viz Agent<br/><i>Distributions, Outliers & Correlations</i>"]
    end

    %% Phase 2: Data Curation & Integrity
    subgraph Prep ["🧹 Phase 2: Data Curation & Integrity"]
        direction TB
        Cleaning["🧼 Data Cleaning Agent<br/><i>Deduplication & Sanitization</i>"]
        Split["✂️ Split Manager<br/><i>Train / Val / Test Partitioning</i>"]
        LeakGuard["🔒 Leakage Guard Agent<br/><i>Pre-fitting Boundary Audit</i>"]
    end

    %% Phase 3: Feature Engineering & Preprocessing
    subgraph MLPipeline ["⚙️ Phase 3: Feature Engineering & Preprocessing"]
        direction TB
        FE["🔧 Feature Engineering Agent<br/><i>Interactions, Math & Temporal</i>"]
        PrepAgent["🛠️ Adaptive Preprocessor Agent<br/><i>Encoding, Imputation & Scaling</i>"]
    end

    %% Phase 4: Modeling & Replanning
    subgraph Experimentation ["🏆 Phase 4: Autonomous ML Benchmarking"]
        direction TB
        MLExp["🤖 ML Experiment Agent<br/><i>10+ Models: RF, ExtraTrees, XGB, CatBoost, LGBM</i>"]
        Eval["📉 Evaluation & Diagnostics Agent<br/><i>Holdout Metrics, F1/RMSE & Residuals</i>"]
        Replan{"🔄 Replanning Loop<br/><i>Metric Threshold Met?</i>"}
    end

    %% Phase 5: Synthesis & Export
    subgraph Packaging ["📦 Phase 5: Synthesis & 10-Folder Delivery"]
        direction TB
        Notebook["📓 Notebook Generator<br/><i>Executable, Tested .ipynb</i>"]
        Reporter["📄 Chief AI Report Agent<br/><i>Executive Business Narrative .md</i>"]
        Artifacts["🗂️ 10-Folder Standardized Project ZIP<br/><i>Models (.pkl), Datasets, Visuals, Code</i>"]
    end

    %% Flow Connections
    Inputs --> Orchestrator
    Orchestrator <--> LLM
    Orchestrator <--> RunState

    Orchestrator --> Discovery
    Profiler --> Planner --> DQ --> EDA

    Discovery --> Prep
    Cleaning --> Split --> LeakGuard

    Prep --> MLPipeline
    FE --> PrepAgent

    MLPipeline --> Experimentation
    MLExp --> Eval --> Replan
    Replan -- "Iterate / Tune" --> MLExp
    Replan -- "Converged / Optimal" --> Packaging

    Notebook --> Artifacts
    Reporter --> Artifacts
```

### 👥 The Specialist Agents:
1. **Goal Planner Agent**: Deconstructs natural language user goals into structured hypotheses and analytical roadmaps.
2. **Profiler Agent**: Inspects dataset shapes, types, sparsity, skewness, and cardinality.
3. **Data Quality Agent**: Calculates holistic data health scores (0-100) and detects anomalies.
4. **EDA Agent**: Generates publication-grade distribution, correlation, and categorical visualization plots.
5. **Cleaning Agent**: Sanitizes null values, fixes types, and eliminates duplicates with transparent audit logs.
6. **Split Manager**: Partitions data into strictly separated Train, Validation, and Test holdouts.
7. **Leakage Guard**: Checks overlap and likely target proxies.
8. **Feature Engineering Agent**: Synthesizes interaction terms, polynomial features, and domain-specific indicators.
9. **Preprocessing Agent**: Applies adaptive one-hot / target encoding, imputation, and feature scaling.
10. **ML Experiment Agent**: Trains candidate algorithms and maintains comprehensive benchmark rankings.
11. **Evaluation Agent**: Computes holdout metrics (F1, ROC-AUC, RMSE, MAE, R²) and residual diagnostics.
12. **Replanning Agent**: Iteratively refines modeling strategies based on validation feedback.
13. **Notebook Generator Agent**: Auto-synthesizes a standalone, executable, reproducible `.ipynb` notebook.
14. **Chief AI Report Agent**: Synthesizes in-depth business narratives and strategic recommendations.

---

## 🛠️ Tech Stack

### 🧠 Agentic AI & LLM Orchestration
- **LangChain / LangChain Core**: Standardized prompt formatting, messaging, and multi-provider agent interfaces.
- **Multi-LLM Provider Engine**: Zero-dependency direct integration with **OpenRouter, Anthropic Claude 3.7 / 3.5, OpenAI GPT-4.5 / GPT-4o, Google Gemini 2.0, DeepSeek, Groq, and Ollama**.
- **Pydantic & Pydantic-Settings v2**: Robust type validation, state schemas, and environment configuration.

### 📊 Machine Learning & Data Engines
- **Scikit-Learn**: Core ML algorithms, pipelines, cross-validation, and metrics evaluation.
- **XGBoost, CatBoost, LightGBM**: State-of-the-art gradient boosted decision trees.
- **Pandas, PyArrow and OpenPyXL** handle tabular processing.
- **DuckDB and Polars** read CSV and Parquet data.

### 🎨 Frontend UI & Visualization
- **React 18 + Vite**: High-performance single-page app with a workspace sidebar, real-time pipeline console, and artifact manager.
- **Foundry Design System**: Warm paper light mode + obsidian dark mode (`#0B0D0E` / chartreuse `#B7F31C`), Fraunces display serif with Inter & JetBrains Mono, furnace-gradient accents, hand-drawn SVG icon set, and a pill light/dark switch.
- **FastAPI (Async Backend)**: High-speed ASGI REST API and Server-Sent Events (SSE) log streaming.
- **Streamlit**: Classic interactive web dashboard.
- **Plotly & Matplotlib**: Interactive and high-res static diagnostic visualizations.

---

## 🎨 Modern UI & Experience

AUDAS offers a **React 18 + Vite** web interface powered by a **FastAPI backend**:
- **Foundry Design System**: Dark-first — an obsidian default (`#0B0D0E`) with a chartreuse accent (`#B7F31C`), plus a warm paper light mode, Fraunces display headings, and a pill light/dark switch at the top-right.
- **Real-Time Pipeline Console**: Live espresso-dark stream of every agent phase with per-agent tag pills, pulsing status, and streaming audit logs.
- **Frontier Model Combobox**: Search, type, or pick top frontier models with instant keyboard navigation.
- **Dedicated Artifact Explorer**: In-browser tabs for inspecting EDA visuals, model leaderboards, data quality scores, and full project downloads.

---

## 🚀 Live Deployments & Web Access

| Service | Technology | Link | Description |
| :--- | :--- | :--- | :--- |
| **Primary Web App** | **React 18 + Vite (Vercel)** | 🔗 **[autonomous-data-science-ai-agent.vercel.app](https://autonomous-data-science-ai-agent.vercel.app/)** | Flagship interactive UI with Deep Black & Royal Purple theme, model search combobox, and real-time agentic stepper. |
| **API Backend** | **FastAPI (Render)** | ⚡ **[audas-backend.onrender.com](https://audas-backend.onrender.com)** | High-speed ASGI REST API and SSE event streaming powering ML execution. |
| **Classic Demo** | **Streamlit Cloud** | 📊 **[autonomous-data-science-ai-agent.streamlit.app](https://autonomous-data-science-ai-agent.streamlit.app/)** | Pure Python standalone web dashboard. |

### 3-Step Workflow:
1. **Upload Dataset / Pick Sample**: Upload your CSV, Excel, or Parquet dataset (or choose the built-in Customer Churn dataset).
2. **Define Goal**: Enter your goal in natural English (e.g. *"Predict customer churn, discover key behavioral drivers, and export top models"*).
3. **Execute & Download**: Run the autonomous pipeline and download the full 10-folder project archive with all trained models, charts, and notebooks.

---

## 📦 Standardized 10-Folder Artifact Contract

Every run creates a standardized, reproducible project directory:

```
Generated_Project_<RUN_ID>/
├── 01_Raw_Data/                 # Immutable copy of raw uploaded data
├── 02_Cleaned_Data/             # Sanitized and type-validated dataset
├── 03_Feature_Engineered_Data/  # Domain interactions and engineered features
├── 04_ML_Ready_Data/            # Imputed, scaled, and encoded ML matrices
├── 05_Notebook/                 # Standalone, validated Jupyter Notebook (.ipynb)
├── 06_Models/                   # Serialized top model artifacts (.pkl) & metadata
├── 07_Visualizations/           # High-resolution EDA and diagnostic charts
├── 08_Reports/                  # Chief AI Scientist executive summaries (.md / .json)
├── 09_Experiments/              # Full candidate experiment benchmark logs (.csv)
└── 10_Metadata/                 # Complete agent execution state history (.json)
```

---

## ⚙️ Local Installation & Quickstart

### Prerequisites
- Python 3.10 or higher
- Node.js 18+ and npm (for React UI)

### 1. Clone & Setup Python Environment
```bash
git clone https://github.com/PiyushAnand2006/Autonomous_Data_Science_AI_Agent.git
cd Autonomous_Data_Science_AI_Agent

# Create and activate virtual environment
python -m venv .venv

# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Option A: Run Full-Stack React + FastAPI App (Recommended)
```bash
# Terminal 1 — Start the FastAPI Backend (Port 8000)
python -m uvicorn aads.api.server:app --port 8000

# Terminal 2 — Start the Vite React Frontend (Port 5173)
cd frontend
npm install
npm run dev
```
Open **[http://localhost:5173](http://localhost:5173)** in your browser.

### Session behavior and deployment

The React build uses the same origin as the API by default. Vite development uses localhost:8000. For local use, keep the app and API on the same hostname. Anonymous development sessions use an HTTP-only cookie. The Streamlit demo and CLI are local tools. Only the React and FastAPI stack implements account access and durable jobs.

For a single-host installation, follow [the deployment guide](docs/deployment.md). Production requires HTTPS and operator-provisioned accounts. Each API process runs one training job at a time. SQLite stores the queue, progress and approval decisions. Interrupted local runs restart with the same ID. Semi-autonomous mode pauses for plan approval. Manual runs also pause before training. Each checkpoint expires after five minutes.

Small CSV and Parquet files support pandas, Polars and DuckDB. Select pandas for Excel. For larger jobs, prefer CSV or Parquet and the FastAPI interface. Streamlit holds uploads in memory and points to local files for projects over 64 MiB.

General AutoML switches to DuckDB batches at 64 MiB by default, including estimated uncompressed Parquet and XLSX sizes. The XLSX reader writes the first sheet to temporary CSV. Allow disk space for expansion and memory for shared strings. Use UTF-8 and consistent column types for large CSVs.

- Every batch contributes to row counts, missing counts and integer/float statistics in `10_Metadata/source_scan.json`. Nonfinite numbers count as missing.
- Profiling, charts and data quality use up to 12,000 observations by default. `AADS_WORKING_ROWS` controls this preview. It does not cap large-file training. Width and row size can reduce preview size. Time series preview the most recent observations.
- Large classification and regression jobs encode batches into temporary float32 files. LightGBM compares two boosting checkpoints on validation data, adding 96- and 128-round candidates for rare binary labels. Classification with exactly two retained timestamps includes elapsed seconds. Classification includes seconds, day of year and chronological hours. Rare binary models use finer hour bins to detect short-lived events. Random splits can place trips from the same hour in both partitions. Test on a later period before using these results for future trips. Exclude any timestamp unavailable at prediction time. For binary labels, the training minority is positive. The learner applies a square-root imbalance weight. For a minority below 10% of training labels, the default validation cutoff maximizes F2 among cutoffs retaining at least 80% of best validation F1 for that model. Set `min_rare_recall` in the pipeline API or `AADSConfig` to a fraction in (0, 1] to maximize validation precision subject to that recall floor for rare binary probability models. Large jobs also use precision to choose the checkpoint in this mode. The floor cannot guarantee recall on new data. Other binary runs maximize F1. F2 gives recall more weight and can increase false positives. Review precision and recall on the untouched test partition. Multiclass runs support up to 256 labels.
- See `10_Metadata/split.json` for training, validation, independent test, excluded target and deployment counts. The ranked model is the evaluated estimator. After scoring, `06_Models/full_refit.pkl` trains on every eligible row, including validation and test observations. Both models accept raw pandas frames and return original labels or numeric predictions. Do not score the deployment refit on these same rows.
- Large forecasts sort the source by time and compare a seasonal model with calendar regressors. For horizons longer than one season, calendar forecasts shrink toward the previous two seasons’ average when patterns vary across cycles. Positive horizons require complete numeric targets and regular, unique timestamps. Use hourly or daily event mode for repeated timestamps. The event workflow aggregates every row before selecting a forecast model.
- Large clustering and anomaly jobs fit MiniBatchKMeans and an online one-class SVM over every observation. Preprocessing and cluster count use the preview. `09_Experiments/source_assignments.parquet` contains predictions in input order with zero-based source positions. The cleaned preview retains its own assignments CSV.
- Resource use depends on data shape. Allow at least four bytes per encoded cell on scratch disk plus temporary sorting, uploads, snapshots and archives. Binned LightGBM training still consumes memory proportional to dataset size. Text features are hashed and may collide. Check explicit drop instructions for target proxies and identifiers. Repeated observations remain in the source, so grouped data may need separate evaluation. See [the large-data benchmark](docs/load-test.md).

- **Streaming numeric regression** reads CSV or Parquet in Arrow batches. Set a numeric target and 1–32 explicitly chosen numeric predictors available at prediction time. Use source order suitable for a train, validation and test split. CLI example: `python -m aads.cli --data trips.csv --target fare_amount --stream-features trip_distance passenger_count`.
- **Hourly or daily event forecasting** counts timestamped rows in UTC bins, filling empty bins with zero. Supply timestamps with offsets if local clock changes matter. Use `python -m aads.cli --data trips.csv --time-column tpep_pickup_datetime --event-interval h --forecast-horizon 24`.
- Streaming workflows are local-only and use Arrow independently of the standard engine choice. Only the web API and CLI expose them. The API upload limit is separate from in-memory training capacity.

### Standard in-memory workflows

- Classification ranks by validation F1, switching to F2 for rare binary labels below 10%. Probability models in that case use the same validation cutoff rule as large jobs. Regression ranks by validation RMSE. The test score belongs only to the winner. Model metadata includes a three-fold training stability check with fixed column exclusions and local features, or a reason it was skipped.
- Forecasting uses a numeric target, one timestamp per row and chronological splits. A positive horizon (default 7, maximum 4,096) requires regular intervals. Calendar regressors compete with persistence, local-level, seasonal mean, median, recency-weighted, level-scaled, damped seasonal and lag-based forecasts. History updates only after a forecast block ends. For local-level and last-value forecasts, persistence and the validation calendar model fade exponentially toward the recent level after one season or the requested block, whichever comes first. Fixed-origin test metrics and rolling-origin errors are reported separately. The system refits the selected estimator on the retained history after scoring and exports `08_Reports/future_forecast.csv` and `06_Models/forecast_refit.pkl`. Set the horizon to 0 for chronological evaluation with supplied predictors. CLI options include `--engine`, `--time-column` and `--forecast-horizon`.
- Descriptive analysis stops after profiling and exploration. Clustering selects KMeans by in-sample silhouette. Anomaly detection uses Isolation Forest. Both produce assignments for cleaned rows and have no supervised leaderboard.
- The generated notebook inspects run artifacts read-only. Reuse the exported preprocessor’s transform_raw method with the AUDAS Python package installed. For classification, decode model output indices using model.aads_classes_. Load only trusted pickle files.

### 3. Option B: Run Streamlit App
```bash
streamlit run aads/app/streamlit_app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 🛡️ Guardrails & Core Principles

- **Data Immutability**: The original raw dataset is treated as read-only and preserved untouched in `01_Raw_Data/`.
- **Holdout evaluation** — Select models on validation rows, then evaluate the winner on separate test rows.
- **Auditability**: Every decision, imputation rationale, and feature selection is recorded in `10_Metadata/run_state.json`.

---

## 📄 License

This project is open-source and licensed under the [MIT License](LICENSE).
