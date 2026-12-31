# AUDAS pipeline review

**Historical baseline.** Findings below describe the checkout before remediation. See the [current workflow and deployment notes](../README.md#session-behavior-and-deployment) for changes.

Reviewed commit `0e7d817` on Windows with Python 3.11.15 and the installed frontend dependencies.

**Decision** — Use synthetic data for demonstrations. Hold off on sharing a deployment with sensitive data or using exported models for predictions. A run can finish all 14 phases, pass notebook validation, and still deliver the wrong model and inconsistent scores.

## How the project works

AUDAS automates tabular model experiments. The [React dashboard](../frontend/src/pages/Dashboard.jsx) calls [FastAPI](../aads/api/server.py) to upload or generate data, preview rows, start a background thread, receive server-sent events and retrieve results. The [CLI](../aads/cli.py) and [Streamlit app](../aads/app/streamlit_app.py) call the same [orchestrator](../aads/agents/orchestrator.py) directly. Pipeline defects therefore affect all three entry points. HTTP persistence and download defects are specific to the web API.

| Stage | Actual work | Where to look in a generated project |
|---|---|---|
| Intake | Create a run folder, copy and hash the input, then read CSV, Excel or Parquet through the loader registry into pandas. | `01_Raw_Data`, `10_Metadata` |
| Profiling and planning | Measure types, missingness, cardinality, suspected identifiers and target candidates. Infer the task, target, proposed drops and steps. | `dataset_profile.json` and decisions in `run_state.json` |
| Quality and exploration | Deduct points for detected issues. Generate distribution, relationship, outlier and correlation charts on raw data. | `10_Metadata/data_quality_report.json`, `07_Visualizations` |
| Cleaning and splitting | Remove flagged columns, normalize placeholders, deduplicate, drop missing targets, derive calendar fields, impute and clip. Randomly split about 65% train, 15% validation and 20% test by default. | `02_Cleaned_Data`, split files in `04_ML_Ready_Data` |
| Leakage checks and features | Check names, correlations, class separation and train/test overlap. Prune suspected proxies. Generate log, difference, ratio and date features. | `10_Metadata/leakage_audit.json`, `03_Feature_Engineered_Data` |
| Preprocessing | Fit the adaptive preprocessor on training features. Scale numbers, one-hot encode low-cardinality categories and frequency encode high-cardinality categories. Transform the other splits. | `04_ML_Ready_Data`, `06_Models` |
| Experiment and evaluation | Train candidates sequentially. Rank classification by F1 and regression by lowest RMSE with tie-breakers. Export four by default, then evaluate the winner on test rows. | `06_Models/model_comparison.json`, `09_Experiments`, `08_Reports/model_report.json` |
| Replanning and delivery | Record a recommendation, execute a generated notebook, write Markdown, Word and PDF reports, then save run state. FastAPI builds the ZIP on request. | `05_Notebook`, `08_Reports`, `10_Metadata/run_state.json` |

**What AI controls.** The planner can use an LLM to propose a target, task and column drops. AI mode can propose arithmetic interactions, explain encoding and draft a report. The [preprocessor](../aads/agents/preprocessing.py) still follows a fixed strategy. The [experiment agent](../aads/agents/ml_experiment.py) adds preset hyperparameters under the “AI-Tuned” label. The orchestrator always calls the same stages. It records proposed steps and approval modes but does not use them to schedule or pause work.

## What the local runs showed

The [integration tests](../aads/tests/integration/test_end_to_end_pipeline.py) passed for both fixtures. Both notebooks executed 12 of 12 cells. The following discrepancies came from comparing the resulting files and calling the API handlers against those files.

| Check | Churn classification | Housing regression |
|---|---|---|
| Train / validation / test rows | 78 / 18 / 24 | 65 / 15 / 20 |
| Candidates and winner | 13, HistGradientBoostingClassifier | 15, ElasticNet |
| Validation score also written as test score | Accuracy 61.11% | RMSE 124,941.01 |
| Separate winner evaluation on test data | Accuracy 54.17% | RMSE 106,489.73 |
| Quality audit / executive summary / API disk reload | 86 / 95 / 98 | 100 / 95 / 98 |
| ML-ready CSV shape / Parquet shape | 96 × 6 / 102 × 7 | 80 × 3 / 85 × 3 |
| Rank-one download in this run | DecisionTreeClassifier | Alternate ElasticNet file |

These are synthetic fixtures for checking software behavior. They say little about attainable performance on real business data.

I also generated 500 churn records and ran the FastAPI worker in-process with the planner provider mocked offline. It selected GaussianNB, recorded validation F1 of 0.6364 and test accuracy of 0.68, and completed with manual approval selected without pausing. The API paired second-ranked LogisticRegression with an AdaBoost filename. The quality audit scored 88 while the executive summary showed 95.

## Highest-priority findings

### 1. A shared server can disclose data and provider keys

**Code review and mock check.** [Settings storage](../aads/core/settings.py) writes provider keys into a shared JSON file. The [settings endpoint](../aads/api/server.py#L878) returns the full object even though a separate key endpoint masks its output. A mocked key came back unchanged. The UI saves and reloads this object. I used a fake key for this check.

The application allows all origins and has no application-level authentication or owner checks on run listing, settings or downloads. Preview and launch accept filesystem paths. File downloads do not consistently enforce containment within an authorized run. ZIPs include raw data. External protections on any deployed instance are unknown.

**Fix first on shared deployments.** Keep keys server-side, return configured status only, enforce ownership on every operation, restrict origins and use server-issued upload and artifact IDs with resolved path checks. Revoke any keys exposed through a shared instance. See [OWASP authorization guidance](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html) and [secret lifecycle guidance](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html).

### 2. Local mode can contact a provider

**Reproduced with a mock.** [The planner](../aads/agents/planner.py#L134) creates a client whenever none was supplied. [Planning](../aads/agents/planner.py#L303) invoked the mock once in local mode. With working connectivity this path can send the objective, target hint, column names and aggregate profile statistics. No successful external transmission was established. The [OpenAI-compatible client](../aads/core/llm.py#L197) also falls back across providers' environment keys.

**Fix.** In local mode call the heuristic planner directly and skip provider discovery. Resolve credentials only for the selected provider. Test that both client creation and network calls stay at zero for a local run.

### 3. Notebook validation changes the deliverables

**Reproduced.** The [generated notebook](../aads/tools/notebook/generator.py#L153) runs a separate two-way split, feature recipe, preprocessor and model competition. It writes to the main CSV and model paths during [validation](../aads/agents/notebook_generator.py#L89). The main preprocessing and feature exports also omit validation rows from their combined Parquet files.

The classification run contained eight ranked pickle files for four ranks. The [download handler](../aads/api/server.py#L848) takes the first filename match, which can vary by filesystem. The exported preprocessor failed on the pipeline's own engineered training data because it expected the notebook-only column `age_x_monthly_spend`. Running all cells successfully only established that the notebook could use its own outputs.

The [validator](../aads/tools/notebook/validator.py#L97) executes cells inside the application process and changes the process-wide working directory. A file digest checks integrity, while execution still shares application permissions and paths. Concurrent jobs can interfere.

**Fix.** Keep the notebook read-only against canonical artifacts or execute it in a restricted, separate process with disposable output paths. Use one manifest for filenames and ranks. Persist the complete transformation and label mapping needed for inference. Require identical predictions after reloading the export on held-out raw rows. Verify that validation leaves every canonical file unchanged.

### 4. Test rows influence training

**Reproduced.** [Cleaning](../aads/tools/processing/cleaner.py#L162) estimates medians, modes, outlier bounds and column-removal thresholds before the [split](../aads/agents/orchestrator.py#L170). In a 100-row check, changing only the 20 future test values moved the imputation for one training row from 38 to 64. The training median stayed 55.5. The later training-only encoder cannot undo this.

The [guard](../aads/tools/processing/leakage.py) also removed `sqft`, the genuine signal in the housing fixture, because its correlation with price was 1.0. The winner's test R² was −0.1552. A separate two-category feature that perfectly encoded a binary target passed the guard. Correlation alone cannot establish when a feature becomes available.

**Fix.** Do only deterministic row hygiene before splitting. Fit statistical cleaning and feature selection on train, reuse those decisions on validation and test, and treat ambiguous proxies as review items. Add a test that changing held-out values cannot change training features. See [scikit-learn guidance on leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

### 5. The same run tells different stories

**Reproduced.** [Model metadata](../aads/agents/ml_experiment.py#L246) copies validation metrics into both score fields before final evaluation. Only the winner gets a separate [test evaluation](../aads/agents/evaluation.py), which reports classification accuracy and a confusion matrix but omits F1. The [executive summary](../aads/tools/reporting/report_builder.py#L128) hardcodes 95 and the [API disk fallback](../aads/api/server.py#L616) hardcodes 98. The [dashboard](../frontend/src/pages/Dashboard.jsx#L177) shows the first metric, usually accuracy for classification, even though F1 selects the winner. Trainer, API and [leaderboard](../frontend/src/pages/Leaderboard.jsx#L35) also break ties differently.

**Fix.** Persist one result after evaluation and use it for the API, UI, reports and reloads. Name the selection metric and split. Leave unmeasured test fields empty. If validation is disabled, avoid ranking and reporting final performance on the same test rows.

## Other bugs and limitations

| Area | Evidence and consequence | Next check or correction |
|---|---|---|
| Task and target selection | **Reproduced.** Explicit classification with floating-point labels 0.0 and 1.0 became regression. A mistyped target silently became `churn`. Both [planning](../aads/agents/planner.py#L446) and [training](../aads/agents/ml_experiment.py#L90) infer task type independently. | Validate explicit targets. Resolve task type once using intent and observed classes. Cover floats caused by missing labels. |
| Unsupported workflows | **Reproduced at the agent boundary.** Descriptive and clustering plans with a float column became regression when passed to the experiment agent. The orchestrator always splits on a target. The chronological split helper never receives a time column from the orchestrator. | Dispatch supported plans explicitly. Reject unsupported tasks clearly. Test that descriptive runs never fit models and forecasting never uses shuffled splits. |
| Replanning | **Reproduced.** Both fixture runs requested hyperparameter tuning with `should_stop=false`. The [orchestrator](../aads/agents/orchestrator.py#L238) discarded the return value and generated the notebook. | Use validation data for any tuning loop and reserve the test set for one final evaluation. Until then, describe the output as advice. |
| Controls and run state | **Reproduced.** The sample recorded DuckDB and manual approval while executing pandas operations without pausing. Its saved state had 14 completed phases, current phase `initialized`, zero registered artifacts, an empty version map and no run directory. The artifact manager separately counted 51. | Wire the controls to actual behavior or hide them. Update [RunState](../aads/core/state.py) from the artifact manager and record the actual engine, versions and terminal status. |
| Labels and small datasets | **Reproduced.** Labels 0 and 2 caused a positive-label error in [F1 scoring](../aads/tools/ml/trainer.py#L481). Five rows across two classes passed the minimum-size check and failed [stratification](../aads/tools/processing/splitter.py). One model exception can abort the whole run. | Check partition capacity and label support first. Save a consistent train-fitted label mapping. Record individual candidate failures and require at least one valid result. |
| Feature count | **Reproduced.** With four numeric inputs, [feature generation](../aads/tools/processing/feature_engineer.py) returned 12 new columns while logging 10 retained. | Apply the limit to the returned frames or make the log match them. |
| Progress and recovery | **Code review.** [Changing tabs](../frontend/src/App.jsx) unmounts the dashboard and closes its stream. The active ID is local to that component. [Stream recovery](../frontend/src/api.js) checks twice over about two seconds. The API creates separate launch and disk IDs, keeps aliases in memory, and treats even incomplete run folders as completed on disk. | Persist one job ID and status from launch onward. Reconnect on navigation, poll until terminal status, and test a page refresh and server restart. |
| Large runs | **Code review.** The stated 500 MB limit is absent from the FastAPI upload handler. Preview reads the full file. The trainer may subsample after loading, cleaning and encoding. Notebook execution trains again. ZIPs use an in-memory buffer. Each launch starts a thread, and the run map has no eviction. | Enforce upload and job limits, bound preview reads, avoid returning estimator internals in JSON, stream archives from disk and define retention. Measure peak memory before advertising capacity. |
| Preview and providers | **Code review.** API preview and notebook CSV readers skip the [loader's](../aads/tools/loaders/csv_loader.py) delimiter and encoding detection. [Streamlit](../aads/app/streamlit_app.py#L293) tries Parquet for an Excel preview and suppresses errors. Groq has a model list but the [client factory](../aads/core/llm.py#L39) rejects it. | Reuse the loader for previews, show parsing errors and test each advertised provider against its factory. |

## Verification and release checks

The Python suite initially returned 126 passes, one failure and 24 warnings in 103 seconds. The OpenRouter factory test depended on DNS and passed alone with DNS access. Mocking provider discovery would make the unit suite more reliable offline. The Vite production build passed. I exercised the FastAPI worker and selected handlers directly, with synthetic inputs and mock credentials. I did not test hosted services, authenticated LLM responses, browser interaction, concurrent jobs or 500 MB inputs.

The existing integration tests primarily assert file presence, phase names and metric keys. Extend them in this order.

1. **Privacy** — Local mode makes zero provider calls. Settings never return secrets. A second user cannot access the first user's uploads, results or downloads.
2. **Exports** — Hash canonical outputs before and after notebook validation. Download each rank and verify identity, schema and predictions against the original fitted pipeline.
3. **ML validity** — Perturb only holdout rows. Recompute winner metrics from saved predictions. Compare them with metadata, API responses, reports and a disk reload. Preserve the raw audit score in every view.
4. **Control flow** — Check target typos, binary labels, tiny classes, unsupported tasks, approval pauses, failed candidates and recovery after a disconnected client.

Until those checks pass, use `10_Metadata/data_quality_report.json` for the recorded audit and `08_Reports/model_report.json` for the winner's measured test result. The latter still reflects the current pre-split cleaning. Re-evaluate any model intended for deployment after correcting that boundary.
