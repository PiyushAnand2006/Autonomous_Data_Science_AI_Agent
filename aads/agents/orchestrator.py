"""
AADS Master Orchestrator — coordinates all specialist agents through the full
autonomous end-to-end data-science lifecycle.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from aads.agents.artifact_manager import ArtifactManager
from aads.agents.cleaning import CleaningAgent
from aads.agents.data_quality import DataQualityAgent
from aads.agents.eda import EDAAgent
from aads.agents.evaluation import EvaluationAgent
from aads.agents.feature_engineering import FeatureEngineeringAgent
from aads.agents.leakage_guard import LeakageGuard
from aads.agents.ml_experiment import MLExperimentAgent
from aads.agents.notebook_generator import NotebookGeneratorAgent
from aads.agents.planner import GoalPlannerAgent
from aads.agents.preprocessing import PreprocessingAgent
from aads.agents.profiler import ProfilerAgent
from aads.agents.report_generator import ReportGeneratorAgent
from aads.agents.split_manager import SplitManager
from aads.core.config import AADSConfig
from aads.core.logging import get_logger
from aads.core.schemas import AutonomyMode, TaskType, ArtifactType
from aads.core.state import RunState
from aads.tools.filesystem.hashing import compute_file_hash
from aads.tools.loaders.registry import LoaderRegistry

logger = get_logger(__name__)


class AADSOrchestrator:
    """The master supervisor agent coordinating the entire AADS lifecycle."""

    def __init__(
        self,
        config: Optional[AADSConfig] = None,
        storage_root: Optional[Union[str, Path]] = None,
    ) -> None:
        self.config = config or AADSConfig()
        if storage_root and str(storage_root).strip():
            p = Path(storage_root)
            self.storage_root = p.resolve() if p.is_absolute() else (self.config.project_root / p).resolve()
        else:
            self.storage_root = self.config.storage_root
        self.loader_registry = LoaderRegistry()

    def run_pipeline(
        self,
        data_path: Union[str, Path],
        user_objective: str,
        target_column: Optional[str] = None,
        run_id: Optional[str] = None,
        autonomy_mode: AutonomyMode = AutonomyMode.FULLY_AUTONOMOUS,
        progress_callback: Optional[Any] = None,
        approval_callback: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Execute the complete end-to-end autonomous data-science workflow.

        Args:
            data_path: Path to the raw dataset file (CSV, XLSX, Parquet).
            user_objective: Natural language task or goal description.
            target_column: Optional explicit target column name.
            run_id: Optional unique run identifier (auto-generated if None).
            autonomy_mode: Fully autonomous, semi-autonomous, or manual.
            progress_callback: Optional callable receiving real-time phase updates.

        Returns:
            Dictionary summarizing all generated artifacts, model metrics, and final RunState.
        """
        source_path = Path(data_path).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {data_path}")

        def _notify(msg: str) -> None:
            if progress_callback:
                try:
                    progress_callback(msg)
                except Exception:
                    pass

        _notify("◈ [INIT] Initializing run state and copying raw data...")

        # 1. Initialize State & Artifact Manager
        state = RunState.create(
            user_objective=user_objective,
            target_column=target_column,
            autonomy_mode=autonomy_mode,
            random_seed=self.config.random_seed,
        )
        if run_id:
            state.run_id = run_id

        artifact_mgr = ArtifactManager(storage_root=self.storage_root)
        run_dir = artifact_mgr.initialize_run(state.run_id)

        logger.info("orchestrator_pipeline_started", run_id=state.run_id, data_path=str(source_path))

        def checkpoint(message):
            if approval_callback is None or not approval_callback(message):
                raise ValueError("Approval declined or timed out")

        if self.config.stream_features and self.config.event_interval:
            raise ValueError("Choose either streaming regression or event forecasting")
        if (self.config.stream_features or self.config.event_interval) and self.config.execution_mode != "local":
            raise ValueError("Streaming workflows require local mode")
        # 2. Immutable Raw Data Copy
        raw_copy_path = artifact_mgr.copy_raw_data(source_path)
        file_hash = compute_file_hash(raw_copy_path)

        # 3. Load Dataset
        from aads.tools.processing.large import large_source, scan
        if self.config.stream_features:
            from aads.agents.stream_regression import run
            top, report, quality = run(raw_copy_path, file_hash, self.config, state, artifact_mgr, _notify, checkpoint)
            return self._finish(state, artifact_mgr, raw_copy_path, top[0]["model_name"], top[0]["metrics"],
                                report, top, "rmse", quality, None, None, True, None, _notify)
        if self.config.event_interval:
            from aads.tools.processing.streaming import event_counts
            _notify("[PROFILER] Aggregating timestamped events in Arrow batches")
            raw_df = event_counts(raw_copy_path, self.config.time_column, self.config.event_interval)
            state.target_column = "event_count"
            user_objective = "Forecast event counts"
            state.user_objective = user_objective
            aggregated = artifact_mgr.get_path("metadata") / "events.json"
            aggregated.write_text(json.dumps(dict(events=int(raw_df.event_count.sum()), intervals=len(raw_df),
                interval=self.config.event_interval, time_column=self.config.time_column)), encoding="utf8")
            artifact_mgr.register_artifact(ArtifactType.METADATA, aggregated, "Event aggregation audit")
        elif large_source(raw_copy_path, self.config.large_file_bytes):
            _notify("[PROFILER] Scanning every batch for full-source statistics and a bounded AutoML working set")
            temporal = any(k in user_objective.lower() for k in ("forecast", "time series", "future trends"))
            raw_df, full = scan(raw_copy_path, state.random_seed, self.config.working_rows, temporal, self.config.time_column)
            state.scan_summary = {k:v for k,v in full.items() if k != "columns"}
            summary_path = artifact_mgr.get_path("metadata") / "source_scan.json"
            summary_path.write_text(json.dumps(full, indent=2, allow_nan=False), encoding="utf8")
            artifact_mgr.register_artifact(ArtifactType.METADATA, summary_path, "Full-source statistics and selection")
            _notify(f"[PROFILER] {full['source_rows']:,} rows scanned. {len(raw_df):,} rows for AutoML ({full['selection']}).")
        else:
            raw_df = self.loader_registry.load(raw_copy_path, engine_name=self.config.default_engine.value)

        # Initialize LLM if in AI Mode
        llm = None
        if self.config.execution_mode == "ai":
            try:
                from aads.core.llm import get_llm
                llm = get_llm(self.config)
                _notify(f"✦ [AI SETUP: {self.config.llm_provider.upper()} ({self.config.llm_model})] Initialized provider reasoning client.")
            except Exception as e:
                _notify(f"⚠ [AI WARNING] Failed to initialize provider ({e}). Falling back to local offline reasoning.")

        raw_df = raw_df.reset_index(drop=True)
        raw_df.columns = raw_df.columns.map(str)
        if raw_df.empty or not raw_df.columns.is_unique:
            raise ValueError("Expected rows and unique column names")
        # 4. Agent: Profiler
        _notify("⬡ [PROFILER] Profiling dataset dimensions, statistics, and column semantics...")
        profiler = ProfilerAgent(config=self.config, artifact_manager=artifact_mgr)
        profile = profiler.run(
            df=raw_df,
            state=state,
            file_path=str(raw_copy_path),
            file_hash=file_hash,
            file_format=source_path.suffix.lstrip(".").lower(),
        )

        # 5. Agent: Goal & Planner
        if self.config.execution_mode == "ai":
            _notify(f"✦ [AI PLANNER] Querying {self.config.llm_provider.upper()} ({self.config.llm_model}) for strategy & task formulation...")
        else:
            _notify("◈ [PLANNER] Formulating task strategy and deterministic execution plan...")
        planner = GoalPlannerAgent(config=self.config, llm=llm)
        from aads.tools.processing.cleaner import clean_dataset
        from aads.tools.processing.splitter import split_dataset
        from aads.tools.profiling.profiler import profile_dataset

        # Resolve the label before exposing any feature statistics to the planner.
        hint = state.target_column.strip() if state.target_column else None
        if hint and hint not in raw_df:
            matches = [c for c in raw_df if c.lower() == hint.lower()]
            if len(matches) != 1:
                raise ValueError(f"Unknown or ambiguous target column: {hint}")
            hint = matches[0]
        preliminary = planner.plan_heuristically(profile, user_objective, hint)
        exploratory = preliminary.task_type in (TaskType.DESCRIPTIVE, TaskType.CLUSTERING, TaskType.ANOMALY)
        forecasting = preliminary.task_type == TaskType.FORECASTING
        state.target_column = None if exploratory else preliminary.target_column
        if exploratory:
            plan = preliminary
            plan.target_column = None
            plan.metric = None
            state.task_type = plan.task_type
            state.columns_to_drop = list(dict.fromkeys(plan.columns_to_drop + profile.suspected_id_columns))
            if hint and hint not in state.columns_to_drop:
                state.columns_to_drop.append(hint)
            state.mark_phase_complete("planning")
        elif state.scan_summary:
            if state.target_column not in raw_df:
                raise ValueError("Specify a valid label column")
            plan = planner.plan(profile=profile, state=state, resolved_task=preliminary.task_type)
            if forecasting:
                plan.metric = "rmse"
        else:
            if self.config.validation_size <= 0:
                raise ValueError("A separate validation split is required for model selection")
            rows, _ = clean_dataset(raw_df, state.target_column, hygiene_only=True)
            time_column = None
            if forecasting:
                dates = [c for c in rows if c != state.target_column and
                         (pd.api.types.is_datetime64_any_dtype(rows[c]) or
                          any(t in c.lower() for t in ("date", "time")))]
                if self.config.time_column:
                    dates = [self.config.time_column] if self.config.time_column in rows and self.config.time_column != state.target_column else []
                if len(dates) != 1 or not pd.api.types.is_numeric_dtype(rows[state.target_column]):
                    raise ValueError("Forecasting requires one date/time column and a numeric target")
                time_column = dates[0]
                rows[time_column] = pd.to_datetime(rows[time_column], errors="raise", utc=True)
                raw_df[time_column] = pd.to_datetime(raw_df[time_column], errors="raise", utc=True)
                if rows[time_column].isna().any() or not rows[time_column].is_unique:
                    raise ValueError("Provide one complete timestamp per observation")
                if self.config.forecast_horizon:
                    # Train on features known for the entire future horizon.
                    history = rows[[time_column, state.target_column]].sort_values(time_column)
                    freq = pd.infer_freq(history[time_column]) if len(history) >= 3 else None
                    if not freq:
                        raise ValueError("Future prediction requires regular intervals. Set horizon to 0 for chronological evaluation only.")
                    rows = rows[[time_column, state.target_column]]
            if preliminary.task_type == TaskType.CLASSIFICATION and "classif" not in user_objective.lower() and pd.api.types.is_numeric_dtype(rows[state.target_column]):
                values = rows[state.target_column]
                if values.nunique() > 20 or (values.nunique() > 2 and pd.api.types.is_float_dtype(values)):
                    preliminary.task_type = TaskType.REGRESSION
            partitions = split_dataset(rows, state.target_column, self.config.test_size,
                                       self.config.validation_size, preliminary.task_type,
                                       state.random_seed, time_column)
            if preliminary.task_type == TaskType.CLASSIFICATION:
                required = rows[state.target_column].nunique()
                if any(y.nunique() != required for y in partitions[3:]):
                    raise ValueError("Each split must include all classes. Add minority-class rows or change the seed.")
            training_profile = profile_dataset(rows.loc[partitions[0].index], config=self.config)
            plan = planner.plan(profile=training_profile, state=state, resolved_task=preliminary.task_type)
            if forecasting:
                state.task_type = plan.task_type = TaskType.FORECASTING
                plan.metric = "rmse"
                state.columns_to_drop = [c for c in state.columns_to_drop if c != time_column]


        if autonomy_mode != AutonomyMode.FULLY_AUTONOMOUS:
            checkpoint(f"Approve {plan.task_type.value} for {state.target_column}? Drop: {state.columns_to_drop}")
        # 6. Agent: Data Quality
        _notify("⬡ [DATA QUALITY] Auditing data quality, missing values, and anomalies...")
        dq_agent = DataQualityAgent(config=self.config, artifact_manager=artifact_mgr)
        dq_report = dq_agent.run(df=raw_df, state=state)

        # 7. Agent: EDA & Visualization
        _notify("◈ [EDA] Generating exploratory data analysis charts and correlation plots...")
        eda_agent = EDAAgent(config=self.config, artifact_manager=artifact_mgr)
        eda_findings = eda_agent.run(df=raw_df, state=state)
        import gc; gc.collect()

        if exploratory:
            from aads.agents.exploration import analyze
            if autonomy_mode == AutonomyMode.MANUAL_APPROVAL and state.task_type != TaskType.DESCRIPTIVE:
                checkpoint(f"Fit {state.task_type.value} on the uploaded observations?")
            best_model_name, eval_report = analyze(raw_df, state, artifact_mgr, dq_report, eda_findings, raw_copy_path)
            best_metrics, top_models, selection_metric = {}, [], None
        elif state.scan_summary:
            from aads.agents.full_fit import run as full_fit
            if autonomy_mode == AutonomyMode.MANUAL_APPROVAL:
                checkpoint("Fit and evaluate the full dataset, then refit for deployment?")
            top_models, eval_report, selection_metric = full_fit(
                raw_copy_path, raw_df, self.config, state, artifact_mgr, _notify)
            best_model_name, best_metrics = top_models[0]["model_name"], top_models[0]["metrics"]
        else:
            # 8. Agent: Data Cleaning
            _notify("⬡ [CLEANER] Sanitizing missing values, date columns, and deduplicating...")
            cleaning_agent = CleaningAgent(config=self.config, artifact_manager=artifact_mgr)
            cleaned_df, cleaning_log = cleaning_agent.run(df=rows if forecasting and self.config.forecast_horizon else raw_df, state=state, train_index=partitions[0].index)
            gc.collect()

            # 9. Agent: Split Manager
            _notify("◈ [SPLITTER] Partitioning data into train/val/test holdouts...")
            split_mgr = SplitManager(config=self.config, artifact_manager=artifact_mgr)
            X_train, X_val, X_test, y_train, y_val, y_test = split_mgr.run(df=cleaned_df, state=state, partitions=partitions)
            cv_rows = rows.loc[X_train.index]
            holdout_rows = rows.loc[X_test.index]
            del partitions, rows, raw_df

            # 10. Agent: Leakage Guard
            _notify("⬡ [LEAKAGE GUARD] Verifying strict data leakage guards and pruning leaky proxies...")
            leakage_guard = LeakageGuard(config=self.config, artifact_manager=artifact_mgr)
            X_train, X_test, X_val, leakage_report = leakage_guard.run(
                X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, state=state, X_val=X_val
            )

            # 11. Agent: Feature Engineering
            if self.config.execution_mode == "ai":
                _notify(f"✦ [AI FEATURE ENG] Selecting high-value features, pruning noise & synthesizing domain interactions with {self.config.llm_provider.upper()}...")
            else:
                _notify("◈ [FEATURE ENG] Constructing domain interactions and feature transformations...")
            fe_agent = FeatureEngineeringAgent(config=self.config, artifact_manager=artifact_mgr, llm=llm)
            X_train_fe, X_test_fe, X_val_fe, fe_log = fe_agent.run(
                X_train=X_train, X_test=X_test, y_train=y_train, state=state, X_val=X_val
            )
            gc.collect()

            # 12. Agent: Preprocessing Pipeline
            if self.config.execution_mode == "ai":
                _notify(f"✦ [AI PREPROCESS] Analyzing feature cardinalities & fitting adaptive encoder pipeline with {self.config.llm_provider.upper()}...")
            else:
                _notify("◈ [PREPROCESS] Fitting adaptive encoder and scaling pipeline...")
            prep_agent = PreprocessingAgent(config=self.config, artifact_manager=artifact_mgr, llm=llm)
            X_train_enc, X_test_enc, X_val_enc, preprocessor = prep_agent.run(
                X_train=X_train_fe, X_test=X_test_fe, state=state, X_val=X_val_fe
            )
            gc.collect()

            if autonomy_mode == AutonomyMode.MANUAL_APPROVAL:
                checkpoint(f"Train on {len(X_train_enc)} rows and {X_train_enc.shape[1]} encoded features?")

            # 13. Agent: ML Experimentation
            _notify("⚡ [ML EXPERIMENT] Training candidate machine learning models and evaluating leaderboard...")

            ml_agent = MLExperimentAgent(config=self.config, artifact_manager=artifact_mgr, llm=llm)
            best_model, best_model_name, best_metrics, experiments = ml_agent.run(
                X_train=X_train_enc,
                y_train=y_train,
                X_eval=X_val_enc,
                y_eval=y_val,
                state=state,
                progress_callback=_notify,
                forecast_times=cv_rows[time_column] if forecasting else None,
            )
            gc.collect()

            from aads.tools.ml.trainer import cross_validate_winner
            _notify("Checking winner stability across training folds...")
            try:
                cv = cross_validate_winner(cv_rows, state, state.get_best_experiment())
            except Exception as exc:
                cv = {"skipped": str(exc)}
            import numpy as np
            import pickle
            if forecasting and self.config.forecast_horizon:
                # Advance the origin to the test boundary only after validation ranking.
                from sklearn.base import clone
                best_model = clone(best_model).fit(pd.concat([X_train_enc, X_val_enc]), pd.concat([y_train, y_val]))
                winner = ml_agent.top_models[0]
                winner["model"] = best_model
                for name in (winner["filename"], "best_model.pkl"):
                    (run_dir / "06_Models" / name).write_bytes(pickle.dumps(best_model))
            with (run_dir / "06_Models/preprocessing_pipeline.pkl").open("rb") as stream:
                restored = pickle.load(stream)
            with (run_dir / "06_Models" / ml_agent.top_models[0]["filename"]).open("rb") as stream:
                exported = pickle.load(stream)
            replay = restored.transform_raw(holdout_rows.drop(columns=state.target_column))
            np.testing.assert_allclose(replay, X_test_enc)
            np.testing.assert_array_equal(exported.predict(replay), best_model.predict(X_test_enc))

            # 14. Agent: Evaluation & Diagnostics
            _notify("◈ [EVALUATION] Computing residual diagnostics and holdout test metrics...")
            eval_agent = EvaluationAgent(config=self.config, artifact_manager=artifact_mgr)
            eval_report = eval_agent.run(
                model=best_model,
                cross_validation=cv,
                last_observation=y_val.iloc[-1] if forecasting else None,
                model_name=best_model_name,
                X_test=X_test_enc,
                y_test=y_test,
                state=state,
            )

            if forecasting and self.config.forecast_horizon:
                from sklearn.base import clone
                from aads.tools.ml.forecast import rolling_predictions
                steps = self.config.forecast_horizon
                rolling, naive = rolling_predictions(exported, pd.concat([y_train, y_val]), X_test_enc, y_test, steps)
                truth = np.asarray(y_test).ravel()
                eval_report["rolling"] = {
                    "horizon": steps, "windows": (len(truth)+steps-1)//steps,
                    "rmse": round(float(np.mean((truth-rolling)**2)**.5), 4),
                    "baseline_rmse": round(float(np.mean((truth-naive)**2)**.5), 4),
                }
                if ml_agent.calendar_control:
                    control = ml_agent.calendar_control
                    comparison = clone(control["model"]).fit(pd.concat([X_train_enc, X_val_enc]), pd.concat([y_train, y_val]))
                    calendar_error = truth - np.asarray(comparison.predict(X_test_enc)).ravel()
                    eval_report["rolling"]["calendar_model"] = control["model_name"]
                    eval_report["rolling"]["calendar_rmse"] = round(float(np.mean(calendar_error**2)**.5), 4)
                backtest = run_dir / "08_Reports/rolling_forecast.csv"
                pd.DataFrame({time_column: holdout_rows[time_column].values, "actual": truth,
                              "forecast": rolling, "last_value": naive}).to_csv(backtest, index=False)
                artifact_mgr.register_artifact(ArtifactType.REPORT, backtest, "Rolling-origin backtest")
                future = pd.DataFrame({time_column: pd.date_range(
                    history[time_column].iloc[-1], periods=self.config.forecast_horizon + 1, freq=freq)[1:]})
                # Keep the independently evaluated model immutable.
                refit = clone(exported).fit(restored.transform_raw(history[[time_column]]), history[state.target_column])
                future["prediction"] = np.asarray(refit.predict(restored.transform_raw(future))).ravel()
                if not np.isfinite(future["prediction"]).all():
                    raise ValueError("Non-finite forecast")
                output = run_dir / "08_Reports/future_forecast.csv"
                future.to_csv(output, index=False)
                artifact_mgr.register_artifact(ArtifactType.REPORT, output, "Future predictions from full-history refit")
                fitted = run_dir / "06_Models/forecast_refit.pkl"
                fitted.write_bytes(pickle.dumps(refit))
                artifact_mgr.register_artifact(ArtifactType.MODEL, fitted, "Full-history refit for future dates")
                eval_report["forecast"] = {"frequency": freq, "horizon": len(future), "time_column": time_column,
                                           "file": "08_Reports/future_forecast.csv"}

            metadata_path = run_dir / "06_Models/model_metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf8"))
            if "forecast" in eval_report:
                metadata["forecast"] = eval_report["forecast"]
                metadata["rolling"] = eval_report["rolling"]
                metadata["validation_protocol"] = "Forecast in horizon-size blocks, updating history only after each block"
                (run_dir / "08_Reports/model_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf8")
            metadata["training_cross_validation"] = cv
            metadata["top_models"][0]["test_metrics"] = eval_report["metrics"]
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf8")

            top_models = ml_agent.top_models
            selection_metric = metadata["selection_metric"]

        return self._finish(state, artifact_mgr, raw_copy_path, best_model_name, best_metrics, eval_report,
                            top_models, selection_metric, dq_report, eda_findings, plan, exploratory, llm, _notify)

    def _finish(self, state, artifact_mgr, raw_copy_path, best_model_name, best_metrics, eval_report,
                top_models, selection_metric, dq_report, eda_findings, plan, exploratory, llm, _notify):
        run_dir = artifact_mgr.current_run_dir
        # 16. Agent: Notebook Generation & Validation
        _notify("⬡ [NOTEBOOK] Synthesizing and programmatically validating Jupyter Notebook...")
        nb_agent = NotebookGeneratorAgent(config=self.config, artifact_manager=artifact_mgr)
        nb_agent.run(
            state=state,
            best_model_name=best_model_name,
            raw_data_filename=raw_copy_path.name,
            top_models=top_models,
        )

        # 17. Agent: Report Generation
        if self.config.execution_mode == "ai":
            _notify(f"✦ [AI REPORTING] Querying {self.config.llm_provider.upper()} ({self.config.llm_model}) for Chief AI Scientist analytical narrative...")
        else:
            _notify("◈ [EXECUTIVE REPORT] Synthesizing comprehensive in-depth executive summary...")
        report_agent = ReportGeneratorAgent(config=self.config, artifact_manager=artifact_mgr, llm=llm)
        exec_summary = report_agent.run(
            state=state,
            best_model_name=best_model_name,
            best_metrics=best_metrics,
            eval_report=eval_report,
            top_models=top_models,
        )

        # 18. Persist final RunState JSON to 10_Metadata/run_state.json
        state_save_path = run_dir / "10_Metadata" / "run_state.json"
        import platform, sklearn
        state.software_versions = {"python": platform.python_version(), "pandas": pd.__version__, "sklearn": sklearn.__version__}
        state.run_dir = str(run_dir)
        state.artifacts = artifact_mgr.artifacts
        if exploratory:
            state.task_plan = state.completed_phases.copy()
        state.current_phase = "completed"
        state.save(state_save_path)

        logger.info(
            "orchestrator_pipeline_finished_successfully",
            run_id=state.run_id,
            completed_phases=state.completed_phases,
            best_model=best_model_name,
            top_models_count=len(top_models),
            artifacts_count=len(artifact_mgr.artifacts),
        )

        return {
            "run_id": state.run_id,
            "run_dir": str(run_dir),
            "state": state,
            "best_model_name": best_model_name,
            "best_metrics": best_metrics,
            "test_metrics": eval_report["metrics"],
            "forecast": eval_report.get("forecast"),
            "baseline_rmse": eval_report.get("baseline_rmse"),
            "rolling": eval_report.get("rolling"),
            "warning": eval_report.get("warning"),
            "selection_metric": selection_metric,
            "top_models": top_models,
            "task_plan": plan,
            "data_quality_report": dq_report,
            "quality_label": "Selected-cell completeness" if self.config.stream_features else ("Working set health" if state.scan_summary else "Data Health Score"),
            "eda_findings": eda_findings,
            "total_artifacts": len(artifact_mgr.artifacts),
            "executive_summary": exec_summary,
        }
