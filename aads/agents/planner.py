"""
AADS Goal & Planning Agent — interprets user intent and dataset profile
to formulate structured, executable task plans.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from aads.core.config import AADSConfig
from aads.core.exceptions import AgentError
from aads.core.llm import get_llm
from aads.core.logging import get_logger
from aads.core.schemas import (
    ALLOWED_PLAN_STEPS,
    DatasetProfile,
    DecisionRecord,
    PlanStep,
    TaskPlan,
    TaskType,
)
from aads.core.state import RunState
from aads.prompts.agents.planner_prompt import (
    PLANNER_SYSTEM_PROMPT,
    PLANNER_USER_PROMPT_TEMPLATE,
)

logger = get_logger(__name__)


def _extract_json_from_text(text: str) -> dict[str, Any]:
    """Extract a JSON dictionary from raw model text."""
    text = text.strip()
    if not text:
        return {}
    # Direct JSON parse attempt
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # Markdown block parse attempt ```json ... ```
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1))
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    # Greedily match outermost { ... }
    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1))
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    return {}


def _is_valid_autonomous_drop_candidate(
    col: str,
    target: Optional[str],
    profile: DatasetProfile,
    user_objective: str,
) -> bool:
    """Validate whether an LLM-suggested column drop is safe and justified.

    Prevents LLM hallucinations from dropping predictive domain features (e.g. lab results,
    glucose, biomarkers, sensor readings, financial metrics) under the mistaken belief
    that strong predictors constitute 'diagnostic leakage'.
    """
    col_lower = col.lower().strip()
    target_lower = target.lower().strip() if target else ""

    # 1. Authoritative user drop instruction
    drop_kw_pattern = rf"(?:drop|remove|exclude|omit|delete|ignore)[^.;\n]*?\b{re.escape(col_lower)}\b"
    if re.search(drop_kw_pattern, user_objective.lower()):
        return True

    # 2. Suspected ID from profiler
    if profile.suspected_id_columns and col in profile.suspected_id_columns:
        return True

    # 3. ID naming conventions
    if re.search(r"(?:^|_)id$|^id(?:_|$)|uuid|guid|mrn|ssn|record_id|patient_id|cust_id|customer_id|row_id|index$", col_lower):
        return True

    col_meta = next((c for c in profile.columns if c.name == col), None) if profile.columns else None

    # 4. Constant column
    if col_meta and col_meta.unique_count <= 1:
        return True

    # 5. High-cardinality discrete identifier
    if col_meta and profile.n_rows > 50:
        if col_meta.unique_count / profile.n_rows > 0.95 and col_meta.dtype.lower() in ("object", "string", "int64", "int32", "int"):
            return True

    # 6. Direct target derivative / score proxy
    if target_lower:
        target_slug = re.sub(r"[^\w]", "", target_lower)
        col_slug = re.sub(r"[^\w]", "", col_lower)
        if (target_slug in col_slug and len(target_slug) > 3) or (col_slug in target_slug and len(col_slug) > 3):
            if any(k in col_slug for k in ["score", "risk", "class", "target", "pred", "outcome", "result", "category", "prob", "label"]):
                return True

    # 7. Obvious post-outcome intervention or recommendation action
    if any(k in col_lower for k in ["recommendation", "consultation", "prescription", "action_taken", "treatment_plan", "next_step"]):
        return True

    return False


class GoalPlannerAgent:
    """Agent that translates natural-language objectives and data profiles into structured plans."""

    def __init__(
        self,
        config: Optional[AADSConfig] = None,
        llm: Any = None,
    ) -> None:
        self.config = config or AADSConfig()
        self.llm = llm

    def _get_llm_instance(self) -> Any:
        if self.llm is not None:
            return self.llm
        try:
            return get_llm(self.config)
        except Exception as e:
            logger.debug("llm_init_skipped_or_failed", error=str(e))
            return None

    def plan_heuristically(
        self,
        profile: DatasetProfile,
        user_objective: str,
        target_column: Optional[str] = None,
    ) -> TaskPlan:
        """Deterministic fallback planner when LLM is unavailable."""
        obj_lower = user_objective.lower()

        # 1. Infer task type
        if any(w in obj_lower for w in ["cluster", "grouping", "segmentation"]):
            task_type = TaskType.CLUSTERING
        elif any(w in obj_lower for w in ["anomaly", "outlier detection"]):
            task_type = TaskType.ANOMALY
        elif any(w in obj_lower for w in ["forecast", "time series", "future trends"]):
            task_type = TaskType.FORECASTING
        elif any(w in obj_lower for w in ["classif", "churn", "predict category", "spam", "survived", "fraud", "binary", "default"]):
            task_type = TaskType.CLASSIFICATION
        elif any(w in obj_lower for w in ["regress", "price", "cost", "salary", "continuous", "amount", "sales", "revenue"]):
            task_type = TaskType.REGRESSION
        elif any(w in obj_lower for w in ["explore", "eda", "summary", "profile", "describe"]) and not any(w in obj_lower for w in ["predict", "train", "model"]):
            task_type = TaskType.DESCRIPTIVE
        else:
            task_type = TaskType.CLASSIFICATION

        # 2. Determine target column if applicable
        all_cols = [c.name for c in profile.columns] if profile.columns else []
        target = None
        
        # If target specified, verify it exists in dataset columns (case-insensitive fallback)
        if target_column:
            if target_column in all_cols:
                target = target_column
            else:
                # Case-insensitive match
                for col_name in all_cols:
                    if col_name.lower() == target_column.lower():
                        target = col_name
                        break

        # Fallback to profile candidates or last column if not found or not specified
        if not target:
            if profile.target_candidates:
                target = profile.target_candidates[0]
            elif all_cols:
                target = all_cols[-1]

        # Check target column profile to confirm classification vs regression
        has_explicit_class_hint = any(w in obj_lower for w in ["classif", "churn", "predict category", "category", "spam", "survived", "fraud", "binary", "default"])
        if target and task_type not in (TaskType.CLUSTERING, TaskType.ANOMALY, TaskType.FORECASTING, TaskType.DESCRIPTIVE):
            target_meta = next((c for c in profile.columns if c.name == target), None)
            if target_meta:
                is_num = target_meta.dtype.lower() in ("float64", "float32", "float", "int64", "int32", "int", "numeric")
                is_float = "float" in target_meta.dtype.lower()
                unique_cnt = target_meta.unique_count
                if not has_explicit_class_hint and is_num and unique_cnt > 2 and (is_float or unique_cnt > 20):
                    task_type = TaskType.REGRESSION
                elif unique_cnt <= 20 or has_explicit_class_hint:
                    task_type = TaskType.CLASSIFICATION
            elif not any(w in obj_lower for w in ["regress", "price", "yield", "amount", "cost"]):
                task_type = TaskType.CLASSIFICATION

        # 3. Autonomous Cognitive Column Triage & User Drop Instruction Extraction
        cols_to_drop: list[str] = []
        triage_reasons: dict[str, str] = {}
        guidelines: list[str] = []

        # A) Extract explicit user drop instructions from Natural Language Goal
        drop_patterns = [
            r"(?:drop|remove|exclude|omit|delete|ignore)\s+(?:the\s+)?(?:column[s]?\s+)?([A-Za-z0-9_,\s]+?)(?:\.|\;|\n|$|\band\b)",
        ]
        for pat in drop_patterns:
            for match in re.finditer(pat, user_objective, re.IGNORECASE):
                raw_cols = match.group(1).split(",")
                for rc in raw_cols:
                    rc_clean = rc.strip().strip("'\"`")
                    for col_name in all_cols:
                        if rc_clean.lower() == col_name.lower() and col_name != target:
                            if col_name not in cols_to_drop:
                                cols_to_drop.append(col_name)
                                triage_reasons[col_name] = f"Explicit user drop instruction in objective ('{rc_clean}')"
                                guidelines.append(f"Drop user-specified column: {col_name}")

        # B) Autonomous ID column triage: add all suspected_id_columns from profile
        if profile.suspected_id_columns:
            for id_col in profile.suspected_id_columns:
                if id_col in all_cols and id_col != target and id_col not in cols_to_drop:
                    cols_to_drop.append(id_col)
                    triage_reasons[id_col] = "Suspected high-cardinality or row identifier"

        # C) Autonomous Target Leakage triage:
        if target:
            target_slug = re.sub(r"[^\w]", "", target.lower())
            for col in all_cols:
                if col == target or col in cols_to_drop:
                    continue
                col_slug = re.sub(r"[^\w]", "", col.lower())
                if (target_slug in col_slug and len(target_slug) > 3) or (col_slug in target_slug and len(col_slug) > 3):
                    if any(k in col_slug for k in ["score", "risk", "class", "target", "pred", "outcome", "result", "category"]):
                        cols_to_drop.append(col)
                        triage_reasons[col] = f"Target leakage: column is a direct derivative/score of target '{target}'"

        # 4. Determine steps based on task type
        if task_type == TaskType.DESCRIPTIVE:
            steps_list = [
                PlanStep(step_id="profiling", description="Inspect dataset schema, missingness, and distributions"),
                PlanStep(step_id="data_quality", description="Detect missing values, anomalies, and inconsistencies", depends_on=["profiling"]),
                PlanStep(step_id="eda", description="Generate distribution plots, correlations, and exploratory summaries", depends_on=["data_quality"]),
                PlanStep(step_id="notebook_generation", description="Generate reproducible Jupyter notebook for analysis", depends_on=["eda"]),
                PlanStep(step_id="report_generation", description="Generate EDA summary report", depends_on=["notebook_generation"]),
            ]
            metric = None
        else:
            steps_list = [
                PlanStep(step_id="profiling", description="Inspect dataset schema, missingness, and distributions"),
                PlanStep(step_id="data_quality", description="Detect missing values and anomalies", depends_on=["profiling"]),
                PlanStep(step_id="eda", description="Generate distribution plots and feature-target relationships", depends_on=["data_quality"]),
                PlanStep(step_id="cleaning", description="Apply justified missing-value imputation and outlier treatment", depends_on=["eda"]),
                PlanStep(step_id="split", description="Create leakage-safe train/test partitions", depends_on=["cleaning"]),
                PlanStep(step_id="leakage_check", description="Verify no train/test contamination or target leakage", depends_on=["split"]),
                PlanStep(step_id="feature_engineering", description="Generate candidate interaction and domain features", depends_on=["leakage_check"]),
                PlanStep(step_id="preprocessing", description="Fit encoders and scalers strictly on training data", depends_on=["feature_engineering"]),
                PlanStep(step_id="ml_experiment", description="Train baseline and candidate machine learning models", depends_on=["preprocessing"]),
                PlanStep(step_id="evaluation", description="Compute diagnostics, metrics, and error analyses", depends_on=["ml_experiment"]),
                PlanStep(step_id="replanning", description="Review model performance and evaluate follow-up runs", depends_on=["evaluation"]),
                PlanStep(step_id="notebook_generation", description="Generate reproducible end-to-end Jupyter notebook", depends_on=["evaluation"]),
                PlanStep(step_id="report_generation", description="Produce final model report, metrics, and artifacts", depends_on=["notebook_generation"]),
            ]
            metric = "rmse" if task_type == TaskType.REGRESSION else "f1"

        return TaskPlan(
            task_type=task_type,
            target_column=target,
            metric=metric,
            steps=steps_list,
            columns_to_drop=cols_to_drop,
            column_triage_reasons=triage_reasons,
            user_guidelines=guidelines,
            reasoning=f"Heuristic plan formulated for objective: '{user_objective}'. Task inferred as {task_type.value}.",
            questions=["Please confirm the target column is correct."] if (not target_column and target) else [],
            notes=[f"Dataset has {profile.n_rows} rows and {profile.n_cols} columns."],
        )

    def plan(
        self,
        profile: DatasetProfile,
        state: RunState,
        resolved_task: TaskType | None = None,
    ) -> TaskPlan:
        """Formulate a task plan using LLM or heuristic fallback.

        Args:
            profile: DatasetProfile from the ProfilerAgent.
            state: The current RunState.

        Returns:
            Validated TaskPlan.
        """
        user_objective = state.user_objective or "Analyze the dataset and build a predictive model."
        target_column_hint = state.target_column or (profile.target_candidates[0] if profile.target_candidates else "None")

        if state.target_column:
            names = {c.name.lower(): c.name for c in profile.columns}
            if state.target_column.strip().lower() not in names:
                raise ValueError(f"Unknown target column: {state.target_column}")
            state.target_column = names[state.target_column.strip().lower()]
        llm = self.llm
        if llm is None and self.config.execution_mode == "ai":
            llm = self._get_llm_instance()
        plan_obj: TaskPlan

        if llm is None:
            logger.info("planner_running_heuristically", reason="No LLM instance available")
            plan_obj = self.plan_heuristically(profile, user_objective, state.target_column)
        else:
            try:
                user_prompt = PLANNER_USER_PROMPT_TEMPLATE.format(
                    user_objective=user_objective,
                    target_column_hint=target_column_hint,
                    dataset_profile_summary=profile.summary_text(),
                )

                try:
                    from langchain_core.messages import HumanMessage, SystemMessage
                    messages = [
                        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                        HumanMessage(content=user_prompt),
                    ]
                except ImportError:
                    messages = [
                        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ]

                response = llm.invoke(messages)
                content = getattr(response, "content", "") or str(response)

                parsed_json = _extract_json_from_text(content)
                if not parsed_json or "steps" not in parsed_json:
                    logger.warning("planner_llm_output_invalid_json", raw_content=content[:200])
                    plan_obj = self.plan_heuristically(profile, user_objective, state.target_column)
                else:
                    # Sanitize and validate steps against allowed vocabulary
                    raw_steps = parsed_json.get("steps", [])
                    validated_steps: list[PlanStep] = []
                    for s in raw_steps:
                        if isinstance(s, dict):
                            s_id = str(s.get("step_id", "")).strip()
                            if s_id in ALLOWED_PLAN_STEPS:
                                validated_steps.append(
                                    PlanStep(
                                        step_id=s_id,
                                        description=str(s.get("description", "")),
                                        depends_on=[d for d in s.get("depends_on", []) if d in ALLOWED_PLAN_STEPS],
                                        config=s.get("config", {}) if isinstance(s.get("config"), dict) else {},
                                    )
                                )
                        elif isinstance(s, str) and s.strip() in ALLOWED_PLAN_STEPS:
                            validated_steps.append(PlanStep(step_id=s.strip()))

                    if not validated_steps:
                        plan_obj = self.plan_heuristically(profile, user_objective, state.target_column)
                    else:
                        task_type_str = str(parsed_json.get("task_type", "classification")).lower().strip()
                        try:
                            task_type = TaskType(task_type_str)
                        except ValueError:
                            task_type = TaskType.CLASSIFICATION

                        raw_target = state.target_column or parsed_json.get("target_column")
                        all_cols = [c.name for c in profile.columns] if profile.columns else []
                        resolved_target = None
                        if raw_target:
                            if raw_target in all_cols:
                                resolved_target = raw_target
                            else:
                                for col_name in all_cols:
                                    if col_name.lower() == str(raw_target).lower():
                                        resolved_target = col_name
                                        break
                        if not resolved_target and all_cols:
                            resolved_target = profile.target_candidates[0] if profile.target_candidates else all_cols[-1]

                        raw_drop_cols = parsed_json.get("columns_to_drop", [])
                        llm_drop_cols = [c for c in raw_drop_cols if isinstance(c, str)]
                        llm_triage_reasons = parsed_json.get("column_triage_reasons", {})
                        if not isinstance(llm_triage_reasons, dict):
                            llm_triage_reasons = {}
                        llm_guidelines = parsed_json.get("user_guidelines", [])
                        if not isinstance(llm_guidelines, list):
                            llm_guidelines = []

                        # Merge heuristic drops (regex user instructions + profile suspected IDs + target leakage)
                        heuristic_plan = self.plan_heuristically(profile, user_objective, resolved_target)

                        # Filter LLM suggested drops with autonomous validation safeguard
                        valid_llm_drop_cols: list[str] = []
                        for c in llm_drop_cols:
                            if c in heuristic_plan.columns_to_drop:
                                valid_llm_drop_cols.append(c)
                            elif _is_valid_autonomous_drop_candidate(c, resolved_target, profile, user_objective):
                                valid_llm_drop_cols.append(c)
                            else:
                                logger.info(
                                    "planner_safeguard_rejected_llm_drop",
                                    column=c,
                                    reason="Feature is an independent predictive signal. Pruning without user instruction causes severe underfitting.",
                                )

                        merged_drop_cols = list(dict.fromkeys(valid_llm_drop_cols + heuristic_plan.columns_to_drop))
                        merged_triage_reasons = {**heuristic_plan.column_triage_reasons, **llm_triage_reasons}
                        merged_guidelines = list(dict.fromkeys(llm_guidelines + heuristic_plan.user_guidelines))

                        # Validate merged drops against all_cols
                        final_drop_cols = [c for c in merged_drop_cols if c in all_cols and c != resolved_target]

                        plan_obj = TaskPlan(
                            task_type=task_type,
                            target_column=resolved_target,
                            metric=parsed_json.get("metric"),
                            steps=validated_steps,
                            columns_to_drop=final_drop_cols,
                            column_triage_reasons={k: v for k, v in merged_triage_reasons.items() if k in final_drop_cols},
                            user_guidelines=merged_guidelines,
                            reasoning=str(parsed_json.get("reasoning", "")),
                            questions=parsed_json.get("questions", []) if isinstance(parsed_json.get("questions"), list) else [],
                            notes=parsed_json.get("notes", []) if isinstance(parsed_json.get("notes"), list) else [],
                        )
            except Exception as e:
                logger.warning("planner_llm_execution_failed", error=str(e))
                plan_obj = self.plan_heuristically(profile, user_objective, state.target_column)

        # Ensure target column actually exists in profile columns
        all_cols = [c.name for c in profile.columns] if profile.columns else []
        if plan_obj.target_column and plan_obj.target_column not in all_cols:
            found = False
            for col_name in all_cols:
                if col_name.lower() == str(plan_obj.target_column).lower():
                    plan_obj.target_column = col_name
                    found = True
                    break
            if not found and all_cols:
                plan_obj.target_column = profile.target_candidates[0] if profile.target_candidates else all_cols[-1]

        # Double check target column profile to guarantee task_type consistency (regression vs classification)
        if plan_obj.target_column and plan_obj.task_type not in (TaskType.CLUSTERING, TaskType.ANOMALY, TaskType.FORECASTING, TaskType.DESCRIPTIVE):
            target_meta = next((c for c in profile.columns if c.name == plan_obj.target_column), None)
            if target_meta:
                is_float = "float" in target_meta.dtype.lower()
                is_num = target_meta.dtype.lower() in ("float64", "float32", "float", "int64", "int32", "int", "numeric")
                unique_cnt = target_meta.unique_count
                if is_num:
                    binary = unique_cnt == 2
                    continuous = unique_cnt > 20 or (is_float and not binary)
                    plan_obj.task_type = TaskType.REGRESSION if continuous else TaskType.CLASSIFICATION
                else:
                    plan_obj.task_type = TaskType.CLASSIFICATION
                plan_obj.metric = "rmse" if plan_obj.task_type == TaskType.REGRESSION else "f1"

        if resolved_task is not None:
            plan_obj.task_type = resolved_task
            plan_obj.metric = "f1" if resolved_task == TaskType.CLASSIFICATION else "rmse"
        # Update state with plan
        state.task_type = plan_obj.task_type
        if plan_obj.target_column:
            state.target_column = plan_obj.target_column
        state.task_plan = [s.step_id for s in plan_obj.steps]
        state.columns_to_drop = list(plan_obj.columns_to_drop)
        state.column_triage_reasons = dict(plan_obj.column_triage_reasons)
        state.user_guidelines = list(plan_obj.user_guidelines)
        state.mark_phase_complete("planning")

        triage_summary = f" Flagged {len(plan_obj.columns_to_drop)} column(s) to drop ({', '.join(plan_obj.columns_to_drop[:5])})." if plan_obj.columns_to_drop else ""
        state.add_decision(
            DecisionRecord(
                agent="planner",
                action="formulate_plan",
                reason=f"Formulated {plan_obj.task_type.value} plan with {len(plan_obj.steps)} steps. Target: {plan_obj.target_column}.{triage_summary}",
                approval_mode=state.autonomy_mode,
                details={
                    "task_type": plan_obj.task_type.value,
                    "target_column": plan_obj.target_column,
                    "metric": plan_obj.metric,
                    "steps": state.task_plan,
                    "columns_to_drop": plan_obj.columns_to_drop,
                    "column_triage_reasons": plan_obj.column_triage_reasons,
                    "user_guidelines": plan_obj.user_guidelines,
                },
            )
        )

        logger.info(
            "planner_agent_completed",
            task_type=plan_obj.task_type.value,
            target=plan_obj.target_column,
            step_count=len(plan_obj.steps),
        )

        return plan_obj
