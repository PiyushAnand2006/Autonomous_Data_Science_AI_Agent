"""Analysis without a prediction target or synthetic holdout scores."""

import pickle

from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.linear_model import SGDOneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score

from aads.agents.cleaning import CleaningAgent
from aads.core.schemas import ArtifactType, TaskType
from aads.tools.processing.preprocessor import build_and_fit_preprocessor


def analyze(df, state, artifacts, quality, eda, raw_path):
    name = "Descriptive analysis"
    lines = [
        f"# {state.task_type.value.title()} analysis",
        state.user_objective,
        quality.summary_text(),
        eda.summary,
        *eda.univariate_insights,
        *eda.bivariate_insights,
        *eda.correlation_insights,
    ]
    if state.task_type != TaskType.DESCRIPTIVE:
        cleaned, cleaning = CleaningAgent(artifact_manager=artifacts).run(df, state)
        if cleaned.empty or len(cleaned) < 4:
            raise ValueError("Need at least four distinct rows and one usable feature")
        encoder, matrix, _ = build_and_fit_preprocessor(cleaned)
        encoder.cleaning_, encoder.input_columns_ = cleaning, list(cleaned)
        encoder.feature_recipe_ = []
        state.mark_phase_complete("preprocessing")
        if state.task_type == TaskType.CLUSTERING:
            choices = []
            for k in range(2, min(6, len(matrix))):
                candidate = KMeans(n_clusters=k, random_state=state.random_seed, n_init=5)
                labels = candidate.fit_predict(matrix)
                if 1 < len(set(labels)) < len(matrix):
                    score = silhouette_score(
                        matrix,
                        labels,
                        sample_size=min(2000, len(matrix)),
                        random_state=state.random_seed,
                    )
                    choices.append((score, candidate))
            if not choices:
                raise ValueError("No distinct clusters found")
            score, model = max(choices, key=lambda choice: choice[0])
            if state.scan_summary:
                model = MiniBatchKMeans(
                    n_clusters=model.n_clusters,
                    init=model.cluster_centers_,
                    n_init=1,
                    random_state=state.random_seed,
                )
                fit_batches(raw_path, encoder, model, state)
                score = silhouette_score(
                    matrix,
                    model.predict(matrix),
                    sample_size=min(2000, len(matrix)),
                    random_state=state.random_seed,
                )
            output = cleaned.assign(cluster=model.predict(matrix))
            lines.append(f"{model.n_clusters} groups, in-sample silhouette {score:.4f}.")
        else:
            if state.scan_summary:
                model = SGDOneClassSVM(random_state=state.random_seed, nu=0.05, average=True)
                fit_batches(raw_path, encoder, model, state)
            else:
                model = IsolationForest(random_state=state.random_seed).fit(matrix)
            flags = model.predict(matrix) == -1
            output = cleaned.assign(anomaly=flags, anomaly_score=-model.decision_function(matrix))
            lines.append(f"Flagged {flags.sum()} of {len(flags)} observations for review.")
        name = type(model).__name__
        state.mark_phase_complete("ml_experiment")
        path = artifacts.get_path("experiments") / "assignments.csv"
        output.to_csv(path, index=False)
        artifacts.register_artifact(
            ArtifactType.EXPERIMENT_LOG, path, "Assignments for cleaned rows"
        )
        lines.append("See 09_Experiments/assignments.csv for assignments on cleaned observations.")
        if state.scan_summary:
            path = artifacts.get_path("experiments") / "source_assignments.parquet"
            count = assign_source(raw_path, encoder, model, path)
            if count != state.scan_summary["source_rows"]:
                raise ValueError("Assignment count differs from scanned rows")
            artifacts.register_artifact(
                ArtifactType.EXPERIMENT_LOG, path, "Assignments for every source row"
            )
            lines.append(
                f"See 09_Experiments/{path.name} for all {count:,} source rows in input order (zero-based)."
            )
        for filename, obj in [("best_model.pkl", model), ("preprocessing_pipeline.pkl", encoder)]:
            path = artifacts.get_path("models") / filename
            path.write_bytes(pickle.dumps(obj))
            artifacts.register_artifact(ArtifactType.MODEL, path, name)
    return name, {"summary": "\n\n".join(lines), "metrics": {}}


def fit_batches(path, encoder, model, state):
    from aads.tools.processing.large import source

    count = 0
    with source(path) as data:
        size = max(8, min(32768, 1000000 // max(len(data.columns), len(encoder.feature_names_), 1)))
        for batch in data.to_arrow_reader(size):
            model.partial_fit(encoder.transform_raw(batch.to_pandas()))
            count += len(batch)
    if count != state.scan_summary["source_rows"]:
        raise ValueError("Incomplete incremental fit")
    state.scan_summary["refit_rows"] = count


def assign_source(raw_path, encoder, model, path):
    """Apply the frozen sample fit to each input observation, including duplicates."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from aads.tools.processing.large import source

    cluster = isinstance(model, (KMeans, MiniBatchKMeans))
    fields = (
        [("cluster", pa.int32())]
        if cluster
        else [("anomaly", pa.bool_()), ("anomaly_score", pa.float64())]
    )
    schema = pa.schema([("source_row", pa.int64()), *fields])
    count = 0
    with source(raw_path) as data, pq.ParquetWriter(path, schema) as out:
        size = max(1, min(32768, 1000000 // max(len(data.columns), len(encoder.feature_names_), 1)))
        for batch in data.to_arrow_reader(size):
            matrix = encoder.transform_raw(batch.to_pandas())
            values = {"source_row": np.arange(count, count + len(batch))}
            if cluster:
                values["cluster"] = model.predict(matrix)
            else:
                scores = -model.decision_function(matrix)
                values.update(anomaly=scores > 0, anomaly_score=scores)
            out.write_table(pa.table(values, schema=schema))
            count += len(batch)
    return count
