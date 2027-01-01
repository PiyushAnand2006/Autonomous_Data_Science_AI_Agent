"""Binary validation cutoffs shared by batch and in-memory models."""

import numpy as np


class RecallClassifier:
    def __init__(self, estimator, threshold):
        self.estimator = estimator
        self.threshold = threshold
        self.aads_classes_ = estimator.aads_classes_

    def predict_proba(self, x):
        return self.estimator.predict_proba(x)

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] >= self.threshold).astype(int)


def histogram(y, probabilities):
    bins = np.floor(probabilities * 10000).astype(int)
    return np.array([np.bincount(bins[y == label], minlength=10001) for label in range(2)])


def binary_scores(hist, threshold=None, rare=False, min_recall=None):
    # Tune on validation counts only. Freeze the cutoff for the independent test.
    fp, tp = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1]
    negatives, positives = hist.sum(axis=1)
    f1 = 2 * tp / np.maximum(1, positives + tp + fp)
    f2 = 5 * tp / np.maximum(1, 4 * positives + tp + fp)
    if threshold is None:
        if not positives or not negatives:
            raise ValueError("Validation needs examples of both labels to tune the threshold")
        objective = np.where(f1 >= 0.8 * f1.max(), f2, -1) if rare else f1
        if rare and min_recall is not None:
            precision = tp / np.maximum(1, tp + fp)
            objective = np.where(tp >= positives * min_recall, precision, -1)
        i = int(objective.argmax())
    else:
        i = round(threshold * 10000)
    return dict(
        f1=float(f1[i]),
        f2=float(f2[i]),
        precision=float(tp[i] / max(1, tp[i] + fp[i])),
        recall=float(tp[i] / max(1, positives)),
        accuracy=float((tp[i] + negatives - fp[i]) / hist.sum()),
    ), i / 10000
