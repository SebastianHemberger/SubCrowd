"""
SubCrowd on multi-choice datasets with k options (Sections III and IV).

    worker_scores(answer, pseudo_truth, classes)   per worker W: W.o_i for every option i
    filter_scores(scores, classes)                 adds competence W.c and bias W.b
    select_workers(scores, classes)                adds whether the filters keep W
    majority_vote_scores(answer, classes)          worker_scores against majority vote
    metrics(predictions, truth, classes)           accuracy and algorithm bias

answer is a questions x workers frame (NaN = no answer) whose columns are the worker
positions 0..n-1; the scores have one row per worker, worker_col = its position.
"""

import numpy as np
import pandas as pd

from subcrowd import truth_discovery

THRESHOLD_FACTOR = 1.0   # Section V-A: both thresholds 1/k on multi-choice datasets

FILTERS = {"none": (False, False), "competence": (True, False),
           "bias": (False, True), "both": (True, True)}


def label_token(label) -> str:
    return str(int(label)).replace("-", "neg_")


def compute_o(predictions: pd.Series, reference: pd.Series, target_label) -> float:
    """W.o_i for option i = target_label: P(W answers i | pseudo-truth is not i)."""
    non_target = reference != target_label
    o_support = int(non_target.sum())
    return (((predictions == target_label) & non_target).sum() / o_support
            if o_support else np.nan)


def worker_scores(answer: pd.DataFrame, pseudo_truth: pd.Series, classes) -> pd.DataFrame:
    """One row per worker: worker_col, reference_accuracy (agreement with the
    pseudo-truth), o_<i> for every option i. Questions without a pseudo-truth
    (NaN or -1) are left out."""
    rows = []

    for worker_col in range(answer.shape[1]):
        worker_answers = answer.iloc[:, worker_col]

        usable = (
            worker_answers.notna()
            & pseudo_truth.notna()
            & pseudo_truth.ne(-1)
        )
        predictions = worker_answers.loc[usable].astype(int)
        usable_reference = pseudo_truth.loc[usable].astype(int)

        row = {
            "worker_col": worker_col,
            "reference_accuracy": (
                float(np.mean(
                    predictions.to_numpy()
                    == usable_reference.to_numpy()
                ))
                if len(predictions) else np.nan
            ),
        }

        for label in classes:
            row[f"o_{label_token(label)}"] = compute_o(
                predictions.reset_index(drop=True),
                usable_reference.reset_index(drop=True),
                label,
            )

        rows.append(row)

    return pd.DataFrame(rows)


def filter_scores(worker_scores: pd.DataFrame, classes) -> pd.DataFrame:
    """Adds competence W.c = mean of the o_i and bias W.b = max_i (o_i - mean of the
    other o_j). A worker is scorable only if every o_i can be computed, i.e. not all
    of the worker's questions have the same pseudo-truth; competence and bias are
    NaN otherwise."""
    k = len(classes)
    if k < 2:
        raise ValueError("The filters need at least two options.")
    result = worker_scores.copy()
    o_values = result[[f"o_{label_token(c)}" for c in classes]].to_numpy(float)
    valid = np.isfinite(o_values).all(axis=1)
    mean_o = o_values.mean(axis=1)
    gaps = o_values - (o_values.sum(axis=1, keepdims=True) - o_values) / (k - 1)
    result["competence"] = np.where(valid, mean_o, np.nan)
    # The maximum is nonnegative mathematically; clamp roundoff near zero.
    result["bias"] = np.where(valid, np.maximum(gaps.max(axis=1), 0), np.nan)
    result["scorable"] = valid
    return result


def threshold(value, classes, factor: float = THRESHOLD_FACTOR) -> float:
    """value, or factor / k where value is None."""
    if len(classes) < 2:
        raise ValueError("The filters need at least two options.")
    value = factor / len(classes) if value is None else value
    if not np.isfinite(value) or value < 0:
        raise ValueError("Thresholds must be finite and nonnegative.")
    return float(value)


def select_workers(worker_scores: pd.DataFrame, classes, filters: str = "both",
                   t_competence: "float | None" = None,
                   t_bias: "float | None" = None) -> pd.DataFrame:
    """filter_scores plus a column kept. The competence filter keeps W if
    W.c < t_competence, the bias filter if W.b < t_bias (both 1/k unless given); a
    filter drops every worker who is not scorable. With filters = "none" every
    worker is kept."""
    if filters not in FILTERS:
        raise ValueError(f"unknown filters '{filters}', choose from {list(FILTERS)}")
    use_competence, use_bias = FILTERS[filters]
    t_competence = threshold(t_competence, classes)
    t_bias = threshold(t_bias, classes)
    result = filter_scores(worker_scores, classes)
    if not use_competence and not use_bias:
        result["kept"] = True
        return result
    selected = result.scorable.copy()
    if use_competence:
        selected &= result.competence.lt(t_competence)
    if use_bias:
        selected &= result.bias.lt(t_bias)
    result["kept"] = selected
    return result


def kept_columns(selected: pd.DataFrame) -> list[int]:
    """The worker positions select_workers kept."""
    return selected.loc[selected["kept"], "worker_col"].astype(int).tolist()


def majority_vote(answer: pd.DataFrame, classes) -> pd.Series:
    """The default pseudo-truth: majority vote on all workers."""
    return pd.Series(truth_discovery.multi_choice(answer, classes, "majority_vote"),
                     index=answer.index)


def majority_vote_scores(answer: pd.DataFrame, classes) -> pd.DataFrame:
    """worker_scores against majority vote, the pseudo-truth of the experiments."""
    return worker_scores(answer, majority_vote(answer, classes), classes)


# --------------------------------------------------------------------------- #
# measures
# --------------------------------------------------------------------------- #
def accuracy(predictions, truth) -> float:
    return float(np.mean(predictions == truth))


def metrics(predictions, truth, classes) -> dict:
    """accuracy, and the algorithm bias (option accuracy disparity): the largest
    difference between one option's accuracy and the mean accuracy over the options.
    A question without a label (-1) counts as wrong. Options absent from the truth
    are left out of the bias."""
    predictions = np.asarray(predictions)
    truth = np.asarray(truth)
    option_accuracies = []
    for label in classes:
        mask = truth == label
        if mask.sum():
            option_accuracies.append(accuracy(predictions[mask], truth[mask]))
    values = np.asarray(option_accuracies)
    return dict(accuracy=accuracy(predictions, truth),
                bias=float(np.max(np.abs(values - values.mean()))) if len(values) else np.nan)
