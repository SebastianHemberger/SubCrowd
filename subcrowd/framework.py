"""
The SubCrowd framework on any crowd answers (Section IV, Fig. 2):

    1. pseudo-truth estimation: a truth discovery approach on all workers
    2. worker scores against the pseudo-truth: competence W.c and bias W.b
    3. the competence filter and the bias filter
    4. the truth discovery approach on the workers that are kept

    run(answers, approach, filters, truth=None, ...)   -> Result

answers is a long table with the columns question, worker, answer. Labels can be
numbers or strings; with two labels the binary version runs (subcrowd/binary.py),
with more the multi-choice version (subcrowd/multichoice.py). Unless given, the
settings are those of the experiments: thresholds 0.2 (binary) or 1/k
(multi-choice), pseudo-truth the approach itself (binary) or majority vote
(multi-choice).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from subcrowd import binary, multichoice, truth_discovery

FILTER_NAMES = {"none": "no filter", "competence": "competence filter",
                "bias": "bias filter", "both": "both filters"}


@dataclass
class Result:
    family: str                 # "binary" or "multi_choice"
    labels: list                # the labels, in sorted order
    approach: str
    filters: str                # none / competence / bias / both
    thresholds: tuple           # (t_competence, t_bias); None where that filter is off
    predictions: pd.DataFrame   # question, original, subcrowd[, truth]
    workers: pd.DataFrame       # worker, scores..., kept
    metrics: dict = field(default_factory=dict)   # {"original": {...}, "SubCrowd": {...}}
    n_uncovered: int = 0        # questions no kept worker answered
    pseudo_truth: str = ""      # the pseudo-truth estimator


def _clean(answers: pd.DataFrame) -> pd.DataFrame:
    answers = answers[["question", "worker", "answer"]].dropna()
    duplicates = answers.duplicated(["question", "worker"], keep="last")
    if duplicates.any():
        print(f"note: {int(duplicates.sum())} repeated answers (same question and worker); "
              f"the last one counts", flush=True)
    return answers[~duplicates].reset_index(drop=True)


def run(answers: pd.DataFrame, approach: str = "majority_vote", filters: str = "both",
        truth: pd.Series | None = None, t_competence: float | None = None,
        t_bias: float | None = None, pseudo_truth: str | None = None) -> Result:
    """answers: columns question, worker, answer. truth: question -> label (optional,
    only to report accuracy and algorithm bias). pseudo_truth: the approach that
    estimates the pseudo-truth, or "gold" for the truth itself."""
    if filters not in FILTER_NAMES:
        raise ValueError(f"unknown filters '{filters}', choose from {list(FILTER_NAMES)}")
    if pseudo_truth == "gold" and truth is None:
        raise ValueError("pseudo-truth 'gold' needs the truth")
    answers = _clean(answers)
    if truth is not None:
        truth = truth[truth.index.isin(set(answers["question"]))]

    present = set(answers["answer"]) | (set(truth) if truth is not None else set())
    try:
        labels = sorted(present)
    except TypeError:                     # numbers and strings mixed
        labels = sorted(present, key=str)
    if len(labels) < 2:
        raise ValueError(f"need at least two different labels, found {labels}")
    code = {label: i for i, label in enumerate(labels)}
    coded = answers.assign(answer=answers["answer"].map(code).astype(int))
    coded_truth = truth.map(code).astype(int) if truth is not None else None

    family = "binary" if len(labels) == 2 else "multi_choice"
    allowed = truth_discovery.BINARY if family == "binary" else truth_discovery.MULTI_CHOICE
    if approach not in allowed:
        raise ValueError(f"'{approach}' does not run on {family} data; choose from {allowed}")
    if pseudo_truth is None:            # the experiments' setting for each family
        pseudo_truth = approach if family == "binary" else "majority_vote"
    if pseudo_truth not in allowed + ["gold"]:
        raise ValueError(f"pseudo-truth '{pseudo_truth}' does not run on {family} data; "
                         f"choose from {allowed + ['gold']}")

    runner = _binary if family == "binary" else _multi_choice
    result = runner(coded, approach, filters, coded_truth, t_competence, t_bias,
                    pseudo_truth, len(labels))
    result.labels = labels

    # back from codes to the labels the data uses
    decode = dict(enumerate(labels))
    for column in ("original", "subcrowd", "truth"):
        if column in result.predictions:
            result.predictions[column] = result.predictions[column].map(decode)
    result.workers = result.workers.rename(
        columns={f"o_{i}": f"o_{label}" for i, label in decode.items()})
    return result


def _binary(coded, approach, filters, truth, t_competence, t_bias, pseudo_truth,
            n_labels) -> Result:
    df = coded.rename(columns={"answer": "label"})[["worker", "question", "label"]]
    t_c = binary.T_COMPETENCE if t_competence is None else t_competence
    t_b = binary.T_BIAS if t_bias is None else t_bias

    original = truth_discovery.binary(df, approach)
    if original is None:
        raise RuntimeError(f"{approach} failed on this data")
    if pseudo_truth == "gold":
        reference = truth
    elif pseudo_truth == approach:
        reference = original
    else:
        reference = truth_discovery.binary(df, pseudo_truth)
        if reference is None:
            raise RuntimeError(f"{pseudo_truth} failed on this data")

    scores = binary.select_workers(df, reference, filters, t_c, t_b)
    kept = binary.kept_answers(df, scores)
    pred = original if filters == "none" else truth_discovery.binary(kept, approach)
    # a question no kept worker answered keeps the original version's label
    filled, n_uncovered = binary.fill_uncovered(pred, original)

    predictions = pd.DataFrame({"original": original,
                                "subcrowd": filled.reindex(original.index)})
    predictions["filled_from_original"] = ~predictions.index.isin(
        [] if pred is None else pred.dropna().index)

    metrics = {}
    if truth is not None:
        predictions["truth"] = truth.reindex(predictions.index)
        for label, p in (("original", original), ("SubCrowd", filled)):
            metrics[label] = dict(accuracy=binary.accuracy(p, truth),
                                  bias=binary.algorithm_bias(p, truth))
    return Result("binary", [], approach, filters, _shown(filters, t_c, t_b),
                  _tidy(predictions), scores.reset_index(), metrics, n_uncovered,
                  pseudo_truth)


def _predict(subset: pd.DataFrame, classes, approach: str) -> np.ndarray:
    """One label per question of a questions x workers frame, -1 where none."""
    if subset.shape[1] == 0 or (approach == "p_td" and subset.shape[1] < 2):
        return np.full(len(subset), -1, dtype=int)
    return truth_discovery.multi_choice(subset, classes, approach)


def _multi_choice(coded, approach, filters, truth, t_competence, t_bias, pseudo_truth,
                  n_labels) -> Result:
    matrix = coded.pivot(index="question", columns="worker", values="answer")
    questions, worker_ids = list(matrix.index), list(matrix.columns)
    # questions x workers, positions as index and columns, NaN = no answer
    answer = pd.DataFrame(matrix.to_numpy(dtype=float))
    classes = list(range(n_labels))

    if pseudo_truth == "majority_vote":
        scores = multichoice.majority_vote_scores(answer, classes)
    else:
        if pseudo_truth == "gold":
            reference = truth.reindex(questions).reset_index(drop=True)
        else:
            reference = pd.Series(_predict(answer, classes, pseudo_truth))
        scores = multichoice.worker_scores(answer, reference, classes)
    selected = multichoice.select_workers(scores, classes, filters, t_competence, t_bias)
    keep = multichoice.kept_columns(selected)
    t_c = multichoice.threshold(t_competence, classes)
    t_b = multichoice.threshold(t_bias, classes)

    original = _predict(answer, classes, approach)
    pred = original if filters == "none" else _predict(answer.iloc[:, keep], classes, approach)
    predictions = pd.DataFrame({"original": original, "subcrowd": pred},
                               index=pd.Index(questions, name="question"))
    predictions = predictions.replace(-1, np.nan)     # -1: no answer left to aggregate
    n_uncovered = int(predictions["subcrowd"].isna().sum())

    o_columns = [f"o_{multichoice.label_token(c)}" for c in classes]
    workers = selected.assign(worker=[worker_ids[int(c)] for c in selected["worker_col"]])
    workers = workers[["worker", "competence", "bias", *o_columns, "reference_accuracy",
                       "kept"]]

    metrics = {}
    if truth is not None:
        predictions["truth"] = truth.reindex(predictions.index)
        has_truth = predictions["truth"].notna().to_numpy()
        gold = predictions["truth"].to_numpy()[has_truth].astype(int)
        for label, p in (("original", original), ("SubCrowd", pred)):
            metrics[label] = multichoice.metrics(np.asarray(p)[has_truth], gold, classes)
    return Result("multi_choice", [], approach, filters, _shown(filters, t_c, t_b),
                  _tidy(predictions), workers.reset_index(drop=True), metrics, n_uncovered,
                  pseudo_truth)


def _shown(filters, t_c, t_b) -> tuple:
    return (t_c if filters in ("competence", "both") else None,
            t_b if filters in ("bias", "both") else None)


def _tidy(predictions: pd.DataFrame) -> pd.DataFrame:
    predictions.index.name = "question"
    return predictions.reset_index()
