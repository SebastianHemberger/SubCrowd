"""
The truth discovery approaches of the paper (Section V-A), one call per family.

    binary(df, approach)                      question -> 0/1 Series, None if it failed
    multi_choice(answer, classes, approach)   one label per question, -1 where none

    df       long table with the columns worker, question, label (0/1)
    answer   questions x workers frame, NaN = no answer, labels as listed in classes

Binary: majority vote, Dawid-Skene, GLAD, P-TD, HITS. Multi-choice: majority vote,
P-TD, HITS and, for the heterogeneous datasets, Hyper-majority vote.

    majority_vote.py   dawid_skene.py   glad.py   p_td.py   hits.py   hyper_mv.py
"""

import numpy as np
import pandas as pd

from . import majority_vote
from .dawid_skene import dawid_skene
from .glad import glad_baseline
from .hits import hits, hits_predict
from .hyper_mv import HYPER_K, HYPER_M, HYPER_SEED, hyper_truth
from .p_td import p_td, p_td_predict

BINARY = ["majority_vote", "dawid_skene", "glad", "p_td", "hits"]
MULTI_CHOICE = ["majority_vote", "p_td", "hits", "hyper_mv"]
NAMES = {"majority_vote": "MV", "dawid_skene": "DS", "glad": "GLAD", "p_td": "P-TD",
         "hits": "HITS", "hyper_mv": "Hyper-MV"}
GLAD_SEED = 0


def to_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """workers x questions matrix of labels; NaN where a worker gave no answer."""
    return df.pivot(index="worker", columns="question", values="label")


def _binary(mat: pd.DataFrame, approach: str) -> pd.Series:
    mv = majority_vote.binary(mat)
    if approach == "majority_vote":
        return mv
    answers = mat.T   # rows = questions, columns = workers
    if approach == "glad":
        predicted = pd.Series(glad_baseline(answers, n_choices=2, seed=GLAD_SEED))
    elif approach == "dawid_skene":
        predicted = pd.Series(dawid_skene(mat)[0])
    elif approach == "p_td":
        predicted = p_td(mat)
    elif approach == "hits":
        predicted = hits(mat)
    else:
        raise ValueError(f"unknown binary approach '{approach}', choose from {BINARY}")
    # a question the approach gives no label keeps majority vote's
    return predicted.reindex(mv.index).fillna(mv).astype(int)


def binary(df: pd.DataFrame, approach: str) -> "pd.Series | None":
    if df.empty or df["worker"].nunique() == 0:
        return None
    try:
        return _binary(to_matrix(df[["worker", "question", "label"]]), approach)
    except Exception as exc:
        print(f"    [warn] {approach} failed: {type(exc).__name__}: {exc}")
        return None


def multi_choice(answer: pd.DataFrame, classes, approach: str) -> np.ndarray:
    if answer.shape[1] == 0:
        return np.full(len(answer), -1, dtype=int)
    if approach == "majority_vote":
        predictions = majority_vote.multi_choice(answer.to_numpy(dtype=float))
    elif approach == "p_td":
        predictions = p_td_predict(answer, classes=classes).to_numpy(dtype=int)
    elif approach == "hits":
        predictions = hits_predict(answer, classes=classes).to_numpy(dtype=int)
    elif approach == "hyper_mv":
        predictions = hyper_truth(answer, k=HYPER_K, m=HYPER_M,
                                  seed=HYPER_SEED).to_numpy(dtype=int)
    else:
        raise ValueError(f"unknown multi-choice approach '{approach}', "
                         f"choose from {MULTI_CHOICE}")
    # a question nobody answered gets no label, not an implicit vote for the first one
    predictions = np.array(predictions, dtype=int, copy=True)
    predictions[~answer.notna().any(axis=1).to_numpy()] = -1
    return predictions
