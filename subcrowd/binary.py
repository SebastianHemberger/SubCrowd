"""
SubCrowd on binary datasets (Sections III and IV). Labels: 1 = "Yes", 0 = "No".

    worker_scores(df, pseudo_truth)    per worker W: W.o, W.p, competence W.c, bias W.b
    select_workers(df, pseudo_truth)   the scores and whether the filters keep W
    subcrowd(df, approach)             the filters, then the approach on the kept workers
    accuracy(pred, truth)              share of questions answered correctly
    algorithm_bias(pred, truth)        option accuracy disparity (Section III-C)

df is a long table with the columns worker, question, label.
"""

import numpy as np
import pandas as pd

from subcrowd import truth_discovery

T_COMPETENCE = 0.2    # Section V-A: both thresholds 0.2 on binary datasets
T_BIAS = 0.2

# which of the two filters each setting applies: (competence filter, bias filter)
FILTERS = {"none": (False, False), "competence": (True, False),
           "bias": (False, True), "both": (True, True)}


def worker_scores(df: pd.DataFrame, pseudo_truth: pd.Series) -> pd.DataFrame:
    """Per worker, against the pseudo-truth (question -> 0/1):
        o           W.o = P(W.answer = Yes | truth = No)    optimistic score
        p           W.p = P(W.answer = No | truth = Yes)    pessimistic score
        competence  W.c = (W.o + W.p) / 2
        bias        W.b = |W.o - W.p|
    o (p) is NaN for a worker who answered no question whose pseudo-truth is No (Yes)."""
    gt = pd.Series(pseudo_truth)
    answers = df.copy()
    answers["gt"] = answers["question"].map(gt)
    answers = answers.dropna(subset=["gt"])
    answers["gt"] = answers["gt"].astype(int)

    recs = []
    for w, grp in answers.groupby("worker"):
        pos = grp[grp["gt"] == 1]
        neg = grp[grp["gt"] == 0]
        o = (neg["label"] == 1).mean() if len(neg) else np.nan
        p = (pos["label"] == 0).mean() if len(pos) else np.nan
        recs.append((w, o, p))

    res = pd.DataFrame(recs, columns=["worker", "o", "p"]).set_index("worker")
    res["competence"] = (res["o"] + res["p"]) / 2.0
    res["bias"] = (res["o"] - res["p"]).abs()
    return res


def select_workers(df: pd.DataFrame, pseudo_truth: pd.Series, filters: str = "both",
                   t_competence: float = T_COMPETENCE, t_bias: float = T_BIAS) -> pd.DataFrame:
    """worker_scores plus a column kept. The competence filter keeps W if
    W.c <= t_competence, the bias filter if W.b <= t_bias; both keep W if W passes
    both. A filter drops every worker whose o or p is NaN."""
    if filters not in FILTERS:
        raise ValueError(f"unknown filters '{filters}', choose from {list(FILTERS)}")
    use_competence, use_bias = FILTERS[filters]
    scores = worker_scores(df, pseudo_truth)
    if not use_competence and not use_bias:
        scores["kept"] = True
        return scores

    def kept(r):
        if np.isnan(r["o"]) or np.isnan(r["p"]):
            return False
        ok = True
        if use_competence:
            ok = ok and (r["competence"] <= t_competence)
        if use_bias:
            ok = ok and (r["bias"] <= t_bias)
        return bool(ok)

    scores["kept"] = scores.apply(kept, axis=1) if len(scores) else pd.Series(dtype=bool)
    return scores


def kept_answers(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """The answers of the workers select_workers kept."""
    return df[df["worker"].isin(set(scores.index[scores["kept"]]))].copy()


def fill_uncovered(pred: "pd.Series | None", fallback: pd.Series) -> tuple[pd.Series, int]:
    """pred, with every question it has no label for taken from fallback; and how
    many questions were filled in."""
    covered = pd.Series(dtype=object) if pred is None else pred.dropna()
    filled = covered.combine_first(fallback)
    return filled, int(len(filled.index.difference(covered.index)))


def subcrowd(df: pd.DataFrame, approach: str, filters: str = "both",
             pseudo_truth: "pd.Series | None" = None, t_competence: float = T_COMPETENCE,
             t_bias: float = T_BIAS, original: "pd.Series | None" = None) -> dict:
    """SubCrowd with a truth discovery approach (truth_discovery.BINARY).

    original      the approach on all workers (computed if not given)
    pseudo_truth  what the workers are scored against; by default original
    Returns dict(predictions, n_workers, n_filled): the approach on the kept workers,
    a question no kept worker answered taking original's label (n_filled of them)."""
    if original is None:
        original = truth_discovery.binary(df, approach)
    if filters == "none":
        kept, pred = df, original
    else:
        scores = select_workers(df, original if pseudo_truth is None else pseudo_truth,
                                filters, t_competence, t_bias)
        kept = kept_answers(df, scores)
        pred = truth_discovery.binary(kept, approach)
    predictions, n_filled = fill_uncovered(pred, original)
    return dict(predictions=predictions, n_workers=int(kept["worker"].nunique()),
                n_filled=n_filled)


# --------------------------------------------------------------------------- #
# measures
# --------------------------------------------------------------------------- #
def accuracy(pred: "pd.Series | None", truth: pd.Series) -> float:
    """Share of the questions with a known truth that pred answers correctly."""
    if pred is None:
        return np.nan
    common = pred.index.intersection(truth.index)
    if len(common) == 0:
        return np.nan
    return float((pred.loc[common] == truth.loc[common]).mean())


def algorithm_bias(pred: "pd.Series | None", truth: pd.Series) -> float:
    """Option accuracy disparity: the largest difference between one option's
    accuracy and the mean accuracy over the options. With two options this is half
    the difference between their accuracies."""
    if pred is None:
        return np.nan
    common = pred.index.intersection(truth.index)
    if len(common) == 0:
        return np.nan
    p, g = pred.loc[common], truth.loc[common]
    accs = []
    for opt in sorted(g.unique()):
        mask = g == opt
        if mask.sum() == 0:
            continue
        accs.append(float((p[mask] == opt).mean()))
    if len(accs) < 2:
        return np.nan
    a = np.asarray(accs)
    return float(max(a.max() - a.mean(), a.mean() - a.min()))
