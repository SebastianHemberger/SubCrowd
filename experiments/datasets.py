"""
The 15 datasets of the paper (Table I), read from data/<folder>/.

    load_binary(name)         (answers, truth): answers a long table with the columns
                              worker, question, label (0/1); truth question -> 0/1
    load_multi_choice(name)   (answer, truth, worker_ids, classes): answer a questions x
                              workers frame (NaN = no answer), truth one label per
                              question, the workers' ids, the sorted labels

Where each dataset comes from is in docs/datasets.md.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DATA = Path(__file__).resolve().parents[1] / "data"

BINARY_FOLDERS = {"Duck": "duck", "RTE": "rte", "SP": "sp", "Product": "product",
                  "Tweet": "tweet"}
MULTI_CHOICE_FOLDERS = {
    "Music": "music", "Face Sentiment": "face_sentiment",
    "Weather Sentiment": "weather_sentiment", "CIFAR-10H": "cifar10h",
    "Chinese": "chinese", "English": "english", "IT": "it", "Medicine": "medicine",
    "Pokemon": "pokemon", "Science": "science",
}

_CACHE: dict = {}


def load_binary(name: str) -> tuple[pd.DataFrame, pd.Series]:
    if name not in BINARY_FOLDERS:
        raise KeyError(f"unknown binary dataset '{name}', expected one of {list(BINARY_FOLDERS)}")
    if ("binary", name) not in _CACHE:
        loader = {"Duck": _duck, "RTE": _rte, "SP": _sp, "Product": _product,
                  "Tweet": _tweet}[name]
        df, gt = loader(DATA / BINARY_FOLDERS[name])
        _CACHE["binary", name] = (df[["worker", "question", "label"]].copy(), gt)
    return _CACHE["binary", name]


def load_multi_choice(name: str) -> tuple[pd.DataFrame, pd.Series, list, list]:
    if name not in MULTI_CHOICE_FOLDERS:
        raise KeyError(f"unknown multi-choice dataset '{name}', "
                       f"expected one of {list(MULTI_CHOICE_FOLDERS)}")
    if ("multi_choice", name) not in _CACHE:
        folder = DATA / MULTI_CHOICE_FOLDERS[name]
        _CACHE["multi_choice", name] = _music(folder) if name == "Music" else _matrix(folder)
    return _CACHE["multi_choice", name]


# --------------------------------------------------------------------------- #
# binary datasets
# --------------------------------------------------------------------------- #
def _duck(folder: Path):
    """answer.yaml {worker: {image: bool}}, truth.yaml {image: bool}."""
    with open(folder / "answer.yaml") as fh:
        labels = yaml.safe_load(fh)
    with open(folder / "truth.yaml") as fh:
        gt = yaml.safe_load(fh)

    rows = []
    for worker, ann in labels.items():
        for image, lab in ann.items():
            rows.append((int(worker), int(image), int(bool(lab))))
    df = pd.DataFrame(rows, columns=["worker", "question", "label"])
    gt_s = pd.Series({int(k): int(bool(v)) for k, v in gt.items()}, name="gt")
    return df, gt_s


def _rte(folder: Path):
    """rte_crowd.txt (question, worker, label), rte_truth.txt (question, truth); tab separated."""
    crowd = pd.read_csv(folder / "rte_crowd.txt", sep="\t", header=None,
                        names=["question", "worker", "raw_label"])
    truth = pd.read_csv(folder / "rte_truth.txt", sep="\t", header=None,
                        names=["question", "raw_truth"])

    crowd["question"] = crowd["question"].astype(str)
    crowd["worker"] = crowd["worker"].astype(str)
    crowd["label"] = (crowd["raw_label"] == 1).astype("int64")

    truth["question"] = truth["question"].astype(str)
    gt_series = (truth.set_index("question")["raw_truth"] == 1).astype("int64")
    gt_series.name = "label"
    gt_series.index.name = "question"

    return crowd[["worker", "question", "label"]].reset_index(drop=True), gt_series


SP_COLUMNS = ["workerID", "taskID", "response", "goldLabel", "timeSpent"]


def _sp(folder: Path):
    """SP_amt.csv: workerID, taskID, response, goldLabel, timeSpent (with or without header)."""
    path = folder / "SP_amt.csv"
    first = path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    fields = [f.strip() for f in first.split(",")]
    # a data row has a numeric response in field 2; otherwise it is a header
    looks_like_data = len(fields) >= 4 and fields[2].lstrip("-").isdigit()
    header = None if looks_like_data else 0
    raw = pd.read_csv(path, header=header, names=SP_COLUMNS if header is None else None)
    if header == 0:
        raw.columns = SP_COLUMNS[: raw.shape[1]]

    raw["workerID"] = raw["workerID"].astype(str)
    raw["taskID"] = raw["taskID"].astype(str)
    raw["response"] = pd.to_numeric(raw["response"], errors="raise").astype("int64")
    raw["goldLabel"] = pd.to_numeric(raw["goldLabel"], errors="raise").astype("int64")

    # the gold label repeats on every row of a question: one value per question
    per_task = raw.groupby("taskID")["goldLabel"].nunique()
    conflicting = per_task[per_task > 1]
    if len(conflicting) > 0:
        raise ValueError(f"{len(conflicting)} questions have conflicting gold labels, "
                         f"e.g. {list(conflicting.index[:5])}")
    gt_series = raw.groupby("taskID")["goldLabel"].first().astype("int64")
    gt_series.index.name = "question"
    gt_series.name = "label"

    cols = {"workerID": "worker", "taskID": "question", "response": "label"}
    return raw[list(cols)].rename(columns=cols).reset_index(drop=True), gt_series


_TRUE = {"1", "1.0", "true", "yes", "y", "t"}
_FALSE = {"0", "0.0", "false", "no", "n", "f", "-1"}


def _to_binary(s: pd.Series, name: str) -> pd.Series:
    norm = s.astype(str).str.strip().str.lower()
    out = norm.map(lambda v: 1 if v in _TRUE else (0 if v in _FALSE else pd.NA))
    unknown = sorted(set(norm[out.isna()]))
    if unknown:
        raise ValueError(f"{name}: unexpected labels {unknown[:10]}")
    return out.astype("int64")


def _product(folder: Path):
    """answer.csv (question, worker, answer), truth.csv (question, truth). A repeated
    (worker, question) answer keeps the first; questions without a truth are dropped."""
    ans = pd.read_csv(folder / "answer.csv")
    ans.columns = [c.strip().lower() for c in ans.columns]
    ans = ans.rename(columns={"answer": "label"})
    ans = ans[["worker", "question", "label"]]

    truth = pd.read_csv(folder / "truth.csv")
    truth.columns = [c.strip().lower() for c in truth.columns]
    truth = truth.rename(columns={"truth": "label"})
    truth = truth[["question", "label"]]

    # ids as strings, so numeric worker ids cannot silently fail to match
    for df in (ans, truth):
        df["question"] = df["question"].astype(str).str.strip()
    ans["worker"] = ans["worker"].astype(str).str.strip()

    ans["label"] = _to_binary(ans["label"], "answer")
    truth["label"] = _to_binary(truth["label"], "truth")

    ans = ans.drop_duplicates(subset=["worker", "question"], keep="first")
    truth = truth.drop_duplicates(subset=["question"], keep="first")
    gt_series = pd.Series(truth["label"].values, index=truth["question"].values,
                          name="label", dtype="int64")
    gt_series.index.name = "question"

    items_gt = set(gt_series.index)
    if set(ans["question"].unique()) - items_gt:
        ans = ans[ans["question"].isin(items_gt)]
    gt_series = gt_series[gt_series.index.isin(set(ans["question"].unique()))]

    long_df = ans.reset_index(drop=True)
    long_df["label"] = long_df["label"].astype("int64")
    return long_df, gt_series


def _tweet(folder: Path):
    """labels.txt (worker question label), evaluation.txt (question gold); whitespace separated."""
    lab = pd.read_csv(folder / "labels.txt", sep=r"\s+", header=None,
                      names=["worker", "question", "label"], engine="python")
    lab["worker"] = lab["worker"].astype(str)
    lab["question"] = lab["question"].astype(str)
    lab["label"] = lab["label"].astype("int64")

    gold = pd.read_csv(folder / "evaluation.txt", sep=r"\s+", header=None,
                       names=["question", "label"], engine="python")
    gt_series = pd.Series(gold["label"].astype("int64").values,
                          index=gold["question"].astype(str).values, name="label")
    gt_series.index.name = "question"

    return lab[["worker", "question", "label"]].reset_index(drop=True), gt_series


# --------------------------------------------------------------------------- #
# multi-choice datasets
# --------------------------------------------------------------------------- #
_MISSING_TEXT = {"", "nan", "na", "none", "null"}


def _detect_separator(path: Path) -> str:
    """Comma, semicolon or tab, from the first non-empty line."""
    with path.open("r", encoding="utf-8-sig") as stream:
        first_line = next((line.strip() for line in stream if line.strip()), "")
    return next((sep for sep in (",", ";", "\t") if sep in first_line), ",")


def _trim_trailing_empty_rows(frame: pd.DataFrame) -> pd.DataFrame:
    end = len(frame)
    while end > 0 and frame.iloc[end - 1].isna().all():
        end -= 1
    return frame.iloc[:end].reset_index(drop=True)


def _trim_trailing_empty_columns(frame: pd.DataFrame) -> pd.DataFrame:
    end = frame.shape[1]
    while end > 0 and frame.iloc[:, end - 1].isna().all():
        end -= 1
    return frame.iloc[:, :end].copy()


def _read_numeric_csv(path: Path) -> pd.DataFrame:
    """The CSV as numbers, genuine missing cells as NaN; fails on a non-numeric label."""
    raw = pd.read_csv(path, sep=_detect_separator(path), header=None, dtype=str,
                      keep_default_na=False, na_filter=False, encoding="utf-8-sig",
                      skip_blank_lines=False)
    normalized = raw.map(
        lambda value: np.nan
        if str(value).strip().lower() in _MISSING_TEXT
        else str(value).strip()
    )
    numeric = normalized.apply(pd.to_numeric, errors="coerce")
    malformed = normalized.notna() & numeric.isna()
    if malformed.any().any():
        row, col = np.argwhere(malformed.to_numpy())[0]
        raise ValueError(f"{path}: non-numeric label {raw.iat[row, col]!r} at row {row + 1}, "
                         f"column {col + 1}")
    return numeric


def _matrix(folder: Path):
    """answer.csv: one row per question, one column per worker, empty = no answer;
    truth.csv: one label per question; workers.csv (optional): column workerID.
    A question without a truth is dropped."""
    answer = _read_numeric_csv(folder / "answer.csv")
    truth_frame = _read_numeric_csv(folder / "truth.csv")

    answer = _trim_trailing_empty_rows(answer)
    answer = _trim_trailing_empty_columns(answer)
    truth_frame = _trim_trailing_empty_rows(truth_frame)
    truth_frame = _trim_trailing_empty_columns(truth_frame)

    if truth_frame.shape[1] != 1:
        raise ValueError(f"{folder}/truth.csv: expected one column, found {truth_frame.shape[1]}")
    if len(answer) != len(truth_frame):
        raise ValueError(f"row count mismatch in {folder}: answer.csv={len(answer)}, "
                         f"truth.csv={len(truth_frame)}")

    truth = truth_frame.iloc[:, 0]
    missing_truth = truth.isna()
    if missing_truth.any():
        warnings.warn(f"{folder}: dropping {int(missing_truth.sum())} question(s) without truth",
                      RuntimeWarning, stacklevel=2)
        answer = answer.loc[~missing_truth].reset_index(drop=True)
        truth = truth.loc[~missing_truth].reset_index(drop=True)

    labels = answer.to_numpy(dtype=float)
    finite_answers = labels[~np.isnan(labels)]
    if finite_answers.size and not np.isfinite(finite_answers).all():
        raise ValueError(f"{folder}/answer.csv: labels must be finite numbers")
    if finite_answers.size and not np.allclose(finite_answers, np.round(finite_answers)):
        raise ValueError(f"{folder}/answer.csv: labels must be integer coded")
    truth_values = truth.to_numpy(dtype=float)
    if not np.isfinite(truth_values).all():
        raise ValueError(f"{folder}/truth.csv: truth labels must be finite")
    if not np.allclose(truth_values, np.round(truth_values)):
        raise ValueError(f"{folder}/truth.csv: truth labels must be integer coded")
    truth_values = np.round(truth_values).astype(int)

    answer = pd.DataFrame(labels)
    truth = pd.Series(truth_values, name="ground_truth")
    worker_ids: list = list(range(answer.shape[1]))
    workers_path = folder / "workers.csv"
    if workers_path.is_file():
        workers = pd.read_csv(workers_path)
        if "workerID" not in workers.columns or len(workers) != answer.shape[1]:
            warnings.warn(f"{workers_path}: workerID does not match the answer columns; "
                          "using column positions", RuntimeWarning, stacklevel=2)
        else:
            worker_ids = workers["workerID"].tolist()
    classes = sorted(set(labels[~np.isnan(labels)].astype(int)) | set(truth_values.tolist()))
    if len(classes) < 2:
        raise ValueError(f"{folder}: expected at least two labels, found {classes}")
    return answer, truth.astype(int), worker_ids, classes


def _integer_labels(values: pd.Series, source: str) -> pd.Series:
    normalized = values.astype("string").str.strip().str.lower()
    normalized = normalized.mask(normalized.isin(_MISSING_TEXT))
    normalized = normalized.replace({"true": "1", "false": "0"})
    numeric = pd.to_numeric(normalized, errors="coerce").astype(float)
    if (normalized.notna() & numeric.isna()).any():
        raise ValueError(f"{source}: labels must be numeric integers or booleans")
    observed = numeric.dropna().to_numpy()
    if not np.isfinite(observed).all() or not np.equal(observed, np.round(observed)).all():
        raise ValueError(f"{source}: labels must be finite integers")
    return numeric


def _music(folder: Path):
    """MS.csv: worker, question, label, truth (no header). Questions and workers are
    sorted by id; repeated identical answers count once."""
    path = folder / "MS.csv"
    data = pd.read_csv(path, dtype={"worker": str, "item": str}, keep_default_na=False,
                       encoding="utf-8-sig", header=None,
                       names=["worker", "item", "label", "truth"])
    answers = data[["item", "worker", "label"]].copy()
    truths = data[["item", "truth"]].rename(columns={"truth": "label"}).copy()
    for frame, columns in ((answers, ("item", "worker")), (truths, ("item",))):
        for column in columns:
            frame[column] = frame[column].astype("string").str.strip()
            if frame[column].isna().any() or frame[column].eq("").any():
                raise ValueError(f"{path}: missing {column} identifiers")
        frame["label"] = _integer_labels(frame.label, str(path))
    answers = answers.dropna(subset=["label"])
    truths = truths.dropna(subset=["label"])
    if truths.groupby("item").label.nunique().gt(1).any():
        raise ValueError(f"{path}: conflicting ground truth")
    truths = truths.drop_duplicates("item")
    answers = answers.loc[answers.item.isin(truths.item)]
    if answers.groupby(["item", "worker"]).label.nunique().gt(1).any():
        raise ValueError(f"{path}: conflicting answers for a worker and question")
    answers = answers.drop_duplicates(["item", "worker"])
    classes = sorted(set(answers.label.astype(int)) | set(truths.label.astype(int)))
    if len(classes) < 2:
        raise ValueError(f"{path}: expected at least two labels, found {classes}")
    if -1 in classes:      # -1 is reserved for "no answer"
        mapping = {label: index for index, label in enumerate(classes)}
        answers["label"] = answers.label.map(mapping)
        truths["label"] = truths.label.map(mapping)
        classes = list(range(len(classes)))
    items = sorted(truths.item)
    workers = sorted(answers.worker.unique())
    answer = answers.pivot(index="item", columns="worker", values="label").reindex(
        index=items, columns=workers,
    ).astype(float)
    truth = truths.set_index("item").label.reindex(items).astype(int).rename("ground_truth")
    answer = answer.reset_index(drop=True)
    return answer, truth.reset_index(drop=True), workers, classes
