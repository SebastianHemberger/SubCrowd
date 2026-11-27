"""
SubCrowd on your own crowd answers, from the command line.

Run     python -m subcrowd answers.csv
        python -m subcrowd answers.csv --truth truth.csv
        python -m subcrowd answers.csv --approach glad --pseudo-truth p_td
        python -m subcrowd answers.csv --filters competence --t-competence 0.3

Input   answers.csv   one row per answer: question, worker, answer
        truth.csv     optional: question, truth (only to report accuracy and bias)

Output  <out>/predictions.csv   per question: the original and the SubCrowd answer
        <out>/workers.csv       per worker: the scores and whether the filters kept them
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

from subcrowd import truth_discovery
from subcrowd.framework import FILTER_NAMES, Result, run


def read_answers(path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if {"question", "worker", "answer"} <= set(frame.columns):
        frame = frame[["question", "worker", "answer"]]
    elif frame.shape[1] == 3:
        frame.columns = ["question", "worker", "answer"]
    else:
        sys.exit(f"{path}: expected the columns question, worker, answer "
                 f"(or three columns in that order), found {list(frame.columns)}")
    return frame


def read_truth(path) -> pd.Series:
    frame = pd.read_csv(path)
    if {"question", "truth"} <= set(frame.columns):
        frame = frame[["question", "truth"]]
    elif frame.shape[1] == 2:
        frame.columns = ["question", "truth"]
    else:
        sys.exit(f"{path}: expected the columns question, truth "
                 f"(or two columns in that order), found {list(frame.columns)}")
    return frame.dropna().drop_duplicates("question", keep="last").set_index("question")["truth"]


def summary(result: Result, n_questions: int) -> str:
    kept = int(result.workers["kept"].sum())
    t_c, t_b = result.thresholds
    shown = ", ".join(f"{name} {value:.3g}" for name, value in
                      (("t_comp", t_c), ("t_bias", t_b)) if value is not None)
    estimator = ("the ground truth" if result.pseudo_truth == "gold"
                 else f"{truth_discovery.NAMES[result.pseudo_truth]} on all workers")
    family = "binary" if result.family == "binary" else "multi-choice"
    lines = [
        f"{family} data: {n_questions} questions, {len(result.workers)} workers, "
        f"labels {' / '.join(map(str, result.labels))}",
        f"approach {truth_discovery.NAMES[result.approach]}, {FILTER_NAMES[result.filters]}"
        + (f" ({shown})" if shown else "") + f", pseudo-truth: {estimator}",
        f"kept {kept} of {len(result.workers)} workers",
    ]
    if result.n_uncovered:
        what = ("keep the original answer" if result.family == "binary"
                else "get no answer (wrong in the accuracy)")
        lines.append(f"{result.n_uncovered} questions have no answer from a kept worker: "
                     f"they {what}")
    if result.metrics:
        lines.append("")
        lines.append(f"{'':12}{'accuracy':>10}{'bias':>8}")
        for label, m in result.metrics.items():
            lines.append(f"{label:12}{m['accuracy']:>10.3f}{m['bias']:>8.3f}")
        lines.append("bias = algorithm bias (option accuracy disparity), 0 = even")
    return "\n".join(lines)


def main(argv: "list[str] | None" = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m subcrowd",
        description="SubCrowd: drop incompetent and biased workers, then run truth "
                    "discovery on the rest.")
    parser.add_argument("answers", help="CSV with the columns question, worker, answer")
    parser.add_argument("--truth", help="CSV with the columns question, truth (optional)")
    parser.add_argument("--approach", default="majority_vote",
                        help=f"truth discovery approach: binary {truth_discovery.BINARY}, "
                             f"multi-choice {truth_discovery.MULTI_CHOICE} "
                             f"(default majority_vote)")
    parser.add_argument("--filters", default="both", choices=list(FILTER_NAMES),
                        help="which filters to apply (default both)")
    parser.add_argument("--t-competence", type=float,
                        help="competence threshold (default: binary 0.2, multi-choice 1/k)")
    parser.add_argument("--t-bias", type=float,
                        help="bias threshold (default: binary 0.2, multi-choice 1/k)")
    parser.add_argument("--pseudo-truth",
                        help="pseudo-truth estimator: any approach (as --approach) or gold "
                             "(needs --truth); default: binary the approach itself, "
                             "multi-choice majority_vote")
    parser.add_argument("--out", help="output folder (default: <answers>_results next to it)")
    args = parser.parse_args(argv)

    answers = read_answers(args.answers)
    truth = read_truth(args.truth) if args.truth else None
    try:
        result = run(answers, args.approach, args.filters, truth,
                     args.t_competence, args.t_bias, args.pseudo_truth)
    except (ValueError, RuntimeError) as error:
        sys.exit(f"error: {error}")

    out = Path(args.out) if args.out else Path(args.answers).with_name(
        Path(args.answers).stem + "_results")
    out.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(out / "predictions.csv", index=False)
    result.workers.to_csv(out / "workers.csv", index=False)

    print(summary(result, answers["question"].nunique()))
    print(f"\n-> {out / 'predictions.csv'}\n-> {out / 'workers.csv'}")


if __name__ == "__main__":
    main()
