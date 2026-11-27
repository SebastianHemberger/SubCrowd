"""Hyper-majority vote (Li, Baba, Kashima, CIKM 2017).

    hyper_truth(answer, k, m, seed)   questions x workers frame (NaN = no answer)
                                      -> question -> label, -1 where no hyper question covers it

Algorithm: shuffle the questions m times and cut each shuffle into hyper questions
of k consecutive questions (each distinct hyper question is kept once). For every
hyper question, the answer tuple most workers gave wins, and each winning tuple
votes for its k single answers; a final majority vote per question decides.

Ties: between answer tuples the tuple of the worker who comes first in the data
wins (pandas value_counts keeps first-seen order); in the final vote the answer
that won a hyper question first wins.

exp6 (Table V) runs it once with the settings below.
"""

import random

import pandas as pd

HYPER_K = 6      # single questions per hyper question
HYPER_M = 200    # sampling rounds
HYPER_SEED = 0


def discover_hyper_question_sets(questions_count, k, m, rng):
    """Return a deduplicated list of sorted k-tuples of question positions.

    For each of m random shuffles of range(questions_count), chunks it into
    consecutive groups of k and keeps each distinct group once.
    """
    seen = set()
    question_sets = []
    for _ in range(m):
        shuffled = list(range(questions_count))
        rng.shuffle(shuffled)
        for start in range(0, questions_count - k + 1, k):
            qset = tuple(sorted(shuffled[start:start + k]))
            if qset in seen:
                continue
            seen.add(qset)
            question_sets.append(qset)
    return question_sets


def hyper_majority_vote_predictions(df, k, m, rng=None):
    """Hyper-MV: majority vote over sampled hyper-question tuples, then a
    final per-question majority vote across the tuples that covered it.

    df : DataFrame, shape (n_questions, n_workers). NaN allowed for "did not answer".
    Returns {question_id: (answer, votes)}, keyed by df's row index.
    """
    rng = rng if rng is not None else random
    questions_count = len(df)
    question_sets = discover_hyper_question_sets(questions_count, k, m, rng)

    tally = {}
    for qset in question_sets:
        sub = df.iloc[list(qset)].T.dropna()
        if sub.empty:
            continue
        counts = sub.value_counts()
        answer_tuple, _ = next(iter(counts.items()))
        for pos, answer in zip(qset, answer_tuple):
            key = (pos, answer)
            tally[key] = tally.get(key, 0) + 1

    final = {}
    for (pos, answer), freq in tally.items():
        if pos not in final or freq > final[pos][1]:
            final[pos] = (answer, freq)

    return {df.index[pos]: value for pos, value in final.items()}


def hyper_truth(answer, k=HYPER_K, m=HYPER_M, seed=HYPER_SEED):
    """
    Run Hyper-Majority-Vote on one items x workers matrix and return
    an item-indexed Series. Items not covered by Hyper-MV are -1.
    """
    rng = random.Random(seed)
    predictions = hyper_majority_vote_predictions(
        answer,
        k,
        m,
        rng=rng,
    )

    truth = pd.Series(-1, index=answer.index, dtype=int)

    for item, (label, _) in predictions.items():
        truth.loc[item] = int(label)

    return truth
