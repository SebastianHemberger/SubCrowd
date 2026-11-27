# SubCrowd: Towards Accurate and Unbiased Truth Discovery

Code and data for the paper. SubCrowd removes incompetent and biased crowd workers before truth discovery:

1. A truth discovery approach on all workers gives a pseudo-truth.
2. Every worker gets a competence score and a bias score against that pseudo-truth.
3. The competence filter and the bias filter keep the workers with low scores.
4. The truth discovery approach runs again on the workers that are kept.

The approaches are majority vote (MV), Dawid-Skene (DS), GLAD, P-TD, HITS and Hyper-majority vote, on binary and multi-choice data.

## Setup

```bash
pip install -r requirements.txt     # Python 3.11
```

## Reproduce the experiments

```bash
python -m experiments.reproduce             # all experiments, about 30 minutes
python -m experiments.reproduce exp1 exp4   # only some of them
```

Each experiment writes one CSV to `results/`:

| Experiment | In the paper | Output |
|---|---|---|
| `exp1` | Tables II and III | `exp1_effectiveness.csv` |
| `exp2` | Fig. 4 | `exp2_ablation.csv` |
| `exp3` | Fig. 6 | `exp3_threshold.csv` |
| `exp4` | Table IV | `exp4_groundtruth.csv` |
| `exp5` | Fig. 5 | `exp5_efficiency.csv`, `exp5_machine.json` |
| `exp6` | Table V | `exp6_heterogeneous.csv` |

Reading the CSVs:

- `filter = none` is the original approach, `filter = both` the approach with SubCrowd. exp2 also has each filter alone (`competence`, `bias`); exp6 uses only the competence filter.
- `accuracy` is a share (0.8241 is 82.41%), `bias` the algorithm bias, `crowd_bias` (exp2) the crowd bias of the kept workers.
- exp3: Fig. 6 shows the rows with `family = binary`.
- exp4: `pseudo_truth` is what the workers were scored against: `majority_vote`, `p_td` or `gold` (the ground truth).
- exp5: `part = original` is the approach on all workers; SubCrowd takes `filter` + `filtered`.

Every number comes out the same on every run, except the run times (exp5 and the `seconds` column). Those depend on the machine, which `exp5_machine.json` records. The paper's timings come from a Windows 11 laptop with an AMD Ryzen 7 5700U and 16 GB RAM. Close other programs while exp5 runs.

The settings (datasets, approaches, thresholds) are in `experiments/settings.py`. The filter thresholds are 0.2 on binary datasets and 1/k on multi-choice datasets with k options.

## Use SubCrowd on your own data

Write the answers as a CSV with one row per answer:

```
question,worker,answer
q1,alice,cat
q1,bob,dog
q2,alice,dog
```

```bash
python -m subcrowd answers.csv
python -m subcrowd answers.csv --truth truth.csv    # truth.csv: question,truth
```

Labels can be numbers or strings. The results go to `answers_results/`: `predictions.csv` (the original and the SubCrowd answer per question) and `workers.csv` (each worker's scores and whether the filters kept them). With `--truth`, it also prints accuracy and bias.

| Option | Values | Default |
|---|---|---|
| `--approach` | binary: `majority_vote`, `dawid_skene`, `glad`, `p_td`, `hits`; multi-choice: `majority_vote`, `p_td`, `hits`, `hyper_mv` | `majority_vote` |
| `--filters` | `none`, `competence`, `bias`, `both` | `both` |
| `--pseudo-truth` | any approach, or `gold` (needs `--truth`) | as in the experiments |
| `--t-competence`, `--t-bias` | the two thresholds | 0.2 binary, 1/k multi-choice |
| `--out` | output folder | `<answers>_results` |

From Python:

```python
import pandas as pd
import subcrowd

answers = pd.read_csv("answers.csv")
result = subcrowd.run(answers, approach="p_td", filters="both")
result.predictions, result.workers
```

## Repository layout

```
subcrowd/            SubCrowd itself
  framework.py         subcrowd.run()
  binary.py            worker scores, filters and measures for binary data
  multichoice.py       the same for multi-choice data
  truth_discovery/     MV, DS, GLAD, P-TD, HITS, Hyper-MV
experiments/         the experiments of the paper
  reproduce.py         the command above
  experiments.py       exp1–exp6
  settings.py          datasets, approaches, thresholds
  datasets.py          loads the datasets from data/
data/                the 15 datasets, one folder each
docs/datasets.md     where each dataset comes from
```
