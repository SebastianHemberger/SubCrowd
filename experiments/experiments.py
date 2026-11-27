"""
The experiments of Section V, each written to one CSV in results/.

    exp1  Tables II, III   accuracy and algorithm bias of every approach, original
                           (filter none) vs. SubCrowd (filter both)
    exp2  Fig. 4           majority vote with no filter, either filter, both filters;
                           the crowd bias of the workers used
    exp3  Fig. 6           majority vote over a grid of both thresholds
    exp4  Table IV         majority vote with both filters, the workers scored against
                           MV, P-TD or the ground truth
    exp5  Fig. 5           run time of the original approach vs. SubCrowd (the filters
                           plus the approach on the kept workers)
    exp6  Table V          the heterogeneous datasets, original vs. the competence filter

Pseudo-truth: on binary datasets the approach itself on all workers, on multi-choice
datasets majority vote (exp4 compares the alternatives).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import datasets, settings
from subcrowd import binary, multichoice, truth_discovery
from subcrowd.truth_discovery import majority_vote
from subcrowd.truth_discovery.p_td import p_td

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

T_COMPETENCE, T_BIAS = settings.BINARY_THRESHOLDS


def write(rows: list[dict], stem: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{stem}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"-> {path.relative_to(ROOT)}", flush=True)
    return path


def log(row: dict) -> None:
    shown = {k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in row.items()}
    print("  " + "  ".join(f"{k}={v}" for k, v in shown.items()), flush=True)


# --------------------------------------------------------------------------- #
# one setting of the filters, both families
# --------------------------------------------------------------------------- #
def binary_arm(df, gt, approach, filters, original, pseudo_truth=None,
               thresholds=(T_COMPETENCE, T_BIAS)) -> dict:
    """n_workers, accuracy, bias of the approach with the given filters."""
    if filters == "none":
        return dict(n_workers=df["worker"].nunique(),
                    accuracy=binary.accuracy(original, gt),
                    bias=binary.algorithm_bias(original, gt))
    result = binary.subcrowd(df, approach, filters, pseudo_truth=pseudo_truth,
                             t_competence=thresholds[0], t_bias=thresholds[1],
                             original=original)
    return dict(n_workers=result["n_workers"],
                accuracy=binary.accuracy(result["predictions"], gt),
                bias=binary.algorithm_bias(result["predictions"], gt))


def binary_workers(df, pseudo_truth, filters) -> list:
    """The workers the filters keep, sorted (so a mean over them is the same on every run)."""
    if filters == "none":
        return sorted(set(df["worker"].unique()))
    scores = binary.select_workers(df, pseudo_truth, filters, T_COMPETENCE, T_BIAS)
    return sorted(set(scores.index[scores["kept"]]))


def multi_choice_workers(data, scores, filters) -> list[int]:
    """The worker columns the filters keep (thresholds 1/k)."""
    answer, _, _, classes = data
    if filters == "none":
        return list(range(answer.shape[1]))
    return multichoice.kept_columns(multichoice.select_workers(scores, classes, filters))


def multi_choice_arm(data, scores, approach, filters) -> dict:
    """n_workers, accuracy, bias of the approach with the given filters; scores are
    the worker scores against the pseudo-truth."""
    answer, truth, _, classes = data
    workers = multi_choice_workers(data, scores, filters)
    if not workers or (approach == "p_td" and len(workers) < 2):   # P-TD needs two
        return dict(n_workers=len(workers), accuracy=np.nan, bias=np.nan)
    predicted = truth_discovery.multi_choice(answer.iloc[:, workers], classes, approach)
    m = multichoice.metrics(predicted, truth, classes)
    return dict(n_workers=len(workers), accuracy=m["accuracy"], bias=m["bias"])


def crowd_bias(bias: pd.Series, workers) -> dict:
    """The mean worker bias of the workers (Section III-B), over those with a bias."""
    scored = bias.reindex(list(workers)).dropna()
    return dict(crowd_bias=float(scored.mean()) if len(scored) else np.nan,
                workers_scored=len(scored))


# --------------------------------------------------------------------------- #
# exp1 (Tables II, III) and exp6 (Table V): approaches x {original, SubCrowd}
# --------------------------------------------------------------------------- #
def binary_rows(name, approaches, arms=("none", "both")):
    df, gt = datasets.load_binary(name)
    for approach in approaches:
        start = time.perf_counter()
        original = truth_discovery.binary(df, approach)
        for arm in arms:
            row = dict(family="binary", dataset=name, approach=approach, filter=arm)
            if original is None:
                row.update(n_workers=np.nan, accuracy=np.nan, bias=np.nan, note="failed")
            else:   # pseudo-truth: the approach's own output on all workers
                row.update(binary_arm(df, gt, approach, arm, original, pseudo_truth=original))
            row["seconds"] = time.perf_counter() - start
            log(row)
            yield row


def multi_choice_rows(name, approaches, arms=("none", "both")):
    data = datasets.load_multi_choice(name)
    scores = multichoice.majority_vote_scores(data[0], data[3])   # pseudo-truth: MV
    for approach in approaches:
        for arm in arms:
            start = time.perf_counter()
            row = dict(family="multi_choice", dataset=name, approach=approach, filter=arm)
            row.update(multi_choice_arm(data, scores, approach, arm))
            row["seconds"] = time.perf_counter() - start
            log(row)
            yield row


def exp1() -> Path:
    print("\n[exp1] accuracy and algorithm bias (Tables II, III)", flush=True)
    rows = [r for n in settings.BINARY
            for r in binary_rows(n, settings.APPROACHES["binary"])]
    rows += [r for n in settings.MULTI_CHOICE
             for r in multi_choice_rows(n, settings.APPROACHES["multi_choice"])]
    return write(rows, "exp1_effectiveness")


def exp6() -> Path:
    print("\n[exp6] heterogeneous datasets (Table V)", flush=True)
    rows = [r for n in settings.HETEROGENEOUS
            for r in multi_choice_rows(n, settings.HETEROGENEOUS_APPROACHES,
                                       arms=("none", "competence"))]
    for row in rows:      # an option means something else on every question
        row.pop("bias")
    return write(rows, "exp6_heterogeneous")


# --------------------------------------------------------------------------- #
# exp2 (Fig. 4): filter effectiveness
# --------------------------------------------------------------------------- #
def exp2() -> Path:
    print("\n[exp2] filter effectiveness (Fig. 4)", flush=True)
    rows = []
    for name in settings.BINARY:
        df, gt = datasets.load_binary(name)
        original = truth_discovery.binary(df, "majority_vote")
        bias = binary.worker_scores(df, original)["bias"]
        for arm in settings.FILTERS:
            rows.append(dict(family="binary", dataset=name, filter=arm,
                             **binary_arm(df, gt, "majority_vote", arm, original),
                             **crowd_bias(bias, binary_workers(df, original, arm))))
            log(rows[-1])
    for name in settings.MULTI_CHOICE:
        data = datasets.load_multi_choice(name)
        scores = multichoice.majority_vote_scores(data[0], data[3])
        bias = multichoice.filter_scores(scores, data[3])
        bias = bias.set_index(bias["worker_col"].astype(int))["bias"]
        for arm in settings.FILTERS:
            rows.append(dict(family="multi_choice", dataset=name, filter=arm,
                             **multi_choice_arm(data, scores, "majority_vote", arm),
                             **crowd_bias(bias, multi_choice_workers(data, scores, arm))))
            log(rows[-1])
    return write(rows, "exp2_ablation")


# --------------------------------------------------------------------------- #
# exp3 (Fig. 6): impact of the thresholds
# --------------------------------------------------------------------------- #
def multi_choice_sweep(name, answer, truth, classes):
    """Majority vote with both filters at t_competence = gf / k^gp and
    t_bias = bf / k^bp. A pair is eligible if it keeps at least two workers and
    leaves at least 95% of the questions answered."""
    reference = multichoice.majority_vote(answer, classes)
    scores = multichoice.filter_scores(
        multichoice.worker_scores(answer, reference, classes), classes)
    k = len(classes)
    cache = {}

    def evaluate(selected):
        key = tuple(selected)
        if key not in cache:
            subset = answer.iloc[:, selected]
            coverage = float(subset.notna().any(axis=1).mean())
            if selected:
                m = multichoice.metrics(
                    truth_discovery.multi_choice(subset, classes, "majority_vote"),
                    truth, classes)
            else:
                m = dict(accuracy=np.nan, bias=np.nan)
            cache[key] = dict(m, coverage=coverage)
        return cache[key]

    for gp in settings.MULTI_CHOICE_POWERS:
        for bp in settings.MULTI_CHOICE_POWERS:
            for gf in settings.MULTI_CHOICE_FACTORS:
                good = scores.scorable & scores.competence.lt(gf / k ** gp)
                for bf in settings.MULTI_CHOICE_FACTORS:
                    selected = np.flatnonzero(good & scores.bias.lt(bf / k ** bp)).tolist()
                    m = evaluate(selected)
                    yield dict(family="multi_choice", dataset=name,
                               t_competence=gf / k ** gp, t_bias=bf / k ** bp,
                               eligible=bool(len(selected) >= 2 and m["coverage"] >= .95),
                               is_default=bool(gf == 1 and gp == 1 and bf == 1 and bp == 1),
                               n_workers=len(selected), accuracy=m["accuracy"],
                               bias=m["bias"])


def exp3() -> Path:
    print("\n[exp3] impact of the thresholds (Fig. 6)", flush=True)
    rows = []
    for name in settings.BINARY:
        start = time.perf_counter()
        df, gt = datasets.load_binary(name)
        original = truth_discovery.binary(df, "majority_vote")
        for t_c in settings.THRESHOLD_GRID:
            for t_b in settings.THRESHOLD_GRID:
                r = binary_arm(df, gt, "majority_vote", "both", original,
                               thresholds=(float(t_c), float(t_b)))
                rows.append(dict(family="binary", dataset=name, t_competence=float(t_c),
                                 t_bias=float(t_b), eligible=True,
                                 is_default=bool(np.isclose(t_c, T_COMPETENCE)
                                                 and np.isclose(t_b, T_BIAS)), **r))
        print(f"  {name}: {len(settings.THRESHOLD_GRID) ** 2} pairs in "
              f"{time.perf_counter() - start:.0f}s", flush=True)
    for name in settings.MULTI_CHOICE:
        start = time.perf_counter()
        answer, truth, _, classes = datasets.load_multi_choice(name)
        before = len(rows)
        rows += multi_choice_sweep(name, answer, truth, classes)
        print(f"  {name}: {len(rows) - before} pairs in "
              f"{time.perf_counter() - start:.0f}s", flush=True)
    return write(rows, "exp3_threshold")


# --------------------------------------------------------------------------- #
# exp4 (Table IV): impact of the pseudo-truth
# --------------------------------------------------------------------------- #
def exp4() -> Path:
    print("\n[exp4] impact of the pseudo-truth (Table IV)", flush=True)
    rows = []
    for name in settings.BINARY:
        df, gt = datasets.load_binary(name)
        matrix = truth_discovery.to_matrix(df)
        original = truth_discovery.binary(df, "majority_vote")
        references = {"majority_vote": majority_vote.binary(matrix), "p_td": p_td(matrix),
                      "gold": gt}
        rows.append(dict(family="binary", dataset=name, pseudo_truth="none",
                         **binary_arm(df, gt, "majority_vote", "none", original)))
        for source in settings.PSEUDO_TRUTHS:
            rows.append(dict(family="binary", dataset=name, pseudo_truth=source,
                             **binary_arm(df, gt, "majority_vote", "both", original,
                                          pseudo_truth=references[source])))
    for name in settings.MULTI_CHOICE:
        data = datasets.load_multi_choice(name)
        answer, truth, _, classes = data
        references = {
            "majority_vote": multichoice.majority_vote(answer, classes),
            "p_td": pd.Series(truth_discovery.multi_choice(answer, classes, "p_td"),
                              index=answer.index),
            "gold": truth,
        }
        rows.append(dict(family="multi_choice", dataset=name, pseudo_truth="none",
                         **multi_choice_arm(data, None, "majority_vote", "none")))
        for source in settings.PSEUDO_TRUTHS:
            scores = multichoice.worker_scores(answer, references[source], classes)
            rows.append(dict(family="multi_choice", dataset=name, pseudo_truth=source,
                             **multi_choice_arm(data, scores, "majority_vote", "both")))
    for row in rows:
        log(row)
    return write(rows, "exp4_groundtruth")


# --------------------------------------------------------------------------- #
# exp5 (Fig. 5): efficiency
# --------------------------------------------------------------------------- #
def _binary_job(name: str, approach: str | None, part: str):
    df, gt = datasets.load_binary(name)

    def kept():   # MV pseudo-truth, both filters at 0.2
        pseudo_truth = truth_discovery.binary(df, "majority_vote")
        scores = binary.select_workers(df, pseudo_truth, "both", T_COMPETENCE, T_BIAS)
        return binary.kept_answers(df, scores), pseudo_truth

    if part == "filter":
        return kept
    if part == "original":
        return lambda: truth_discovery.binary(df, approach)
    subset, pseudo_truth = kept()
    return lambda: binary.fill_uncovered(truth_discovery.binary(subset, approach),
                                         pseudo_truth)


def _multi_choice_job(name: str, approach: str | None, part: str):
    answer, _, _, classes = datasets.load_multi_choice(name)

    def kept():   # MV pseudo-truth, both filters at 1/k
        scores = multichoice.majority_vote_scores(answer, classes)
        selected = multichoice.select_workers(scores, classes, "both")
        return answer.iloc[:, multichoice.kept_columns(selected)]

    if part == "filter":
        return kept
    if part == "original":
        return lambda: truth_discovery.multi_choice(answer, classes, approach)
    subset = kept()
    return lambda: truth_discovery.multi_choice(subset, classes, approach)


def awake_clock() -> float:
    """Seconds the machine has been awake. On Windows perf_counter keeps counting
    through standby, so a laptop going to sleep mid-run would be timed as the
    approach; the unbiased interrupt time tells the two apart. It only ticks every
    ~16 ms, too coarse to time with."""
    if os.name == "nt":
        import ctypes

        ticks = ctypes.c_ulonglong()
        ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks))
        return ticks.value / 1e7
    return time.perf_counter()


def timed_once(job) -> float:
    """Wall-clock seconds of one undisturbed run: a run the machine slept through
    measured the nap, so it is thrown away and run again."""
    while True:
        start, awake = time.perf_counter(), awake_clock()
        job()
        seconds = time.perf_counter() - start
        if seconds - (awake_clock() - awake) < 1.0:
            return seconds
        print(f"  machine slept during a run ({seconds:.0f}s), repeating it", flush=True)


def _timing_child(family: str, name: str, approach: str | None, part: str,
                  repeats: int, out: "mp.Queue") -> None:
    """Runs in its own process: prepares, says "ready", then one time per run."""
    try:
        job = (_binary_job if family == "binary" else _multi_choice_job)(name, approach, part)
        out.put("ready")
        for _ in range(repeats):
            out.put(timed_once(job))
    except Exception as exc:  # reported, not raised: the parent records it
        out.put(f"{type(exc).__name__}: {exc}")


def timed_runs(family, name, approach, part, repeats=settings.REPEATS) -> list[dict]:
    context = mp.get_context("spawn")
    out = context.Queue()
    child = context.Process(target=_timing_child,
                            args=(family, name, approach, part, repeats, out))
    child.start()
    rows, base = [], dict(family=family, dataset=name, approach=approach or "", part=part)
    try:
        got = out.get(timeout=settings.PREPARE_TIMEOUT)
        if got != "ready":
            return [dict(base, run=0, seconds=np.nan, status=str(got))]
        for run in range(1, repeats + 1):
            try:
                got = out.get(timeout=settings.TIMEOUT)
            except queue.Empty:
                rows.append(dict(base, run=run, seconds=settings.TIMEOUT, status="timeout"))
                break
            if isinstance(got, str):
                rows.append(dict(base, run=run, seconds=np.nan, status=got))
                break
            rows.append(dict(base, run=run, seconds=float(got), status="ok"))
    finally:
        if child.is_alive():
            child.terminate()
        child.join()
    for row in rows:
        log(row)
    return rows


def machine_info() -> dict:
    """The machine the timings run on: CPU, cores, RAM, OS, power, library versions."""
    import platform
    import sys

    info = dict(cpu=platform.processor(), logical_cores=os.cpu_count(),
                os=platform.platform(), python=sys.version.split()[0],
                numpy=np.__version__, pandas=pd.__version__)
    if os.name == "nt":
        import winreg

        def reg(path, key):
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as handle:
                return winreg.QueryValueEx(handle, key)[0]
        import ctypes

        installed = ctypes.c_ulonglong()     # kilobytes; Windows can use somewhat less
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(installed)):
            info["ram_installed_gb"] = round(installed.value / 2 ** 20, 1)
        info["cpu"] = reg(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                          "ProcessorNameString").strip()
        nt = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
        build = int(reg(nt, "CurrentBuild"))
        # ProductName still says "Windows 10" on Windows 11; the build number tells
        name = "Windows 11" if build >= 22000 else "Windows 10"
        edition = reg(nt, 'EditionID')
        edition = {'Core': 'Home', 'Professional': 'Pro'}.get(edition, edition)
        info["os"] = f"{name} {edition} {reg(nt, 'DisplayVersion')} (build {build})"
        try:   # Settings > Power mode; best power efficiency limits CPU boost even plugged in
            modes = {"961cc777-2547-4f9d-8174-7d86181b8a7a": "best power efficiency",
                     "00000000-0000-0000-0000-000000000000": "balanced",
                     "3af9b8d9-7c97-431d-ad78-34a8bfea439f": "better performance",
                     "ded574b5-45a0-4f42-8737-46345c09c238": "best performance"}
            mode = reg(r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes",
                       "ActiveOverlayAcPowerScheme")
            info["power_mode_plugged_in"] = modes.get(mode.lower(), mode)
        except OSError:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as handle:
            info["cpu"] = next((line.split(":", 1)[1].strip() for line in handle
                                if line.startswith("model name")), info["cpu"])
    try:
        import psutil

        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
        battery = psutil.sensors_battery()
        info["power"] = ("desktop" if battery is None else
                         "plugged in" if battery.power_plugged else "on battery")
    except ImportError:
        pass
    return info


def exp5() -> Path:
    """Every timing in one run on one machine; exp5_machine.json records which."""
    print("\n[exp5] efficiency (Fig. 5)", flush=True)
    machine = machine_info()
    print("  machine: " + ", ".join(f"{k}={v}" for k, v in machine.items()), flush=True)
    if machine.get("power") == "on battery":
        print("  !! on battery: the CPU may be throttled, plug in for comparable timings",
              flush=True)
    machine["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for family, name in settings.EFFICIENCY.items():
        rows += timed_runs(family, name, None, "filter")
        for approach in settings.APPROACHES[family]:
            for part in ("original", "filtered"):
                rows += timed_runs(family, name, approach, part)
    machine["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    machine["power_at_end"] = machine_info().get("power")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "exp5_machine.json").write_text(json.dumps(machine, indent=2), encoding="utf-8")
    return write(rows, "exp5_efficiency")


EXPERIMENTS = {"exp1": exp1, "exp2": exp2, "exp3": exp3, "exp4": exp4,
               "exp5": exp5, "exp6": exp6}
