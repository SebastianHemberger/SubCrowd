"""
Every experiment of the paper with one command, each written to one CSV in results/.

Run     python -m experiments.reproduce                # all of them (about half an hour)
        python -m experiments.reproduce exp1 exp4      # a subset

exp5 times its runs, so nothing else heavy should run on the machine meanwhile;
it goes last so the other experiments don't share the CPU with it.
"""

from __future__ import annotations

import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", category=RuntimeWarning)

from experiments import experiments

ORDER = ["exp1", "exp2", "exp3", "exp4", "exp6", "exp5"]


def main(argv: "list[str] | None" = None) -> None:
    chosen = list(sys.argv[1:] if argv is None else argv) or ORDER
    unknown = [c for c in chosen if c not in experiments.EXPERIMENTS]
    if unknown:
        sys.exit(f"unknown experiment(s): {unknown}; choose from {ORDER}")
    total = time.perf_counter()
    for name in [n for n in ORDER if n in chosen]:
        start = time.perf_counter()
        experiments.EXPERIMENTS[name]()
        print(f"=== {name} done in {time.perf_counter() - start:.0f}s ===", flush=True)
    print(f"\nall done in {time.perf_counter() - total:.0f}s -> "
          f"{experiments.RESULTS.relative_to(experiments.ROOT)}", flush=True)


if __name__ == "__main__":
    main()
