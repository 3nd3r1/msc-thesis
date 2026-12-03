"""BARGAIN's recall target query on the SUPG datasets, against Table 5(c) of the BARGAIN paper."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from BARGAIN import BARGAIN_R, Oracle, Proxy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/lib"))

from report import report

DATA = ROOT / "data/supg"
RESULTS = Path(__file__).resolve().parent / "results"
TARGET = 0.9
DELTA = 0.1
BUDGET = 400
RUNS = 50
VARIANTS = {"U": dict(beta=0), "A": dict(beta=0.02, r=150)}
PAPER = {
    "onto": (11165, 0.02, 2.5, 28.0),
    "tacred": (22631, 0.02, 2.4, 22.0),
    "imagenet": (50000, 0.001, 0.1, 97.8),
    "jackson": (973085, 0.29, 59.1, 56.1),
}


class Scores(Proxy):
    def __init__(self, p):
        super().__init__(verbose=False)
        self.p = p

    def get_preds_and_scores(self, indxs, data_records):
        return np.ones(len(indxs), bool), self.p[np.asarray(indxs, int)]


class Labels(Oracle):
    def __init__(self, y):
        super().__init__(verbose=False)
        self.y = y

    def oracle_func(self, input, proxy_output):
        return True, bool(self.y[int(input)])


def run(y, p):
    rows = []
    records = list(range(len(y)))
    for variant, params in VARIANTS.items():
        for seed in range(RUNS):
            found = np.array(BARGAIN_R(Scores(p), Labels(y), DELTA, TARGET, BUDGET, seed=seed, **params).process(records), int)
            hit = y[found].sum()
            rows.append({"variant": variant, "precision": hit / max(len(found), 1), "recall": hit / y.sum()})
    return pd.DataFrame(rows).groupby("variant").agg(
        precision=("precision", "mean"),
        met=("recall", lambda r: (r >= TARGET).mean()),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["synthetic"]:
        rng = np.random.default_rng(0)
        y = (rng.random(5000) < 0.05).astype(int)
        p = np.clip(0.6 * y + rng.normal(0.2, 0.15, len(y)), 0, 1)
        print(run(y, p))
        sys.exit()

    out, save = report(RESULTS, "reproduce")
    out(f"BARGAIN_R on the SUPG datasets, recall target {TARGET}, delta {DELTA}, budget {BUDGET}, mean of {RUNS} runs")
    out("paper: n, positive rate and precision of BARGAIN_R-U and BARGAIN_R-A from Tables 4 and 5(c) of arXiv 2509.02896")
    out("U is uniform sampling, A is adaptive with beta 0.02 and r 150 as in the paper, met is the share of runs at the target")
    out()
    out(f"{'dataset':>9} {'n':>8} {'paper n':>8} {'rate':>6} {'paper':>6} {'v':>2} {'prec':>6} {'paper':>6} {'met':>5}")
    for name, (pn, prate, pu, pa) in PAPER.items():
        path = DATA / name / "source.csv"
        if not path.exists():
            out(f"{name:>9} missing {path}")
            continue
        df = pd.read_csv(path)
        y = df["label"].to_numpy().astype(int)
        p = df["proxy_score"].to_numpy()
        res = run(y, p)
        for variant, paper in (("U", pu), ("A", pa)):
            r = res.loc[variant]
            out(f"{name:>9} {len(y):>8} {pn:>8} {y.mean():>6.3f} {prate:>6.3f} {variant:>2} {r.precision:>6.1%} {paper:>5.1f}% {r.met:>5.0%}")
        print(name, flush=True)
    save()
