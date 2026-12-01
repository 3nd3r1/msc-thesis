"""Recall against oracle calls per dataset for the four CAL orders of 07 on the full data,
with the mean QBCB stop of each order and the cost of BARGAIN plus checking from 07 marked.
The curves are computed once into data/recall_calls.json, the plot is redrawn from it."""

import json
import os
import sys

for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(var, "1")
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/lib"))

from corpora import DATASETS, loaded, proxy_scores, subgraph, vectors_for
from guarantee import cal, knn_draw, qbcb_asked, rewire, stop_count
from search import adjacency

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data/recall_calls.json"
SEVEN = ROOT / "experiments/07_cal_links/results/draws.jsonl"
NAMES = ["cad", "meld", "cora", "stack"]
TITLES = {"cad": "CAD", "meld": "MELD", "cora": "Cora", "stack": "Stack"}
ARMS = ["cal+links", "cal", "cal+knn", "cal+rewired"]
COLORS = {"cal+links": "#2a78d6", "cal": "#eb6834", "cal+knn": "#1baf7a", "cal+rewired": "#eda100"}
T, DELTA, K = 0.9, 0.1, 40
RUNS = 500
GRID = np.linspace(0, 1, 201)
WORKERS = int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) // 2)))
DATA = {}


def one(job):
    name, key, arm = job
    d = DATA[name]
    y, p = d["predicates"][key]
    n = len(y)
    nb = {"cal": None, "cal+knn": d["knn"], "cal+rewired": d["rewired"], "cal+links": d["links"]}[arm]
    o = cal(p, y, d["vectors"], None if nb is None else adjacency(nb, n))
    found = np.concatenate([[0], np.cumsum(y[o])]) / y.sum()
    curve = found[np.ceil(GRID * n).astype(int)]
    rng = np.random.default_rng(0)
    stops = [qbcb_asked(o, y, K, stop_count(K, T, DELTA), rng) for _ in range(RUNS)]
    cost = np.mean([a.mean() for a in stops])
    recall = np.mean([(y & a).sum() / y.sum() for a in stops])
    print(name, key, arm, flush=True)
    return name, key, arm, curve.tolist(), float(cost), float(recall)


def compute():
    for name in NAMES:
        ds = DATASETS[name]
        nodes, edges, _, masks, pools = loaded(ds)
        mask = pools[1][1]
        n = int(mask.sum())
        links = subgraph(mask, edges)
        scores = proxy_scores(ds, len(nodes))
        tie = np.random.default_rng(0).random(n) * 1e-9
        vectors = vectors_for(nodes)[mask]
        DATA[name] = {
            "links": links,
            "knn": knn_draw(vectors, np.arange(n), max(1, round(len(links) / n))),
            "rewired": rewire(links, 0),
            "vectors": vectors,
            "predicates": {key: (masks[key][mask], np.nan_to_num(scores[key][mask]) + tie) for key, _, _ in ds.predicates},
        }
    jobs = [(name, key, arm) for name in NAMES for key in DATA[name]["predicates"] for arm in ARMS]
    out = {}
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
        for name, key, arm, curve, cost, recall in pool.map(one, jobs):
            out.setdefault(name, {}).setdefault(key, {})[arm] = {"curve": curve, "cost": cost, "recall": recall}
    DATA_FILE.parent.mkdir(exist_ok=True)
    DATA_FILE.write_text(json.dumps(out))


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads(DATA_FILE.read_text())
    seven = {r["name"]: r["costs"] for r in map(json.loads, SEVEN.read_text().splitlines()) if r["draw"] == 0}
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, axes = plt.subplots(2, 4, figsize=(7, 3.9), sharey="row")
    for col, name in enumerate(NAMES):
        preds = res[name]
        b = np.mean([seven[name][k]["bargain"] for k in preds])
        stops = {}
        for arm in ARMS[1:] + ARMS[:1]:
            curve = np.mean([preds[k][arm]["curve"] for k in preds], axis=0)
            stops[arm] = (100 * np.mean([preds[k][arm]["cost"] for k in preds]), np.mean([preds[k][arm]["recall"] for k in preds]))
            for ax in axes[:, col]:
                ax.plot(GRID * 100, curve, color=COLORS[arm], lw=1.5, label=arm)
                ax.plot(*stops[arm], "o", ms=5, color=COLORS[arm], mec="white", mew=1, zorder=4)
        xs = [x for x, _ in stops.values()]
        lo, hi = min(xs) - 6, max(xs) + 6
        top, zoom = axes[:, col]
        top.add_patch(plt.Rectangle((lo, 0.85), hi - lo, 0.17, fc="#e4e3df", ec="none", zorder=0))
        top.set_xlim(0, 100)
        top.set_ylim(0, 1.02)
        top.set_title(TITLES[name], fontsize=9, loc="left")
        zoom.set_xlim(lo, hi)
        zoom.set_ylim(0.85, 1.0)
        zoom.set_xlabel("oracle calls, % of rows")
        for ax in (top, zoom):
            ax.axhline(T, color="#b5b4ae", lw=0.8, ls=":")
            if ax is top or lo < b < hi:
                ax.axvline(b, color="#52514e", lw=1, ls="--", label="bargain")
            ax.grid(color="#e4e3df", lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("recall")
    axes[1, 0].set_ylabel("recall, zoomed")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "recall_calls.pdf")
    fig.savefig(HERE / "recall_calls.png", dpi=200)


if __name__ == "__main__":
    if not DATA_FILE.exists():
        compute()
    plot()
