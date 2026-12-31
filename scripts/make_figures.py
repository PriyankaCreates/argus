"""Figures and the level sweep for the README.

usage: python scripts/make_figures.py <cache folder> <results folder> <figures folder>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from argus.metrics import event_scores  # noqa: E402
from argus.mission import load  # noqa: E402

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#9c9c9c", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#cfcfcf", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                     "grid.linewidth": 0.8, "axes.axisbelow": True})


def main(cache, res, figs):
    cache, res, figs = Path(cache), Path(res), Path(figs)
    figs.mkdir(parents=True, exist_ok=True)
    m = load(cache)
    T, tr = len(m.grid), m.train_end
    nominal = np.load(cache / "nominal.npy")
    targets = np.flatnonzero(m.channels.Target.values == "YES")
    tnames = m.channels.Channel[targets].tolist()
    ev, gap = m.scored_events(tr, T, tnames), m.gap_mask(tr, T)
    key = json.load(open(res / "key_numbers.json"))
    nod = json.load(open(res / "ablation_no_drift_key_numbers.json"))

    # ---- level sweep on the test half (descriptive only) ----------------
    rows = []
    peaks = {}
    for name, f in (("drift-corrected", "S.npy"), ("no drift correction", "S_nodrift.npy")):
        S = np.load(cache / f)
        Q = np.quantile(S[nominal], 0.999, axis=0) + 1e-6
        peaks[name] = (S / Q)
        pk = peaks[name][tr:].max(1)
        for k in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15):
            s = event_scores(pk > k, ev, gap)
            rows.append({"scores": name, "level": k, **{a: s[a] for a in ("tp", "fp", "precision", "recall", "f0.5")}})
    sweep = pd.DataFrame(rows)
    sweep.round(4).to_csv(res / "level_sweep_test.csv", index=False)

    # ---- 1. headline ----------------------------------------------------
    rows = [
        ("Fixed 3-sigma limits", key["GlobalSTD3"]),
        ("Limits, level tuned", key["GlobalSTD, k tuned on training"]),
        ("Forecaster, no drift fix", nod["Forecaster only, level tuned on training"]),
        ("Forecaster + drift fix", key["Forecaster only, level tuned on training"]),
    ]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"wspace": 0.55})
    y = np.arange(len(rows))[::-1]
    fa = [r[1]["fp"] for r in rows]
    caught = [r[1]["tp"] for r in rows]
    cols = [GRAY, GRAY, GRAY, BLUE]
    ax[0].barh(y, [max(v, 0.8) for v in fa], color=cols, height=0.55)
    ax[0].set_xscale("log")
    ax[0].set_xlim(0.5, 3000)
    for yi, v in zip(y, fa):
        ax[0].text(max(v, 0.8) * 1.25, yi, f"{v}", va="center", color=INK)
    ax[0].set_yticks(y, [r[0] for r in rows])
    ax[0].set_title("False alarms, 2007 to 2013 (log scale)", loc="left", color=INK, fontsize=11)
    ax[0].grid(axis="y", visible=False)
    ax[1].barh(y, caught, color=cols, height=0.55)
    for yi, v in zip(y, caught):
        ax[1].text(v + 1.5, yi, f"{v} of {len(ev)}", va="center", color=INK)
    ax[1].set_xlim(0, len(ev))
    ax[1].set_yticks(y, [""] * len(y))
    ax[1].set_title("Events caught", loc="left", color=INK, fontsize=11)
    ax[1].grid(axis="y", visible=False)
    fig.suptitle("ESA Mission 1 test years: the drift fix takes false alarms from 238 to 1",
                 x=0.01, y=1.06, ha="left", color=INK, fontsize=12.5)
    fig.savefig(figs / "headline.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- 2. precision vs recall as the alarm level moves ----------------
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name, c in (("drift-corrected", BLUE), ("no drift correction", ORANGE)):
        d = sweep[sweep.scores == name].sort_values("recall")
        ax.plot(d.recall, d.precision, color=c, lw=2, marker="o", ms=8,
                markeredgecolor="white", markeredgewidth=2, label=name)
    t1 = key["Forecaster only, level tuned on training"]
    t0 = nod["Forecaster only, level tuned on training"]
    for t in (t1, t0):
        ax.scatter([t["recall"]], [t["precision"]], s=140, facecolor="none", edgecolor=INK, lw=1.5, zorder=5)
    ax.annotate("level picked on training years", (t1["recall"], t1["precision"]), xytext=(40, -40),
                textcoords="offset points", color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.annotate("level picked on training years", (t0["recall"], t0["precision"]), xytext=(25, 45),
                textcoords="offset points", color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.legend(frameon=False, loc="center right")
    ax.set_xlabel("Share of events caught (recall)")
    ax.set_ylabel("Corrected precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_title("Each dot is one alarm level, scored on 2007 to 2013", loc="left", color=INK, fontsize=11)
    fig.savefig(figs / "level_sweep.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- 3. what drift does to one channel -------------------------------
    nd, dc = peaks["no drift correction"], peaks["drift-corrected"]
    j = int(np.argmax(np.median(nd[tr:], 0) / (np.median(nd[:tr][nominal[:tr]], 0) + 1e-6)))
    day = 720
    n = (T // day) * day
    t_days = m.grid[:n:day]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(t_days, np.median(nd[:n, j].reshape(-1, day), 1), color=ORANGE, lw=1.5, label="no drift correction")
    ax.plot(t_days, np.median(dc[:n, j].reshape(-1, day), 1), color=BLUE, lw=1.5, label="drift-corrected")
    ax.axvline(m.grid[tr], color=MUTED, lw=1, ls="--")
    ax.text(m.grid[tr], ax.get_ylim()[1] * 0.92, "  test years start", color=MUTED)
    ax.set_yscale("log")
    ax.set_ylabel("Daily median score")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"{tnames[j]}: slow change after 2007 keeps the plain score high for years",
                 loc="left", color=INK, fontsize=11)
    fig.savefig(figs / "drift.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- 4. the learned alarm filter vs label budget ---------------------
    lb = pd.read_csv(res / "label_budget.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.errorbar(lb.budget, lb["f0.5_mean"], yerr=lb["f0.5_std"], color=ORANGE, lw=2, marker="o", ms=8,
                capsize=3, markeredgecolor="white", markeredgewidth=2)
    ax.axhline(t1["f0.5"], color=BLUE, lw=2)
    ax.text(lb.budget.min(), t1["f0.5"] + 0.02, "forecaster + drift fix, no labels needed", color=INK)
    ax.text(lb.budget.min(), 0.3, "learned alarm filter (mean of 10 draws)", color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Past alarms reviewed by an operator")
    ax.set_ylabel("Corrected event-wise F0.5")
    ax.set_ylim(0, 1)
    ax.set_title("Training a filter on alarm verdicts did not help", loc="left", color=INK, fontsize=11)
    fig.savefig(figs / "label_budget.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(sweep.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
