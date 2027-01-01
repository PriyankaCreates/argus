"""Can the drift-corrected forecaster catch more events?

Two ways to trade a few more false alarms for more caught events, both
chosen on the training years (2000 to 2006) only:

1. One alarm level for all channels, set lower. The level is the lowest
   one whose out-of-sample false alarms on the training years stay within
   a budget (1, 2, 4 or 8 per year).
2. A separate alarm level for each channel group. Starting from option 1,
   one group's level is changed at a time, keeping a change only if it
   catches more training events within the same budget, or the same events
   with fewer false alarms.

The test years (2007 to 2013) are scored once per option, at the end.

usage: python scripts/run_recall.py <cache folder> <results folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from argus.metrics import event_scores  # noqa: E402
from argus.mission import load  # noqa: E402

YEARS = 7                     # both halves cover seven years
BUDGETS = (1, 2, 4, 8)        # false alarms per year allowed on the training years
SWEEP = np.round(np.arange(1.25, 4.001, 0.05), 2)
GROUP_LEVELS = np.array([1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 1e9])


def main(cache, out):
    cache, out = Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = load(cache)
    T, tr = len(m.grid), m.train_end
    S = np.load(cache / "S.npy")
    nominal = np.load(cache / "nominal.npy")
    targets = np.flatnonzero(m.channels.Target.values == "YES")
    tnames = m.channels.Channel[targets].tolist()
    norm = S / (np.quantile(S[nominal], 0.999, axis=0) + 1e-6)
    groups = m.channels.Group.values[targets]
    names = sorted(set(groups), key=str)
    gpeak = np.stack([norm[:, groups == g].max(1) for g in names], 1)   # (T, G)
    peak = gpeak.max(1)

    ev_tr, gap_tr = m.scored_events(0, tr, tnames), m.gap_mask(0, tr)
    ev_te, gap_te = m.scored_events(tr, T, tnames), m.gap_mask(tr, T)
    an_te = m.scored_events(tr, T, tnames, anomalies_only=True)

    def train(mask):
        s = event_scores(mask, ev_tr, gap_tr)
        return s["tp"], s["fp"]

    def test(mask):
        s = event_scores(mask, ev_te, gap_te)
        return {"events_caught": s["tp"], "events": len(ev_te), "false_alarms": s["fp"],
                "false_alarms_per_year": round(s["fp"] / YEARS, 2),
                "anomalies_caught": event_scores(mask, an_te, gap_te)["tp"], "anomalies": len(an_te),
                "precision": round(s["precision"], 4), "recall": round(s["recall"], 4),
                "f0.5": round(s["f0.5"], 4)}

    # sweep of one level: training and test side by side, for the record
    rows = []
    for k in SWEEP:
        tp, fp = train(peak[:tr] > k)
        rows.append({"level": k, "train_events_caught": tp, "train_false_alarms": fp,
                     **{"test_" + a: b for a, b in test(peak[tr:] > k).items()}})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(out / "recall_level_sweep.csv", index=False)
    print(sweep[["level", "train_events_caught", "train_false_alarms",
                 "test_events_caught", "test_false_alarms"]].to_string(index=False), flush=True)

    options = [{"option": "Current: one level, tuned for F0.5 (2.5)", "budget_per_year": None,
                "train_events_caught": train(peak[:tr] > 2.5)[0],
                "train_false_alarms": train(peak[:tr] > 2.5)[1], **test(peak[tr:] > 2.5)}]
    group_levels = {}
    for b in BUDGETS:
        cap = b * YEARS
        ok = sweep[sweep.train_false_alarms <= cap]
        k = float(ok.level.min()) if len(ok) else float(SWEEP.max())
        tp, fp = train(peak[:tr] > k)
        options.append({"option": f"One level, at most {b} false alarm{'s' if b > 1 else ''} a year in training ({k:g})",
                        "budget_per_year": b, "train_events_caught": tp, "train_false_alarms": fp,
                        **test(peak[tr:] > k)})

        lv = np.full(len(names), k)
        best = train((gpeak[:tr] > lv).any(1))
        improved = True
        while improved:
            improved = False
            cand = None
            for g in range(len(names)):
                for v in GROUP_LEVELS:
                    if v == lv[g]:
                        continue
                    trial = lv.copy()
                    trial[g] = v
                    tp, fp = train((gpeak[:tr] > trial).any(1))
                    if fp > cap:
                        continue
                    better = tp > best[0] or (tp == best[0] and fp < best[1])
                    if better and (cand is None or (tp, -fp) > (cand[0], -cand[1])):
                        cand = (tp, fp, g, v)
            if cand:
                best = cand[:2]
                lv[cand[2]] = cand[3]
                improved = True
        group_levels[b] = {str(n): (None if v >= 1e9 else float(v)) for n, v in zip(names, lv)}
        options.append({"option": f"Own level per group, at most {b} false alarm{'s' if b > 1 else ''} a year in training",
                        "budget_per_year": b, "train_events_caught": int(best[0]),
                        "train_false_alarms": int(best[1]), **test((gpeak[tr:] > lv).any(1))})
        print(options[-2]["option"], options[-2]["events_caught"], options[-2]["false_alarms"], flush=True)
        print(options[-1]["option"], options[-1]["events_caught"], options[-1]["false_alarms"], flush=True)

    df = pd.DataFrame(options)
    df.to_csv(out / "recall_options.csv", index=False)
    json.dump({"groups": [str(n) for n in names], "levels_by_budget": group_levels},
              open(out / "recall_group_levels.json", "w"), indent=1)
    cols = ["option", "events_caught", "false_alarms", "false_alarms_per_year", "anomalies_caught", "f0.5"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    (out / "recall_options.md").write_text("\n".join(lines) + "\n")
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
