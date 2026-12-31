"""Stage 2 and every comparison, on Mission 1's test half (2007-2013).

All thresholds are chosen on the training years only. The test half is
touched once, at the end.

usage: python scripts/run_triage.py <cache folder> <results folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from argus.metrics import event_scores  # noqa: E402
from argus.mission import load  # noqa: E402
from argus.triage import (FEATURES, Context, best_threshold, features,  # noqa: E402
                            label_segments, make_model, mask_from, merge)

C0 = float(__import__("os").environ.get("ARGUS_C0", "1.0"))  # stage-1 alarm level, in units of the training 99.9th percentile
MERGE_GAP = 30    # join alarms less than an hour apart
N_BLOCKS = 4
BUDGETS = [int(b) if b != "all" else None for b in __import__("os").environ.get("ARGUS_BUDGETS", "25,50,100,200,400,all").split(",")]
SEEDS = range(10)


def r3(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def main(cache, out):
    cache, out = Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = load(cache)
    T, tr = len(m.grid), m.train_end
    S = np.load(cache / __import__("os").environ.get("ARGUS_SCORES", "S.npy"))
    Z = np.load(cache / "Z.npy", mmap_mode="r")
    nominal = np.load(cache / "nominal.npy")
    targets = np.flatnonzero(m.channels.Target.values == "YES")
    tnames = m.channels.Channel[targets].tolist()

    Q = np.quantile(S[nominal], 0.999, axis=0) + 1e-6
    norm = S / Q

    # min / max bins in the same standard units as Z
    X = m.X
    mu = np.nanmean(np.asarray(X[:tr, :, 0])[nominal[:tr]][:, targets], 0)
    sd = np.nanstd(np.asarray(X[:tr, :, 0])[nominal[:tr]][:, targets], 0)
    sd[sd < 1e-9] = 1.0
    Xmin = np.nan_to_num((np.asarray(X[:, targets, 1]) - mu) / sd).astype(np.float32)
    Xmax = np.nan_to_num((np.asarray(X[:, targets, 2]) - mu) / sd).astype(np.float32)
    lo_r = np.quantile(Xmin[:tr][nominal[:tr]], 0.0005, axis=0)
    hi_r = np.quantile(Xmax[:tr][nominal[:tr]], 0.9995, axis=0)

    tcs = pd.read_csv(cache / "telecommands.csv")
    TC = np.asarray(m.TC)
    tc_any = TC.sum(1).astype(np.int32)
    prio = tcs.Priority.values
    tc_prio = np.zeros(T, np.int8)                 # 0 = none, 1..4 = priority 0..3
    for j in np.argsort(prio):
        tc_prio[TC[:, j] > 0] = prio[j] + 1
    subs = m.channels.Subsystem.values[targets]
    groups = m.channels.Group.values[targets]

    def ctx(lo, hi):
        return Context(norm[lo:hi], np.asarray(Z[lo:hi][:, targets]), Xmin[lo:hi], Xmax[lo:hi],
                       lo_r, hi_r, tc_any[lo:hi], tc_prio[lo:hi], subs, groups)

    ev_tr, gap_tr = m.scored_events(0, tr, tnames), m.gap_mask(0, tr)
    ev_te, gap_te = m.scored_events(tr, T, tnames), m.gap_mask(tr, T)
    an_te = m.scored_events(tr, T, tnames, anomalies_only=True)
    results = {}

    def score_test(mask, name, extra=None):
        s = event_scores(mask, ev_te, gap_te)
        a = event_scores(mask, an_te, gap_te)
        s["recall_anomalies_only"] = a["recall"]
        if extra:
            s.update(extra)
        results[name] = r3(s)
        print(name, results[name], flush=True)

    # ---- baselines, thresholds picked on the training years -------------
    Xl = np.asarray(X[:, targets, 0])
    gmu = np.nanmean(Xl[:tr][nominal[:tr]], 0)
    gsd = np.nanstd(Xl[:tr][nominal[:tr]], 0) + 1e-9
    gz = np.nan_to_num(np.abs((Xl - gmu) / gsd)).max(1)
    for k in (3, 5):
        score_test(gz[tr:] > k, f"GlobalSTD{k}")
    best = max(((event_scores(gz[:tr] > k, ev_tr, gap_tr)["f0.5"], k)
                for k in (3, 4, 5, 6, 8, 10, 15, 20, 30, 50)))
    score_test(gz[tr:] > best[1], "GlobalSTD, k tuned on training", {"k": best[1]})

    peak = norm.max(1)
    grid_k = [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8]
    best = max(((event_scores(peak[:tr] > k, ev_tr, gap_tr)["f0.5"], k) for k in grid_k))
    score_test(peak[tr:] > best[1], "Forecaster only, level tuned on training", {"k": best[1]})
    score_test(peak[tr:] > C0, "Forecaster only, sensitive (stage-1 alarms)")

    # ---- stage-1 alarms and their features ------------------------------
    seg_tr = merge(peak[:tr] > C0, MERGE_GAP)
    seg_te = merge(peak[tr:] > C0, MERGE_GAP)
    F_tr = features(ctx(0, tr), seg_tr, C0)
    F_te = features(ctx(tr, T), seg_te, C0)
    y_tr = label_segments(F_tr, ev_tr)
    y_te = label_segments(F_te, ev_te)
    print("stage-1 alarms: train", len(F_tr), "real", int(y_tr.sum()),
          "| test", len(F_te), "real", int(y_te.sum()), flush=True)
    F_tr.assign(y=y_tr).to_csv(out / "alarms_train.csv", index=False)

    block = np.minimum((F_tr.start.values * N_BLOCKS) // tr, N_BLOCKS - 1)

    def fit_and_cut(idx, seed):
        """Train on the reviewed alarms `idx`; pick the cut by time-block CV."""
        p_oof = np.full(len(F_tr), np.nan)
        for b in range(N_BLOCKS):
            trn = idx[block[idx] != b]
            if len(set(y_tr[trn])) < 2:
                continue
            mdl = make_model(seed).fit(F_tr.loc[trn, FEATURES], y_tr[trn])
            te = np.flatnonzero(block == b)
            p_oof[te] = mdl.predict_proba(F_tr.loc[te, FEATURES])[:, 1]
        ok = ~np.isnan(p_oof)
        cut, _ = best_threshold(p_oof[ok], F_tr[ok].reset_index(drop=True), ev_tr, tr, gap_tr)
        mdl = make_model(seed).fit(F_tr.loc[idx, FEATURES], y_tr[idx])
        return mdl, cut

    curve = []
    for B in BUDGETS:
        runs = []
        for seed in (SEEDS if B else [0]):
            rng = np.random.default_rng(seed)
            idx = np.arange(len(F_tr)) if B is None else np.sort(rng.choice(len(F_tr), min(B, len(F_tr)), replace=False))
            if len(set(y_tr[idx])) < 2:
                continue
            mdl, cut = fit_and_cut(idx, seed)
            p = mdl.predict_proba(F_te[FEATURES])[:, 1]
            mask = mask_from(F_te, p >= cut, T - tr)
            s = event_scores(mask, ev_te, gap_te)
            s["recall_anomalies_only"] = event_scores(mask, an_te, gap_te)["recall"]
            runs.append(s)
            if B is None:
                imp = dict(zip(FEATURES, np.round(_perm_importance(mdl, F_te, y_te), 4)))
                json.dump(imp, open(out / "feature_importance.json", "w"), indent=1)
        df = pd.DataFrame(runs)
        row = {"budget": B or len(F_tr), "runs": len(df)}
        for c in ("precision", "recall", "f0.5", "fp", "tp", "recall_anomalies_only"):
            row[c + "_mean"] = round(float(df[c].mean()), 4)
            row[c + "_std"] = round(float(df[c].std(ddof=0)), 4)
        curve.append(row)
        print("budget", row, flush=True)
    pd.DataFrame(curve).to_csv(out / "label_budget.csv", index=False)
    full = curve[-1]
    results["Learned alarm filter (all past alarms reviewed)"] = {k.replace("_mean", ""): v for k, v in full.items() if k.endswith("_mean")}
    for c in curve:
        if c["budget"] == 100:
            results["Learned alarm filter (100 alarms reviewed, mean of 10)"] = {
                k.replace("_mean", ""): v for k, v in c.items() if k.endswith("_mean")}

    results["_meta"] = {
        "grid": "2 minutes", "train": "2000-01 to 2006-12", "test": "2007-01 to 2013-12",
        "test_events": len(ev_te), "test_anomalies": len(an_te),
        "stage1_alarms_train": len(F_tr), "stage1_alarms_test": len(F_te),
        "paper_full_set_best": {"method": "Telemanom-ESA-Pruned", "precision": 0.050, "recall": 0.870, "f0.5": 0.061,
                                "note": "30-second grid, official scorer; not directly comparable"},
    }
    json.dump(results, open(out / "key_numbers.json", "w"), indent=1)
    pd.DataFrame({k: v for k, v in results.items() if not k.startswith("_")}).T.to_csv(out / "test_scores.csv")


def _perm_importance(mdl, F, y, reps=5):
    from sklearn.inspection import permutation_importance
    r = permutation_importance(mdl, F[FEATURES], y, scoring="average_precision", n_repeats=reps, random_state=0)
    return r.importances_mean


if __name__ == "__main__":
    main(*sys.argv[1:3])
