"""Stage 2: the alarm filter.

Stage 1 is tuned to miss almost nothing, so it raises many alarms. Each
alarm becomes one row of features (how loud, how long, how many channels
and subsystems, whether a telecommand was just sent, whether values left
their training range...). A small gradient-boosted classifier, trained on
operators' past verdicts (real fault or false alarm), decides which alarms
to keep. The label budget is the number of past alarms an operator had to
review, not the number of labelled anomalies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .metrics import event_scores, segments

FEATURES = [
    "log_dur", "peak", "mean", "n_channels", "n_subsystems", "n_groups",
    "multi_frac", "tc_near", "tc_prio", "log_since_tc", "out_of_range",
    "step", "spike", "persist", "peak_sub",
]


def merge(mask, gap):
    """Join alarm segments separated by fewer than `gap` samples."""
    segs = segments(mask)
    out = []
    for s, e in segs:
        if out and s - out[-1][1] < gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


class Context:
    """Everything the feature builder needs, for one stretch of the grid."""

    def __init__(self, norm, Z, Xmin, Xmax, lo_range, hi_range, tc_any, tc_prio,
                 subsystems, groups):
        self.norm, self.Z = norm, Z
        self.Xmin, self.Xmax = Xmin, Xmax
        self.lo_range, self.hi_range = lo_range, hi_range
        self.tc_any, self.tc_prio = tc_any, tc_prio
        self.subsystems, self.groups = np.asarray(subsystems), np.asarray(groups)
        idx = np.flatnonzero(tc_any > 0)
        self.tc_idx = idx
        self.sub_codes = {s: i for i, s in enumerate(sorted(set(self.subsystems)))}


def features(ctx: Context, segs, c0=1.0, tc_window=15, persist_after=30):
    rows = []
    T = ctx.norm.shape[0]
    for s, e in segs:
        blk = ctx.norm[s:e]
        peak_t = blk.max(1)
        chmax = blk.max(0)
        inv = np.flatnonzero(chmax > c0)
        if inv.size == 0:
            inv = np.array([int(chmax.argmax())])
        a = max(0, s - tc_window)
        tc_near = int(ctx.tc_any[a:e].sum())
        tc_prio = int(ctx.tc_prio[a:e].max()) if e > a else 0
        k = np.searchsorted(ctx.tc_idx, s, side="right") - 1
        since = (s - ctx.tc_idx[k]) if k >= 0 else 10**6
        # how far min/max left the training range, in channel std units
        zmin = ctx.Xmin[s:e][:, inv].min(0)
        zmax = ctx.Xmax[s:e][:, inv].max(0)
        oor = np.maximum(ctx.lo_range[inv] - zmin, zmax - ctx.hi_range[inv]).max()
        b0, b1 = max(0, s - 5), min(T - 1, e + 5)
        step = float(np.abs(ctx.Z[b1, inv] - ctx.Z[b0, inv]).max())
        spike = float(((ctx.Xmax[s:e][:, inv] - ctx.Xmin[s:e][:, inv])).max())
        pe = min(T, e + persist_after)
        persist = float(ctx.norm[e:pe].max()) if pe > e else 0.0
        pk = int(chmax.argmax())
        rows.append({
            "start": s, "end": e,
            "log_dur": np.log1p(e - s), "peak": float(chmax.max()), "mean": float(peak_t.mean()),
            "n_channels": inv.size, "n_subsystems": len(set(ctx.subsystems[inv])),
            "n_groups": len(set(ctx.groups[inv])),
            "multi_frac": float(((blk > c0).sum(1) > 1).mean()),
            "tc_near": tc_near, "tc_prio": tc_prio, "log_since_tc": np.log1p(since),
            "out_of_range": float(oor), "step": step, "spike": spike, "persist": persist,
            "peak_sub": ctx.sub_codes[ctx.subsystems[pk]],
        })
    return pd.DataFrame(rows)


def label_segments(df, events, ignore=None):
    truth = np.zeros(int(df.end.max()) + 1 if len(df) else 1, bool)
    for s, e in events:
        truth[s:min(e, truth.size)] = True
    y = np.array([truth[s:e].any() for s, e in zip(df.start, df.end)])
    return y


def make_model(seed=0):
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
        class_weight="balanced", random_state=seed)


def mask_from(df, keep, n):
    m = np.zeros(n, bool)
    for s, e in zip(df.start[keep], df.end[keep]):
        m[s:e] = True
    return m


def best_threshold(p, df, events, n, ignore=None, beta_key="f0.5"):
    """Pick the probability cut that maximises event-wise F0.5."""
    best = (-1.0, 0.5)
    for t in np.unique(np.round(np.quantile(p, np.linspace(0, 1, 101)), 4)):
        s = event_scores(mask_from(df, p >= t, n), events, ignore)
        if s[beta_key] > best[0]:
            best = (s[beta_key], float(t))
    return best[1], best[0]
