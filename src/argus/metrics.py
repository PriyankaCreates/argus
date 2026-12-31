"""Event-wise scores in the style of ESA-ADB (Kotowski et al., 2024).

Re-implemented from the paper's definitions, not copied from the official
code, so numbers are close to but not guaranteed identical to the paper's.

All inputs live on one regular time grid (one entry per sample).
"""
from __future__ import annotations

import numpy as np


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs as half-open [start, end) index pairs."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def event_scores(
    pred: np.ndarray,
    events: list[tuple[int, int]],
    ignore: np.ndarray | None = None,
    beta: float = 0.5,
) -> dict:
    """Corrected event-wise precision, recall and F-beta.

    pred    boolean alarm mask on the grid
    events  annotated events as [start, end) index pairs
    ignore  optional mask of samples excluded from scoring (e.g. comm gaps)

    TP_e  annotated events overlapped by at least one alarm
    FN_e  annotated events with no alarm
    FP_e  alarm segments that overlap no annotated event
    TNR_t share of nominal samples with no alarm; precision is multiplied
          by it so that alarming everywhere cannot score well.
    Alarming precision counts extra alarm segments on an already-detected
    event as redundant.
    """
    pred = np.asarray(pred, dtype=bool).copy()
    n = pred.size
    if ignore is not None:
        pred &= ~np.asarray(ignore, dtype=bool)
    truth = np.zeros(n, dtype=bool)
    for s, e in events:
        truth[s:e] = True

    tp = 0
    redundant = 0
    for s, e in events:
        if pred[s:e].any():
            tp += 1
            redundant += max(0, len(segments(pred[s:e])) - 1)
    fn = len(events) - tp

    fp = 0
    for s, e in segments(pred):
        if not truth[s:e].any():
            fp += 1

    nominal = ~truth
    if ignore is not None:
        nominal &= ~np.asarray(ignore, dtype=bool)
    n_nom = int(nominal.sum())
    tnr = float((nominal & ~pred).sum() / n_nom) if n_nom else 1.0

    prec_raw = tp / (tp + fp) if (tp + fp) else 0.0
    prec = prec_raw * tnr
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    b2 = beta * beta
    f = (1 + b2) * prec * rec / (b2 * prec + rec) if (prec + rec) else 0.0
    alarm_prec = tp / (tp + redundant) if (tp + redundant) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": prec, "precision_raw": prec_raw, "tnr": tnr,
        "recall": rec, f"f{beta:g}": f, "alarm_precision": alarm_prec,
    }
