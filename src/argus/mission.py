"""Mission 1 cache: arrays, splits and events, ready for detectors."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import events_on_grid

TRAIN_END = np.datetime64("2007-01-01")   # first 84 months
VAL_START = np.datetime64("2006-10-01")   # last 3 months of training


@dataclass
class Mission:
    X: np.ndarray            # (T, C, 3) last / min / max per bin
    TC: np.ndarray           # (T, K) telecommand counts per bin
    grid: np.ndarray
    channels: pd.DataFrame
    events: dict             # id -> (i0, i1, channels)
    kinds: dict              # id -> Anomaly / Rare Event / Communication Gap
    train_end: int
    val_start: int

    def subset(self, names):
        return [self.channels.Channel.tolist().index(n) for n in names]

    def scored_events(self, lo, hi, channels=None, anomalies_only=False):
        """Events starting in [lo, hi), excluding communication gaps."""
        out = []
        for eid, (i0, i1, ch) in self.events.items():
            k = self.kinds[eid]
            if k == "Communication Gap" or not (lo <= i0 < hi):
                continue
            if anomalies_only and k != "Anomaly":
                continue
            if channels is not None and not set(ch) & set(channels):
                continue
            out.append((i0 - lo, min(i1, hi) - lo))
        return out

    def gap_mask(self, lo, hi):
        m = np.zeros(hi - lo, bool)
        for eid, (i0, i1, _) in self.events.items():
            if self.kinds[eid] == "Communication Gap":
                a, b = max(i0, lo), min(i1, hi)
                if a < b:
                    m[a - lo:b - lo] = True
        return m

    def label_mask(self, lo, hi, channels=None):
        """True on any annotated sample (anomalies, rare events and gaps)."""
        m = np.zeros(hi - lo, bool)
        for eid, (i0, i1, ch) in self.events.items():
            if channels is not None and not set(ch) & set(channels) and self.kinds[eid] != "Communication Gap":
                continue
            a, b = max(i0, lo), min(i1, hi)
            if a < b:
                m[a - lo:b - lo] = True
        return m


def load(cache: str | Path) -> Mission:
    cache = Path(cache)
    X = np.load(cache / "X.npy", mmap_mode="r")
    TC = np.load(cache / "TC.npy", mmap_mode="r")
    grid = np.load(cache / "grid.npy")
    channels = pd.read_csv(cache / "channels.csv")
    labels = pd.read_csv(cache / "labels.csv")
    kinds = pd.read_csv(cache / "anomaly_types.csv").set_index("ID").Category.to_dict()
    events = events_on_grid(labels, pd.DatetimeIndex(grid), labels.ID.unique())
    return Mission(X, TC, grid, channels, events, kinds,
                   int(np.searchsorted(grid, TRAIN_END)), int(np.searchsorted(grid, VAL_START)))
