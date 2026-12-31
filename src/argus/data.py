"""Load ESA-ADB Mission 1 and put every channel on one regular grid.

The channel files are pandas pickles. We never call pickle.load directly:
a restricted unpickler only allows numpy and pandas classes, so a tampered
file cannot run code.
"""
from __future__ import annotations

import io
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

_ALLOWED_PREFIXES = ("numpy", "pandas", "pyarrow", "_codecs")
_ALLOWED_EXACT = {("builtins", "slice"), ("builtins", "object"), ("builtins", "bytearray"),
                  ("collections", "OrderedDict"), ("datetime", "datetime"), ("datetime", "timedelta")}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in _ALLOWED_PREFIXES or (module, name) in _ALLOWED_EXACT:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def safe_load(raw: bytes):
    return _SafeUnpickler(io.BytesIO(raw)).load()


def read_series(zip_path: Path) -> pd.Series:
    """One channel or telecommand file -> Series with a DatetimeIndex."""
    with zipfile.ZipFile(zip_path) as z:
        (name,) = z.namelist()
        obj = safe_load(z.read(name))
    if isinstance(obj, pd.DataFrame):
        obj = obj.iloc[:, 0]
    obj.index = pd.DatetimeIndex(obj.index).tz_localize(None) if obj.index.tz is not None else pd.DatetimeIndex(obj.index)
    return obj.sort_index()


def to_grid(s: pd.Series, grid: pd.DatetimeIndex) -> np.ndarray:
    """Zero-order hold (last known value) onto the grid, as ESA-ADB does."""
    s = s[~s.index.duplicated(keep="last")]
    idx = np.searchsorted(s.index.values, grid.values, side="right") - 1
    out = np.full(len(grid), np.nan, dtype=np.float32)
    ok = idx >= 0
    out[ok] = s.values[idx[ok]].astype(np.float32)
    return out


def events_on_grid(labels: pd.DataFrame, grid: pd.DatetimeIndex, ids) -> dict:
    """Map each event id to a [start, end) index range on the grid, plus its channels."""
    out = {}
    g = grid.values
    for eid in ids:
        rows = labels[labels.ID == eid]
        s = pd.to_datetime(rows.StartTime).dt.tz_localize(None).min()
        e = pd.to_datetime(rows.EndTime).dt.tz_localize(None).max()
        i0 = int(np.searchsorted(g, np.datetime64(s), side="left"))
        i1 = int(np.searchsorted(g, np.datetime64(e), side="right"))
        if i1 <= i0:
            i1 = i0 + 1
        out[eid] = (i0, min(i1, len(g)), sorted(rows.Channel.unique()))
    return out
