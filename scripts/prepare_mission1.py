"""Resample ESA-ADB Mission 1 onto a 2-minute grid and cache it.

Each 2-minute bin keeps the last value (as ESA-ADB's zero-order hold does)
plus the bin's min and max, so short spikes survive the coarser grid.
Telecommands become counts per bin.

usage: python scripts/prepare_mission1.py <ESA-Mission1 folder> <cache folder>
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from argus.data import read_series  # noqa: E402

STEP = "2min"
START, END = pd.Timestamp("2000-01-01"), pd.Timestamp("2014-01-01")
GRID = pd.date_range(START, END, freq=STEP, inclusive="left")


def channel(path):
    s = read_series(path).astype(np.float32)
    r = s.resample(STEP, origin=START)
    agg = pd.DataFrame({"last": r.last(), "min": r.min(), "max": r.max()}).reindex(GRID)
    agg["last"] = agg["last"].ffill()          # hold last value through empty bins
    agg["min"] = agg["min"].fillna(agg["last"])
    agg["max"] = agg["max"].fillna(agg["last"])
    return path.stem, agg.to_numpy(np.float32)


def telecommand(path):
    s = read_series(path)
    c = s.resample(STEP, origin=START).count().reindex(GRID, fill_value=0)
    return path.stem, c.to_numpy(np.uint8)


def main(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    chans = pd.read_csv(src / "channels.csv")
    names = chans.Channel.tolist()
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(channel, [src / "channels" / f"{n}.zip" for n in names]))
        tcs = pd.read_csv(src / "telecommands.csv")
        tres = dict(ex.map(telecommand, [src / "telecommands" / f"{n}.zip" for n in tcs.Telecommand]))
    X = np.stack([res[n] for n in names], axis=1)          # (T, C, 3)
    TC = np.stack([tres[n] for n in tcs.Telecommand], axis=1)
    np.save(out / "X.npy", X)
    np.save(out / "TC.npy", TC)
    np.save(out / "grid.npy", GRID.values)
    chans.to_csv(out / "channels.csv", index=False)
    tcs.to_csv(out / "telecommands.csv", index=False)
    for f in ("labels.csv", "anomaly_types.csv"):
        (out / f).write_bytes((src / f).read_bytes())
    print(X.shape, TC.shape, np.isnan(X).mean())


if __name__ == "__main__":
    main(*sys.argv[1:3])
