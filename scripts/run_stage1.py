"""Stage 1 scores with cross-fitting.

Training years are cut into 4 time blocks; each block is scored by a
forecaster fitted on the other three, so the alarm filter later learns
from honest out-of-sample residuals. The test half is scored by a
forecaster fitted on all training years.

usage: python scripts/run_stage1.py <cache folder> [--no-drift]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from argus.detect import Forecaster, drift_free, ewma, standardise  # noqa: E402
from argus.mission import load  # noqa: E402

SPAN = 15        # 30-minute smoothing on the 2-minute grid
LONG = 1440      # 2-day running level that slow drift is measured against
N_BLOCKS = 4


def main(cache, drift=True):
    cache = Path(cache)

    def score(f, Zpart):
        if drift:
            return drift_free(f.residual_z(Zpart, signed=True), LONG, SPAN)
        return ewma(f.residual_z(Zpart), SPAN)  # ablation: no drift correction
    m = load(cache)
    T, tr = len(m.grid), m.train_end
    Xl = np.asarray(m.X[:, :, 0])
    lab = m.label_mask(0, T)
    nominal = np.zeros(T, bool)
    nominal[:tr] = ~lab[:tr]
    Z, _, _ = standardise(Xl, nominal)
    targets = np.flatnonzero(m.channels.Target.values == "YES")
    groups = m.channels.Group.values

    S = np.empty((T, len(targets)), np.float32)
    edges = np.linspace(0, tr, N_BLOCKS + 1).astype(int)
    for b in range(N_BLOCKS):
        lo, hi = edges[b], edges[b + 1]
        fit_mask = nominal.copy()
        fit_mask[lo:hi] = False
        f = Forecaster(groups, targets).fit(Z, fit_mask)
        pad = 4 * LONG
        a = max(0, lo - pad)
        S[lo:hi] = score(f, Z[a:hi])[lo - a:]
        print("block", b, "done", flush=True)
    f = Forecaster(groups, targets).fit(Z, nominal)
    a = tr - 4 * LONG
    S[tr:] = score(f, Z[a:])[tr - a:]
    np.save(cache / ("S.npy" if drift else "S_nodrift.npy"), S)
    np.save(cache / "Z.npy", Z)
    np.save(cache / "nominal.npy", nominal)
    print("saved", S.shape)


if __name__ == "__main__":
    main(sys.argv[1], drift="--no-drift" not in sys.argv)
