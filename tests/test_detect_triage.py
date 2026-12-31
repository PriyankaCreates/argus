import numpy as np
from argus.data import safe_load, to_grid
from argus.detect import Forecaster, drift_free, ewma, standardise
from argus.triage import merge


def test_ewma_matches_loop():
    x = np.random.default_rng(0).normal(size=(200, 3)).astype(np.float32)
    a = 2 / 6
    ref = np.empty_like(x)
    acc = x[0].astype(np.float64)
    for t in range(len(x)):
        acc = a * x[t] + (1 - a) * acc
        ref[t] = acc
    assert np.allclose(ewma(x, 5), ref, atol=1e-5)


def test_forecaster_flags_a_broken_relationship():
    rng = np.random.default_rng(1)
    T = 5000
    base = np.cumsum(rng.normal(size=T)) * 0.1
    X = np.stack([base + rng.normal(scale=0.05, size=T), base + rng.normal(scale=0.05, size=T)], 1)
    X[4000:4010, 1] += 3.0                     # channel 1 stops following channel 0
    nominal = np.zeros(T, bool)
    nominal[:3000] = True
    Z, _, _ = standardise(X, nominal)
    f = Forecaster(groups=[1, 1], targets=[1]).fit(Z, nominal)
    r = f.residual_z(Z)[:, 0]
    assert r[4000:4010].mean() > 10 * np.median(r[3000:3900])


def test_drift_free_forgets_slow_drift_but_keeps_jumps():
    T = 20000
    r = np.linspace(0, 20, T, dtype=np.float32)[:, None]   # slow drift
    r[15000:15020] += 30                                    # sudden jump
    s = drift_free(r, 1440, 15)[:, 0]
    assert s[12000:14000].max() < 1.0
    assert s[15000:15040].max() > 10


def test_merge_joins_close_alarms():
    m = np.zeros(100, bool)
    m[10:12] = m[15:17] = m[60:62] = True
    assert merge(m, 5) == [(10, 17), (60, 62)]


def test_zero_order_hold_grid():
    import pandas as pd
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2000-01-01 00:00:30", "2000-01-01 00:05:00"]))
    grid = pd.date_range("2000-01-01", periods=4, freq="2min")
    g = to_grid(s, grid)
    assert np.isnan(g[0]) and g[1] == 1.0 and g[2] == 1.0 and g[3] == 2.0


def test_safe_load_blocks_foreign_code():
    import pickle
    import pytest

    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    with pytest.raises(pickle.UnpicklingError):
        safe_load(pickle.dumps(Evil()))
    import pandas as pd
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.date_range("2000", periods=2))
    assert safe_load(pickle.dumps(df)).equals(df)
