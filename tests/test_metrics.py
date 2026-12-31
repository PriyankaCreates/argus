import numpy as np
from argus.metrics import segments, event_scores


def test_segments():
    m = np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)
    assert segments(m) == [(1, 3), (4, 5), (7, 8)]
    assert segments(np.zeros(4, bool)) == []


def test_perfect_detector():
    pred = np.zeros(100, bool)
    pred[10:20] = True
    pred[50:55] = True
    s = event_scores(pred, [(10, 20), (50, 55)])
    assert s["tp"] == 2 and s["fp"] == 0 and s["fn"] == 0
    assert s["precision"] == 1.0 and s["recall"] == 1.0 and s["f0.5"] == 1.0


def test_flag_everything_is_punished():
    pred = np.ones(1000, bool)
    s = event_scores(pred, [(10, 20)])
    assert s["recall"] == 1.0
    assert s["tnr"] == 0.0 and s["f0.5"] == 0.0


def test_false_alarm_and_miss():
    pred = np.zeros(100, bool)
    pred[10:12] = True   # hits event 1
    pred[80:82] = True   # false alarm
    s = event_scores(pred, [(10, 20), (40, 50)])
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)
    assert s["precision_raw"] == 0.5
    assert abs(s["precision"] - 0.5 * 78 / 80) < 1e-9  # 2 of 80 nominal samples flagged


def test_redundant_alarms_and_ignore():
    pred = np.zeros(100, bool)
    pred[10:11] = True
    pred[13:14] = True
    pred[60:70] = True
    ignore = np.zeros(100, bool)
    ignore[55:75] = True
    s = event_scores(pred, [(10, 20)], ignore=ignore)
    assert s["fp"] == 0
    assert s["alarm_precision"] == 0.5
