# Argus

**Fewer false alarms in satellite telemetry, tested on 14 years of real ESA mission data.**

Spacecraft operators watch thousands of telemetry channels. Automatic anomaly
detectors exist, but on real missions they raise so many false alarms that
operators stop trusting them. ESA released its Anomaly Detection Benchmark
(ESA-ADB) in 2024 to make this measurable: real telemetry from three missions,
with every anomaly annotated by ESA engineers. On the full set of Mission 1
channels, the best published detector reaches a corrected precision of only
0.05.

This project asks one question: **can a cheap, explainable detector keep false
alarms near zero for years after it was tuned?**

![headline](figures/headline.png)

## Result

Trained on Mission 1's first seven years (2000 to 2006) and scored on the last
seven (2007 to 2013), with every threshold picked on the training years only:

| Method | False alarms (7 years) | Events caught (of 91) | Real anomalies caught (of 55) | Corrected precision | F0.5 |
|---|---:|---:|---:|---:|---:|
| Fixed 3-sigma limits | 525 | 45 | 24 | 0.065 | 0.079 |
| Limits, level tuned on training | 4 | 29 | 19 | 0.726 | 0.578 |
| Forecaster, no drift fix | 238 | 51 | 24 | 0.146 | 0.171 |
| **Forecaster + drift fix** | **1** | **30** | **13** | **0.968** | **0.698** |
| Learned alarm filter, 100 reviewed alarms (mean of 10) | 166 | 13 | 4 | 0.080 | 0.083 |

Three findings:

1. **Slow drift is what breaks alarm levels.** After 2007, several channels
   slowly change their behaviour (ageing, new operating modes). A level tuned
   on 2000 to 2006 then fires constantly: 238 false alarms. Scoring each
   residual against its own two-day running level removes that, and the level
   picked on the training years still holds seven years later: one false alarm.
2. **The drift fix makes tuning transfer, not detection better.** If you could
   pick the level by looking at the test years, the plain forecaster would also
   reach zero false alarms (see the sweep below). Operators can't do that, so
   what matters is that the training-year level keeps working.
3. **A learned alarm filter did not help.** I trained a gradient-boosted
   classifier on past alarms labelled real or false (the verdicts an operator
   would give), with 25 to 13,790 reviewed alarms. It never came close to the
   simple drift-corrected forecaster. That is a negative result worth knowing:
   the problem here is drift, not a lack of labels.

The honest limit: the low false-alarm setting catches a third of all events and
only 13 of the 55 real anomalies. Tuned 3-sigma limits catch more real anomalies
(19) at the cost of 4 false alarms. Raising recall without bringing the false
alarms back is the open problem this repository leaves.

![level sweep](figures/level_sweep.png)

![drift](figures/drift.png)

![label budget](figures/label_budget.png)

## Can it catch more events?

The low false-alarm setting catches 30 of 91 events. I tried two ways to
trade a few more false alarms for more catches, both chosen on the training
years only and scored once on the test years:

- **One lower alarm level.** The lowest level whose out-of-sample false
  alarms on the training years stay within a budget of 1, 2, 4 or 8 a year.
- **A separate level for each channel group.** Starting from that level, each
  of the 13 groups may move its own level up, down or off, one change at a
  time, as long as it catches more training events within the same budget.

| Option (test years, 2007 to 2013) | Events caught (of 91) | False alarms (7 years) | Per year | Real anomalies caught (of 55) |
|---|---:|---:|---:|---:|
| Current: one level at 2.5 | 30 | 1 | 0.14 | 13 |
| One level at 1.95 (budget 1, 2 or 4 a year) | 32 | 9 | 1.3 | 14 |
| One level at 1.85 (budget 8 a year) | 33 | 23 | 3.3 | 15 |
| Own level per group (budget 1, 2 or 4 a year) | 31 | 10 | 1.4 | 14 |
| Own level per group (budget 8 a year) | 31 | 9 | 1.3 | 14 |

What this shows:

1. **Lowering the level buys very little.** Going from 2.5 to 1.95 catches two
   more events for eight more false alarms. Below about 1.7 the caught events
   barely move while false alarms climb into the hundreds; catching 53 events
   takes 3,401 false alarms (`results/mission1/recall_level_sweep.csv`).
2. **Per-group levels overfit.** On the training years they looked better
   than one level (67 events and 2 false alarms, against 65 and 5), but on the
   test years they caught fewer events. Thirteen levels fitted to the same
   training events learn the past, not the future.
3. **Most missed events are not just under the line.** Even at level 1.0,
   where the forecaster raises over 20,000 alarms, 19 test events are never
   touched. More recall needs a different signal, such as the min and max of
   each bin or expected telecommand effects, not a lower threshold.

So the current setting stays the recommended one. Reproduce with
`make recall` after `make stage1`.

## How it works

**Stage 1, forecaster.** Each of the 58 monitored channels is predicted from
its own last three values and from the current and previous values of the
other channels in its group. The forecasters are ridge regressions fitted on
nominal training data, so scoring a sample is a few dot products, small
enough for an onboard computer.

**Drift fix.** The signed residual is compared with its own exponentially
weighted average over the previous two days, and the absolute difference is
smoothed over 30 minutes. Slow change moves the average along with it and
stops alarming. A sudden break still stands out. Everything is causal.

**Alarm level.** Each channel's score is divided by its 99.9th percentile on
nominal training data. One alarm level for all channels is then picked to
maximise the benchmark's F0.5 on the training years, using out-of-sample
scores: the training years are cut into four blocks and each block is scored
by forecasters fitted on the other three.

**Learned alarm filter (the negative result).** Stage 1 is run at a sensitive
level, nearby alarms are merged, and each alarm gets 15 features (duration,
loudness, how many channels and subsystems, telecommands sent just before,
whether values left their training range, and so on). A small gradient-boosted
classifier learns which alarms were real. The number of past alarms it may
learn from is the label budget.

## Scoring

ESA-ADB's headline metric is the corrected event-wise F0.5: an alarm segment
that touches no annotated event is a false alarm, an event touched by any alarm
is caught, and precision is multiplied by the share of nominal time left
un-alarmed, so alarming everywhere cannot score well. Rare nominal events count
as events, communication gaps are excluded, as in the paper.

`src/argus/metrics.py` re-implements this from the paper's definitions.

## Comparing with the paper

These numbers are **not directly comparable** with the published ESA-ADB
tables, for two reasons:

- To fit 14 years of 76 channels in memory, the data sits on a 2-minute grid
  (each bin keeps the last value plus its minimum and maximum), not the
  paper's 30-second grid. Coarser bins merge nearby alarm segments, which
  lowers false-alarm counts for every method.
- The scorer is my re-implementation, not the official code.

As a sanity check, the same fixed 5-sigma limits on the paper's 6-channel
subset score F0.5 0.30 here and 0.25 in the paper, so the scale matches. The
fairest comparison is the one in the table above: every method run through the
same grid and the same scorer. The paper's best full-set result
(Telemanom-ESA-Pruned, corrected precision 0.050, recall 0.870, F0.5 0.061)
is context, not a head-to-head.

## Reproduce

Needs about 12 GB of RAM and 15 GB of disk. The full run takes about 20 minutes
on 4 CPU cores.

```bash
pip install -r requirements.txt
make data        # 3.8 GB from Zenodo
make all         # resample, score, compare, draw figures
make test
```

Results land in `results/mission1/` (`key_numbers.json`, `test_scores.csv`,
`level_sweep_test.csv`, `label_budget.csv`).

The channel files are pandas pickles. They are read with a restricted
unpickler that only accepts numpy, pandas and pyarrow classes, so a tampered
file cannot run code.

## What's next

- Run the same pipeline on Missions 2 and 3.
- Raise recall with new signals (bin min and max, telecommands to expect
  commanded changes), since lower or per-group alarm levels did not help.
- Measure the forecaster's cost on a microcontroller-class CPU.

## Data and credit

Data: ESA Anomaly Detection Benchmark, Mission 1, by Kotowski et al.,
[Zenodo record 15237121](https://zenodo.org/records/15237121).
Paper: [European Space Agency Benchmark for Anomaly Detection in Satellite
Telemetry](https://arxiv.org/abs/2406.17826). The data is not redistributed here.

Code: MIT licence.
