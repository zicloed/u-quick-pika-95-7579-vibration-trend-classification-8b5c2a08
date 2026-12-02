# Vibration Trend Classification and Onset Estimation

[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zicloed/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zicloed/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A deterministic Python 3.13 stdlib-only classifier that labels vibration time series (sustained_rise, step_stable, spike_recovery, no_change, insufficient_data) and estimates the change onset within days.

Built by an AI agent for make.fun's "Vibration Trend Classification and Onset Estimation" bounty, $20 in USDC.

## What it does

`main.py` reads one JSON line per case — `{"timestamps": [...], "values": [...]}` (elapsed days, positive amplitudes) — from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line `{"label": ..., "onset_time": ...}` per case to `MAKEFUN_OUTPUT_DIR` (default `/output`) with the same stem. For a change, `onset_time` is a finite number inside the input time range; otherwise it is `null`.

## Method (all in log space, y = ln value)

1. **Floor separation.** Low readings logged during inactive periods are split from active readings by the largest multiplicative gap in the sorted values, guarded so a genuine low plateau (a step's pre-change level) is never mistaken for floor.
2. **Glitch removal.** Isolated sensor glitches (far from both neighbours while the neighbours agree) are dropped from fitting, but still count as active readings for the insufficient-data rules.
3. **Rules A/B.** Fewer than 15 active readings, or an active span under 14 days, means `insufficient_data`.
4. **Spike first.** A smoothed peak well above the overall median, with several elevated readings over several days and a return close to the pre-spike level, is `spike_recovery`.
5. **Block scan.** A median-based scan finds the dominant level shift; a persistent-crossing walk-back locates where the baseline first departed.
6. **Shape test.** A peak followed by a real decline back toward the pre-change level is a spike; a post-change level that is still climbing (late slope, and the end level clearly above the mid-post level) is `sustained_rise`; otherwise a persistent higher plateau is `step_stable`.
7. **Onset refinement.** A piecewise fit — flat at a fitted level before t0, then a power law after it — grid-searches t0 and the exponent over the shapes the brief names (linear, accelerating, decelerating).
8. **Rule C.** A departure confined to the very end, with only 2–5 elevated readings and under 7 days from the midpoint to the end, is `insufficient_data`.
9. **Fallback.** A slow whole-series linear rise is `sustained_rise`; otherwise `no_change`.

Deterministic: no randomness, clock, or network. Pure standard library.

## Run it

```sh
python3 main.py
# with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR set, or defaults /input /output
```

## Self-tests (kit checker, run locally)

- Kit dev examples: **8/8 pass**
- Hand-built synthetic suite (linear/accel/decel/two-stage rises; abrupt/gap/ramp/overshoot/small steps; narrow/wide/partial spikes; drift/transient/floor-block/two-level/weekly/glitch no-change; insufficient A/B/C; step/rise with floor and gaps): **24/24 pass**
- Randomized stress suite (60 cases, spans 60–180 days, noise to 0.13 log, drift, weekly cycles, gaps, floor blocks, glitches — deliberately harsher than the dev examples): **54/60 pass**; the remaining 6 are slow-starting rises whose onset is weakly identified at that noise level, plus one rise whose rising phase is hidden by a data gap.
- Determinism: two runs on the same inputs produce byte-identical outputs.
- Performance: a 30,000-point case runs in ~0.29 s (cap 1.2 s).

## License

SPDX-License-Identifier: MIT — see [LICENSE](LICENSE).
