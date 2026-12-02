"""Vibration trend classification and onset estimation.

Reads one JSON line per case: {"timestamps": [...], "values": [...]}
(elapsed days, positive amplitudes) from MAKEFUN_INPUT_DIR, and writes
one JSON line {"label": ..., "onset_time": ...} per case to
MAKEFUN_OUTPUT_DIR with the same stem.

Method (all in log space, y = ln value, so multiplicative noise and
level shifts become additive):
  1. Separate low "floor" readings logged during inactive periods from
     active readings by the largest multiplicative gap below the median,
     guarded so a genuine low plateau (a step's pre-level) is never
     mistaken for floor.
  2. Drop isolated sensor glitches (a reading far from both neighbours
     while the neighbours agree); glitches still count as active
     readings for the insufficient-data rules, but never steer a fit.
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, means insufficient_data.
  4. A block scan finds the dominant level shift; a persistent-crossing
     walk-back locates where the baseline first departed, and the
     post-onset shape decides sustained_rise / step_stable /
     spike_recovery.
  5. With no confirmed change, rule C catches a departure confined to
     the last 2-5 elevated readings within 7 days of the end.
  6. Otherwise no_change.

Pure standard library, deterministic: no randomness, no clock, no
network, no environment reads beyond the input/output directory
contract. O(n log n), easily inside the 1.2 s cap at 30 000 points.
"""

import json
import math
import os
import statistics
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def median(xs):
    return statistics.median(xs)


def mad_sigma(vals):
    """Robust noise scale from first differences of a series."""
    if len(vals) < 3:
        return 0.05
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    med = median(diffs)
    mad = median([abs(d - med) for d in diffs])
    # Diffs of two readings have sqrt(2) times the point noise.
    sigma = 1.4826 * mad / math.sqrt(2.0)
    if sigma <= 0.0:
        # Fall back to the spread of the values themselves.
        sigma = 1.4826 * median([abs(v - median(vals)) for v in vals])
    if sigma <= 0.0:
        sigma = 0.05
    return min(max(sigma, 0.02), 0.6)


def ols_slope(ts, ys):
    """Least-squares slope of y on t with its standard error."""
    n = len(ts)
    if n < 3:
        return 0.0, 1e9
    mt = sum(ts) / n
    my = sum(ys) / n
    sxx = sum((t - mt) ** 2 for t in ts)
    if sxx <= 0.0:
        return 0.0, 1e9
    sxy = sum((t - mt) * (y - my) for t, y in zip(ts, ys))
    slope = sxy / sxx
    resid = [y - (my + slope * (t - mt)) for t, y in zip(ts, ys)]
    dof = max(n - 2, 1)
    s2 = sum(r * r for r in resid) / dof
    se = math.sqrt(s2 / sxx) if s2 > 0 else 0.0
    return slope, se


def rolling_median(vals, win):
    """Median of vals[i:i+win] for each i (short tail windows shrink)."""
    out = []
    n = len(vals)
    for i in range(n):
        out.append(median(vals[i:min(n, i + win)]))
    return out


def split_floor(ts, vs):
    """Return a boolean mask: True where the reading is active.

    Floor readings form a tight, very low cluster separated from the
    active readings by a large multiplicative gap. A genuine low
    plateau is protected: the split is accepted only when the low
    cluster is tiny in absolute terms, or when active readings exist
    on both sides of it in time (floor blocks / interleaved floor).
    """
    n = len(vs)
    active = [True] * n
    if n < 4:
        return active
    order = sorted(range(n), key=lambda i: vs[i])
    sv = [vs[i] for i in order]
    # Candidate splits: the largest multiplicative gaps between
    # consecutive sorted values. The median must not cut the search
    # short: when floor readings are the majority (a long inactive
    # block), the median itself sits inside the floor cluster.
    gaps = []
    for k in range(n - 1):
        if sv[k] <= 0.0 or sv[k + 1] <= 0.0:
            continue
        gaps.append((math.log(sv[k + 1] / sv[k]), k))
    gaps.sort(reverse=True)
    for gap, k in gaps[:5]:
        if gap < math.log(1.5):
            break
        low_idx = set(order[:k + 1])
        high_vals = [vs[i] for i in range(n) if i not in low_idx]
        low_max = sv[k]
        if low_max > 0.4 * median(high_vals):
            continue
        low_times = [ts[i] for i in low_idx]
        high_times = [ts[i] for i in range(n) if i not in low_idx]
        interleaved = (
            min(high_times) < min(low_times)
            and max(high_times) > max(low_times)
        )
        if low_max > 0.35 and not interleaved:
            continue
        for i in low_idx:
            active[i] = False
        return active
    return active


def find_glitches(ts, ys):
    """Indices of isolated glitches: far from both neighbours, while
    the neighbours agree with each other. Endpoints checked against
    their two nearest neighbours."""
    n = len(ys)
    bad = set()
    if n < 3:
        return bad
    for i in range(1, n - 1):
        d_prev = abs(ys[i] - ys[i - 1])
        d_next = abs(ys[i] - ys[i + 1])
        d_nb = abs(ys[i - 1] - ys[i + 1])
        if d_prev > 0.7 and d_next > 0.7 and d_nb < 0.45:
            bad.add(i)
    if abs(ys[0] - ys[1]) > 0.9 and abs(ys[1] - ys[2]) < 0.45:
        bad.add(0)
    if abs(ys[-1] - ys[-2]) > 0.9 and abs(ys[-2] - ys[-3]) < 0.45:
        bad.add(n - 1)
    return bad


def first_sustained_crossing(ts, ys, start, limit, thr, persist_to=None):
    """Earliest index i in [start, limit) whose next readings stay
    above thr: the median of the next 5 readings within 7 days (at
    least 3 of them) and of the next 10 within 14 days (at least 5)
    both clear it. The time windows matter: without them a trigger
    just before a sampling gap borrows the post-gap readings and
    fires days early. When persist_to is given, the median of the
    readings from i up to persist_to must also clear thr, so a brief
    transient that decays long before the detected change cannot
    trigger it. Returns None when nothing qualifies."""
    n = len(ys)
    end = min(limit, n)
    for i in range(start, end):
        win5 = [ys[k] for k in range(i, min(n, i + 8))
                if ts[k] - ts[i] <= 7.0][:5]
        if len(win5) < 3 or median(win5) <= thr:
            continue
        win10 = [ys[k] for k in range(i, min(n, i + 15))
                 if ts[k] - ts[i] <= 14.0][:10]
        if len(win10) < 5 or median(win10) <= thr:
            continue
        if persist_to is not None and persist_to > i:
            if median(ys[i:persist_to]) <= thr:
                continue
        return i
    return None


def classify(ts, vs):
    """ts, vs: raw input arrays. Returns (label, onset_time)."""
    n = len(ts)
    t_raw = list(ts)
    if n == 0:
        return "insufficient_data", None
    # Keep only finite, positive readings, in time order.
    pairs = sorted(
        (t, v) for t, v in zip(ts, vs)
        if isinstance(t, (int, float)) and isinstance(v, (int, float))
        and math.isfinite(t) and math.isfinite(v) and v > 0.0
    )
    if not pairs:
        return "insufficient_data", None
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    n = len(ts)

    active = split_floor(ts, vs)
    at = [ts[i] for i in range(n) if active[i]]
    av = [vs[i] for i in range(n) if active[i]]
    # Rule A: fewer than 15 active readings (glitches count).
    if len(at) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitch timestamps count).
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    ay = [math.log(v) for v in av]
    glitch = find_glitches(at, ay)
    ct = [at[i] for i in range(len(at)) if i not in glitch]
    cy = [ay[i] for i in range(len(at)) if i not in glitch]
    if len(ct) < 15:
        return "insufficient_data", None
    sigma = mad_sigma(cy)
    total_span = ct[-1] - ct[0]

    # ---- Spike first: a localised peak that later recovers. A
    # median-based scan can miss a spike whose long recovered tail
    # drags the post-change median back to the baseline. ------------
    spike = detect_spike(ct, cy, sigma)
    if spike is not None:
        label, onset = spike
        onset = min(max(onset, t_raw[0]), t_raw[-1])
        return label, onset

    # ---- Block scan for the dominant level shift -------------------
    npts = len(ct)
    block = max(5, npts // 90)
    nb = (npts + block - 1) // block
    block_med = []
    block_n = []
    block_t0 = []
    block_t1 = []
    for b in range(nb):
        seg = cy[b * block:(b + 1) * block]
        block_med.append(median(seg))
        block_n.append(len(seg))
        block_t0.append(ct[b * block])
        block_t1.append(ct[min(npts, (b + 1) * block) - 1])

    best = None  # (score, boundary_block, pre_med, post_med)
    for b in range(1, nb):
        n_pre = sum(block_n[:b])
        n_post = sum(block_n[b:])
        if n_pre < 6 or n_post < 7:
            continue
        pre_span = block_t1[b - 1] - block_t0[0]
        post_span = block_t1[-1] - block_t0[b]
        if pre_span < 10.0 or post_span < 14.0:
            continue
        pre_med = median(block_med[:b])
        post_med = median(block_med[b:])
        diff = post_med - pre_med
        if abs(diff) < 0.16:
            continue
        se = sigma * math.sqrt(3.0 / n_pre + 3.0 / n_post)
        score = abs(diff) / se if se > 0 else 0.0
        if score >= 4.5 and (best is None or score > best[0]):
            best = (score, b, pre_med, post_med)

    onset_idx = None
    pre_level = None
    if best is not None:
        _, b, pre_med, post_med = best
        # Pre-level from the median of the pre-cut block medians: a
        # plain median over the pre-cut points is biased by a transient
        # cluster or by risen readings when the cut sits mid-rise.
        cut = b * block
        pre_level = median(block_med[:b])
        sigma_pre = mad_sigma(cy[:cut]) if cut >= 6 else sigma
        thr = pre_level + max(0.12, 1.8 * sigma_pre)
        trig = first_sustained_crossing(ct, cy, 0, cut + block, thr,
                                        persist_to=cut + block)
        if trig is not None and trig > 0:
            onset_idx = trig
        else:
            # Fall back to the split boundary itself.
            onset_idx = min(cut, npts - 1)
            if onset_idx <= 0:
                onset_idx = None

    if onset_idx is not None:
        label, onset = classify_change(ct, cy, onset_idx, pre_level, sigma)
        if label is not None:
            onset = min(max(onset, t_raw[0]), t_raw[-1])
            return label, onset

    # ---- Rule C: a departure confined to the very end --------------
    if rule_c(ct, cy, sigma):
        return "insufficient_data", None

    # ---- Fallback: a slow, whole-series linear rise ----------------
    slope, se = ols_slope(ct, cy)
    if slope > 0 and slope * total_span > 0.5 and slope > 3.0 * se:
        m0 = median(cy)
        thr = m0 + max(0.12, 1.8 * sigma)
        trig = first_sustained_crossing(ct, cy, 0, npts, thr)
        if trig is not None and trig > 0:
            onset = (ct[trig - 1] + ct[trig]) / 2.0
            onset = min(max(onset, t_raw[0]), t_raw[-1])
            return "sustained_rise", onset

    return "no_change", None


def refine_onset(ct, cy, trigger_t, fit_end_t, lo_days=60.0):
    """Refine a change onset by a piecewise fit: flat at level L
    before t0, then a power law L + c*(t - t0)**p after it, with L
    fitted, not assumed. Grid-searches t0 (1-day steps) and p over
    the shapes the brief names -- linear, accelerating, decelerating
    -- and returns the argmin t0. Fixing L from the data biases the
    answer whenever the baseline drifts or the early window holds a
    transient; fitting L avoids both. Points are subsampled to
    <= 400 so the search stays fast at 30 000 readings."""
    pts = [(t, y) for t, y in zip(ct, cy)
           if trigger_t - lo_days <= t <= fit_end_t]
    if len(pts) < 8:
        return None
    stride = max(1, len(pts) // 400)
    pts = pts[::stride]
    best = None
    t0 = trigger_t - lo_days
    while t0 <= trigger_t + 20.0:
        for p in (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
            xs = []
            ys = []
            for ti, yi in pts:
                xs.append(0.0 if ti < t0 else (ti - t0) ** p)
                ys.append(yi)
            n = len(xs)
            sx = sum(xs)
            sxx = sum(x * x for x in xs)
            sy = sum(ys)
            sxy = sum(x * y for x, y in zip(xs, ys))
            det = n * sxx - sx * sx
            if abs(det) < 1e-12:
                continue
            intercept = (sy * sxx - sx * sxy) / det
            c = (n * sxy - sx * sy) / det
            if c < 0:
                continue
            sse = sum((yi - (intercept + c * x)) ** 2
                      for x, yi in zip(xs, ys))
            if best is None or sse < best[0]:
                best = (sse, t0)
        t0 += 1.0
    return None if best is None else best[1]


def detect_spike(ct, cy, sigma):
    """A genuine spike: the smoothed series peaks well above the
    overall median, the elevation lasts several days with several
    readings, and the readings after it return close to the level
    before it. A step's overshoot fails the recovery test, a rise
    fails it because its peak sits at the end, and a brief restart
    transient fails the elevation-span test.
    Returns ("spike_recovery", onset) or None."""
    n = len(ct)
    if n < 20:
        return None
    sm = rolling_median(cy, 5)
    gmed = median(cy)
    peak = max(sm)
    if peak - gmed < 0.35:
        return None
    peak_i = sm.index(peak)
    # Contiguous elevated region around the peak.
    thr_hi = gmed + 0.35 * (peak - gmed)
    lo = peak_i
    while lo > 0 and sm[lo - 1] > thr_hi:
        lo -= 1
    hi = peak_i
    while hi < n - 1 and sm[hi + 1] > thr_hi:
        hi += 1
    if lo < 6:
        return None
    pre_vals = cy[:lo]
    if ct[lo - 1] - ct[0] < 10.0:
        return None
    pre_med = median(pre_vals)
    if peak - pre_med < 0.35:
        return None
    # Readings after the region must have returned near the pre level.
    if hi + 1 >= n:
        return None
    post_vals = cy[hi + 1:]
    post_med = median(post_vals)
    if abs(post_med - pre_med) > 0.30:
        return None
    # The post-onset group (onset to the end) must span >= 14 days
    # with >= 7 readings; checked once the onset is located.
    # Elevated phase: several readings over several days. Count the
    # raw readings above the half-height in the region and a week
    # either side of it: the smoothed region is narrow when sampling
    # is sparse, and the falling flank's elevated readings sit just
    # outside it. (Steps and rises are already excluded by the
    # recovery test above, so this cannot admit them.)
    half = pre_med + 0.5 * (peak - pre_med)
    elev_t = [ct[i] for i in range(n)
              if cy[i] >= half
              and ct[lo] - 7.0 <= ct[i] <= ct[hi] + 7.0]
    if len(elev_t) < 4 or elev_t[-1] - elev_t[0] < 2.0:
        return None
    sigma_pre = mad_sigma(pre_vals)
    thr = pre_med + max(0.12, 1.8 * sigma_pre)
    trig = first_sustained_crossing(ct, cy, 0, hi + 1, thr,
                                    persist_to=hi + 1)
    if trig is None or trig <= 0:
        return None
    if len(ct) - trig < 7 or ct[-1] - ct[trig] < 14.0:
        return None
    onset = (ct[trig - 1] + ct[trig]) / 2.0
    # Fit up to the raw maximum inside the elevated region: the
    # smoothed peak's index can sit at the region's edge when the
    # spike is narrow and the sampling sparse.
    peak_raw_i = max(range(lo, hi + 1), key=lambda i: cy[i])
    refined = refine_onset(ct, cy, ct[trig], ct[peak_raw_i], lo_days=15.0)
    if refined is not None:
        onset = refined
    return "spike_recovery", onset


def classify_change(ct, cy, j, pre_level, sigma):
    """Given onset index j (first post-onset clean point) and the
    pre-change level, decide the change kind. Returns
    (label, onset_time) or (None, None) when the departure is not a
    confirmed change (a brief transient, say)."""
    post_t = ct[j:]
    post_y = cy[j:]
    if len(post_y) < 7 or post_t[-1] - post_t[0] < 14.0:
        return None, None
    onset = (ct[j - 1] + ct[j]) / 2.0 if j > 0 else ct[j]
    post_span = post_t[-1] - post_t[0]

    # End level: median over the last quarter of the post span.
    late_cut = post_t[-1] - 0.25 * post_span
    late_vals = [y for t, y in zip(post_t, post_y) if t >= late_cut]
    end_level = median(late_vals) if late_vals else median(post_y)

    # Peak of the smoothed post series (magnitude), and the time of
    # the raw maximum (timing): the smoothed peak's index can sit at
    # the post segment's first point when a narrow spike's whole
    # elevation fits inside the first smoothing window, which would
    # make the refine fit baseline only.
    smooth = rolling_median(post_y, 5)
    peak = max(smooth)
    peak_i = smooth.index(peak)
    peak_t = post_t[post_y.index(max(post_y))]

    # Late slope: OLS over the last 35% of the post span.
    slope_cut = post_t[-1] - 0.35 * post_span
    st = [t for t in post_t if t >= slope_cut]
    sy = [y for t, y in zip(post_t, post_y) if t >= slope_cut]
    if len(st) < 5:
        st, sy = post_t, post_y
    slope, slope_se = ols_slope(st, sy)
    late_span = st[-1] - st[0] if len(st) > 1 else 0.0

    # Mid-post level: median over the 35-60% band of the post span,
    # for telling a rise that is slowing down from a step.
    mid_vals = [y for t, y in zip(post_t, post_y)
                if post_t[0] + 0.35 * post_span <= t
                <= post_t[0] + 0.60 * post_span]
    mid_level = median(mid_vals) if mid_vals else median(post_y)

    rise_end = end_level - pre_level
    rise_peak = peak - pre_level

    label = None
    # --- spike_recovery: a peak, then a real decline back toward the
    # pre-change level, with the elevation lasting several days. ---
    if rise_peak > 0.30 and (peak - end_level) > 0.25:
        if rise_end < 0.45 * rise_peak:
            # Level just after the peak vs the end level: must decline.
            # The window is short (a twentieth of the post span, at
            # least 3 days): a narrow spike recovers within days, so
            # a longer window fills with recovered readings and hides
            # the decline.
            after_cut = peak_t + max(3.0, 0.05 * post_span)
            after_vals = [y for t, y in zip(post_t, post_y)
                          if peak_t <= t <= after_cut]
            after_level = median(after_vals) if after_vals else peak
            n_after = sum(1 for t in post_t if t > peak_t)
            if (after_level - end_level) > 0.15 and n_after >= 4 \
                    and (post_t[-1] - peak_t) >= 5.0:
                # Elevated phase spans several days with several readings.
                half = pre_level + 0.5 * rise_peak
                elev = [t for t, y in zip(post_t, post_y) if y >= half]
                if len(elev) >= 4 and elev[-1] - elev[0] >= 2.5:
                    label = "spike_recovery"

    # --- sustained_rise: still climbing significantly at the end. ---
    # A slowing rise can have a late slope too small for the strict
    # significance cut while the end level is still clearly above the
    # mid-post level; that second shape also counts as a rise.
    if label is None and rise_end > 0.16 and slope > 0 \
            and slope * late_span > 0.05 \
            and ((slope > 2.5 * slope_se and
                  (end_level - mid_level) > 0.12) or
                 (slope > 1.0 * slope_se and
                  (end_level - mid_level) > 0.15)):
        label = "sustained_rise"

    # --- step_stable: a persistent higher plateau. ------------------
    if label is None and rise_end > 0.16:
        label = "step_stable"

    if label is None:
        # A detected shift that leaves the end level at the baseline is a
        # transient, not a confirmed change.
        return None, None

    # --- Refine the onset for the chosen shape. --------------------
    if label == "step_stable":
        thr_step = pre_level + max(0.12, 1.8 * sigma,
                                   0.25 * (end_level - pre_level))
        # The departure must persist to the end of the series: a brief
        # restart transient early on can otherwise clear the step
        # threshold on its first ten readings alone.
        trig2 = first_sustained_crossing(ct, cy, 0, len(ct), thr_step,
                                         persist_to=len(ct))
        if trig2 is not None and trig2 > 0:
            onset = (ct[trig2 - 1] + ct[trig2]) / 2.0
    elif label == "spike_recovery":
        # Narrow window: a spike's rise is fast, so a wide pre-window
        # lets the power-law fit wander in the flat baseline and place
        # the onset far too early.
        refined = refine_onset(ct, cy, ct[j], peak_t, lo_days=15.0)
        if refined is not None:
            onset = refined
    else:  # sustained_rise
        refined = refine_onset(ct, cy, ct[j], post_t[-1])
        if refined is not None:
            onset = refined

    # --- Re-validate the confirmed-change group at the refined onset.
    post2 = [t for t in ct if t >= onset]
    if len(post2) < 7 or post2[-1] - post2[0] < 14.0:
        return None, None
    return label, onset


def rule_c(ct, cy, sigma):
    """Rule C: a clear upward departure only at the very end, 2-5
    elevated active readings (glitches already excluded), with the
    last active time less than 7 days after the midpoint between the
    last pre-departure active time and the first elevated tail time.
    Returns True when C applies."""
    n = len(ct)
    if n < 17:
        return False
    # Baseline from the first 70% of the span.
    cut_t = ct[0] + 0.70 * (ct[-1] - ct[0])
    base_vals = [y for t, y in zip(ct, cy) if t <= cut_t]
    if len(base_vals) < 10:
        return False
    m0 = median(base_vals)
    thr = m0 + max(0.16, 2.0 * sigma)
    # Trailing run of elevated readings (consecutive from the end).
    k = 0
    i = n - 1
    while i >= 0 and cy[i] > thr:
        k += 1
        i -= 1
    if k < 2 or k > 5:
        return False
    tail = cy[n - k:]
    if median(tail) - m0 <= 0.20:
        return False
    first_tail_t = ct[n - k]
    last_pre_t = ct[n - k - 1] if n - k - 1 >= 0 else ct[0]
    mid = (last_pre_t + first_tail_t) / 2.0
    if ct[-1] - mid >= 7.0:
        return False
    # A return to an earlier high regime does not trigger C.
    early_vals = [y for t, y in zip(ct, cy)
                  if t <= ct[0] + 0.25 * (ct[-1] - ct[0])]
    if early_vals and abs(median(tail) - median(early_vals)) < 0.20:
        return False
    # Any earlier sustained window at the tail level also rules C out.
    win = 8
    for s in range(0, max(0, n - k - win + 1)):
        wmed = median(cy[s:s + win])
        if abs(median(tail) - wmed) < 0.20:
            return False
    return True


def run_case(data):
    ts = data.get("timestamps", [])
    vs = data.get("values", [])
    label, onset = classify(ts, vs)
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    ins = [nm for nm in names if nm.endswith(".in")]
    if not ins:
        # No case file: still write nothing and exit cleanly.
        return 0
    for nm in ins:
        stem = nm[:-3]
        with open(os.path.join(in_dir, nm), "r", encoding="utf-8") as f:
            data = json.load(f)
        ans = run_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
