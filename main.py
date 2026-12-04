"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<id>.in and writes {"label": ..., "onset_time": ...} to
MAKEFUN_OUTPUT_DIR/<id>.out. Standard library only.

Pipeline:
  1. Inactive/floor exclusion: the largest multiplicative gap in the sorted
     values (>= 3x, low set <= 75% of n) marks readings below it as inactive.
  2. Rule A (< 15 active readings) or Rule B (active span < 14 days) ->
     insufficient_data, regardless of shape.
  3. Spike: the reading group around the series maximum (>= max/2), needing
     >= 2 readings, >= 1 day, <= 25% of the series, and a later return toward
     the pre-elevation level -> spike_recovery at the group's first reading.
  4. Sustained shift: earliest time-split with gate (pre >= 6 readings and
     >= 10 days, post >= 7 and >= 14 days), post median >= 1.2x pre median and
     >= 80% of post readings >= 1.2x pre median. Onset = first post reading
     >= k x pre median (k = 1.3 for large shifts, 1.2 otherwise) whose tail
     stays >= 1.1x for >= 70%. Rise vs step: tercile medians over the
     post-onset window.
  5. Rule C (end-only departure, 2-5 elevated readings, < 7 days from the
     pre-departure group) or an unconfirmed clear departure ->
     insufficient_data; else no_change.
"""

import json
import os
import sys


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def floor_threshold(values):
    s = sorted(values)
    n = len(s)
    best_r = 0.0
    best_i = -1
    for i in range(n - 1):
        a = s[i]
        if a <= 0.0:
            continue
        r = s[i + 1] / a
        if r > best_r:
            best_r = r
            best_i = i
    if best_i >= 0 and best_r >= 3.0 and (best_i + 1) * 4 <= n * 3:
        return s[best_i]
    return 0.0


def gate_ok(pre, post):
    if len(pre) < 6 or len(post) < 7:
        return False
    pts = [t for (t, _) in pre]
    qts = [t for (t, _) in post]
    return pts[-1] - pts[0] >= 10.0 and qts[-1] - qts[0] >= 14.0


def shift_ok(pre, post):
    """Clear sustained departure: median ratio and persistence both required."""
    if not gate_ok(pre, post):
        return False
    pm = median([v for (_, v) in pre])
    qm = median([v for (_, v) in post])
    if pm <= 0.0 or qm < 1.2 * pm:
        return False
    thr = 1.2 * pm
    n = len(post)
    above = sum(1 for (_, v) in post if v >= thr)
    return above * 5 >= n * 4  # >= 80%


def find_departure(post, pre_level, k):
    """First post reading >= k*pre_level whose tail keeps >= 1.1*pre_level (>=70%)."""
    thr = k * pre_level
    keep = 1.1 * pre_level
    n = len(post)
    for j in range(n):
        if post[j][1] < thr:
            continue
        tail = post[j:]
        above = sum(1 for (_, v) in tail if v >= keep)
        if above * 10 >= 7 * len(tail):
            return j
    return -1


def terciles_rising(post_onset):
    """True if the post-onset window is still rising at its end."""
    if len(post_onset) < 6:
        return False
    t0 = post_onset[0][0]
    span = post_onset[-1][0] - t0
    if span <= 0.0:
        return False
    mid1 = t0 + span / 3.0
    mid2 = t0 + 2.0 * span / 3.0
    first = [v for (t, v) in post_onset if t <= mid1]
    second = [v for (t, v) in post_onset if mid1 < t <= mid2]
    third = [v for (t, v) in post_onset if t > mid2]
    if not first or not second or not third:
        h = len(post_onset) // 2
        return median([v for (_, v) in post_onset[h:]]) > 1.1 * median([v for (_, v) in post_onset[:h]])
    m1 = median(first)
    m2 = median(second)
    m3 = median(third)
    return m3 >= m2 and m3 >= 1.15 * m1


def scan_for_shift(act):
    """Earliest confirmed sustained departure -> (kind, onset_time), else None."""
    n = len(act)
    if n < 13:
        return None
    if n <= 300:
        return scan_exact(act)
    return scan_blocks(act)


def scan_exact(act):
    n = len(act)
    if n < 13:
        return None
    for i in range(6, n - 6):
        pre = act[:i]
        post = act[i:]
        if not shift_ok(pre, post):
            continue
        pm = median([v for (_, v) in pre])
        qm = median([v for (_, v) in post])
        k = 1.3 if qm >= 2.0 * pm else 1.2
        j = find_departure(post, pm, k)
        if j < 0:
            continue
        rising = terciles_rising(post[j:])
        kind = "sustained_rise" if rising else "step_stable"
        return (kind, act[i + j][0])
    return None


def scan_blocks(act):
    """Large-n path: block-median boundaries, then limited exact verify."""
    n = len(act)
    bs = max(2, n // 256)
    blocks = []
    for a in range(0, n, bs):
        vals = [v for (_, v) in act[a:a + bs]]
        if vals:
            blocks.append(median(vals))
    cands = []
    for b in range(1, len(blocks)):
        pre = median(blocks[:b])
        post = median(blocks[b:])
        if pre > 0.0 and post >= 1.2 * pre:
            cands.append(b)
            if len(cands) >= 8:
                break
    for b in cands[:4]:
        for d in (-2, -1, 0, 1, 2):
            i = b * bs + d
            if 6 <= i <= n - 7:
                pre = act[:i]
                post = act[i:]
                if not shift_ok(pre, post):
                    continue
                pm = median([v for (_, v) in pre])
                qm = median([v for (_, v) in post])
                k = 1.3 if qm >= 2.0 * pm else 1.2
                j = find_departure(post, pm, k)
                if j < 0:
                    continue
                rising = terciles_rising(post[j:])
                kind = "sustained_rise" if rising else "step_stable"
                return (kind, act[i + j][0])
    return None


def weak_departure(act):
    """Any split with a real median ratio lift (ambiguous-departure bucket)."""
    n = len(act)
    if n < 15 or n > 300:
        return False
    for i in range(6, n - 2):
        pre = act[:i]
        post = act[i:]
        pm = median([v for (_, v) in pre])
        qm = median([v for (_, v) in post])
        if pm > 0.0 and qm >= 1.2 * pm:
            return True
    return False


def spike_group(act):
    """Readings around the series max (>= max/2) if they form a bounded group."""
    if len(act) < 6:
        return None
    mx = max(v for (_, v) in act)
    if mx <= 0.0:
        return None
    half = mx / 2.0
    grp = [k for k, (t, v) in enumerate(act) if v >= half]
    if len(grp) < 2 or len(grp) * 4 > len(act):
        return None
    first = grp[0]
    last = grp[-1]
    span = act[last][0] - act[first][0]
    if span < 1.0 or (last - first + 1) < 2:
        return None
    return first


def classify(ts, vs):
    n = len(ts)
    if n < 4 or len(vs) != n:
        return ("insufficient_data", None)

    thr = floor_threshold(vs)
    act = [(t, v) for t, v in zip(ts, vs) if v > thr] if thr > 0.0 else list(zip(ts, vs))

    # Rule A / Rule B
    if len(act) < 15:
        return ("insufficient_data", None)
    if act[-1][0] - act[0][0] < 14.0:
        return ("insufficient_data", None)

    # Spike: elevation around the max that recovers toward the earlier level.
    first_e = spike_group(act)
    if first_e is not None and first_e >= 2:
        pre_e = [v for (_, v) in act[:first_e]]
        l_pre = median(pre_e)
        post_e = act[first_e:]
        if any(v <= 1.6 * l_pre for (_, v) in post_e[1:]):
            return ("spike_recovery", act[first_e][0])

    # Sustained shift
    result = scan_for_shift(act)
    if result is not None:
        return result

    # Rule C: clear upward departure only at the very end, 2-5 elevated readings.
    c = rule_c(act)
    if c is not None:
        return c

    # Unconfirmed clear departure -> insufficient_data; else no_change.
    if weak_departure(act):
        return ("insufficient_data", None)
    return ("no_change", None)


def rule_c(act):
    """End-only departure: 2-5 elevated readings, tight < 7d midpoint gap."""
    n = len(act)
    if n < 15:
        return None
    # baseline = readings before the last 8; elevated tail = last readings clearly above
    base = [v for (_, v) in act[:-8]]
    if len(base) < 10:
        return None
    base_med = median(base)
    if base_med <= 0.0:
        return None
    thr = 1.5 * base_med
    # candidate elevated run = trailing run of readings >= thr
    run = 0
    for k in range(n - 1, -1, -1):
        if act[k][1] >= thr:
            run += 1
        else:
            break
    if run < 2 or run > 5:
        return None
    first_el = act[n - run][0]
    last_act = act[-1][0]
    # last pre-departure active timestamp = reading before the run
    last_pre = act[n - run - 1][0]
    mid = (last_pre + first_el) / 2.0
    if last_act - mid < 7.0:
        return ("insufficient_data", None)
    return None


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_path = None
    stem = None
    try:
        entries = os.listdir(indir)
    except OSError:
        entries = []
    for name in sorted(entries):
        if name.endswith(".in"):
            in_path = os.path.join(indir, name)
            stem = name[:-3]
            break
    if in_path is None:
        sys.stderr.write("no .in file\n")
        sys.exit(1)
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.readline())
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    out = {"label": label, "onset_time": onset}
    with open(os.path.join(outdir, stem + ".out"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
