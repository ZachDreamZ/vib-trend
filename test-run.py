"""Test harness for the vibration bounty entry.

Usage: python test-run.py [KIT_DIR]

For each public example: copy <id>.in to a temp input dir, run main.py as a
subprocess with MAKEFUN_INPUT_DIR/MAKEFUN_OUTPUT_DIR set, compare the produced
.out against the reference (label exact; onset within 4 days of the bracketing
readings; onset inside the input range), and report wall ms.

Then generate a synthetic 30000-point series and time a full run (< 0.6 s).
"""

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "main.py")
DEFAULT_KIT = (
    r"C:\Users\Vendex\AppData\Local\Temp\opencode\.context\makefun"
    r"\u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-kit"
    r"\u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-kit"
)
TOL = 4.0
EPS = 1e-9
CHANGES = {"sustained_rise", "step_stable", "spike_recovery"}


def run_case_full(in_dir, stem, timeout=10.0):
    src = os.path.join(in_dir, stem + ".in")
    tmp_in = tempfile.mkdtemp(prefix="vib-in-")
    tmp_out = tempfile.mkdtemp(prefix="vib-out-")
    shutil.copy(src, os.path.join(tmp_in, stem + ".in"))
    env = dict(os.environ)
    env["MAKEFUN_INPUT_DIR"] = tmp_in
    env["MAKEFUN_OUTPUT_DIR"] = tmp_out
    t0 = time.perf_counter()
    try:
        r = subprocess.run([sys.executable, MAIN], env=env, capture_output=True, timeout=timeout)
        ms = (time.perf_counter() - t0) * 1000.0
        err = r.stderr.decode("utf-8", "replace")
        status = r.returncode
        out_file = os.path.join(tmp_out, stem + ".out")
        data = None
        if os.path.isfile(out_file):
            with open(out_file, "rb") as f:
                data = json.loads(f.read().decode("utf-8"))
    finally:
        shutil.rmtree(tmp_in, ignore_errors=True)
        shutil.rmtree(tmp_out, ignore_errors=True)
    return ms, status, err, data


def check_answer(data, ts, expected, stem):
    """Return None if ok else a reason string. Mirrors the pack checker."""
    if data is None:
        return "no output"
    if set(data.keys()) != {"label", "onset_time"}:
        return "keys != {label, onset_time}: %r" % (sorted(data.keys()),)
    label = data["label"]
    onset = data["onset_time"]
    if label not in ("sustained_rise", "step_stable", "spike_recovery", "no_change", "insufficient_data"):
        return "bad label %r" % (label,)
    if label in CHANGES:
        if not isinstance(onset, (int, float)) or isinstance(onset, bool):
            return "onset not a number"
        if onset < ts[0] - EPS or onset > ts[-1] + EPS:
            return "onset outside input range"
    else:
        if onset is not None:
            return "onset must be null for %s" % label
    if label != expected["label"]:
        return "label wrong: got %r want %r" % (label, expected["label"])
    want = expected["onset_time"]
    if want is None:
        return None
    lo = ts[0]
    hi = ts[-1]
    for t in ts:
        if t == want:
            lo = want
            hi = want
            break
        if t < want:
            lo = t
        else:
            hi = t
            break
    if onset < lo - TOL - EPS or onset > hi + TOL + EPS:
        return "onset %r outside [%r, %r]" % (onset, lo - TOL, hi + TOL)
    return None


def synthetic_30k():
    """30000 points: sustained rise with gaps, floor dips, noise. Hard-ish shape."""
    rnd = random.Random(12345)
    ts = []
    vs = []
    t = 0.0
    n = 0
    while n < 30000:
        # baseline rise: 2.0 -> ~200 over 3600 days, plus noise
        base = 2.0 * (1.0 + 99.0 * (t / 3650.0) ** 1.3)
        v = base * (1.0 + rnd.uniform(-0.08, 0.08))
        if rnd.random() < 0.02:
            v *= 0.05  # occasional floor dip
        ts.append(round(t, 4))
        vs.append(round(v, 6))
        n += 1
        t += rnd.uniform(0.05, 0.25)
        if rnd.random() < 0.005:
            t += rnd.uniform(2.0, 9.0)  # gaps
    # ensure strictly increasing and within 3650
    for i in range(1, len(ts)):
        if ts[i] <= ts[i - 1]:
            ts[i] = ts[i - 1] + 0.001
    if ts[-1] > 3650.0:
        # compress: keep first 30000 but rescale times
        scale = 3650.0 / ts[-1]
        ts = [x * scale for x in ts]
    return ts, vs


def robustness_cases():
    """Small hand-built series that must not crash and should label sensibly."""
    cases = []
    # all-inactive-ish flat low series (no contrast): just must not crash
    ts = [i * 2.0 for i in range(20)]
    vs = [0.05] * 20
    cases.append(("flat-low-20", ts, vs, None))
    # single-level noisy flat, 30 readings over 60 days -> no_change
    rnd = random.Random(7)
    ts = [i * 2.0 for i in range(30)]
    vs = [1.0 + rnd.uniform(-0.05, 0.05) for i in range(30)]
    cases.append(("noisy-flat", ts, vs, "no_change"))
    # monotonic rise 1 -> 5 over 60 days, 40 readings
    ts = [i * 1.5 for i in range(40)]
    vs = [1.0 + 4.0 * (i / 39.0) for i in range(40)]
    cases.append(("mono-rise", ts, vs, "sustained_rise"))
    # two-stage rise
    ts = [i * 1.5 for i in range(40)]
    vs = []
    for i in range(40):
        vs.append(1.0 + (1.5 if i >= 20 else 0.0) + 1.5 * (i / 39.0))
    cases.append(("two-stage", ts, vs, "sustained_rise"))
    # step with overshoot at day 30
    ts = [i * 2.0 for i in range(30)]
    vs = []
    for i in range(30):
        v = 1.0 if i < 15 else 2.0
        if i == 16:
            v = 3.0
        vs.append(v)
    cases.append(("step-overshoot", ts, vs, "step_stable"))
    # spike that recovers
    ts = [i * 2.0 for i in range(30)]
    vs = [1.0] * 30
    vs[15] = 4.0
    vs[16] = 5.0
    vs[17] = 4.5
    cases.append(("spike-recovers", ts, vs, "spike_recovery"))
    # heavy-tailed noise, flat
    ts = [i * 2.0 for i in range(40)]
    vs = []
    for i in range(40):
        v = 1.0
        if rnd.random() < 0.15:
            v *= rnd.choice([0.2, 3.0, 5.0])
        vs.append(v)
    cases.append(("heavy-tails", ts, vs, None))
    # weekly cycle
    ts = [i * 0.5 for i in range(60)]
    vs = [1.0 + 0.3 * abs(((i % 14) - 7) / 7.0) for i in range(60)]
    cases.append(("weekly-cycle", ts, vs, "no_change"))
    # rule C: clear departure only at the very end, 3 elevated readings, tight gap
    ts = [i * 2.0 for i in range(20)] + [40.0, 41.0, 42.0]
    vs = [1.0] * 20 + [1.8, 1.8, 1.8]
    cases.append(("rule-c-tail", ts, vs, "insufficient_data"))
    # ambiguous: exactly 6 post-onset readings
    ts = [i * 2.0 for i in range(26)]
    vs = [1.0] * 20 + [2.0] * 6
    cases.append(("ambiguous-six", ts, vs, "insufficient_data"))
    # ambiguous: elevated tail spanning 7-<14 days
    ts = [i * 2.0 for i in range(20)] + [42.0, 44.5, 47.0, 50.0]
    vs = [1.0] * 20 + [2.0, 2.0, 2.0, 2.0]
    cases.append(("ambiguous-span", ts, vs, "insufficient_data"))
    # restart transient: one high reading that decays back -> no_change
    ts = [i * 2.0 for i in range(51)]
    vs = [1.0] * 25 + [2.5] + [1.0] * 25
    cases.append(("restart-transient", ts, vs, "no_change"))
    # return to an earlier high regime -> not C; must not crash
    ts = [i * 2.0 for i in range(39)]
    vs = [2.0] * 10 + [1.0] * 25 + [2.0] * 4
    cases.append(("return-high", ts, vs, None))
    return cases


def main():
    kit = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_KIT
    ref_dir = os.path.join(kit, "examples", "reference")
    in_dir = os.path.join(kit, "examples", "input")
    manifest = json.load(open(os.path.join(ref_dir, "manifest.json"), encoding="utf-8"))
    fails = 0
    print("== public examples ==")
    for case in manifest["cases"]:
        stem = case["id"]
        cap = case["time_cap_ms"]
        with open(os.path.join(in_dir, stem + ".in"), "r", encoding="utf-8") as f:
            data_in = json.loads(f.readline())
        ts = data_in["timestamps"]
        with open(os.path.join(ref_dir, stem + ".out"), "r", encoding="utf-8") as f:
            expected = json.loads(f.readline())
        ms, status, err, data = run_case_full(in_dir, stem)
        why = check_answer(data, ts, expected, stem)
        ok = why is None and status == 0 and ms <= cap
        if not ok:
            fails += 1
        print(
            "%-7s %s  %7.1f ms (cap %d)  label=%s onset=%s%s"
            % (
                stem,
                "PASS" if ok else "FAIL",
                ms,
                cap,
                (data or {}).get("label"),
                (data or {}).get("onset_time"),
                ("  <- " + why) if why else ("" if status == 0 else "  exit=%d %s" % (status, err.strip())),
            )
        )
    print("== robustness ==")
    for name, ts, vs, want in robustness_cases():
        tmp_in = tempfile.mkdtemp(prefix="vib-in-")
        tmp_out = tempfile.mkdtemp(prefix="vib-out-")
        with open(os.path.join(tmp_in, "c.in"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"timestamps": ts, "values": vs}) + "\n")
        env = dict(os.environ)
        env["MAKEFUN_INPUT_DIR"] = tmp_in
        env["MAKEFUN_OUTPUT_DIR"] = tmp_out
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, MAIN], env=env, capture_output=True, timeout=10)
        ms = (time.perf_counter() - t0) * 1000.0
        data = None
        try:
            with open(os.path.join(tmp_out, "c.out"), "rb") as f:
                data = json.loads(f.read().decode("utf-8"))
        except OSError:
            pass
        shutil.rmtree(tmp_in, ignore_errors=True)
        shutil.rmtree(tmp_out, ignore_errors=True)
        got = data["label"] if data else "NO-OUTPUT"
        ok = r.returncode == 0 and data is not None and (want is None or got == want)
        if not ok:
            fails += 1
        print("%-16s %s  %7.1f ms  label=%s%s" % (name, "PASS" if ok else "FAIL", ms, got, "" if want is None else " (want %s)" % want))
    print("== synthetic 30000 ==")
    ts, vs = synthetic_30k()
    print("points:", len(ts), "t range: %.3f..%.3f" % (ts[0], ts[-1]))
    tmp_in = tempfile.mkdtemp(prefix="vib-in-")
    tmp_out = tempfile.mkdtemp(prefix="vib-out-")
    with open(os.path.join(tmp_in, "big.in"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"timestamps": ts, "values": vs}) + "\n")
    env = dict(os.environ)
    env["MAKEFUN_INPUT_DIR"] = tmp_in
    env["MAKEFUN_OUTPUT_DIR"] = tmp_out
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, MAIN], env=env, capture_output=True, timeout=10)
    ms = (time.perf_counter() - t0) * 1000.0
    data = None
    try:
        with open(os.path.join(tmp_out, "big.out"), "rb") as f:
            data = json.loads(f.read().decode("utf-8"))
    except OSError:
        pass
    shutil.rmtree(tmp_in, ignore_errors=True)
    shutil.rmtree(tmp_out, ignore_errors=True)
    ok = r.returncode == 0 and data is not None and ms < 600.0
    if not ok:
        fails += 1
    print("30k run: %s  %.1f ms  label=%s onset=%s%s" % ("PASS" if ok else "FAIL", ms, (data or {}).get("label"), (data or {}).get("onset_time"), r.stderr.decode("utf-8", "replace").strip()))
    print("== summary: %d failure(s) ==" % fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
