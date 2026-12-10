#!/usr/bin/env python3
"""
Muroto DAS -- Study 1, manuscript Figure 7: re-draw the edge-measurement figure of one final
sub-array with publication labels.

Reads the caches, guide, corridor, side, kpad, clearance and fibre range from the header of the
FINAL picker CSV, runs pick_fundamental_v3_5_pub_v1.py with exactly these settings (the bootstrap
is seeded, so the picks are identical), and checks that the new measurement equals the final one.
Outputs (pubfig_ prefix, never used by other scripts):
  out/pubfig_fundamental_<tag>_<range>km_<stamp>.csv
  fig/pubfig_fundamental_<tag>_<range>km_<stamp>.png      (250 dpi)

usage (from study1_passive/code):
  python3 replot_pick_pub_v1.py --like $(ls -t ../out/fundamental_TARGET_d2d3_v35_w5_12.48-17.48km_*.csv | head -1)
  python3 replot_pick_pub_v1.py --like $(ls -t ../out/fundamental_DEEP_d2d3_v35_L5_28.20-33.20km_*.csv | head -1)
"""
import argparse
import csv
import os
import re
import subprocess
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))


def read(fn):
    rows = list(csv.DictReader(l for l in open(fn) if not l.startswith(("#", '"#'))))
    f = np.array([float(r["freq_hz"]) for r in rows])
    c = np.array([float(r["c_meas_ms"]) for r in rows])
    q = np.array([r["quotable_edge"] == "1" for r in rows])
    return f, c, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--like", required=True, help="final fundamental_*.csv of the sub-array")
    a = ap.parse_args()
    head = open(a.like).read(4000)
    m = re.search(r"# caches: ([^\n\"]+)", head)
    caches = [c.strip() for c in m.group(1).split(";")] if m else []
    mg = re.search(r"mode 0 of ([\d.]+)\(z\+5\)\^([\d.]+)", head)
    mw = re.search(r"corridor \+-([\d.]+)", head)
    ms = re.search(r"side (\w+)", head)
    mk = re.search(r"kpad (\d+)", head)
    mc = re.search(r"clear ([\d.]+)", head)
    mr = re.search(r"array ([\d.]+)-([\d.]+) km", head)
    if not (caches and mg and mw and ms and mk and mr):
        raise SystemExit("cannot read caches / guide / corridor / side / kpad / array from the header")
    tag = re.sub(r"^fundamental_|_[\d.]+-[\d.]+km_\d{8}_\d{4}.*$", "", os.path.basename(a.like))
    # the header gives the first/last channel to 2 decimals: recover the exact channel set
    sys.path.insert(0, CODE)
    from pick_fundamental_v3_5 import cache_list
    files = cache_list(caches)
    if not files:
        raise SystemExit("caches not found")
    tn = np.load(files[0])["trace_number"].astype(float) / 1000.0
    lo = [x for x in tn if f"{x:.2f}" == mr.group(1)]
    hi = [x for x in tn if f"{x:.2f}" == mr.group(2)]
    if not lo or not hi:
        raise SystemExit("cannot match the header fibre range to the cache channels")
    f0, c0, q0 = read(a.like)
    # up to two channels round to the same 2-decimal value: try the combinations until the
    # re-run reproduces the final measurement exactly; outputs of non-matching runs are removed
    for x0 in sorted(set(lo), reverse=True):
        for x1 in sorted(set(hi)):
            km0, km1 = x0 - 0.001, x1 + 0.001
            cmd = [sys.executable, os.path.join(CODE, "pick_fundamental_v3_5_pub_v1.py"),
                   "--caches"] + caches + \
                  ["--km0", f"{km0:.4f}", "--km1", f"{km1:.4f}", "--guide", mg.group(1), mg.group(2),
                   "--width", mw.group(1), "--side", ms.group(1), "--kpad", mk.group(1), "--tag", tag]
            if mc:
                cmd += ["--clear", mc.group(1)]
            print(f"\nrun: channels {x0:.3f}-{x1:.3f} km, guide {mg.group(1)} {mg.group(2)}, corridor "
                  f"+-{mw.group(1)}, side {ms.group(1)}, kpad {mk.group(1)}, clear {mc.group(1) if mc else 'default'}",
                  flush=True)
            p = subprocess.run(cmd, capture_output=True, text=True)
            log = p.stdout.replace("\r", "\n")
            if p.returncode != 0:
                print(p.stderr[-2000:]); raise SystemExit("picker failed")
            wc = re.search(r"wrote (\S+pubfig_fundamental\S+\.csv)", log)
            wf = re.search(r"wrote (\S+pubfig_fundamental\S+\.png)", log)
            if not (wc and wf):
                raise SystemExit("no pubfig output written")
            f1, c1, q1 = read(wc.group(1))
            same = (len(f0) == len(f1)) and np.array_equal(q0, q1) and \
                np.allclose(np.where(q0, c0, 0), np.where(q1, c1, 0), atol=0.15)
            if same:
                print(f"IDENTICAL to {os.path.basename(a.like)} (same accepted bins and values)")
                print(f"wrote {wc.group(1)}\nwrote {wf.group(1)}")
                return
            print("  not identical -- trying the next channel range")
            for fn in (wc.group(1), wf.group(1)):
                os.remove(fn)
    raise SystemExit("no channel range reproduced the final measurement: do not use; send the output")


if __name__ == "__main__":
    main()
