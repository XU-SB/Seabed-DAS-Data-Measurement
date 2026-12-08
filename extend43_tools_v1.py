#!/usr/bin/env python3
"""
Muroto DAS -- Study 1: helper for the test extension of DEEP from 34.80 to 43.10 km
(run_task1_extend43_v1.sh).  The final model (vs_model_v15_passive_ms1_10.48-34.80km_*) is
NOT changed; everything written here carries "ext43" in its name.

Sub-commands (run from study1_passive/code):
  caches   check that the DEEP f-k caches named in the reference picker CSV reach 43.10 km
           python3 extend43_tools_v1.py caches --like ../out/fundamental_DEEP_d2d3_v35_18.20-26.50km_<stamp>.csv
  table    Table-3-style summary of the new sub-arrays (kernel range, ridge/edge, chi2/dof,
           class, Vs at 25-300 m) from their vs_profile_v5 CSVs
           python3 extend43_tools_v1.py table
  compare  extended model vs final model: ratio on the common part (10.48-34.80 km) and
           Vs / depth of constraint along the whole line
           python3 extend43_tools_v1.py compare
Outputs: out/ext43_table_v1_<stamp>.csv, out/ext43_compare_v1_<stamp>.csv,
         fig/ext43_compare_v1_10.48-43.10km_<stamp>.png  (no PDF)
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from muroto_paths import P  # noqa: E402

P.use("study1")
import datetime as dt  # noqa: E402
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M")
FINAL_MODEL = "vs_model_v15_passive_ms1_10.48-34.80km_*.csv"
EXT_MODEL = "vs_model_v15_passive_ms1_ext43_*.csv"
ZQ = (25, 50, 100, 150, 200, 300, 400)


def fresh(path):
    base, ext = os.path.splitext(path)
    k, out = 1, path
    while os.path.exists(out):
        out = f"{base}_{k}{ext}"; k += 1
    return out


def newest(pattern, exclude=None):
    c = [f for f in glob.glob(P.out(pattern)) if not (exclude and exclude in os.path.basename(f))]
    c = [f for f in c if "_clean_" not in os.path.basename(f)]
    return sorted(c, key=os.path.getmtime)[-1] if c else None


# ------------------------------------------------------------------ caches
def cmd_caches(a):
    from pick_fundamental_v3_5 import cache_list
    head = open(a.like).read(4000)
    m = re.search(r"# caches: ([^\n\"]+)", head)
    if not m:
        raise SystemExit("no '# caches:' line in the header of --like")
    files = cache_list([c.strip() for c in m.group(1).split(";")])
    if not files:
        raise SystemExit("no cache file found")
    lo, hi = [], []
    for fn in files:
        tn = np.load(fn)["trace_number"].astype(float) / 1000.0
        lo.append(tn[0]); hi.append(tn[-1])
        print(f"{os.path.basename(fn)}: fibre {tn[0]:.3f}-{tn[-1]:.3f} km")
    if max(lo) > a.km0 + 0.02 or min(hi) < a.km1 - 0.02:
        print(f"CACHES DO NOT COVER {a.km0:.2f}-{a.km1:.2f} km (common range "
              f"{max(lo):.3f}-{min(hi):.3f} km): new caches would be needed -- STOP")
        sys.exit(1)
    print(f"OK: all {len(files)} caches cover {a.km0:.2f}-{a.km1:.2f} km")


# ------------------------------------------------------------------ table
def read_profile(fn):
    head = "".join(l for l in open(fn) if l.startswith(("#", '"#')))
    g = lambda pat: re.search(pat, head)
    m = g(r"chi2/dof \(beta mid\) ([\d.]+)"); chi = float(m.group(1)) if m else np.nan
    m = g(r"kernel range (\d+)-(\d+) m"); kr = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    m = g(r"ridge/edge_c ([\d.na]+) \((\w+) synthetic range\)")
    ratio, cal = (m.group(1), m.group(2)) if m else ("nan", "unknown")
    rows = list(csv.DictReader(l for l in open(fn) if not l.startswith(("#", '"#'))))
    z = np.array([float(r["depth_below_seafloor_m"]) for r in rows])
    v = np.array([float(r["vs_median_ms"]) for r in rows])
    return chi, kr, ratio, cal, z, v


def klass(cal, chi):
    calibrated = cal.lower() in ("within", "inside", "in")
    return ("A" if chi <= 3 else "B") if calibrated else ("C" if chi <= 3 else "D")


def cmd_table(a):
    files = [f for f in glob.glob(P.out("vs_profile_v5_*ext43*.csv"))]
    if not files:
        raise SystemExit("no vs_profile_v5_*ext43* file in out/")
    best = {}
    for f in sorted(files, key=os.path.getmtime):          # newest per sub-array wins
        m = re.search(r"_L(\d+(?:\.\d+)?)_([\d.]+-[\d.]+)km_", os.path.basename(f))
        if m:
            best[(float(m.group(1)), m.group(2))] = f
    fc = fresh(P.out(f"ext43_table_v1_{STAMP}.csv"))
    with open(fc, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subarray_km", "L_km", "kernel_range_m", "ridge_edge", "calibration",
                    "chi2dof", "class"] + [f"vs_{z}m" for z in ZQ] + ["source"])
        print(f"{'sub-array':13s} {'L':>4s} {'kernel':>8s} {'r/e':>6s} {'chi2/nu':>7s} cls  "
              + " ".join(f"{z:>5d}" for z in ZQ))
        for (L, rng), f in sorted(best.items()):
            chi, kr, ratio, cal, z, v = read_profile(f)
            c = klass(cal, chi)
            vs = [float(np.interp(q, z, v)) if q <= kr[1] else np.nan for q in ZQ]
            w.writerow([rng, f"{L:g}", f"{kr[0]}-{kr[1]}", ratio, cal, f"{chi:.2f}", c]
                       + [f"{x:.0f}" if np.isfinite(x) else "" for x in vs] + [os.path.basename(f)])
            print(f"{rng:13s} {L:4g} {kr[0]:3d}-{kr[1]:<4d} {ratio:>6s} {chi:7.2f}  {c}   "
                  + " ".join(f"{x:5.0f}" if np.isfinite(x) else "    -" for x in vs))
    print(f"\n(class from ridge/edge calibration flag and chi2/dof <= 3; '{cal}' is the flag text)")
    print(f"wrote {fc}")


# ------------------------------------------------------------------ compare
def load_model(fn):
    d = {}
    for r in csv.DictReader(l for l in open(fn) if not l.startswith(("#", '"#'))):
        if r["medium"] != "sediment":
            continue
        d[(round(float(r["fibre_km"]), 3), int(float(r["depth_bsf_m"])))] = (
            float(r["vs_median_ms"]), r["within_kernel_range"] == "1")
    return d


def cmd_compare(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ff = a.final or newest(FINAL_MODEL, exclude="ext43")
    fe = a.ext or newest(EXT_MODEL)
    if not ff or not fe:
        raise SystemExit(f"missing model CSV: final {ff}, extended {fe}")
    print(f"final:    {os.path.basename(ff)}\nextended: {os.path.basename(fe)}")
    F, E = load_model(ff), load_model(fe)
    xs_e = sorted({k[0] for k in E}); xs_f = sorted({k[0] for k in F})

    # ratio on the common part, cells within the kernel range in both
    segs = [(10.4, 18.05), (18.15, 28.0), (28.0, 30.0), (30.0, 32.0), (32.0, 34.81)]
    fc = fresh(P.out(f"ext43_compare_v1_{STAMP}.csv"))
    with open(fc, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "x0_km", "x1_km", "n_cells", "median_ratio_ext_over_final",
                    "max_abs_change_pct"])
        print("\nextended / final Vs on the common part (cells within the kernel range in both):")
        for x0, x1 in segs:
            r = np.array([E[k][0] / F[k][0] for k in F if k in E and x0 <= k[0] < x1
                          and F[k][1] and E[k][1]])
            if r.size:
                print(f"  {x0:5.2f}-{x1:5.2f} km: N {r.size:6d}  median {np.median(r):.4f}  "
                      f"max |change| {100 * np.max(np.abs(r - 1)):.2f} %")
                w.writerow(["common", x0, x1, r.size, f"{np.median(r):.4f}",
                            f"{100 * np.max(np.abs(r - 1)):.2f}"])
        # depth of constraint and Vs along the line
        def along(M, xs, z):
            return np.array([M[(x, z)][0] if (x, z) in M and M[(x, z)][1] else np.nan for x in xs])

        def zbot(M, xs):
            return np.array([max([k[1] for k in M if k[0] == x and M[k][1]] or [np.nan]) for x in xs])
        zb_e, zb_f = zbot(E, xs_e), zbot(F, xs_f)
        new = np.array(xs_e) > 34.81
        print(f"\nnew part 34.80-{max(xs_e):.2f} km: constrained to {np.nanmin(zb_e[new]):.0f}-"
              f"{np.nanmax(zb_e[new]):.0f} m below the seafloor (median {np.nanmedian(zb_e[new]):.0f} m)")
        for z in (50, 100, 200, 300):
            v = along(E, xs_e, z)[new]
            if np.isfinite(v).any():
                print(f"  Vs at {z:3d} m: {np.nanmin(v):.0f}-{np.nanmax(v):.0f} m/s")
                w.writerow([f"new_vs_{z}m", 34.80, max(xs_e), int(np.isfinite(v).sum()),
                            f"{np.nanmin(v):.0f}-{np.nanmax(v):.0f} m/s", ""])
        w.writerow(["new_constrained_depth_m", 34.80, max(xs_e), int(new.sum()),
                    f"{np.nanmin(zb_e[new]):.0f}-{np.nanmax(zb_e[new]):.0f}", ""])

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for z, c in zip((50, 100, 200, 300), ("C0", "C1", "C2", "C3")):
        ax[0].plot(xs_e, along(E, xs_e, z), "-", color=c, lw=1.5, label=f"{z} m, extended")
        ax[0].plot(xs_f, along(F, xs_f, z), "--", color="k", lw=0.9,
                   label="final model" if z == 50 else None)
    ax[0].set_ylabel("Vs (m/s), within kernel range")
    ax[0].legend(fontsize=7, ncol=5, loc="upper left"); ax[0].grid(alpha=0.3)
    ax[1].plot(xs_e, zb_e, "-", color="C0", label="extended")
    ax[1].plot(xs_f, zb_f, "--", color="k", label="final")
    ax[1].invert_yaxis(); ax[1].set_ylabel("bottom of constrained depth (m bsf)")
    ax[1].set_xlabel("fibre distance (km)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    for a_ in ax:
        a_.axvspan(34.80, max(xs_e), color="0.9", zorder=0)
        a_.axvline(18.10, color="r", ls=":", lw=0.8)
    ax[0].set_title("Test extension of DEEP to 43.10 km (grey: new part); dashed: final model "
                    "10.48-34.80 km", fontsize=10)
    fig.tight_layout()
    fp = fresh(P.fig(f"ext43_compare_v1_{min(xs_e):.2f}-{max(xs_e):.2f}km_{STAMP}.png"))
    fig.savefig(fp, dpi=150)
    print(f"\nwrote {fc}\nwrote {fp}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("caches"); c.add_argument("--like", required=True)
    c.add_argument("--km0", type=float, default=29.20); c.add_argument("--km1", type=float, default=43.10)
    sp.add_parser("table")
    c = sp.add_parser("compare"); c.add_argument("--final", default=None); c.add_argument("--ext", default=None)
    a = ap.parse_args()
    {"caches": cmd_caches, "table": cmd_table, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
