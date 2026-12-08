#!/usr/bin/env python3
"""
Muroto DAS -- Study 1: gauge-clearance test on all 23 final sub-arrays.

Question: on DEEP 27.20-32.20 km the highest accepted bins (1.38-1.51 Hz) rise with frequency
just above the 2.0 c_g clearance, and removing them changes Vs at 25-50 m by 15-28 % while
100-150 m changes by < 3 %.  Does this happen elsewhere?

For each final sub-array this script re-runs the inversion of invert_vs_v5.py (same picker CSV,
band, kbins-min 8, z0 1-400 m, betas, seed 1) with the clearance raised from 2.0 to --clear
(default 2.3), and compares with the final profile (vs_profile_v5_*_fin1_* / *_long1_*).
No per-window figures.  Output:
  out/clearance_test_v1_c<clear>_<stamp>.csv   one row per sub-array and depth
  fig/clearance_test_v1_c<clear>_<stamp>.png   test / final Vs ratio against depth
The final model is NOT changed.

usage (from study1_passive/code):
  python3 clearance_test_v1.py --list                 # only lists the files it would use (seconds)
  nohup python3 clearance_test_v1.py > ../out/clearance_test_$(date +%Y%m%d_%H%M).log 2>&1 &
"""
import argparse
import csv
import glob
import os
import re
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import invert_vs_v5 as iv                    # noqa: E402  (sets P.use("study1"))
from invert_vs_v1 import kernel, fresh       # noqa: E402

import matplotlib                            # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt              # noqa: E402

TGT5 = ["10.48-15.47", "11.48-16.48", "12.48-17.48", "13.01-18.00"]
DEEP5 = ["18.20-23.20", "19.20-24.20", "20.20-25.20", "21.20-26.20", "22.20-27.20", "23.20-28.20",
         "24.20-29.20", "25.20-30.20", "26.20-31.20", "27.20-32.20", "28.20-33.20", "29.20-34.20",
         "29.80-34.80"]
DEEPL = ["18.20-28.20", "20.20-30.20", "22.20-32.20", "24.20-34.20", "24.80-34.80"]
ZQ = (25, 50, 100, 150, 200, 300)


def jobs():
    """(label, picker glob, final tag, band)"""
    J = [(r, f"fundamental_TARGET_*v35*_{r}km_*.csv", "fin1", (0.55, 1.05)) for r in TGT5]
    J += [(r, f"fundamental_DEEP_*v35_L5_{r}km_*.csv", "fin1", (0.55, 2.0)) for r in DEEP5]
    J += [("10.48-18.00", "fundamental_TARGET_d2d3_v35_L7*_10.48-18.00km_*.csv", "long1", (0.3, 1.05))]
    J += [(r, f"fundamental_DEEP_d2d3_v35_L10_{r}km_*.csv", "long1", (0.3, 2.0)) for r in DEEPL]
    return J


def newest(pattern):
    c = sorted(glob.glob(iv.P.out(pattern)), key=os.path.getmtime)
    return c[-1] if c else None


def final_profile(pick, rng, tag):
    stem = re.sub(r"_\d{8}_\d{4}.*$", "", os.path.basename(pick).replace("fundamental_", "", 1))
    return newest(f"vs_profile_v5_{stem}*_{tag}_{rng}km_*.csv")


def read_profile(fn):
    head = open(fn).readline()
    m = re.search(r"chi2/dof \(beta mid\) ([\d.]+)", head)
    k = re.search(r"kernel range (\d+)-(\d+) m", head)
    rows = list(csv.DictReader(l for l in open(fn) if not l.startswith(("#", '"#'))))
    z = np.array([float(r["depth_below_seafloor_m"]) for r in rows])
    v = np.array([float(r["vs_median_ms"]) for r in rows])
    return z, v, (float(m.group(1)) if m else np.nan), (float(k.group(2)) if k else np.nan)


def select(d, band, clear, kbins=8.0, df=0.02):
    f, ce = d["f"], d["ce"]
    L_m = (d["km"][1] - d["km"][0]) * 1000.0
    m = d["q"] & (f >= band[0]) & (f <= band[1]) & np.isfinite(ce)
    with np.errstate(invalid="ignore"):
        m &= ce > clear * d["glim"]
        m &= f * L_m / ce >= kbins
    sel = []
    for g in np.arange(band[0], band[1] + 1e-9, df):
        i = np.where(m)[0]
        j = i[np.argmin(np.abs(f[i] - g))] if i.size else None
        if j is not None and abs(f[j] - g) <= df / 2 and j not in sel:
            sel.append(j)
    sel = np.array(sorted(sel), dtype=int)
    so = np.maximum(0.5 * (d["p84"][sel] - d["p16"][sel]), 0.01 * ce[sel])
    return f[sel], ce[sel], so


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clear", type=float, default=2.3)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="sub-array ranges to run, e.g. 27.20-32.20")
    a = ap.parse_args()

    found = []
    for rng, pat, tag, band in jobs():
        if a.only and rng not in a.only:
            continue
        pk = newest(pat)
        pf = final_profile(pk, rng, tag) if pk else None
        print(f"{rng:12s} {tag:6s} picker: {os.path.basename(pk) if pk else 'MISSING'}  |  "
              f"final: {os.path.basename(pf) if pf else 'MISSING'}")
        found.append((rng, tag, band, pk, pf))
    if a.list:
        return
    if any(x[3] is None or x[4] is None for x in found):
        print("STOP: missing files above"); return

    s = SimpleNamespace(vw=1.48, nsamp=4000, nchain=6000, nstart=4, burn=1500, beta_cons=1.17,
                        A=[3.0, 300.0], b=[0.05, 1.0], z0=[1.0, 400.0], h=[20.0, 400.0], J=2.5)
    betas = [1.03, 1.05, 1.07, 1.17]
    zz = np.linspace(0.0, 500.0, 251)
    stamp = iv.STAMP
    fc = fresh(iv.P.out(f"clearance_test_v1_c{a.clear:g}_{stamp}.csv"))
    out = []
    with open(fc, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subarray_km", "scale", "n_final", "n_test", "fmax_final_hz", "fmax_test_hz",
                    "chi2dof_final", "chi2dof_test", "kernel_bottom_final_m", "kernel_bottom_test_m",
                    "depth_m", "vs_final_ms", "vs_test_ms", "ratio_test_over_final"])
        for rng, tag, band, pk, pf in found:
            d = iv.read_pick(pk)
            f0, _, _ = select(d, band, 2.0)
            fo, co, so = select(d, band, a.clear)
            zf, vf, chif, zkf = read_profile(pf)
            if len(fo) < 8:
                print(f"{rng}: only {len(fo)} points with clearance {a.clear} -- skipped")
                continue
            res = iv.run("pl", s, fo, co, so, d["water"], betas, zz, np.random.default_rng(1))
            med = res[1.05]["pc"][1]
            chit = res[1.05]["chi2"] / res[1.05]["dof"]
            mdl = iv.layered(res[1.05]["best"], d["water"] / 1000.0, s.vw)
            zb = np.concatenate([[0.0], np.cumsum(mdl[0][1:])])[:-1] * 1000.0
            reach = []
            for kk in kernel(mdl, np.array([fo[0], fo[len(fo) // 2], fo[-1]])):
                k = np.abs(kk[1:])[:len(zb)]
                reach.append(zb[np.searchsorted(np.cumsum(k) / k.sum(), 0.9)])
            zkt = max(reach)
            ratios = []
            for z in ZQ:
                vfz = float(np.interp(z, zf, vf)); vtz = float(np.interp(z, zz, med))
                ratios.append(vtz / vfz)
                w.writerow([rng, tag, len(f0), len(fo), f"{f0[-1]:.3f}", f"{fo[-1]:.3f}",
                            f"{chif:.2f}", f"{chit:.2f}", f"{zkf:.0f}", f"{zkt:.0f}", z,
                            f"{vfz:.0f}", f"{vtz:.0f}", f"{vtz / vfz:.3f}"])
            fh.flush()
            out.append((rng, tag, np.array(ratios), min(zkf, zkt)))
            print(f"\n=== {rng} ({tag}): points {len(f0)} -> {len(fo)}, fmax {f0[-1]:.2f} -> {fo[-1]:.2f} Hz, "
                  f"chi2/dof {chif:.2f} -> {chit:.2f}, kernel bottom {zkf:.0f} -> {zkt:.0f} m")
            print("    test/final Vs: " + "  ".join(f"{z} m {r:.3f}" for z, r in zip(ZQ, ratios)))

    print(f"\nwrote {fc}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    cm = plt.get_cmap("viridis")
    for rng, tag, r, zk in out:
        x0, x1 = map(float, rng.split("-")); xc = 0.5 * (x0 + x1)
        a_ = ax[0] if tag == "fin1" else ax[1]
        ok = np.array(ZQ) <= zk
        a_.plot(r[ok], np.array(ZQ)[ok], "o-", color=cm((xc - 12) / 22), ms=4, lw=1.2,
                label=f"{rng} km")
    for a_, t in zip(ax, ("(a) 5 km sub-arrays", "(b) long sub-arrays")):
        a_.axvspan(0.97, 1.03, color="0.88", zorder=0)
        a_.axvline(1.0, color="k", lw=0.8)
        a_.set_xlabel(f"Vs(clearance {a.clear:g}) / Vs(final, clearance 2.0)")
        a_.set_title(t); a_.grid(alpha=0.3)
        if any(not l_.get_label().startswith('_') for l_ in a_.get_lines()):
            a_.legend(fontsize=6.5, ncol=2)
    ax[0].set_ylabel("depth below seafloor (m)"); ax[0].set_ylim(320, 0)
    fig.suptitle(f"Clearance test: {a.clear:g} c_g vs 2.0 c_g (within the kernel range only; grey: +-3 %)")
    fig.tight_layout()
    fp = fresh(iv.P.fig(f"clearance_test_v1_c{a.clear:g}_{stamp}.png"))
    fig.savefig(fp, dpi=200)
    print(f"wrote {fp}")


if __name__ == "__main__":
    main()
