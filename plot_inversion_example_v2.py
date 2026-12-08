#!/usr/bin/env python3
"""
Muroto DAS -- Study 1 manuscript, Figure 7: representative 1-D inversion.  v2:
  - the automatic profile check uses only the final runs (tags fin1, long1), never fk1/runA/runB
  - grey points relabelled "picker bins not used" (they fail Eqs. 12-13 or the 0.02 Hz resampling)
  - prints Vs at 25/50/100/150/200/300 m for comparison between runs (e.g. a band-limit test)

Re-runs the final inversion of ONE sub-array with exactly the settings and random seed of
invert_vs_v5.py (same picker CSV, same band, clear-min, kbins-min, z0 prior, betas, seed 1),
so the profile is the one in the final model, and draws:
  (a) dispersion: c_edge_corr / beta (nominal mid and conservative) with sigma,
      predicted curves of the best models, rejected picker bins, the 2.0 c_g line
  (b) residuals (obs - fit) / sigma for beta mid, with chi2/dof
  (c) Vs(z): nominal median, nominal band (envelope of beta 1.03/1.05/1.07, 16-84 %),
      conservative median (beta 1.17); outside the kernel range shaded
  (d) normalised |K| for Vs at the lowest, middle and highest used frequency, z90 marked
Writes fig/vs_inversion_example_v1_<range>_<stamp>.png (+ .pdf) and a CSV with the data and
the predicted curves.  Never overwrites (fresh()).  Run from study1_passive/code.

usage (one sub-array per call):
  python3 plot_inversion_example_v2.py --csv <picker CSV> --fband 0.55 1.05
optional:
  --profile <vs_profile_v5 CSV of the final run>   prints the difference to the re-run
  --label "TARGET 12.48-17.48 km (5 km), class A"  panel title
"""
import argparse
import csv
import glob
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import invert_vs_v5 as iv          # noqa: E402  (sets P.use("study1"))
from invert_vs_v1 import mode0, kernel, fresh   # noqa: E402

import matplotlib                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402

G = 104.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="picker CSV (pick_fundamental_v3_5 output)")
    ap.add_argument("--fband", type=float, nargs=2, required=True)
    ap.add_argument("--clear-min", type=float, default=2.0)
    ap.add_argument("--kbins-min", type=float, default=8.0)
    ap.add_argument("--z0", type=float, nargs=2, default=[1.0, 400.0])
    ap.add_argument("--profile", default=None, help="final vs_profile_v5 CSV, for a check")
    ap.add_argument("--label", default=None)
    ap.add_argument("--zmax-plot", type=float, default=None)
    a = ap.parse_args()

    # same defaults as invert_vs_v5.py
    s = SimpleNamespace(fband=a.fband, clear_min=a.clear_min, kbins_min=a.kbins_min, df=0.02,
                        sig_floor=0.01, edge_bias=[1.03, 1.07], beta_cons=1.17, ratio_max=1.17,
                        vw=1.48, nsamp=4000, nchain=6000, nstart=4, burn=1500,
                        A=[3.0, 300.0], b=[0.05, 1.0], z0=a.z0, h=[20.0, 400.0], J=2.5,
                        zmax=500.0, seed=1)

    d = iv.read_pick(a.csv)
    water = d["water"]
    rng_km = f"{d['km'][0]:.2f}-{d['km'][1]:.2f}km"
    L_m = (d["km"][1] - d["km"][0]) * 1000.0
    f, ce = d["f"], d["ce"]
    m = d["q"] & (f >= s.fband[0]) & (f <= s.fband[1]) & np.isfinite(ce)
    with np.errstate(invalid="ignore"):
        m &= ce > s.clear_min * d["glim"]
        m &= f * L_m / ce >= s.kbins_min
    sel = []
    for g in np.arange(s.fband[0], s.fband[1] + 1e-9, s.df):
        i = np.where(m)[0]
        j = i[np.argmin(np.abs(f[i] - g))] if i.size else None
        if j is not None and abs(f[j] - g) <= s.df / 2 and j not in sel:
            sel.append(j)
    sel = np.array(sorted(sel))
    fo, co = f[sel], ce[sel]
    so = np.maximum(0.5 * (d["p84"][sel] - d["p16"][sel]), s.sig_floor * co)
    mi = m & d["inter"] & np.isfinite(d["ridge"])
    ratio = float(np.median(d["ridge"][mi] / ce[mi])) if mi.sum() >= 5 else np.nan
    print(f"{rng_km}: water {water:.0f} m, {len(fo)} points {fo[0]:.3f}-{fo[-1]:.3f} Hz, "
          f"ridge/edge {ratio:.3f}")

    betas = [s.edge_bias[0], 0.5 * sum(s.edge_bias), s.edge_bias[1], s.beta_cons]
    zz = np.linspace(0.0, s.zmax, 251)
    res = iv.run("pl", s, fo, co, so, water, betas, zz, np.random.default_rng(s.seed))
    bmid, bcons = betas[1], betas[3]
    lo = np.min([res[x]["pc"][0] for x in betas[:3]], axis=0)
    hi = np.max([res[x]["pc"][2] for x in betas[:3]], axis=0)
    med = res[bmid]["pc"][1]
    cons = res[bcons]["pc"][1]
    chi = res[bmid]["chi2"] / res[bmid]["dof"]

    # predicted curves of the best models on a fine grid
    ff = np.linspace(fo[0], fo[-1], 80)
    pm = mode0(iv.layered(res[bmid]["best"], water / 1000.0, s.vw), ff)
    pc = mode0(iv.layered(res[bcons]["best"], water / 1000.0, s.vw), ff)
    pr = mode0(iv.layered(res[bmid]["best"], water / 1000.0, s.vw), fo)
    rr = (co / bmid - pr) / (so / bmid)

    # kernels, as in invert_vs_v5.py
    mdl = iv.layered(res[bmid]["best"], water / 1000.0, s.vw)
    zb = np.concatenate([[0.0], np.cumsum(mdl[0][1:])])[:-1] * 1000.0
    kf = np.array([fo[0], fo[len(fo) // 2], fo[-1]])
    K = kernel(mdl, kf)
    kk, reach = [], []
    for i in range(len(kf)):
        k = np.abs(K[i][1:])[:len(zb)]
        cum = np.cumsum(k) / k.sum()
        reach.append(zb[np.searchsorted(cum, 0.9)])
        dens = k / (mdl[0][1:][:len(zb)] * 1000.0)       # per metre: layers are 10-250 m thick
        kk.append(dens / dens.max())
    zr, ztop = max(reach), 20.0
    print("Vs (m/s), nominal median [band] conservative: " + "  ".join(
        f"{z:.0f} m {med[np.argmin(abs(zz - z))]:.0f} [{lo[np.argmin(abs(zz - z))]:.0f}-"
        f"{hi[np.argmin(abs(zz - z))]:.0f}] {cons[np.argmin(abs(zz - z))]:.0f}"
        for z in (25, 50, 100, 150, 200, 300)))
    print(f"chi2/dof {chi:.2f}; kernel range {ztop:.0f}-{zr:.0f} m; "
          f"Vs(100 m) {med[np.argmin(abs(zz - 100))]:.0f} m/s")

    # optional check against the final profile
    pf = a.profile
    if pf is None:
        import re
        stem = re.sub(r"_\d{8}_\d{4}.*$", "", os.path.basename(a.csv).replace("fundamental_", "", 1))
        cand = [c_ for c_ in glob.glob(iv.P.out(f"vs_profile_v5_{stem}*{rng_km}*.csv"))
                if re.search(r"_(fin1|long1)_", os.path.basename(c_))]
        cand = sorted(cand, key=os.path.getmtime)
        if len(cand) > 1:
            print("several final profiles match; using the newest -- give --profile to choose:")
            for c_ in cand:
                print("   ", os.path.basename(c_))
        pf = cand[-1] if cand else None
    if pf:
        rows = list(csv.DictReader(l for l in open(pf) if not l.startswith(("#", '"#'))))
        zp = np.array([float(r["depth_below_seafloor_m"]) for r in rows])
        vp_ = np.array([float(r["vs_median_ms"]) for r in rows])
        ok = (zp >= ztop) & (zp <= zr)
        dv = np.interp(zp[ok], zz, med) / vp_[ok] - 1
        print(f"check against {os.path.basename(pf)}: median |difference| "
              f"{100 * np.median(np.abs(dv)):.2f} %, max {100 * np.max(np.abs(dv)):.2f} % "
              f"(within the kernel range)")

    # ------------------------------------------------------------------ figure
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8})
    fig = plt.figure(figsize=(13, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 1.1], width_ratios=[1.25, 1, 0.8],
                          hspace=0.08, wspace=0.3)
    a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[1, 0], sharex=a1)
    a3 = fig.add_subplot(gs[:, 1]); a4 = fig.add_subplot(gs[:, 2], sharey=a3)

    rej = d["q"] & (f >= s.fband[0]) & (f <= s.fband[1]) & np.isfinite(ce) & ~m
    a1.plot(f[rej], ce[rej] / bmid, ".", color="0.7", ms=3, label="picker bins not used")
    a1.errorbar(fo, co / bmid, yerr=so / bmid, fmt="o", ms=3, color="tab:red", lw=0.8,
                label=fr"$\hat c_e/\beta$, $\beta$ = {bmid:.2f} (used)")
    a1.plot(fo, co / bcons, "o", ms=3, mfc="none", color="tab:blue", mew=0.8,
            label=fr"$\hat c_e/\beta$, $\beta$ = {bcons:.2f}")
    a1.plot(ff, pm, "k-", lw=1.4, label="best model, nominal")
    a1.plot(ff, pc, "k--", lw=1.2, label="best model, conservative")
    fg = np.linspace(s.fband[0], s.fband[1], 50)
    a1.plot(fg, 2.0 * 1.657 * fg * G / bmid, color="tab:red", ls=":", lw=1, label=r"2.0 $c_g$ / $\beta$")
    a1.set_ylabel("phase velocity (m/s)")
    a1.set_xlim(s.fband[0] - 0.02, s.fband[1] + 0.02)
    yl = np.nanpercentile(np.r_[co / bcons, co / bmid], [0, 100])
    a1.set_ylim(0.85 * yl[0], 1.12 * yl[1])
    a1.legend(loc="upper right", fontsize=7)
    a1.set_title(f"(a) dispersion; ridge/edge {ratio:.2f}", fontsize=10)
    plt.setp(a1.get_xticklabels(), visible=False)
    a2.axhspan(-1, 1, color="0.9")
    a2.plot(fo, rr, "o-", ms=3, color="tab:red", lw=0.8)
    a2.axhline(0, color="k", lw=0.6)
    a2.set_ylabel(r"(obs$-$fit)/$\sigma$")
    a2.set_xlabel("frequency (Hz)")
    a2.text(0.02, 0.92, fr"(b) $\chi^2/\nu$ = {chi:.2f}", transform=a2.transAxes, va="top", fontsize=9)
    rmax = max(3.0, np.nanmax(np.abs(rr)) * 1.15)
    a2.set_ylim(-rmax, rmax)

    zplot = a.zmax_plot or min(s.zmax, 1.6 * zr)
    a3.fill_betweenx(zz, lo, hi, color="tab:red", alpha=0.25, lw=0,
                     label=r"nominal band ($\beta$ 1.03-1.07, 16-84 %)")
    a3.plot(med, zz, color="tab:red", lw=1.6, label=r"nominal median ($\beta$ = 1.05)")
    a3.plot(cons, zz, color="tab:blue", lw=1.3, ls="--", label=r"conservative ($\beta$ = 1.17)")
    for za, zb_ in ((0, ztop), (zr, zplot)):
        a3.axhspan(za, zb_, color="0.85", zorder=0)
    a3.text(0.97, (zr + zplot) / 2 / zplot, "outside the\nkernel range", transform=a3.transAxes,
            ha="right", va="center", fontsize=8, color="0.35")
    a3.set_ylim(zplot, 0)
    vmax = np.nanmax(hi[zz <= zplot])
    a3.set_xlim(0.8 * np.nanmin(cons[zz >= 5]), 1.05 * vmax)
    a3.set_xlabel(r"$V_S$ (m/s)")
    a3.set_ylabel("depth below seafloor (m)")
    a3.legend(loc="lower left", fontsize=7)
    a3.set_title(f"(c) $V_S$; kernel range {ztop:.0f}-{zr:.0f} m", fontsize=10)

    for k, fq, zrr, col in zip(kk, kf, reach, ("tab:purple", "tab:green", "tab:orange")):
        a4.step(k, zb, where="post", color=col, lw=1.3, label=f"{fq:.2f} Hz")
        a4.axhline(zrr, color=col, ls=":", lw=1)
    a4.axhspan(0, ztop, color="0.85", zorder=0)
    a4.set_xlim(0, 1.05)
    a4.set_xlabel(r"|$K$| per metre (normalised)")
    a4.legend(loc="lower right", fontsize=7, title=r"dotted: $z_{90}$", title_fontsize=7)
    a4.set_title(r"(d) $V_S$ sensitivity", fontsize=10)
    plt.setp(a4.get_yticklabels(), visible=False)

    lab = a.label or f"sub-array {rng_km.replace('km', ' km')}, L = {L_m / 1000:.2f} km"
    fig.suptitle(lab, fontsize=11)
    stamp = iv.STAMP
    fo_png = fresh(iv.P.fig(f"vs_inversion_example_v2_{rng_km}_{stamp}.png"))
    fig.savefig(fo_png, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.splitext(fo_png)[0] + ".pdf", bbox_inches="tight")
    print(f"wrote {fo_png} (+ .pdf)")

    fc = fresh(iv.P.out(f"vs_inversion_example_v2_{rng_km}_{stamp}.csv"))
    with open(fc, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"# {os.path.basename(a.csv)}; chi2/dof {chi:.2f}; ridge/edge {ratio:.3f}; "
                    f"kernel range {ztop:.0f}-{zr:.0f} m; z90 at {', '.join(f'{x:.2f}' for x in kf)} Hz = "
                    f"{', '.join(f'{x:.0f}' for x in reach)} m"])
        w.writerow(["freq_hz", "c_edge_corr_ms", "sigma_ms", "pred_beta_mid_ms", "residual_sigma"])
        for i in range(len(fo)):
            w.writerow([f"{fo[i]:.3f}", f"{co[i]:.1f}", f"{so[i]:.1f}", f"{pr[i]:.1f}", f"{rr[i]:.2f}"])
    print(f"wrote {fc}")


if __name__ == "__main__":
    main()
