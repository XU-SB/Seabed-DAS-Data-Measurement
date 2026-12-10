#!/usr/bin/env python3
"""
PUBLICATION-FIGURE VERSION (pub_v1) of make_vs_model_v15.py: identical model; only the figure
labels differ (no internal names, chi2/nu as symbol, 250 dpi).  Outputs are named
pubfig_vs_model_v15[_clean]_<tag>_<range>km_*.csv/png so that no other script picks them up.
Manuscript Figure 9:
  python3 make_vs_model_v15_pub_v1.py --csv <vs_section_passive_final1_...csv> --csv-long <vs_section_passive_long1_...csv> --tag passive_ms1

v15 = v14 with the Vs colour map starting at the water colour: turbo is cut below the
position of the water Vp on the Vp scale, so the lowest Vs has the colour of the water
and the seafloor has no dark band.  Output name vs_model_v15[_clean]_*.
v14 = v13 with the water in (a) drawn in the colour it has in (b) (turbo at the water Vp on
the Vp colour scale).  Output name vs_model_v14[_clean]_*.
v13 = v12 with the Vs panel in the same colour map as Vp (turbo, --vs-cmap), black
contours and a magenta switch-depth line (white is unreadable on turbo).  Output vs_model_v13[_clean]_*.
v12 = v9 with --clean drawing no quality strip and no legend (the full version is
identical to v9).  Output name vs_model_v12[_clean]_*.
v9 = v8 without panel (c) (uncertainty map): two panels, Vs and Vp.  In the --clean
version the depth of validity is therefore no longer drawn; it is stated in the title
and in the CSV (column ok).  Output name vs_model_v9[_clean]_*.
v8 = v7 with the window markers in panel (a) replaced by a two-row quality strip in
the water column: one tile per sub-array, from half-way to its neighbours' centres
(row 1: 5 km sub-arrays; row 2: long sub-arrays, used below the 5 km kernel range),
coloured by reliability class:
  A  bias check passed, chi2/dof <= --chi2-max      (green)
  B  bias check passed, chi2/dof >  --chi2-max      (light green)
  C  bias not calibrated, chi2/dof <= --chi2-max    (orange)
  D  bias not calibrated, chi2/dof >  --chi2-max    (red)
("bias check" = ridge/edge within the synthetic range for edge picks, side check for
fkfit; "unknown" counts as not calibrated).  A legend under the figure explains
the classes; tile width is the sampling, the window length (lateral resolution) is
written in the row label.  Output name vs_model_v8[_clean]_*.
v7 = v6 + --clean: a presentation version without the hatching of the depths
outside the kernel range (panels a, b) and without the switch-depth lines (a, c);
Vs contours are drawn over the whole sediment column.  Panel (c) still shows only
the kernel range, so the figure itself keeps the depth of validity.  Without
--clean the figure is identical to v6.  Output name vs_model_v7[_clean]_*.
v6 = v5 + the long-window bars are drawn too (below the short-window bars, thicker,
same colour/style rules: black/red = bias check passed/not, solid/dotted =
chi2/dof <= / > --chi2-max), so the reliability of the part below the switch
depth is visible.  Output name vs_model_v6_*.
v5 = v4 + multi-scale: --csv-long, a second section from longer sub-arrays (e.g.
10 km).  At each x the short-window profile is used down to the bottom of its
kernel range; below that, where the long-window profile is within ITS kernel
range, the long-window profile is used, blended linearly over the 25 m above the
switch depth.  Lateral resolution below the switch depth is the long window
length; the switch depth is drawn in panel (a).  Where both are within their
kernel ranges the median long/short Vs ratio is printed (consistency check).
Output name vs_model_v5_*.
v4 = v3 for profiles inverted from fkfit_v1.py curves: the bar colour is set by
the fkfit one-sided-noise check (median |c(k>0)/c(k<0) - 1| from the fkfit CSV
header) instead of the ridge/edge ratio, which is 1 by construction for fkfit:
black = side check <= --side-max (default 5 %), red = above (one-sided noise; the
two-sided fit can be biased by ~10 %).  Profiles from edge picks keep the v3 rule.
Output name vs_model_v4_*.
v3 = v2 with the sub-array bars in 6 rows (v2: 3 rows, so windows 3 km apart
overlapped on one row and a later bar overdrew an earlier one); output name
vs_model_v3_*.
v2 = v1 + window-level reliability flags on the sub-array bars of panel (a):
  colour  black = ridge/edge within the synthetic calibration range,
          red   = outside it or unknown (edge bias not calibrated)
  style   solid = chi2/dof (beta mid) <= --chi2-max (default 3),
          dotted = above it (dispersion has systematic ripples that no smooth 1-D
          model fits; sigma was inflated by sqrt(chi2/dof) in the MCMC)
chi2/dof is read from the header of each source profile CSV (out/ directory).

Muroto DAS -- Task 1: turn a vs_section CSV (section_vs_v2.py) into a gridded
2-D velocity model in depth below the SEA SURFACE, with the water column.

What is measured and what is not
--------------------------------
* Sediment Vs: from the passive inversions, one 1-D profile per sub-array,
  hung under the local seafloor.  Between sub-array centres Vs is linearly
  interpolated in x at constant depth below seafloor; beyond the outermost
  centres it is held constant to the sub-array end.  Lateral resolution is the
  sub-array length (each profile is a sub-array average), NOT the grid step and
  NOT the window step.
* Within-kernel flag: a cell is 1 only if every profile used for it is within
  its kernel range at that depth.  Cells with flag 0 carry the prior (power-law
  extrapolation) and are drawn hatched/greyed.
* Water: Vp = --vw (default 1.48 km/s, the value used in the picker and the
  inversion), Vs = 0, rho = 1.03.  Bathymetry is depth_m of
  muroto_das_channel_geometry.csv along the fibre.  The inversion used one
  median water depth per sub-array; here each profile is draped under the local
  seafloor -- an assumption, not a measurement.
* Vp and rho of the sediment: Brocher (2005) from the nominal Vs with the same
  1.52 km/s floor as the forward model.  For Vs < ~0.6 km/s the floor is what
  you see.  Vp is NOT constrained by the data.

Usage
    python3 make_vs_model_v15.py --csv ../out/vs_section_<tag>_<range>km_<stamp>.csv
Output
    out/vs_model_<tag>_<range>km_<stamp>.csv   (long format, one row per cell)
    fig/vs_model_<tag>_<range>km_<stamp>.png   (Vs, Vp, uncertainty)
"""

import argparse
import csv
import datetime as dt
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
from mode_id import brocher_vp, brocher_rho  # noqa: E402

P.use("study1")
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M")
SIDE_MAX = [5.0]
BENDS_KM = (10.39, 18.10)


def fresh(path):
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 2
    while os.path.exists(f"{stem}_{k}{ext}"):
        k += 1
    return f"{stem}_{k}{ext}"


def read_section(fn):
    rows = list(csv.DictReader(open(fn)))
    prof = {}
    for r in rows:
        key = (float(r["x0_km"]), float(r["x1_km"]))
        prof.setdefault(key, []).append(r)
    out = []
    for (x0, x1), rr in prof.items():
        g = lambda k: np.array([float(r[k]) for r in rr])
        ratio = rr[0]["ridge_edge_ratio"]
        cal = "unknown" if ratio.lower() == "nan" else rr[0]["calibration"]
        chi2, sidechk = np.nan, np.nan
        src = P.out(rr[0]["source"])
        if os.path.exists(src):
            h0 = open(src).readline()
            m_ = re.search(r"chi2/dof \(beta mid\) ([\d.]+)", h0)
            chi2 = float(m_.group(1)) if m_ else np.nan
            m_ = re.search(r"# from (\S+?);", h0)
            if m_ and m_.group(1).startswith("fkfit") and os.path.exists(P.out(m_.group(1))):
                m2 = re.search(r"side check ([\d.]+) %", open(P.out(m_.group(1))).read(3000))
                if m2:
                    sidechk = float(m2.group(1))
                    cal = "within" if sidechk <= SIDE_MAX[0] else "OUTSIDE"
        out.append(dict(x0=x0, x1=x1, xc=0.5 * (x0 + x1), z=g("depth_m"), chi2=chi2, side=sidechk,
                        med=g("vs_median_ms"), lo=g("vs_p16_ms"), hi=g("vs_p84_ms"),
                        cons=g("vs_median_conservative_ms"),
                        ok=g("within_kernel_range") > 0, ratio=ratio, cal=cal))
    out.sort(key=lambda d: d["xc"])
    xc = np.array([d["xc"] for d in out])
    if np.any(np.diff(xc) < 0.2):
        raise SystemExit("two sub-arrays have centres < 0.2 km apart; pass a section "
                         "without duplicated windows")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="vs_section_*.csv from section_vs_v2.py")
    ap.add_argument("--dx", type=float, default=0.1, help="grid step along fibre, km")
    ap.add_argument("--dz", type=float, default=5.0, help="grid step in depth, m")
    ap.add_argument("--vw", type=float, default=1.48, help="water Vp, km/s")
    ap.add_argument("--vs-range", type=float, nargs=2, default=[150.0, 800.0])
    ap.add_argument("--vs-cmap", default="turbo")
    ap.add_argument("--chi2-max", type=float, default=3.0)
    ap.add_argument("--side-max", type=float, default=5.0, help="fkfit side check limit, %%")
    ap.add_argument("--csv-long", default="", help="section CSV from longer sub-arrays")
    ap.add_argument("--clean", action="store_true",
                    help="presentation version: no hatching, no switch-depth lines")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    SIDE_MAX[0] = a.side_max
    pr = read_section(a.csv)
    xc = np.array([d["xc"] for d in pr])
    zsf = pr[0]["z"]
    for d in pr:
        if not np.allclose(d["z"], zsf):
            raise SystemExit("profiles have different depth grids")
    print(f"{len(pr)} profiles")
    for d in pr:
        zok = d["z"][d["ok"]]
        print(f"  {d['x0']:6.2f}-{d['x1']:6.2f} km  centre {d['xc']:6.2f}  length "
              f"{d['x1'] - d['x0']:.2f} km  kernel {zok.min():.0f}-{zok.max():.0f} m  "
              f"ridge/edge {d['ratio']} side check {d['side']:.1f} % ({d['cal']})  chi2/dof {d['chi2']:.2f}")

    # bathymetry along the fibre
    g = list(csv.DictReader(open(P.require(P.geometry("muroto_das_channel_geometry.csv")))))
    gk = np.array([float(r["fibre_km"]) for r in g])
    gd = np.array([float(r["depth_m"]) for r in g])
    xmin, xmax = min(d["x0"] for d in pr), max(d["x1"] for d in pr)
    x = np.arange(xmin, xmax + 1e-9, a.dx)
    bathy = np.interp(x, gk, gd)
    print(f"water depth {bathy.min():.0f}-{bathy.max():.0f} m over {xmin:.2f}-{xmax:.2f} km")

    # lateral interpolation at constant depth below seafloor
    def lateral(pr_):
        xc_ = np.array([d["xc"] for d in pr_])
        M_ = {k: np.array([d[k] for d in pr_]) for k in ("med", "lo", "hi", "cons")}
        OK_ = np.array([d["ok"] for d in pr_])
        V_ = {k: np.full((len(x), len(zsf)), np.nan) for k in M_}
        ok_ = np.zeros((len(x), len(zsf)), bool)
        ex_ = np.zeros(len(x), bool)
        cov = np.zeros(len(x), bool)
        for d in pr_:
            cov |= (x >= d["x0"] - 1e-9) & (x <= d["x1"] + 1e-9)
        for i, xi in enumerate(x):
            if not cov[i]:
                continue                       # e.g. a gap between sub-arrays at a bend
            j = np.searchsorted(xc_, xi)
            if j == 0 or j == len(xc_):
                jj, w = [min(j, len(xc_) - 1)], [1.0]
                ex_[i] = True
            else:
                t = (xi - xc_[j - 1]) / (xc_[j] - xc_[j - 1])
                jj, w = [j - 1, j], [1 - t, t]
            for k in M_:
                V_[k][i] = sum(wi * M_[k][ji] for ji, wi in zip(jj, w))
            ok_[i] = np.all(OK_[jj], axis=0)
        return V_, ok_, ex_

    M = ("med", "lo", "hi", "cons")
    nz = len(zsf)
    Vsf, oksf, extrap = lateral(pr)
    trans = np.full(len(x), np.nan)
    prL = []
    if a.csv_long:
        prL = read_section(a.csv_long)
        if not np.allclose(prL[0]["z"], zsf):
            raise SystemExit("long-window profiles have a different depth grid")
        print(f"{len(prL)} long-window profiles")
        for d in prL:
            zok = d["z"][d["ok"]]
            print(f"  long {d['x0']:6.2f}-{d['x1']:6.2f} km  kernel {zok.min():.0f}-{zok.max():.0f} m  "
                  f"({d['cal']})  chi2/dof {d['chi2']:.2f}")
        VL, okL, _ = lateral(prL)
        both = oksf & okL & (zsf[None, :] >= 50)
        with np.errstate(invalid="ignore"):
            rat = VL["med"][both] / Vsf["med"][both]
        if rat.size:
            print(f"long/short Vs where both are within their kernel ranges (>= 50 m): median "
                  f"{np.median(rat):.3f}, 16-84 % {np.percentile(rat, 16):.3f}-{np.percentile(rat, 84):.3f}")
        for i in range(len(x)):
            if not oksf[i].any() or not okL[i].any():
                continue
            zs = zsf[oksf[i]].max()
            deep = (zsf > zs) & okL[i]
            if not deep.any():
                continue
            trans[i] = zs
            bl = (zsf > zs - 25) & (zsf <= zs) & okL[i]
            wgt = (zsf[bl] - (zs - 25)) / 25.0
            for k in M:
                Vsf[k][i, bl] = (1 - wgt) * Vsf[k][i, bl] + wgt * VL[k][i, bl]
                Vsf[k][i, deep] = VL[k][i, deep]
            oksf[i, deep] = True
            # below the long kernel range keep the long-window extrapolation too
            below = zsf > zsf[okL[i]].max()
            for k in M:
                Vsf[k][i, below] = VL[k][i, below]
        print(f"long windows used below the short kernel range at {np.isfinite(trans).sum()} of "
              f"{len(x)} x positions")

    # grid in depth below sea surface
    zmax = bathy.max() + zsf.max()
    z = np.arange(0.0, zmax + 1e-9, a.dz)
    shape = (len(z), len(x))
    vs = {k: np.full(shape, np.nan) for k in M}
    ok = np.zeros(shape, bool)
    water = z[:, None] < bathy[None, :]
    for i in range(len(x)):
        zb = z - bathy[i]
        s = (zb >= 0) & (zb <= zsf.max())
        if not np.isfinite(Vsf["med"][i]).any():
            continue
        for k in M:
            vs[k][s, i] = np.interp(zb[s], zsf, Vsf[k][i])
        ok[s, i] = np.interp(zb[s], zsf, oksf[i].astype(float)) > 0.999
    vp = np.where(water, a.vw * 1000.0,
                  np.maximum(brocher_vp(vs["med"] / 1000.0), 1.52) * 1000.0)
    vp[~water & ~np.isfinite(vs["med"])] = np.nan
    rho = np.where(water, 1.03, brocher_rho(vp / 1000.0))
    vs_out = np.where(water, 0.0, vs["med"])

    # ------------------------------------------------------------ outputs
    rk = f"{xmin:.2f}-{xmax:.2f}km"
    tg = (f"_{a.tag}" if a.tag else "") + f"_{rk}"
    vname = "pubfig_vs_model_v15_clean" if a.clean else "pubfig_vs_model_v15"
    fc = fresh(P.out(f"{vname}{tg}_{STAMP}.csv"))
    with open(fc, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"# from {os.path.basename(a.csv)}; water Vp {a.vw * 1000:.0f} m/s, "
                    f"Vs 0, rho 1.03; sediment Vp/rho Brocher (2005) from nominal Vs, "
                    f"floor 1520 m/s, NOT constrained by data; lateral resolution = "
                    f"sub-array length; extrapolated_x = beyond outermost centre"])
        w.writerow(["fibre_km", "depth_bsl_m", "depth_bsf_m", "water_depth_m", "medium",
                    "vs_median_ms", "vs_p16_ms", "vs_p84_ms", "vs_median_conservative_ms",
                    "vp_ms", "rho_gcc", "within_kernel_range", "extrapolated_x"])
        for i in range(len(x)):
            for j in range(len(z)):
                if not water[j, i] and not np.isfinite(vs["med"][j, i]):
                    continue
                med = "water" if water[j, i] else "sediment"
                f_ = (lambda v: f"{v:.1f}") if not water[j, i] else (lambda v: "0")
                w.writerow([f"{x[i]:.3f}", f"{z[j]:.0f}", f"{z[j] - bathy[i]:.0f}",
                            f"{bathy[i]:.0f}", med, f"{vs_out[j, i]:.1f}",
                            f_(vs["lo"][j, i]), f_(vs["hi"][j, i]), f_(vs["cons"][j, i]),
                            f"{vp[j, i]:.0f}", f"{rho[j, i]:.3f}",
                            int(ok[j, i]) if not water[j, i] else "",
                            int(extrap[i])])

    ext = [x[0] - a.dx / 2, x[-1] + a.dx / 2, z[-1] + a.dz / 2, -a.dz / 2]
    fig, ax = plt.subplots(2, 1, figsize=(14, 9.5), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 3]))
    ztop = max(0.0, bathy.min() - 150)
    # (a) Vs, zoomed to the seafloor
    t0 = (a.vw * 1000 - 1400) / (np.nanmax(vp) - 1400)
    cm = plt.matplotlib.colors.ListedColormap(plt.get_cmap(a.vs_cmap)(np.linspace(t0, 1, 256)))
    cm.set_bad((1, 1, 1, 0))
    im = ax[0].imshow(np.where(water, np.nan, vs["med"]), extent=ext, aspect="auto",
                      cmap=cm, vmin=a.vs_range[0], vmax=a.vs_range[1],
                      interpolation="nearest")
    ax[0].imshow(np.where(water, 1.0, np.nan), extent=ext, aspect="auto",
                 cmap=plt.matplotlib.colors.ListedColormap([plt.get_cmap("turbo")(
                     (a.vw * 1000 - 1400) / (np.nanmax(vp) - 1400))]),
                 interpolation="nearest")
    if not a.clean:
        ax[0].contourf(x, z, (~ok & ~water & np.isfinite(vs["med"])).astype(float),
                       levels=[0.5, 1.5], colors="none", hatches=["////"])
        ax[0].contourf(x, z, (~ok & ~water & np.isfinite(vs["med"])).astype(float),
                       levels=[0.5, 1.5], colors=[(1, 1, 1, 0.55)])
    cs = ax[0].contour(x, z, np.where(water | (~ok if not a.clean else False), np.nan, vs["med"]),
                       levels=np.arange(200, 1000, 50), colors="k", linewidths=0.6)
    ax[0].clabel(cs, fmt="%d", fontsize=7)
    if np.isfinite(trans).any() and not a.clean:
        ax[0].plot(x, bathy + trans, "m--", lw=1.6)
        i_ = int(np.nanargmax(np.where(np.isfinite(trans), x, np.nan)))
        ax[0].text(x[i_], bathy[i_] + trans[i_] + 15, "switch depth (long sub-arrays below)",
                   color="m", fontsize=8, ha="right", va="top")
    ax[0].set_ylim(bathy.max() + zsf.max(), ztop)
    kb = np.array([zsf[oksf[i]].max() for i in range(len(x)) if oksf[i].any()])
    fig.colorbar(im, ax=ax[0], label=r"$V_S$ (m/s)", pad=0.01)
    ax[0].set_title(r"(a) $V_S$ (nominal median); contours every 50 m/s" if a.clean else
                    r"(a) $V_S$ (nominal median); hatched: outside the kernel range; "
                    "contours every 50 m/s", fontsize=10)
    from matplotlib.patches import Patch
    CLS = {"A": ("#1a9850", rf"A: calibrated, $\chi^2/\nu \leq$ {a.chi2_max:g}"),
           "B": ("#a6d96a", rf"B: calibrated, $\chi^2/\nu >$ {a.chi2_max:g}"),
           "C": ("#fdae61", rf"C: not calibrated, $\chi^2/\nu \leq$ {a.chi2_max:g}"),
           "D": ("#d73027", rf"D: not calibrated, $\chi^2/\nu >$ {a.chi2_max:g}")}

    def cls(d):
        good = not (np.isfinite(d["chi2"]) and d["chi2"] > a.chi2_max)
        if d["cal"] == "within":
            return "A" if good else "B"
        return "C" if good else "D"

    def tiles(prs):
        prs = sorted(prs, key=lambda d: d["xc"])
        out = []
        for i, d in enumerate(prs):
            if i == 0 or prs[i - 1]["x1"] <= d["x0"]:
                l = d["x0"]
            else:
                l = 0.5 * (prs[i - 1]["xc"] + d["xc"])
            if i == len(prs) - 1 or prs[i + 1]["x0"] >= d["x1"]:
                r = d["x1"]
            else:
                r = 0.5 * (prs[i + 1]["xc"] + d["xc"])
            out.append((l, r, d))
        return out

    span = bathy.max() + zsf.max() - ztop
    rows = [(pr, "class of the 5 km sub-arrays")]
    if prL:
        rows.append((prL, "class of the long sub-arrays (TARGET 7.52 km, DEEP 10 km)"))
    hrow = 0.045 * span
    for n, (prs, lab) in enumerate([] if a.clean else rows):
        y0 = ztop + 0.045 * span + n * (hrow + 0.045 * span)
        for l, r, d in tiles(prs):
            c = cls(d)
            ax[0].add_patch(plt.Rectangle((l, y0), r - l, hrow, facecolor=CLS[c][0],
                                          edgecolor="k", lw=0.4))
            ax[0].text(0.5 * (l + r), y0 + 0.5 * hrow, c, ha="center", va="center", fontsize=6)
        ax[0].text(x[0], y0 - 0.004 * span, lab, fontsize=7, ha="left", va="bottom", color="w")
    if not a.clean:
        fig.legend(handles=[Patch(facecolor=v[0], edgecolor="k", label=v[1]) for v in CLS.values()],
                   loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    # (b) Vp from the sea surface
    im = ax[1].imshow(vp, extent=ext, aspect="auto", cmap="turbo",
                      vmin=1400, vmax=np.nanmax(vp), interpolation="nearest")
    ax[1].set_ylim(z[-1], 0)
    fig.colorbar(im, ax=ax[1], label=r"$V_P$ (m/s)", pad=0.01)
    ax[1].set_title(rf"(b) $V_P$: water {a.vw * 1000:.0f} m/s; sediment from $V_S$ (Brocher 2005), "
                    "minimum 1520 m/s; not constrained by the data", fontsize=10)
    hatch = (~ok & ~water & np.isfinite(vs["med"])).astype(float)
    if not a.clean:
        ax[1].contourf(x, z, hatch, levels=[0.5, 1.5], colors="none", hatches=["////"])
    for n, axi in enumerate(ax):
        if n < 2:
            axi.plot(x, bathy, "k-", lw=1)
            axi.set_ylabel("depth below sea surface (m)")
        for b in BENDS_KM:
            if xmin < b < xmax:
                axi.axvline(b, color="r", ls="--", lw=0.8)
    ax[1].set_xlabel("fibre distance (km)")
    fig.tight_layout(rect=(0, 0 if a.clean else 0.03, 1, 1))
    ff = fresh(P.fig(f"{vname}{tg}_{STAMP}.png"))
    fig.savefig(ff, dpi=250)
    print(f"wrote {fc}\nwrote {ff}")


if __name__ == "__main__":
    main()
