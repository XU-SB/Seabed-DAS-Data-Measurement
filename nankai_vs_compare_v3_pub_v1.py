#!/usr/bin/env python3
"""
PUBLICATION-FIGURE VERSION (pub_v1) of nankai_vs_compare_v3.py: identical computation; the
<datum>_diff figure (manuscript Figure 12) has publication labels, panel letters, no title,
250 dpi; --rels selects the relations (default brocher mudrock); file prefix
pubfig_nankai_vs_cmp_v3.

Study 1 validation -- compare the passive-DAS Vs model (make_vs_model_v15.py output)
with Vs derived from the JAMSTEC Nankai 3D Vp model (llzv_extract_v1.py cube).

v3 changes (from v2)
  * contour lines of the % difference on the <datum>_diff figure
    (--pc-levels, default +-10/20/30/50 %; 0 % bold), labelled
  * file prefix nankai_vs_cmp_v3

v2 changes (from v1)
  * datum 'bsf' removed (v1 run: water only in 0-300 m -> model depth is not bsf)
  * datum 'model': seafloor = depth where the (bilinear) Vp column crosses --vw-thr,
    linear between the last water node and the first sediment node
  * every cell records its depth below the MODEL seafloor (z_below_model_sf_m)
  * figure abs: 2-D sections in absolute depth below sea level
  * figure <datum>_diff: DAS (100 m box-car) and reference Vs side by side
    plus the relative difference (ref - DAS)/DAS in %, kernel range only
  * statistics per fibre segment (--xseg) and per depth bin

Steps
-----
1. Every grid column x (fibre_km) of the DAS model is located on the Nankai grid
   with the as-laid channel lon/lat (muroto_das_channel_geometry.csv, interpolated
   in fibre_km) and the affine grid of nankai3d_grid_v1 (vectorised ll2ilxl).
2. Vp(z) at that point: bilinear in (IL, XL) on the 500 m grid (NaN nodes dropped,
   weights renormalised), then linear in depth between the 100 m nodes
   (= trilinear interpolation); never across the water/sediment boundary.
3. Depth datum of the .llzv model is not documented ("_shift" in the file name).
   Two hypotheses (--datum, default both):
     model : reference column hung under its own MODEL seafloor
     bsl   : model depth = depth below sea level; seafloor = cable depth_m
4. Vp -> Vs, km/s, each with its validity range (outside -> NaN):
     brocher  Brocher (2005) eq. 1 regression       1.5  <= Vp <= 8.0
     mudrock  Castagna et al. (1985)                 1.36 <  Vp <= 4.5
     hamilton Hamilton (1979) silt-clay/turbidite    Vp >= 1.512
              1.512-1.555  Vs = 3.884 Vp - 5.757
              1.555-1.650  Vs = 1.137 Vp - 1.485
              1.650-2.150  Vs = 0.991 - 1.136 Vp + 0.47 Vp^2
              > 2.150      Vs = 0.78 Vp - 0.962
              (check the coefficients against Hamilton 1979, JASA 66, 1093,
              before publication)
     donet    regional fit Vs = sum c_k Vp^k from --donet-poly; skipped if not given
5. The v15 grid is regular in depth below SEA level; each DAS column is
   re-sampled onto a common bsf grid (0, 5, 10, ... m).
6. The DAS Vs is compared (a) as is and (b) box-car averaged over --zsmooth m
   (default 100 m), only where within_kernel_range = 1.  Ratio = reference / DAS.

Output (in --out-dir, never overwritten)
------
nankai_vs_cmp_v3_seafloor_<stamp>.csv / .png         seafloor diagnostic
nankai_vs_cmp_v3_<datum>_<stamp>.csv                 long format, one row per cell
nankai_vs_cmp_v3_<datum>_stats_<stamp>.csv           ratio statistics, segment x depth bin
nankai_vs_cmp_v3_abs_<stamp>.png                     2-D sections, absolute depth
nankai_vs_cmp_v3_<datum>_diff_<stamp>.png            2-D DAS vs reference + % difference
nankai_vs_cmp_v3_<datum>_profiles_<stamp>.png        1-D profiles
"""
import argparse
import csv
import datetime as dt
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nankai3d_grid_v1 import MINV, B, _fwd, vs_brocher, vs_mudrock  # noqa: E402

STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M")
BENDS_KM = (10.39, 18.10)
REL = ("brocher", "mudrock", "hamilton", "donet")
COL = dict(brocher="#1f77b4", mudrock="#2ca02c", hamilton="#d62728", donet="#9467bd")


def fresh(path):
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 2
    while os.path.exists(f"{stem}_{k}{ext}"):
        k += 1
    return f"{stem}_{k}{ext}"


# ------------------------------------------------------------------ Vp -> Vs
def vs_hamilton(vp):
    vp = np.asarray(vp, float)
    vs = np.full(vp.shape, np.nan)
    m = (vp >= 1.512) & (vp < 1.555)
    vs[m] = 3.884 * vp[m] - 5.757
    m = (vp >= 1.555) & (vp < 1.650)
    vs[m] = 1.137 * vp[m] - 1.485
    m = (vp >= 1.650) & (vp <= 2.150)
    vs[m] = 0.991 - 1.136 * vp[m] + 0.47 * vp[m] ** 2
    m = vp > 2.150
    vs[m] = 0.78 * vp[m] - 0.962
    return vs


def convert(vp, a):
    """dict relation -> Vs (km/s), NaN outside the validity range."""
    vp = np.asarray(vp, float)
    out = {}
    with np.errstate(invalid="ignore"):
        v = vs_brocher(vp)
        out["brocher"] = np.where((vp >= 1.5) & (vp <= 8.0), v, np.nan)
        v = vs_mudrock(vp)
        out["mudrock"] = np.where((vp > 1.36) & (vp <= 4.5), v, np.nan)
        out["hamilton"] = vs_hamilton(vp)
        if a.donet_poly:
            v = np.polynomial.polynomial.polyval(vp, a.donet_poly)
            lo, hi = a.donet_vp_range
            out["donet"] = np.where((vp >= lo) & (vp <= hi) & (v > 0), v, np.nan)
    return out


# ------------------------------------------------------------------ readers
def read_vs_model(fn, dz=5.0):
    """v15 CSV -> regular depth-below-seafloor grid (0, dz, 2dz, ...)."""
    lines = [l for l in open(fn) if not (l.startswith("#") or l.startswith('"#'))]
    rows = [r for r in csv.DictReader(lines) if r["medium"] == "sediment"]
    keys = ("vs_median_ms", "vs_p16_ms", "vs_p84_ms", "vs_median_conservative_ms")
    cols = {}
    for r in rows:
        x = round(float(r["fibre_km"]), 3)
        c = cols.setdefault(x, {"z": [], "ok": [], "wd": float(r["water_depth_m"]),
                               **{k: [] for k in keys}})
        c["z"].append(float(r["depth_bsf_m"]))
        c["ok"].append(1.0 if r["within_kernel_range"].strip() == "1" else 0.0)
        for k in keys:
            c[k].append(float(r[k]))
    xs = np.array(sorted(cols))
    zmax = min(max(c["z"]) for c in cols.values())
    zb = np.arange(0.0, zmax + 1e-6, dz)
    G = {k: np.full((len(zb), len(xs)), np.nan) for k in keys}
    okf = np.zeros((len(zb), len(xs)))
    wd = np.zeros(len(xs))
    for i, x in enumerate(xs):
        c = cols[x]
        o = np.argsort(c["z"])
        z = np.asarray(c["z"])[o]
        for k in keys:
            v = np.asarray(c[k])[o]
            G[k][:, i] = np.interp(zb, z, v, left=v[0], right=np.nan)
        okv = np.asarray(c["ok"])[o]
        okf[:, i] = np.interp(zb, z, okv, left=okv[0], right=0.0)
        wd[i] = c["wd"]
    return xs, zb, G, okf >= 0.5, wd


def read_geometry(fn):
    g = list(csv.DictReader(open(fn)))
    f = lambda k: np.array([float(r[k]) for r in g])
    return f("fibre_km"), f("lon"), f("lat"), f("depth_m")


# ------------------------------------------------------------------ cube sampling
def column(cube, il, xl):
    """Bilinear Vp(z) column (km/s) at fractional (il, xl); None if outside."""
    vp, ils, xls = cube["vp"], cube["il"], cube["xl"]
    fi, fx = il - ils[0], xl - xls[0]
    i0, x0 = int(np.floor(fi)), int(np.floor(fx))
    if i0 < 0 or x0 < 0 or i0 + 1 >= len(ils) or x0 + 1 >= len(xls):
        return None
    ti, tx = fi - i0, fx - x0
    acc = np.zeros(vp.shape[0])
    wsum = np.zeros(vp.shape[0])
    for di, wi in ((0, 1 - ti), (1, ti)):
        for dx, wx in ((0, 1 - tx), (1, tx)):
            c = vp[:, i0 + di, x0 + dx].astype(float)
            w = wi * wx * np.isfinite(c)
            acc += w * np.nan_to_num(c)
            wsum += w
    with np.errstate(invalid="ignore"):
        col = np.where(wsum > 0, acc / wsum, np.nan)
    return col / 1000.0


def model_seafloor(col, depth, thr):
    """Depth (m) where Vp crosses thr, linear between the last water node and
    the first sediment node."""
    k = np.where(np.isfinite(col) & (col > thr))[0]
    if not k.size:
        return np.nan, np.nan
    k = k[0]
    if k == 0 or not np.isfinite(col[k - 1]):
        return depth[k], col[k]
    t = (thr - col[k - 1]) / (col[k] - col[k - 1])
    return depth[k - 1] + np.clip(t, 0.0, 1.0) * (depth[k] - depth[k - 1]), col[k]


def sample(col, depth, z, thr, zsf=None):
    """Vp (km/s) at absolute model depths z, linear in depth.
    zsf given: nodes above zsf ignored, first sediment Vp held from zsf down.
    zsf None: plain linear interpolation; NaN if a bracketing node is water."""
    if zsf is not None:
        good = np.isfinite(col) & (col > thr) & (depth >= zsf)
        if not good.any():
            return np.full(z.shape, np.nan)
        zn = np.concatenate([[zsf], depth[good]])
        vn = np.concatenate([[col[good][0]], col[good]])
        return np.interp(z, zn, vn, left=np.nan, right=np.nan)
    v = np.interp(z, depth, col, left=np.nan, right=np.nan)
    k = np.clip(np.searchsorted(depth, z, side="right") - 1, 0, len(depth) - 2)
    wet = ~(col[k] > thr) | ~(col[k + 1] > thr)
    exact = np.isclose(z, depth[k]) & (col[k] > thr)
    return np.where(wet & ~exact, np.nan, v)


def boxcar(v, z, width):
    """Running mean over +-width/2 in depth, NaN-aware."""
    if width <= 0:
        return v.copy()
    out = np.full(v.shape, np.nan)
    for j in range(len(z)):
        m = np.abs(z - z[j]) <= width / 2
        s = v[m]
        s = s[np.isfinite(s)]
        if s.size and np.isfinite(v[j]):
            out[j] = s.mean()
    return out


def bends(axi, xs, color="k"):
    for b in BENDS_KM:
        if xs[0] < b < xs[-1]:
            axi.axvline(b, color=color, ls="--", lw=0.6)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", required=True, help="npz from llzv_extract_v1.py")
    ap.add_argument("--vs-model", required=True, help="vs_model_v15_*.csv")
    ap.add_argument("--geometry", required=True, help="muroto_das_channel_geometry.csv")
    ap.add_argument("--datum", nargs="+", choices=["model", "bsl"], default=["model", "bsl"])
    ap.add_argument("--xseg", type=float, nargs="+", default=[10.39, 18.10, 25.0, 35.0],
                    help="fibre-km segment edges for the statistics")
    ap.add_argument("--pc-levels", type=float, nargs="+",
                    default=[-50, -30, -20, -10, 10, 20, 30, 50],
                    help="contour levels (%%) on the difference panels; 0 always drawn bold")
    ap.add_argument("--abs-zrange", type=float, nargs=2, default=None,
                    help="depth range (m bsl) of the absolute-depth figure")
    ap.add_argument("--vw-thr", type=float, default=1.52,
                    help="Vp (km/s) above which a model node counts as sediment")
    ap.add_argument("--zsmooth", type=float, default=100.0,
                    help="box-car width (m) applied to the DAS Vs")
    ap.add_argument("--zmax", type=float, default=300.0, help="max depth below seafloor, m")
    ap.add_argument("--zbins", type=float, nargs="+", default=[0, 50, 100, 200, 300])
    ap.add_argument("--donet-poly", type=float, nargs="+", default=None,
                    help="c0 c1 c2 ... : Vs = sum c_k Vp^k (km/s)")
    ap.add_argument("--donet-vp-range", type=float, nargs=2, default=[1.5, 4.5])
    ap.add_argument("--profiles-km", type=float, nargs="+", default=None)
    ap.add_argument("--vs-range", type=float, nargs=2, default=[150.0, 800.0])
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rels", nargs="+", choices=["brocher", "mudrock", "hamilton"],
                    default=["brocher", "mudrock"], help="relations shown and tabulated")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tg = (f"_{a.tag}" if a.tag else "")
    name = lambda s, ext: fresh(os.path.join(a.out_dir, f"pubfig_nankai_vs_cmp_v3{tg}_{s}_{STAMP}.{ext}"))

    d = np.load(a.cube)
    cube = dict(vp=d["vp"], il=d["il"], xl=d["xl"])
    depth = d["depth"].astype(float)
    print(f"cube {cube['vp'].shape} (z, IL, XL): IL {cube['il'][0]}-{cube['il'][-1]}, "
          f"XL {cube['xl'][0]}-{cube['xl'][-1]}, depth {depth[0]:.0f}-{depth[-1]:.0f} m")

    xs, zb, G, ok, wd_das = read_vs_model(a.vs_model)
    keep = zb <= a.zmax
    zb = zb[keep]
    G = {k: v[keep] for k, v in G.items()}
    ok = ok[keep]
    print(f"DAS model: {len(xs)} columns {xs[0]:.2f}-{xs[-1]:.2f} km, depth bsf 0-{zb[-1]:.0f} m, "
          f"{ok.sum()} cells within the kernel range")

    gk, glon, glat, gdep = read_geometry(a.geometry)
    lon, lat, bathy = np.interp(xs, gk, glon), np.interp(xs, gk, glat), np.interp(xs, gk, gdep)
    gx, gy = _fwd.transform(lon, lat)
    xl, il = MINV @ np.vstack([np.asarray(gx) - B[0], np.asarray(gy) - B[1]])
    print(f"cable on the Nankai grid: IL {il.min():.1f}-{il.max():.1f}, XL {xl.min():.1f}-{xl.max():.1f}")
    print(f"water depth: geometry csv {np.nanmin(bathy):.0f}-{np.nanmax(bathy):.0f} m, "
          f"v15 water_depth_m {wd_das.min():.0f}-{wd_das.max():.0f} m")

    cols = [column(cube, il[i], xl[i]) for i in range(len(xs))]
    nout = sum(c is None for c in cols)
    if nout:
        print(f"WARNING: {nout} columns outside the cube -- extract a larger box")
    zsf = np.full(len(xs), np.nan)
    vp_top = np.full(len(xs), np.nan)
    for i, c in enumerate(cols):
        if c is not None:
            zsf[i], vp_top[i] = model_seafloor(c, depth, a.vw_thr)

    # ---------------------------------------------------- seafloor diagnostic
    dzs = zsf - bathy
    print("\nseafloor diagnostic (model seafloor = Vp crossing of --vw-thr):")
    print(f"  cable bathymetry          {np.nanmin(bathy):6.0f} - {np.nanmax(bathy):6.0f} m")
    print(f"  model seafloor (Vp>{a.vw_thr})  {np.nanmin(zsf):6.0f} - {np.nanmax(zsf):6.0f} m")
    print(f"  model - cable             median {np.nanmedian(dzs):+6.0f} m, "
          f"16-84 % {np.nanpercentile(dzs, 16):+.0f} to {np.nanpercentile(dzs, 84):+.0f} m")
    print(f"  Vp at first sediment node median {np.nanmedian(vp_top):.3f} km/s")
    fs = name("seafloor", "csv")
    with open(fs, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fibre_km", "lon", "lat", "il", "xl", "cable_depth_m",
                    "model_seafloor_m", "model_minus_cable_m", "vp_first_sediment_kms"])
        for i in range(len(xs)):
            w.writerow([f"{xs[i]:.3f}", f"{lon[i]:.6f}", f"{lat[i]:.6f}", f"{il[i]:.2f}",
                        f"{xl[i]:.2f}", f"{bathy[i]:.1f}", f"{zsf[i]:.0f}", f"{dzs[i]:.0f}",
                        f"{vp_top[i]:.3f}"])
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(xs, bathy, "k-", label="cable depth_m (as-laid)")
    ax[0].plot(xs, zsf, "C1-", lw=1.5, label=f"model seafloor (Vp crosses {a.vw_thr} km/s)")
    ax[0].invert_yaxis()
    ax[0].set_ylabel("depth (m)")
    ax[0].legend(fontsize=8)
    ax[1].plot(xs, vp_top, "C1.-", ms=3)
    ax[1].set_ylabel("Vp first sediment node (km/s)")
    ax[1].set_xlabel("fibre distance (km); red dashed = cable bends")
    for axi in ax:
        bends(axi, xs, "r")
        axi.grid(alpha=0.3)
    fig.suptitle("Nankai 3D model seafloor vs cable bathymetry")
    fig.tight_layout()
    ff = name("seafloor", "png")
    fig.savefig(ff, dpi=140)
    plt.close(fig)
    print(f"wrote {fs}\nwrote {ff}")

    # ---------------------------------------------------- DAS, smoothed
    das = {k: G[k] / 1000.0 for k in G}
    das_s = np.full_like(das["vs_median_ms"], np.nan)
    for i in range(len(xs)):
        das_s[:, i] = boxcar(das["vs_median_ms"][:, i], zb, a.zsmooth)

    for datum in a.datum:
        VP = np.full((len(zb), len(xs)), np.nan)
        for i, c in enumerate(cols):
            if c is None:
                continue
            if datum == "model":
                if np.isfinite(zsf[i]):
                    VP[:, i] = sample(c, depth, zsf[i] + zb, a.vw_thr, zsf[i])
            else:
                VP[:, i] = sample(c, depth, bathy[i] + zb, a.vw_thr)
        shift = np.zeros(len(xs)) if datum == "model" else (bathy - zsf)
        zbm = zb[:, None] + shift[None, :]
        if datum == "bsl":
            print(f"\n  [bsl] DAS 0 m bsf sits {np.nanmin(zbm[0]):.0f}-{np.nanmax(zbm[0]):.0f} m "
                  f"(median {np.nanmedian(zbm[0]):.0f} m) below the MODEL seafloor")
        if not np.isfinite(VP).any():
            print(f"\n=== datum {datum}: no sediment Vp in 0-{zb[-1]:.0f} m -- skipped")
            continue
        VS = convert(VP, a)
        rels = [r for r in REL if r in VS and r in a.rels]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            print(f"\n=== datum {datum}: reference Vp at 0 / {zb[-1]:.0f} m bsf, median "
                  f"{np.nanmedian(VP[0]):.3f} / {np.nanmedian(VP[-1]):.3f} km/s; "
                  f"{int(np.isfinite(VP).sum())} of {VP.size} cells have sediment Vp")

        # long CSV
        fc = name(datum, "csv")
        with open(fc, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([f"# datum {datum}; cube {os.path.basename(a.cube)}; DAS "
                        f"{os.path.basename(a.vs_model)}; vw_thr {a.vw_thr}; zsmooth {a.zsmooth} m; "
                        f"donet_poly {a.donet_poly}"])
            w.writerow(["fibre_km", "depth_bsf_m", "z_below_model_sf_m", "il", "xl", "vp_ref_kms"] +
                       [f"vs_{r}_kms" for r in rels] +
                       ["das_vs_median_kms", "das_vs_p16_kms", "das_vs_p84_kms",
                        "das_vs_cons_kms", f"das_vs_median_smooth{a.zsmooth:.0f}_kms",
                        "within_kernel_range"])
            for i in range(len(xs)):
                for j in range(len(zb)):
                    if not np.isfinite(das["vs_median_ms"][j, i]):
                        continue
                    w.writerow([f"{xs[i]:.3f}", f"{zb[j]:.0f}", f"{zbm[j, i]:.0f}",
                                f"{il[i]:.2f}", f"{xl[i]:.2f}", f"{VP[j, i]:.3f}"] +
                               [f"{VS[r][j, i]:.3f}" for r in rels] +
                               [f"{das[k][j, i]:.3f}" for k in ("vs_median_ms", "vs_p16_ms",
                                                                 "vs_p84_ms",
                                                                 "vs_median_conservative_ms")] +
                               [f"{das_s[j, i]:.3f}", int(ok[j, i])])

        # statistics: segment x depth bin
        fst = name(f"{datum}_stats", "csv")
        segs = [(lo, hi) for lo, hi in zip(a.xseg[:-1], a.xseg[1:])
                if hi > xs[0] and lo < xs[-1]] + [(xs[0] - 1e-6, xs[-1] + 1e-6)]
        with open(fst, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["relation", "das", "x0_km", "x1_km", "z0_m", "z1_m", "n",
                        "ratio_median", "ratio_p16", "ratio_p84", "frac_within_das_p16_p84"])
            for x0, x1 in segs:
                mx = (xs >= x0) & (xs < x1)
                lab_x = ("all" if (x0, x1) == segs[-1]
                         else f"{max(x0, xs[0]):.1f}-{min(x1, xs[-1]):.1f} km")
                print(f"  --- segment {lab_x}: ratio ref / DAS {a.zsmooth:.0f} m box-car, "
                      f"kernel range, median [16-84 %] N")
                print(f"  {'bin (m)':>10s} " + " ".join(f"{r:>24s}" for r in rels))
                for z0, z1 in zip(a.zbins[:-1], a.zbins[1:]):
                    mz = (zb >= z0) & (zb < z1)
                    line = f"  {z0:4.0f}-{z1:<5.0f} "
                    for r in rels:
                        for lab, dv in (("raw", das["vs_median_ms"]), ("smooth", das_s)):
                            m = mz[:, None] & mx[None, :] & ok & np.isfinite(VS[r]) & np.isfinite(dv)
                            if not m.any():
                                w.writerow([r, lab, f"{x0:.2f}", f"{x1:.2f}", z0, z1, 0,
                                            "", "", "", ""])
                                if lab == "smooth":
                                    line += f"{'--':>24s}"
                                continue
                            q = VS[r][m] / dv[m]
                            inside = np.mean((VS[r][m] >= das["vs_p16_ms"][m]) &
                                             (VS[r][m] <= das["vs_p84_ms"][m]))
                            p = np.percentile(q, (16, 50, 84))
                            w.writerow([r, lab, f"{x0:.2f}", f"{x1:.2f}", z0, z1, m.sum(),
                                        f"{p[1]:.3f}", f"{p[0]:.3f}", f"{p[2]:.3f}",
                                        f"{inside:.3f}"])
                            if lab == "smooth":
                                line += f"{p[1]:8.2f} [{p[0]:.2f}-{p[2]:.2f}] {m.sum():5d}"
                    print(line)

        # 2-D, absolute depth below sea level (datum independent: written once)
        if datum == a.datum[0]:
            if a.abs_zrange:
                za0, za1 = a.abs_zrange
            else:
                za0 = 50.0 * np.floor((min(np.nanmin(zsf), np.nanmin(bathy)) - 50.0) / 50.0)
                za1 = 50.0 * np.ceil((np.nanmax(bathy) + zb[-1] + 50.0) / 50.0)
            za = np.arange(za0, za1 + 1e-6, 5.0)
            A_das = np.full((len(za), len(xs)), np.nan)
            A_ref = {r: np.full((len(za), len(xs)), np.nan) for r in rels}
            for i, c in enumerate(cols):
                A_das[:, i] = np.interp(za - bathy[i], zb, das["vs_median_ms"][:, i],
                                        left=np.nan, right=np.nan)
                if c is None or not np.isfinite(zsf[i]):
                    continue
                cv = convert(sample(c, depth, za, a.vw_thr, zsf[i]), a)
                for r in rels:
                    A_ref[r][:, i] = cv[r]
            kb = np.array([bathy[i] + (zb[ok[:, i]].max() if ok[:, i].any() else np.nan)
                           for i in range(len(xs))])
            exa = [xs[0], xs[-1], za[-1], za[0]]
            panels = [("DAS passive Vs (median), hung under the cable bathymetry", A_das)] + \
                     [(f"Nankai Vp -> Vs, {r} (model depth frame)", A_ref[r]) for r in rels]
            fig, ax = plt.subplots(len(panels), 1, figsize=(13, 2.5 * len(panels)), sharex=True)
            for axi, (t, v) in zip(ax, panels):
                axi.set_facecolor("0.85")
                im = axi.imshow(v * 1000.0, extent=exa, aspect="auto", cmap="turbo",
                                vmin=a.vs_range[0], vmax=a.vs_range[1], interpolation="nearest")
                axi.plot(xs, bathy, "k-", lw=1.4, label="cable seafloor")
                axi.plot(xs, zsf, "w--", lw=1.2, label="model seafloor")
                axi.plot(xs, kb, "m:", lw=1.2, label="DAS kernel-range bottom")
                bends(axi, xs)
                axi.set_ylim(za[-1], za[0])
                axi.set_ylabel("depth bsl (m)")
                axi.set_title(t, fontsize=9)
                fig.colorbar(im, ax=axi, pad=0.01, label="Vs (m/s)")
            ax[0].legend(fontsize=7, loc="lower left", ncol=3)
            ax[-1].set_xlabel("fibre distance (km); grey = water / no data")
            fig.suptitle("absolute depth below sea level -- DAS under the cable seafloor, "
                         "Nankai Vs in its own depth frame (below its model seafloor)")
            fig.tight_layout()
            ff = name("abs", "png")
            fig.savefig(ff, dpi=130)
            plt.close(fig)
            print(f"  wrote {ff}")

        # 2-D, depth below seafloor: DAS | reference | % difference with contours (publication)
        RN = {"brocher": "Brocher (2005)", "mudrock": "mudrock line", "hamilton": "Hamilton (1979)"}
        LT = "abcdefghij"
        ext = [xs[0], xs[-1], zb[-1], zb[0]]
        lv = sorted(set(v for v in a.pc_levels if v != 0))
        plt.rcParams.update({"font.size": 10})
        fig, ax = plt.subplots(len(rels) + 1, 2, figsize=(15, 2.9 * (len(rels) + 1)),
                               sharex=True, sharey=True)
        dmask = lambda v: np.where(ok, v, np.nan)
        im = ax[0, 0].imshow(dmask(das_s) * 1000, extent=ext, aspect="auto", cmap="turbo",
                             vmin=a.vs_range[0], vmax=a.vs_range[1], interpolation="nearest")
        ax[0, 0].set_title(rf"(a) DAS $V_S$, {a.zsmooth:.0f} m boxcar, within the kernel range",
                           fontsize=10)
        fig.colorbar(im, ax=ax[0, 0], pad=0.01, label=r"$V_S$ (m/s)")
        im = ax[0, 1].imshow(np.where(ok, zbm, np.nan), extent=ext, aspect="auto",
                             cmap="viridis", interpolation="nearest")
        ax[0, 1].set_title("(b) depth of the sampled reference below its own model seafloor",
                           fontsize=10)
        fig.colorbar(im, ax=ax[0, 1], pad=0.01, label="m")
        for k, r in enumerate(rels, start=1):
            im = ax[k, 0].imshow(dmask(VS[r]) * 1000, extent=ext, aspect="auto", cmap="turbo",
                                 vmin=a.vs_range[0], vmax=a.vs_range[1], interpolation="nearest")
            ax[k, 0].set_title(rf"({LT[2 * k]}) reference $V_S$ from $V_P$, {RN[r]}", fontsize=10)
            fig.colorbar(im, ax=ax[k, 0], pad=0.01, label=r"$V_S$ (m/s)")
            with np.errstate(invalid="ignore", divide="ignore"):
                pc = dmask(100.0 * (VS[r] - das_s) / das_s)
            im = ax[k, 1].imshow(pc, extent=ext, aspect="auto", cmap="RdBu_r",
                                 vmin=-50, vmax=50, interpolation="nearest")
            if np.isfinite(pc).sum() > 4:
                pcf = np.ma.masked_invalid(pc)
                cs = ax[k, 1].contour(xs, zb, pcf, levels=lv, colors="k", linewidths=0.7,
                                      linestyles=["--" if v < 0 else "-" for v in lv])
                ax[k, 1].clabel(cs, fmt="%+.0f", fontsize=7, inline=True)
                cs0 = ax[k, 1].contour(xs, zb, pcf, levels=[0.0], colors="k", linewidths=1.8)
                ax[k, 1].clabel(cs0, fmt="0", fontsize=7, inline=True)
            ax[k, 1].set_title(rf"({LT[2 * k + 1]}) (reference $-$ DAS)/DAS, {RN[r]}", fontsize=10)
            fig.colorbar(im, ax=ax[k, 1], pad=0.01, label="%")
        for axi in ax.ravel():
            axi.set_facecolor("0.85")
            bends(axi, xs)
        for axi in ax[:, 0]:
            axi.set_ylabel("depth below seafloor (m)")
        ax[-1, 0].set_xlabel("fibre distance (km)")
        ax[-1, 1].set_xlabel("fibre distance (km)")
        fig.tight_layout()
        ff = name(f"{datum}_diff", "png")
        fig.savefig(ff, dpi=250)
        plt.close(fig)
        print(f"  wrote {ff}")

        # 1-D profiles
        pk = a.profiles_km or list(np.linspace(xs[0], xs[-1], 6)[1:-1])
        fig, ax = plt.subplots(1, len(pk), figsize=(3.2 * len(pk), 5.5), sharey=True,
                               squeeze=False)
        for axi, x0 in zip(ax[0], pk):
            i = int(np.argmin(np.abs(xs - x0)))
            axi.fill_betweenx(zb, das["vs_p16_ms"][:, i] * 1000, das["vs_p84_ms"][:, i] * 1000,
                              color="0.8", label="DAS p16-p84")
            axi.plot(das["vs_median_ms"][:, i] * 1000, zb, "k-", lw=2, label="DAS median")
            axi.plot(das["vs_median_conservative_ms"][:, i] * 1000, zb, "k--", lw=1,
                     label="DAS conservative")
            axi.plot(das_s[:, i] * 1000, zb, "k:", lw=1.2, label=f"DAS {a.zsmooth:.0f} m box-car")
            for r in rels:
                axi.plot(VS[r][:, i] * 1000, zb, color=COL[r], lw=1.6, label=r)
            zk = zb[ok[:, i]]
            if zk.size:
                axi.axhspan(zk.max(), zb[-1], color="k", alpha=0.07, lw=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                axi.set_title(f"{xs[i]:.1f} km\nVp ref {np.nanmin(VP[:, i]):.2f}-"
                              f"{np.nanmax(VP[:, i]):.2f} km/s; 0 m bsf = "
                              f"{zbm[0, i]:.0f} m below model sf", fontsize=8)
            axi.set_xlabel("Vs (m/s)")
            axi.set_xlim(0, a.vs_range[1] * 1.2)
            axi.grid(alpha=0.3)
        ax[0, 0].set_ylim(zb[-1], 0)
        ax[0, 0].set_ylabel("depth below seafloor (m); grey = below DAS kernel range")
        ax[0, -1].legend(fontsize=7, loc="lower left")
        fig.suptitle(f"1-D comparison -- datum '{datum}'")
        fig.tight_layout()
        ff = name(f"{datum}_profiles", "png")
        fig.savefig(ff, dpi=130)
        plt.close(fig)
        print(f"  wrote {fc}\n  wrote {fst}\n  wrote {ff}")


if __name__ == "__main__":
    main()
