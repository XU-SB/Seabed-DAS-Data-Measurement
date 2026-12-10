#!/usr/bin/env python3
"""
PUBLICATION-FIGURE VERSION (pub_v1) of nankai_vs_compare_v4.py: identical computation; the
win_model figure (manuscript Figure 10) and the <datum>_win_diff figure (Figure 13) have
publication labels, no title, 250 dpi; file prefix pubfig_nankai_vs_cmp_v4.

Study 1 validation, v4 -- effect of the multi-scale (two-window) merge on the
comparison with the JAMSTEC Nankai 3D model.

Two DAS models are rebuilt from the section CSVs with the SAME rules as
make_vs_model_v15.py (nothing in study1_passive is modified):
  short : 5 km sub-arrays only (vs_section_passive_final1_*.csv)
  ms    : multi-scale = 5 km down to the bottom of its kernel range, below it the
          long sub-arrays (vs_section_passive_long1_*.csv) where they are within
          THEIR kernel range, linear blend over the 25 m above the switch depth
Each cell of 'ms' carries
  source : 0 = 5 km, 1 = 25 m blend, 2 = long window, 3 = long-window extrapolation
  class  : A/B/C/D of the sub-array that supplies it (v15 rule):
           A bias calibrated, chi2/dof <= --chi2-max   B calibrated, chi2/dof > max
           C not calibrated, chi2/dof <= max           D not calibrated, chi2/dof > max
           ("calibrated" = calibration column 'within'; ridge/edge nan = unknown =
           not calibrated; chi2/dof read from the header of the source profile CSV)
Lateral rule (v15): one 1-D profile per sub-array, linear in x between centres at
constant depth below seafloor, held constant beyond the outermost centres; a cell is
within the kernel range only if every profile used for it is.

Reference: Nankai 3D Vp (llzv_extract_v1.py cube), trilinear, datum 'bsl' (default)
or 'model', converted to Vs (Brocher, mud-rock, Hamilton) -- as in v3.

Optional --vs-model: the published v15 CSV; the rebuilt 'ms' model is compared
with it (consistency check of the rebuild).

Output (in --out-dir, never overwritten), prefix nankai_vs_cmp_v4_
  win_subarrays_<stamp>.csv           one row per sub-array: window, range, kernel, class
  win_model_<stamp>.png               DAS short / ms, source map, class map, long/short
  <datum>_win_<stamp>.csv             long format, one row per cell
  <datum>_win_stats_<stamp>.csv       ratio statistics: model x segment x depth bin,
                                      source x class, overlap region
  <datum>_win_diff_<stamp>.png        % difference, without (5 km only) | with long windows
  <datum>_win_groups_<stamp>.png      ratio vs depth (both models), ratio by source/class
  <datum>_win_profiles_<stamp>.png    1-D profiles, both models + reference
"""
import argparse
import csv
import datetime as dt
import glob
import os
import re
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, BoundaryNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from nankai3d_grid_v1 import MINV, B, _fwd, vs_brocher, vs_mudrock  # noqa: E402

STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M")
BENDS_KM = (10.39, 18.10)
REL = ("brocher", "mudrock", "hamilton")
COL = dict(brocher="#1f77b4", mudrock="#2ca02c", hamilton="#d62728")
CLS = ("A", "B", "C", "D")
CLS_COL = ("#1a9850", "#a6d96a", "#fdae61", "#d73027")
SRC_NAME = ("5 km", "blend", "long", "long extrap.")
SRC_COL = ("#4575b4", "#91bfdb", "#fc8d59", "#d9d9d9")


# ================================================================== helpers
def fresh(path):
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 2
    while os.path.exists(f"{stem}_{k}{ext}"):
        k += 1
    return f"{stem}_{k}{ext}"


def newest(p):
    """Path, or the newest file matching a glob pattern."""
    if any(ch in p for ch in "*?["):
        fs = sorted(glob.glob(p), key=os.path.getmtime)
        if not fs:
            raise SystemExit(f"no file matches {p}")
        print(f"{p}\n  -> {fs[-1]}")
        return fs[-1]
    if not os.path.exists(p):
        raise SystemExit(f"not found: {p}")
    return p


def pct(q):
    return np.percentile(q, (16, 50, 84))


def bends(axi, xs, color="k"):
    for b in BENDS_KM:
        if xs[0] < b < xs[-1]:
            axi.axvline(b, color=color, ls="--", lw=0.6)


# ================================================================== Vp -> Vs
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


def convert(vp):
    vp = np.asarray(vp, float)
    with np.errstate(invalid="ignore"):
        return dict(brocher=np.where((vp >= 1.5) & (vp <= 8.0), vs_brocher(vp), np.nan),
                    mudrock=np.where((vp > 1.36) & (vp <= 4.5), vs_mudrock(vp), np.nan),
                    hamilton=vs_hamilton(vp))


# ================================================================== Nankai cube
def column(cube, il, xl):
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
        return np.where(wsum > 0, acc / wsum, np.nan) / 1000.0


def model_seafloor(col, depth, thr):
    k = np.where(np.isfinite(col) & (col > thr))[0]
    if not k.size:
        return np.nan
    k = k[0]
    if k == 0 or not np.isfinite(col[k - 1]):
        return depth[k]
    t = (thr - col[k - 1]) / (col[k] - col[k - 1])
    return depth[k - 1] + np.clip(t, 0.0, 1.0) * (depth[k] - depth[k - 1])


def sample(col, depth, z, thr, zsf=None):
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
    out = np.full(v.shape, np.nan)
    for j in range(len(z)):
        s = v[np.abs(z - z[j]) <= width / 2]
        s = s[np.isfinite(s)]
        if s.size and np.isfinite(v[j]):
            out[j] = s.mean()
    return out


# ================================================================== DAS sections
def read_section(fn, side_max):
    lines = [l for l in open(fn) if not (l.startswith("#") or l.startswith('"#'))]
    rows = list(csv.DictReader(lines))
    prof = {}
    for r in rows:
        prof.setdefault((float(r["x0_km"]), float(r["x1_km"])), []).append(r)
    sdir = os.path.dirname(os.path.abspath(fn))
    out = []
    for (x0, x1), rr in prof.items():
        g = lambda k: np.array([float(r[k]) for r in rr])
        ratio = rr[0].get("ridge_edge_ratio", "nan").strip()
        cal = "unknown" if ratio.lower() in ("nan", "") else rr[0].get("calibration", "unknown")
        chi2 = np.nan
        src = rr[0].get("source", "").strip()
        sp = src if os.path.isabs(src) else os.path.join(sdir, src)
        found = bool(src) and os.path.exists(sp)
        if found:
            h0 = open(sp).readline()
            m = re.search(r"chi2/dof \(beta mid\) ([\d.]+)", h0)
            chi2 = float(m.group(1)) if m else np.nan
            m = re.search(r"# from (\S+?);", h0)
            if m and m.group(1).startswith("fkfit"):
                fk = os.path.join(sdir, m.group(1))
                if os.path.exists(fk):
                    m2 = re.search(r"side check ([\d.]+) %", open(fk).read(3000))
                    if m2:
                        cal = "within" if float(m2.group(1)) <= side_max else "OUTSIDE"
        z = g("depth_m")
        o = np.argsort(z)
        out.append(dict(x0=x0, x1=x1, xc=0.5 * (x0 + x1), z=z[o], chi2=chi2, cal=cal,
                        ratio=ratio, found=found,
                        med=g("vs_median_ms")[o], lo=g("vs_p16_ms")[o], hi=g("vs_p84_ms")[o],
                        cons=g("vs_median_conservative_ms")[o],
                        ok=(g("within_kernel_range") > 0)[o]))
    out.sort(key=lambda d: d["xc"])
    return out


def classify(d, chi2_max):
    good = not (np.isfinite(d["chi2"]) and d["chi2"] > chi2_max)
    if d["cal"] == "within":
        return 0 if good else 1
    return 2 if good else 3


def tile_class(prs, x, chi2_max):
    """v15 tiles: each x belongs to the sub-array whose tile (half-way to the
    neighbouring centres, or its own end) contains it."""
    prs = sorted(prs, key=lambda d: d["xc"])
    cid = np.full(len(x), -1)
    for i, d in enumerate(prs):
        l = d["x0"] if i == 0 or prs[i - 1]["x1"] <= d["x0"] else 0.5 * (prs[i - 1]["xc"] + d["xc"])
        r = (d["x1"] if i == len(prs) - 1 or prs[i + 1]["x0"] >= d["x1"]
             else 0.5 * (prs[i + 1]["xc"] + d["xc"]))
        cid[(x >= l - 1e-9) & (x <= r + 1e-9)] = classify(d, chi2_max)
    return cid


def lateral(prs, x):
    """v15 lateral interpolation; arrays (nx, nz) on the section depth grid."""
    xc = np.array([d["xc"] for d in prs])
    M = {k: np.array([d[k] for d in prs]) for k in ("med", "lo", "hi", "cons")}
    OK = np.array([d["ok"] for d in prs])
    nz = OK.shape[1]
    V = {k: np.full((len(x), nz), np.nan) for k in M}
    ok = np.zeros((len(x), nz), bool)
    cov = np.zeros(len(x), bool)
    for d in prs:
        cov |= (x >= d["x0"] - 1e-9) & (x <= d["x1"] + 1e-9)
    for i, xi in enumerate(x):
        if not cov[i]:
            continue
        j = np.searchsorted(xc, xi)
        if j == 0 or j == len(xc):
            jj, w = [min(j, len(xc) - 1)], [1.0]
        else:
            t = (xi - xc[j - 1]) / (xc[j] - xc[j - 1])
            jj, w = [j - 1, j], [1 - t, t]
        for k in M:
            V[k][i] = sum(wi * M[k][ji] for ji, wi in zip(jj, w))
        ok[i] = np.all(OK[jj], axis=0)
    return V, ok


def merge(Vs, oks, VL, okL, zsf):
    """v15 multi-scale merge; returns merged V, ok, source, switch depth."""
    K = ("med", "lo", "hi", "cons")
    V = {k: Vs[k].copy() for k in K}
    ok = oks.copy()
    src = np.where(np.isfinite(Vs["med"]), 0, -1)
    trans = np.full(Vs["med"].shape[0], np.nan)
    for i in range(len(trans)):
        if not oks[i].any() or not okL[i].any():
            continue
        zs = zsf[oks[i]].max()
        deep = (zsf > zs) & okL[i]
        if not deep.any():
            continue
        trans[i] = zs
        bl = (zsf > zs - 25) & (zsf <= zs) & okL[i]
        wgt = (zsf[bl] - (zs - 25)) / 25.0
        for k in K:
            V[k][i, bl] = (1 - wgt) * V[k][i, bl] + wgt * VL[k][i, bl]
            V[k][i, deep] = VL[k][i, deep]
        ok[i, deep] = True
        src[i, bl] = 1
        src[i, deep] = 2
        below = zsf > zsf[okL[i]].max()
        for k in K:
            V[k][i, below] = VL[k][i, below]
        src[i, below] = 3
    return V, ok, src, trans


def to_grid(a, zsf, zb, kind="f"):
    """(nx, nz_section) -> (nz_grid, nx) on the regular bsf grid zb."""
    out = np.full((len(zb), a.shape[0]), np.nan if kind == "f" else -1,
                  dtype=float if kind == "f" else int)
    inside = (zb >= zsf[0]) & (zb <= zsf[-1])
    idx = np.clip(np.round(np.interp(zb, zsf, np.arange(len(zsf)))).astype(int), 0, len(zsf) - 1)
    for i in range(a.shape[0]):
        if kind == "f":
            out[:, i] = np.interp(zb, zsf, a[i], left=np.nan, right=np.nan)
        elif kind == "b":
            out[:, i] = np.where(inside, np.interp(zb, zsf, a[i].astype(float)) > 0.999, 0)
        else:
            out[:, i] = np.where(inside, a[i][idx], -1)
    return out.astype(bool) if kind == "b" else out


def read_vs15(fn):
    """published v15 CSV -> {x: (zbsf, vs_median_ms)} for sediment cells."""
    lines = [l for l in open(fn) if not (l.startswith("#") or l.startswith('"#'))]
    d = {}
    for r in csv.DictReader(lines):
        if r["medium"] != "sediment":
            continue
        d.setdefault(round(float(r["fibre_km"]), 3), []).append(
            (float(r["depth_bsf_m"]), float(r["vs_median_ms"])))
    return {k: np.array(sorted(v)) for k, v in d.items()}


# ================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--csv-short", required=True,
                    help="vs_section_passive_final1_*.csv (glob allowed: newest is used)")
    ap.add_argument("--csv-long", required=True,
                    help="vs_section_passive_long1_*.csv (glob allowed: newest is used)")
    ap.add_argument("--vs-model", default="", help="published v15 CSV, consistency check")
    ap.add_argument("--datum", nargs="+", choices=["bsl", "model"], default=["bsl"])
    ap.add_argument("--rels", nargs="+", choices=list(REL), default=["brocher", "hamilton"],
                    help="relations drawn in the figures (all three are in the CSVs)")
    ap.add_argument("--chi2-max", type=float, default=3.0)
    ap.add_argument("--side-max", type=float, default=5.0)
    ap.add_argument("--dx", type=float, default=0.1)
    ap.add_argument("--dz", type=float, default=5.0)
    ap.add_argument("--zmax", type=float, default=500.0, help="max depth below seafloor, m")
    ap.add_argument("--zbins", type=float, nargs="+", default=[0, 50, 100, 200, 300, 400, 500])
    ap.add_argument("--xseg", type=float, nargs="+", default=[10.39, 18.10, 25.0, 35.0])
    ap.add_argument("--zsmooth", type=float, default=100.0)
    ap.add_argument("--vw-thr", type=float, default=1.52)
    ap.add_argument("--pc-levels", type=float, nargs="+",
                    default=[-50, -30, -20, -10, 10, 20, 30, 50])
    ap.add_argument("--profiles-km", type=float, nargs="+", default=None)
    ap.add_argument("--vs-range", type=float, nargs=2, default=[150.0, 900.0])
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tg = f"_{a.tag}" if a.tag else ""
    name = lambda s, ext: fresh(os.path.join(a.out_dir, f"pubfig_nankai_vs_cmp_v4{tg}_{s}_{STAMP}.{ext}"))
    rels_all = list(REL)
    rels = a.rels

    # ------------------------------------------------------------ DAS sections
    fs, fl = newest(a.csv_short), newest(a.csv_long)
    pr, prL = read_section(fs, a.side_max), read_section(fl, a.side_max)
    zsf = pr[0]["z"]
    for d in pr + prL:
        if not np.allclose(d["z"], zsf):
            raise SystemExit("profiles have different depth grids")
    fsub = name("win_subarrays", "csv")
    with open(fsub, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["window", "x0_km", "x1_km", "length_km", "kernel_top_m", "kernel_bottom_m",
                    "ridge_edge", "calibration", "chi2_dof", "class", "source_found"])
        for lab, prs in (("5km", pr), ("long", prL)):
            print(f"\n{lab} sub-arrays ({len(prs)}):")
            for d in prs:
                zk = d["z"][d["ok"]]
                c = CLS[classify(d, a.chi2_max)]
                print(f"  {d['x0']:6.2f}-{d['x1']:6.2f} km  L {d['x1'] - d['x0']:5.2f}  kernel "
                      f"{zk.min():4.0f}-{zk.max():4.0f} m  ridge/edge {d['ratio']:>6s}  "
                      f"{d['cal']:8s} chi2/dof {d['chi2']:5.2f}  class {c}"
                      + ("" if d["found"] else "  (source CSV not found: chi2 unknown)"))
                w.writerow([lab, d["x0"], d["x1"], f"{d['x1'] - d['x0']:.2f}", f"{zk.min():.0f}",
                            f"{zk.max():.0f}", d["ratio"], d["cal"], f"{d['chi2']:.3f}", c,
                            int(d["found"])])
    nmiss = sum(not d["found"] for d in pr + prL)
    if nmiss:
        print(f"WARNING: {nmiss} source profile CSVs not found -> chi2 unknown -> counted as fit good")

    xmin, xmax = min(d["x0"] for d in pr), max(d["x1"] for d in pr)
    xs = np.arange(xmin, xmax + 1e-9, a.dx)
    Vs_, oks_ = lateral(pr, xs)
    VL_, okL_ = lateral(prL, xs)
    Vm_, okm_, src_, trans = merge(Vs_, oks_, VL_, okL_, zsf)
    cS, cL = tile_class(pr, xs, a.chi2_max), tile_class(prL, xs, a.chi2_max)
    cls_ = np.where(src_ >= 2, cL[:, None], cS[:, None])
    cls_[src_ < 0] = -1

    zb = np.arange(0.0, min(a.zmax, zsf[-1]) + 1e-6, a.dz)
    G = lambda arr, k="f": to_grid(arr, zsf, zb, k)
    das = dict(short={k: G(Vs_[k]) / 1000 for k in Vs_}, ms={k: G(Vm_[k]) / 1000 for k in Vm_},
               long={k: G(VL_[k]) / 1000 for k in VL_})
    OK = dict(short=G(oks_, "b"), ms=G(okm_, "b"), long=G(okL_, "b"))
    SRC, CL = G(src_, "i"), G(cls_, "i")
    with np.errstate(invalid="ignore"):
        ov = OK["short"] & OK["long"] & (zb[:, None] >= 50)
        rls = das["long"]["med"] / das["short"]["med"]
    print(f"\ngrid {len(xs)} x {xs[0]:.2f}-{xs[-1]:.2f} km, depth bsf 0-{zb[-1]:.0f} m")
    for k in ("short", "ms"):
        kb = [zb[OK[k][:, i]].max() for i in range(len(xs)) if OK[k][:, i].any()]
        print(f"  {k:5s}: kernel-range bottom {min(kb):.0f}-{max(kb):.0f} m (median "
              f"{np.median(kb):.0f}), {OK[k].sum()} cells within the kernel range")
    print(f"  long windows used below the 5 km kernel range at {np.isfinite(trans).sum()} of "
          f"{len(xs)} x; switch depth {np.nanmin(trans):.0f}-{np.nanmax(trans):.0f} m")
    if ov.any():
        p = pct(rls[ov])
        print(f"  long/short Vs where both within kernel (>= 50 m): median {p[1]:.3f} "
              f"[{p[0]:.3f}-{p[2]:.3f}], N {ov.sum()}")

    if a.vs_model:
        v15 = read_vs15(newest(a.vs_model))
        dif = []
        for i, x in enumerate(xs):
            c = v15.get(round(x, 3))
            if c is None:
                continue
            ref = np.interp(zb, c[:, 0], c[:, 1], left=np.nan, right=np.nan) / 1000
            m = np.isfinite(ref) & np.isfinite(das["ms"]["med"][:, i]) & (zb >= 5)
            dif.append(np.abs(das["ms"]["med"][m, i] / ref[m] - 1))
        dif = np.concatenate(dif) if dif else np.array([])
        if dif.size:
            print(f"  rebuild vs published v15: |rel. diff| median {100 * np.median(dif):.2f} %, "
                  f"99 % {100 * np.percentile(dif, 99):.2f} % (N {dif.size}; >1 % means the "
                  f"rebuild differs -- tell me)")

    for k in ("short", "ms"):
        das[k]["smooth"] = np.full_like(das[k]["med"], np.nan)
        for i in range(len(xs)):
            das[k]["smooth"][:, i] = boxcar(das[k]["med"][:, i], zb, a.zsmooth)

    # ------------------------------------------------------------ figure: DAS models
    ext = [xs[0], xs[-1], zb[-1], zb[0]]
    kb_s = np.array([zb[OK["short"][:, i]].max() if OK["short"][:, i].any() else np.nan
                     for i in range(len(xs))])
    kb_m = np.array([zb[OK["ms"][:, i]].max() if OK["ms"][:, i].any() else np.nan
                     for i in range(len(xs))])
    fig, ax = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
    plt.rcParams.update({"font.size": 10})
    for axi, k, t in ((ax[0], "short", r"(a) $V_S$ from the 5 km sub-arrays only"),
                      (ax[1], "ms", r"(b) multi-aperture model")):
        im = axi.imshow(das[k]["med"] * 1000, extent=ext, aspect="auto", cmap="turbo",
                        vmin=a.vs_range[0], vmax=a.vs_range[1], interpolation="nearest")
        axi.contourf(xs, zb, (~OK[k] & np.isfinite(das[k]["med"])).astype(float),
                     levels=[0.5, 1.5], colors="none", hatches=["////"])
        cs = axi.contour(xs, zb, np.where(OK[k], das[k]["med"] * 1000, np.nan),
                         levels=np.arange(200, 1000, 100), colors="k", linewidths=0.5)
        axi.clabel(cs, fmt="%d", fontsize=6)
        fig.colorbar(im, ax=axi, pad=0.01, label=r"$V_S$ (m/s)")
        axi.set_title(t + "; hatched: outside the kernel range", fontsize=10)
    ax[1].plot(xs, trans, "m--", lw=1.4, label="switch depth")
    ax[1].legend(fontsize=7, loc="lower right")
    im = ax[2].imshow(np.where(SRC >= 0, SRC, np.nan), extent=ext, aspect="auto",
                      cmap=ListedColormap(SRC_COL), norm=BoundaryNorm(np.arange(-0.5, 4), 4),
                      interpolation="nearest")
    ax[2].set_title("(c) source of each cell in the multi-aperture model", fontsize=10)
    SRC_LEG = ("5 km", "25 m blend", "long sub-array", "long, extrapolated")
    ax[2].legend(handles=[Patch(color=c, label=n) for c, n in zip(SRC_COL, SRC_LEG)],
                 fontsize=7, loc="lower right", ncol=4)
    ax[3].imshow(np.where(CL >= 0, CL, np.nan), extent=ext, aspect="auto",
                 cmap=ListedColormap(CLS_COL), norm=BoundaryNorm(np.arange(-0.5, 4), 4),
                 interpolation="nearest")
    ax[3].contourf(xs, zb, (~OK["ms"] & (CL >= 0)).astype(float), levels=[0.5, 1.5],
                   colors="none", hatches=["////"])
    ax[3].plot(xs, trans, "k--", lw=1.0)
    ax[3].set_title("(d) reliability class of the supplying sub-array; hatched: outside the "
                    "kernel range", fontsize=10)
    ax[3].legend(handles=[Patch(color=c, label=n) for c, n in zip(CLS_COL, CLS)],
                 fontsize=7, loc="lower right", ncol=4)
    with np.errstate(invalid="ignore"):
        q = np.where(ov, np.log2(rls), np.nan)
    im = ax[4].imshow(q, extent=ext, aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=0.3,
                      interpolation="nearest")
    cb = fig.colorbar(im, ax=ax[4], pad=0.01, ticks=np.log2([0.85, 0.93, 1, 1.07, 1.17]))
    cb.ax.set_yticklabels(["0.85", "0.93", "1", "1.07", "1.17"])
    ax[4].set_title(r"(e) long / 5 km $V_S$ where both are within their kernel ranges "
                    r"($\geq$ 50 m)", fontsize=10)
    for axi in ax:
        axi.set_facecolor("0.85")
        axi.set_ylabel("depth below\nseafloor (m)")
        bends(axi, xs)
    for axi in ax[2:4]:
        fig.colorbar(plt.cm.ScalarMappable(), ax=axi, pad=0.01).ax.set_visible(False)
    ax[-1].set_xlabel("fibre distance (km)")
    fig.tight_layout()
    ff = name("win_model", "png")
    fig.savefig(ff, dpi=250)
    plt.close(fig)
    print(f"wrote {fsub}\nwrote {ff}")

    # ------------------------------------------------------------ reference
    d = np.load(a.cube)
    cube = dict(vp=d["vp"], il=d["il"], xl=d["xl"])
    depth = d["depth"].astype(float)
    gk, glon, glat, gdep = (np.array([float(r[k]) for r in csv.DictReader(open(a.geometry))])
                            for k in ("fibre_km", "lon", "lat", "depth_m"))
    lon, lat, bathy = np.interp(xs, gk, glon), np.interp(xs, gk, glat), np.interp(xs, gk, gdep)
    gx, gy = _fwd.transform(lon, lat)
    xl, il = MINV @ np.vstack([np.asarray(gx) - B[0], np.asarray(gy) - B[1]])
    cols = [column(cube, il[i], xl[i]) for i in range(len(xs))]
    if any(c is None for c in cols):
        print("WARNING: some columns outside the cube")
    zmsf = np.array([model_seafloor(c, depth, a.vw_thr) if c is not None else np.nan
                     for c in cols])

    segs = [(lo, hi) for lo, hi in zip(a.xseg[:-1], a.xseg[1:]) if hi > xs[0] and lo < xs[-1]]
    segs.append((xs[0] - 1e-6, xs[-1] + 1e-6))
    seglab = lambda s: ("all" if s == segs[-1]
                        else f"{max(s[0], xs[0]):.1f}-{min(s[1], xs[-1]):.1f} km")

    for datum in a.datum:
        VP = np.full((len(zb), len(xs)), np.nan)
        for i, c in enumerate(cols):
            if c is None:
                continue
            if datum == "model":
                if np.isfinite(zmsf[i]):
                    VP[:, i] = sample(c, depth, zmsf[i] + zb, a.vw_thr, zmsf[i])
            else:
                VP[:, i] = sample(c, depth, bathy[i] + zb, a.vw_thr)
        VS = convert(VP)
        shift = np.zeros(len(xs)) if datum == "model" else (bathy - zmsf)
        zbm = zb[:, None] + shift[None, :]
        print(f"\n=================== datum {datum} ===================")

        # ---------------------------------------------- long CSV
        fc = name(f"{datum}_win", "csv")
        with open(fc, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([f"# datum {datum}; short {os.path.basename(fs)}; long "
                        f"{os.path.basename(fl)}; zsmooth {a.zsmooth} m; chi2_max {a.chi2_max}"])
            w.writerow(["fibre_km", "depth_bsf_m", "z_below_model_sf_m", "vp_ref_kms"] +
                       [f"vs_{r}_kms" for r in rels_all] +
                       ["short_med_kms", "short_smooth_kms", "short_ok",
                        "ms_med_kms", "ms_p16_kms", "ms_p84_kms", "ms_smooth_kms", "ms_ok",
                        "ms_source", "ms_class", "long_med_kms", "long_ok"])
            for i in range(len(xs)):
                for j in range(len(zb)):
                    if not np.isfinite(das["ms"]["med"][j, i]):
                        continue
                    f3 = lambda v: f"{v:.3f}"
                    w.writerow([f"{xs[i]:.3f}", f"{zb[j]:.0f}", f"{zbm[j, i]:.0f}",
                                f3(VP[j, i])] + [f3(VS[r][j, i]) for r in rels_all] +
                               [f3(das["short"]["med"][j, i]), f3(das["short"]["smooth"][j, i]),
                                int(OK["short"][j, i]),
                                f3(das["ms"]["med"][j, i]), f3(das["ms"]["lo"][j, i]),
                                f3(das["ms"]["hi"][j, i]), f3(das["ms"]["smooth"][j, i]),
                                int(OK["ms"][j, i]),
                                SRC_NAME[SRC[j, i]] if SRC[j, i] >= 0 else "",
                                CLS[CL[j, i]] if CL[j, i] >= 0 else "",
                                f3(das["long"]["med"][j, i]), int(OK["long"][j, i])])

        # ---------------------------------------------- statistics
        fst = name(f"{datum}_win_stats", "csv")
        st = open(fst, "w", newline="")
        W = csv.writer(st)
        W.writerow(["table", "model", "group", "z0_m", "z1_m", "relation", "n",
                    "ratio_median", "ratio_p16", "ratio_p84"])

        def stat(m, r, dv):
            mm = m & np.isfinite(VS[r]) & np.isfinite(dv)
            if not mm.any():
                return None
            return mm.sum(), pct(VS[r][mm] / dv[mm])

        cell = lambda s: (f"{s[1][1]:5.2f} [{s[1][0]:.2f}-{s[1][2]:.2f}] {s[0]:5d}"
                          if s else f"{'--':>23s}")

        print(f"(1) WITHOUT (5 km only) vs WITH long windows: ratio ref / DAS "
              f"{a.zsmooth:.0f} m box-car, kernel range of each model, median [16-84 %] N")
        for sg in segs:
            mx = (xs >= sg[0]) & (xs < sg[1])
            print(f"  --- segment {seglab(sg)}")
            print(f"  {'bin (m)':>9s} | " + " ".join(f"{'5km ' + r:>23s}" for r in rels) +
                  " | " + " ".join(f"{'ms ' + r:>23s}" for r in rels))
            for z0, z1 in zip(a.zbins[:-1], a.zbins[1:]):
                mz = ((zb >= z0) & (zb < z1))[:, None] & mx[None, :]
                parts = {}
                for mod in ("short", "ms"):
                    for r in rels_all:
                        s = stat(mz & OK[mod], r, das[mod]["smooth"])
                        parts[mod, r] = s
                        W.writerow(["1", mod, seglab(sg), z0, z1, r] +
                                   ([s[0], f"{s[1][1]:.3f}", f"{s[1][0]:.3f}", f"{s[1][2]:.3f}"]
                                    if s else [0, "", "", ""]))
                print(f"  {z0:4.0f}-{z1:<4.0f} | " +
                      " ".join(cell(parts["short", r]) for r in rels) + " | " +
                      " ".join(cell(parts["ms", r]) for r in rels))

        print(f"\n(2) multi-scale model by source and class (all depths in the kernel range)")
        print(f"  {'group':>14s} " + " ".join(f"{r:>23s}" for r in rels))
        groups = []
        for sv, sn in ((0, "5 km"), (2, "long")):
            for ci, cn in enumerate(CLS):
                m = OK["ms"] & (SRC == sv) & (CL == ci)
                if m.sum() < 10:
                    continue
                g = f"{sn} {cn}"
                res = {}
                for r in rels_all:
                    s = stat(m, r, das["ms"]["smooth"])
                    res[r] = s
                    W.writerow(["2", "ms", g, "", "", r] +
                               ([s[0], f"{s[1][1]:.3f}", f"{s[1][0]:.3f}", f"{s[1][2]:.3f}"]
                                if s else [0, "", "", ""]))
                groups.append((g, res))
                print(f"  {g:>14s} " + " ".join(cell(res[r]) for r in rels))

        print(f"\n(3) overlap (both windows within their kernel ranges, >= 50 m): "
              f"which window agrees better with the reference?")
        lsm = np.full_like(das["long"]["med"], np.nan)
        for i in range(len(xs)):
            lsm[:, i] = boxcar(das["long"]["med"][:, i], zb, a.zsmooth)
        print(f"  {'bin (m)':>9s} " + " ".join(f"{'ref/5km ' + r:>23s} {'ref/long ' + r:>23s}"
                                                for r in rels))
        for z0, z1 in zip(a.zbins[:-1], a.zbins[1:]):
            m = ov & ((zb >= z0) & (zb < z1))[:, None]
            line = f"  {z0:4.0f}-{z1:<4.0f} "
            for r in rels_all:
                s1, s2 = stat(m, r, das["short"]["smooth"]), stat(m, r, lsm)
                for lab, s in (("5km", s1), ("long", s2)):
                    W.writerow(["3", lab, "overlap", z0, z1, r] +
                               ([s[0], f"{s[1][1]:.3f}", f"{s[1][0]:.3f}", f"{s[1][2]:.3f}"]
                                if s else [0, "", "", ""]))
                if r in rels:
                    line += f"{cell(s1)} {cell(s2)} "
            print(line)
        st.close()

        # ---------------------------------------------- figure: % difference
        lv = sorted(set(v for v in a.pc_levels if v != 0))
        fig, ax = plt.subplots(len(rels) + 1, 2, figsize=(16, 2.8 * (len(rels) + 1)),
                               sharex=True, sharey=True)
        RN = {"brocher": "Brocher (2005)", "mudrock": "mudrock line", "hamilton": "Hamilton (1979)"}
        LT = "abcdefghij"
        plt.rcParams.update({"font.size": 10})
        for c, mod, t in ((0, "short", "5 km sub-arrays only"),
                          (1, "ms", "multi-aperture model")):
            im = ax[0, c].imshow(np.where(OK[mod], das[mod]["smooth"], np.nan) * 1000, extent=ext,
                                 aspect="auto", cmap="turbo", vmin=a.vs_range[0],
                                 vmax=a.vs_range[1], interpolation="nearest")
            ax[0, c].set_title(rf"({LT[c]}) DAS $V_S$, {a.zsmooth:.0f} m boxcar: {t}", fontsize=10)
            fig.colorbar(im, ax=ax[0, c], pad=0.01, label=r"$V_S$ (m/s)")
            for k, r in enumerate(rels, start=1):
                with np.errstate(invalid="ignore", divide="ignore"):
                    pc = np.where(OK[mod], 100 * (VS[r] - das[mod]["smooth"]) / das[mod]["smooth"],
                                  np.nan)
                im = ax[k, c].imshow(pc, extent=ext, aspect="auto", cmap="RdBu_r", vmin=-50,
                                     vmax=50, interpolation="nearest")
                if np.isfinite(pc).sum() > 4:
                    pcm = np.ma.masked_invalid(pc)
                    cs = ax[k, c].contour(xs, zb, pcm, levels=lv, colors="k", linewidths=0.6,
                                          linestyles=["--" if v < 0 else "-" for v in lv])
                    ax[k, c].clabel(cs, fmt="%+.0f", fontsize=6, inline=True)
                    cs = ax[k, c].contour(xs, zb, pcm, levels=[0.0], colors="k", linewidths=1.6)
                    ax[k, c].clabel(cs, fmt="0", fontsize=6, inline=True)
                ax[k, c].set_title(rf"({LT[2 * k + c]}) (reference $-$ DAS)/DAS, {RN[r]}: {t}",
                                   fontsize=10)
                fig.colorbar(im, ax=ax[k, c], pad=0.01, label="%")
        for axi in ax[:, 1]:
            axi.plot(xs, trans, "m--", lw=1.3)
        for axi in ax[:, 0]:
            axi.plot(xs, kb_s, "m:", lw=1.3)
            axi.set_ylabel("depth below seafloor (m)")
        for axi in ax.ravel():
            axi.set_facecolor("0.85")
            bends(axi, xs)
        ax[-1, 0].set_xlabel("fibre distance (km)")
        ax[-1, 1].set_xlabel("fibre distance (km)")
        fig.tight_layout()
        ff = name(f"{datum}_win_diff", "png")
        fig.savefig(ff, dpi=250)
        plt.close(fig)
        print(f"wrote {fc}\nwrote {fst}\nwrote {ff}")

        # ---------------------------------------------- figure: groups
        fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw=dict(width_ratios=[1, 1.6]))
        for r in rels:
            for mod, ls in (("short", "--"), ("ms", "-")):
                med, lo, hi = (np.full(len(zb), np.nan) for _ in range(3))
                for j in range(len(zb)):
                    m = OK[mod][j] & np.isfinite(VS[r][j]) & np.isfinite(das[mod]["smooth"][j])
                    if m.sum() >= 5:
                        lo[j], med[j], hi[j] = pct(VS[r][j, m] / das[mod]["smooth"][j, m])
                ax[0].plot(med, zb, ls, color=COL[r], lw=1.6,
                           label=f"{r}, {'5 km only' if mod == 'short' else 'multi-scale'}")
                if mod == "ms":
                    ax[0].fill_betweenx(zb, lo, hi, color=COL[r], alpha=0.12, lw=0)
        ax[0].axvline(1, color="k", lw=0.8)
        ax[0].axvspan(0.9, 1.1, color="k", alpha=0.06)
        ax[0].axhspan(np.nanmin(trans), np.nanmax(trans), color="m", alpha=0.08,
                      label="switch-depth range")
        ax[0].set_ylim(zb[-1], 0)
        ax[0].set_xlim(0.4, 2.0)
        ax[0].set_xscale("log")
        ax[0].set_xticks([0.5, 0.7, 0.9, 1, 1.1, 1.5, 2])
        ax[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax[0].get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[0].set_xlabel("ref / DAS (median over x; band = 16-84 %, multi-scale)")
        ax[0].set_ylabel("depth bsf (m)")
        ax[0].set_title("(a) ratio vs depth, with and without long windows", fontsize=9)
        ax[0].legend(fontsize=7, loc="lower right")
        ax[0].grid(alpha=0.3)
        nr = len(rels)
        for gi, (g, res) in enumerate(groups):
            ci = CLS.index(g.split()[-1])
            for k, r in enumerate(rels):
                s = res[r]
                if not s:
                    continue
                xp = gi + (k - (nr - 1) / 2) * 0.25
                ax[1].errorbar(xp, s[1][1], yerr=[[s[1][1] - s[1][0]], [s[1][2] - s[1][1]]],
                               fmt="o", color=COL[r], ms=5, capsize=3,
                               label=r if gi == 0 else None)
            ax[1].axvspan(gi - 0.45, gi + 0.45, color=CLS_COL[ci], alpha=0.25, lw=0)
            ax[1].text(gi, 0.42, f"N {res[rels[0]][0] if res[rels[0]] else 0}", ha="center",
                       fontsize=7)
        ax[1].set_xticks(range(len(groups)))
        ax[1].set_xticklabels([g for g, _ in groups], fontsize=8)
        ax[1].axhline(1, color="k", lw=0.8)
        ax[1].axhspan(0.9, 1.1, color="k", alpha=0.06)
        ax[1].set_ylim(0.4, 2.0)
        ax[1].set_yscale("log")
        ax[1].set_yticks([0.5, 0.7, 0.9, 1, 1.1, 1.5, 2])
        ax[1].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax[1].get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[1].set_ylabel("ref / DAS, median [16-84 %]")
        ax[1].set_title("(b) multi-scale model by window and reliability class "
                        "(background = class colour)", fontsize=9)
        ax[1].legend(fontsize=7)
        ax[1].grid(alpha=0.3, axis="y")
        fig.suptitle(f"agreement with the Nankai reference -- datum '{datum}'")
        fig.tight_layout()
        ff = name(f"{datum}_win_groups", "png")
        fig.savefig(ff, dpi=130)
        plt.close(fig)
        print(f"wrote {ff}")

        # ---------------------------------------------- figure: profiles
        pk = a.profiles_km or list(np.linspace(xs[0], xs[-1], 8)[1:-1])
        fig, ax = plt.subplots(1, len(pk), figsize=(3.2 * len(pk), 6), sharey=True, squeeze=False)
        for axi, x0 in zip(ax[0], pk):
            i = int(np.argmin(np.abs(xs - x0)))
            m = OK["ms"][:, i]
            axi.fill_betweenx(zb, np.where(m, das["ms"]["lo"][:, i], np.nan) * 1000,
                              np.where(m, das["ms"]["hi"][:, i], np.nan) * 1000,
                              color="0.8", label="ms p16-p84")
            axi.plot(np.where(m, das["ms"]["med"][:, i], np.nan) * 1000, zb, "k-", lw=2,
                     label="multi-scale (with long)")
            ms_ = OK["short"][:, i]
            axi.plot(np.where(ms_, das["short"]["med"][:, i], np.nan) * 1000, zb, "--",
                     color="0.35", lw=1.4, label="5 km only (without)")
            axi.plot(np.where(~ms_, das["short"]["med"][:, i], np.nan) * 1000, zb, ":",
                     color="0.35", lw=1.0, label="5 km, extrapolated")
            for r in rels:
                axi.plot(VS[r][:, i] * 1000, zb, color=COL[r], lw=1.5, label=r)
            if np.isfinite(trans[i]):
                axi.axhline(trans[i], color="m", ls="--", lw=1)
            axi.set_title(f"{xs[i]:.1f} km  class 5km {CLS[cS[i]] if cS[i] >= 0 else '-'} / "
                          f"long {CLS[cL[i]] if cL[i] >= 0 else '-'}\n0 m bsf = {zbm[0, i]:.0f} m "
                          "below model sf", fontsize=8)
            axi.set_xlabel("Vs (m/s)")
            axi.set_xlim(0, a.vs_range[1] * 1.1)
            axi.grid(alpha=0.3)
        ax[0, 0].set_ylim(zb[-1], 0)
        ax[0, 0].set_ylabel("depth bsf (m); magenta = switch depth")
        ax[0, -1].legend(fontsize=6, loc="lower left")
        fig.suptitle(f"1-D: with / without long windows vs Nankai reference -- datum '{datum}'")
        fig.tight_layout()
        ff = name(f"{datum}_win_profiles", "png")
        fig.savefig(ff, dpi=130)
        plt.close(fig)
        print(f"wrote {ff}")


if __name__ == "__main__":
    main()
