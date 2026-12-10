#!/usr/bin/env python3
"""
PUBLICATION-FIGURE VERSION (pub_v1) of pick_fundamental_v3_5.py: identical picking (seeded
bootstrap, same defaults); only the figure labels differ, and the outputs are named
pubfig_fundamental_*.csv / .png (250 dpi) so that no other script picks them up.
Used for manuscript Figure 7 via replot_pick_pub_v1.py.

Muroto DAS -- Task 1, step 5: pick the FUNDAMENTAL mode inside a corridor,
with an error bar, and show how it converges with record length.

Why a corridor.  Two automatic ridge pickers (first maximum above the edge
reaching 0.5 of the column; slowest prominent maximum above the gauge limit)
both hopped, bin by bin, between the fundamental and the brighter branch
above it, and the second also locked onto wiggles just above the gauge mask.
Automatic branch selection is not reliable on this data.  The fundamental is
therefore picked only inside a corridor of +-(--width) around a GUIDE curve,
and every frequency where the corridor does not contain one clear interior
maximum is refused, not guessed.

The guide.  The fundamental (mode 0) of a model water + Vs = A (z + 5 m)^b,
from mode_id.py's H_slow fit for the same array and day (--guide A b), or any
(f, c) table (--guide-csv).  It only centres the corridor; the pick comes
from the data.  The corridor is drawn on the figure: check it.

Two estimates per frequency, because both are biased and in opposite senses:
  ridge   the corridor maximum.  For azimuthally isotropic noise the f-k power
          of a mode peaks at its true phase velocity; with a dominant
          oblique direction the peak moves UP (c / cos theta).
  edge    the first velocity where the column exceeds --edge (0.25) of its
          maximum.  Biased DOWN by the array response: with a Hann taper the
          k-main-lobe half-width at -6 dB is ~1/L, so
              edge_corr = edge / (1 - edge / (f L)),   L = array length.
          The correction assumes the column maximum is the mode's own peak.
The bias of each is not known yet: it is the next step (synthetic test with
the real array lengths and several azimuth distributions).  Until then
report both; do not invert either alone.

Quotable, all must hold:
  * one interior maximum in the corridor (not on its boundary, no second
    maximum of at least --second of the first)
  * ridge > --clear x the gauge 0.5 contour; ridge spans >= 4 k-bins
  * bootstrap 16-84 % half-range <= --max-rel; no branch hop
    (|pick - running median| > --hop-tol)

v3.4 -- the MEASUREMENT is the corrected edge, not the ridge.
Synthetic test B on the TARGET geometry (7.5 km, 10 m, G 104 m, two modes,
1 h each; scratchpad make_syn_bias.py) gave, median over 0.6-1.1 Hz:
    noise field                         ridge/true  edge_c/true  ridge/edge_c
    isotropic                             1.040       1.040        1.00
    isotropic, +-10 % linear gradient     1.042       1.038        1.01
    isotropic, 25 % step mid-array        1.24        1.18         1.02  (tracks the fast half)
    50 % isotropic + 50 % beam at +-35 deg 1.17       1.08         1.06
    beam only at +-30 deg                 1.11*       1.09         1.01
    beam only at +-45 deg                 1.11*       1.26         --    (* = corridor edge)
    isotropic, weak fundamental (a0 0.5)  1.04        1.63         0.64  (edge on mode 1)
The edge is never further from the truth than the ridge except when the
fundamental is weak, and that case shows as ridge/edge_c < 1.  So:
  quotable_edge = edge_c clear of the gauge (> --clear x 0.5 contour), >= 8 k-bins
                  (at ~6 k-bins, 0.5 Hz, the mixed case was +15 %, outside the range),
                  bootstrap half-range <= --max-rel, no hop (> --edge-hop-tol),
                  and edge_c <= --edge-max-ratio x ridge (default 1.10)
  c_meas = edge_c / mean(--edge-bias), systematic range edge_c / --edge-bias
The bias range 1.04-1.08 is the isotropic and mixed cases.  A noise field with
NO in-line energy (beam only) biases the edge by more and cannot be detected
from the data alone; that is a stated assumption, not a measured fact.

v3.5 -- edge threshold crossing interpolated between velocity-grid nodes
(v3.4 was quantised to the 6 m/s grid); output names carry the fibre range,
and the bias range is re-measured with the interpolated edge on the same
synthetics (edge_c/true on edge-quotable bins, median and 16-84 %):
    isotropic 1.029 (1.020-1.048), +-10 % gradient 1.027 (1.017-1.048),
    50 % isotropic + beam at +-35 deg 1.067 (1.045-1.094), weak fundamental: none quotable
so the default --edge-bias is 1.03 1.07 (v3.4: 1.04 1.08).
e.g. fundamental_<tag>_10.48-18.00km_<stamp>.csv.

Usage
-----
    python3 pick_fundamental.py --caches "passive_fk_TARGET_d2_cont_s*_n480.npz" \\
            --guide 35.4 0.519 --tag TARGET_d2
    python3 pick_fundamental.py --caches "passive_fk_DEEP_d2_cont_s*_n480.npz" \\
            --km0 18.20 --km1 43.10 --guide 91.5 0.372 --tag DEEP_d2
"""

import argparse
import csv
import datetime as dt
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P, GAUGE_M  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import passive_fk as pfk  # noqa: E402  whitening and f-c resampling as in passive_fk.py

P.use("study1")
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M")
TN_STEP = 10.0


def fresh(path):
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 2
    while os.path.exists(f"{stem}_{k}{ext}"):
        k += 1
    return f"{stem}_{k}{ext}"


def window_fc(seg, fs, vg, fmax, a):
    """f-c power of ONE window, as passive_fk.fk_welch + fk_to_fc do it."""
    if a.whiten:
        seg = pfk.whiten(seg, fs, a.fmin * 0.5, min(fmax * 1.5, fs / 2 * 0.9))
    nch, nw = seg.shape
    x = seg * np.hanning(nw)[None, :] * np.hanning(nch)[:, None]
    F = np.fft.rfft(x, axis=1)
    f = np.fft.rfftfreq(nw, 1 / fs)
    keep = f <= fmax
    # Zero-pad in k.  fk_to_fc interpolates linearly between k nodes, so any
    # maximum it returns sits exactly on a node: without padding the ridge is
    # quantised to c = f / (n dk), a step of c / n (17 % at 0.3 Hz on DEEP).
    # Padding interpolates the spectrum; it does not improve the resolution.
    nk = nch * a.kpad
    Fk = np.fft.fftshift(np.fft.fft(F[:, keep], n=nk, axis=0), axes=0)
    k = np.fft.fftshift(np.fft.fftfreq(nk, TN_STEP))
    dk_phys = 1.0 / (nch * TN_STEP)
    Pk = np.abs(Fk) ** 2
    # --side: keep one sign of k only (one propagation direction along the
    # fibre).  Oblique or one-sided noise shows as a ridge that differs
    # between the two sides; lateral velocity variation does not.
    if a.side == "pos":
        Pk[k < 0] = 0.0
    elif a.side == "neg":
        Pk[k > 0] = 0.0
    return pfk.fk_to_fc(Pk, f[keep], k, vg), f[keep], dk_phys


# ------------------------------------------------------------------ guide
def guide_curve(a, f, water_km):
    if a.guide_csv:
        g = np.loadtxt(a.guide_csv, delimiter=",", comments="#")
        return np.interp(f, g[:, 0], g[:, 1], left=np.nan, right=np.nan), \
            f"table {os.path.basename(a.guide_csv)}"
    from mode_id import model, modes      # same model family as mode_id.py
    A, b = a.guide
    c = modes(model(A, b, water_km, a.vw), f, nmode=1)[0]
    return c, f"mode 0 of {A:g}(z+5)^{b:g}, water {water_km * 1000:.0f} m"


# ------------------------------------------------------------------- pick
def pick(Cpow, f, vg, guide, L_m, a):
    """Edge, corrected edge and corridor ridge per frequency, with flags."""
    aa = np.pi * f[None, :] * GAUGE_M / vg[:, None]
    gr = np.where(aa > 0, np.sin(aa) / np.maximum(aa, 1e-30), 1.0)
    valid = np.abs(gr) >= 0.5
    C = np.where(valid, Cpow, 0.0)
    vlim = np.array([vg[np.argmax(valid[:, i])] if valid[:, i].any() else np.nan
                     for i in range(len(f))])
    n = len(f)
    edge = np.full(n, np.nan); ecorr = np.full(n, np.nan)
    ridge = np.full(n, np.nan)
    flag = np.array([""] * n, dtype=object)
    ker = np.ones(5) / 5
    for i in range(n):
        col = C[:, i]
        mx = col.max()
        if mx <= 0:
            flag[i] = "empty"; continue
        col = np.convolve(col / mx, ker, mode="same")
        idx = np.where(C[:, i] / mx > a.edge)[0]
        if idx.size:
            # v3.5: linear interpolation of the threshold crossing between grid
            # nodes; v3.4 returned the node itself, a 6 m/s (2 % at 300 m/s) step
            j = idx[0]
            edge[i] = vg[j]
            if j > 0:
                y0, y1 = C[j - 1, i] / mx, C[j, i] / mx
                if y1 > y0:
                    edge[i] = vg[j - 1] + (a.edge - y0) / (y1 - y0) * (vg[j] - vg[j - 1])
            r = edge[i] / (f[i] * L_m)
            if r < 0.5:
                ecorr[i] = edge[i] / (1.0 - r)
        g = guide[i]
        if not np.isfinite(g):
            flag[i] = "no guide"; continue
        lo, hi = g * (1 - a.width), g * (1 + a.width)
        if np.isfinite(vlim[i]):
            lo = max(lo, vlim[i])
        m = np.where((vg >= lo) & (vg <= hi))[0]
        if m.size < 5:
            flag[i] = "corridor in gauge"; continue
        seg = col[m]
        loc = np.where((seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:]))[0] + 1
        loc = [j for j in loc if seg[j] - seg[:j + 1].min() >= a.prom
               and seg[j] - seg[j:].min() >= a.prom]
        if not loc:
            j = int(np.argmax(seg))
            ridge[i] = vg[m[j]]
            flag[i] = "corridor boundary"
            continue
        loc = sorted(loc, key=lambda j: -seg[j])
        ridge[i] = vg[m[loc[0]]]
        if len(loc) > 1 and seg[loc[1]] >= a.second * seg[loc[0]]:
            flag[i] = "two maxima"
    return edge, ecorr, ridge, vlim, flag


def branch_hops(f, c, width_hz, tol):
    hop = np.zeros(len(f), bool)
    h = max(2, int(round(width_hz / (f[1] - f[0]) / 2)))
    for i in range(len(f)):
        if not np.isfinite(c[i]):
            continue
        nb = c[max(0, i - h):i + h + 1]
        nb = nb[np.isfinite(nb)]
        if nb.size >= 3:
            med = np.median(nb)
            hop[i] = abs(c[i] - med) / med > tol
    return hop


def cache_list(patterns):
    files = []
    for p_ in patterns:
        pat = p_ if os.path.sep in p_ else P.cache(p_)
        files += sorted(glob.glob(pat))

    def key(fn):
        m = re.search(r"_s(\d+)_n\d+", os.path.basename(fn))
        return (os.path.basename(fn).split("_cont")[0], int(m.group(1)) if m else 0)
    return sorted(dict.fromkeys(files), key=key)


def longest_run(fq, df):
    if not len(fq):
        return None
    runs, cur = [], [fq[0], fq[0]]
    for x in fq[1:]:
        if x - cur[1] <= 4 * df:
            cur[1] = x
        else:
            runs.append(cur); cur = [x, x]
    runs.append(cur)
    return max(runs, key=lambda r: r[1] - r[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--km0", type=float, default=None)
    ap.add_argument("--km1", type=float, default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--guide", type=float, nargs=2, metavar=("A", "b"),
                   help="mode_id.py H_slow fit for this array and day")
    g.add_argument("--guide-csv", default="", help="f_hz,c_ms table")
    ap.add_argument("--width", type=float, default=0.12,
                    help="corridor half-width, fraction of the guide")
    ap.add_argument("--vw", type=float, default=1.48, help="water Vp, km/s")
    ap.add_argument("--win", type=float, default=300.0)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--block", type=int, default=6)
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--fmin", type=float, default=0.15)
    ap.add_argument("--fmax", type=float, default=2.0)
    ap.add_argument("--vmin", type=float, default=80.0)
    ap.add_argument("--vmax", type=float, default=2500.0)
    ap.add_argument("--nv", type=int, default=400)
    ap.add_argument("--kpad", type=int, default=8,
                    help="zero-pad factor in k (1 = the quantised v3.0 behaviour)")
    ap.add_argument("--side", choices=["both", "pos", "neg"], default="both",
                    help="k > 0, k < 0 or both (default) -- direction test")
    ap.add_argument("--edge", type=float, default=0.25)
    ap.add_argument("--prom", type=float, default=0.03,
                    help="a corridor maximum must rise this much (fraction of "
                         "the column max) above the corridor on BOTH sides")
    ap.add_argument("--second", type=float, default=0.8,
                    help="a second corridor maximum this strong makes the "
                         "pick ambiguous")
    ap.add_argument("--edge-bias", type=float, nargs=2, default=[1.03, 1.07],
                    help="edge_c / true range from synthetic test B")
    ap.add_argument("--edge-max-ratio", type=float, default=1.10,
                    help="edge_c above this x ridge = edge on a higher mode")
    ap.add_argument("--edge-hop-tol", type=float, default=0.08)
    ap.add_argument("--edge-kmin", type=float, default=8.0,
                    help="edge must lie at >= this many k-bins (B: 6 bins gave +15 %%)")
    ap.add_argument("--hop-width", type=float, default=0.05)
    ap.add_argument("--hop-tol", type=float, default=0.06)
    ap.add_argument("--clear", type=float, default=1.5)
    ap.add_argument("--max-rel", type=float, default=0.10)
    ap.add_argument("--hours", type=float, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--no-whiten", dest="whiten", action="store_false")
    ap.add_argument("--allow-file-detrend", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    files = cache_list(a.caches)
    if not files:
        raise SystemExit(f"no cache matches {a.caches}")
    vg = np.linspace(a.vmin, a.vmax, a.nv)
    blocks, btime, info = [], [], []
    f = dk = None
    t_acc = 0.0
    km_lo = km_hi = None
    for fn in files:
        try:
            z = np.load(fn)
            dtr = str(z["detrend"]) if "detrend" in z.files else "file"
            tn = z["trace_number"].astype(float)
        except Exception as e:
            raise SystemExit(f"{os.path.basename(fn)}: cannot read ({e}) -- still "
                             "being written by the extraction batch?")
        if dtr != "continuous" and not a.allow_file_detrend:
            raise SystemExit(f"{os.path.basename(fn)}: detrend '{dtr}' carries the "
                             "file-boundary artefact")
        fs = float(z["fs"])
        k0 = tn[0] / 1000 if a.km0 is None else a.km0
        k1 = tn[-1] / 1000 if a.km1 is None else a.km1
        sel = (tn / 1000 >= k0 - 1e-6) & (tn / 1000 <= k1 + 1e-6)
        d = z["data"][sel]
        km_lo, km_hi = tn[sel][0] / 1000, tn[sel][-1] / 1000
        nw = int(a.win * fs)
        step = int(nw * (1 - a.overlap))
        starts = list(range(0, d.shape[1] - nw + 1, step))
        amb = str(z["ambient"]) if "ambient" in z.files else "?"
        skip = int(z["skip"]) if "skip" in z.files else -1
        print(f"{os.path.basename(fn)}: {amb}, skip {skip}, "
              f"{d.shape[1] / fs / 3600:.2f} h, fibre {km_lo:.2f}-{km_hi:.2f} km "
              f"({sel.sum()} ch), {len(starts)} windows")
        info.append(os.path.basename(fn))
        acc, n_in = None, 0
        for i, s0 in enumerate(starts):
            Cw, f, dk = window_fc(d[:, s0:s0 + nw].astype(np.float64), fs, vg,
                                  a.fmax, a)
            acc = Cw if acc is None else acc + Cw
            n_in += 1
            if n_in == a.block or i == len(starts) - 1:
                if n_in >= max(2, a.block // 2):
                    blocks.append(acc / n_in)
                    btime.append(t_acc + (s0 + nw) / fs / 3600.0)
                acc, n_in = None, 0
            print(f"    window {i + 1}/{len(starts)}", end="\r", flush=True)
        print()
        t_acc += d.shape[1] / fs / 3600.0
        del d
    B = np.array(blocks)
    btime = np.array(btime)
    fm = f >= a.fmin
    f = f[fm]; B = B[:, :, fm]
    L_m = (km_hi - km_lo) * 1000.0 + TN_STEP

    rows = list(csv.DictReader(open(P.require(P.geometry(
        "muroto_das_channel_geometry.csv")))))
    gk = np.array([float(r["fibre_km"]) for r in rows])
    gd = np.array([float(r["depth_m"]) for r in rows])
    wsel = gd[(gk >= km_lo) & (gk <= km_hi)]
    water_km = float(np.median(wsel)) / 1000.0
    print(f"water depth over the array: median {np.median(wsel):.0f} m, "
          f"range {wsel.min():.0f}-{wsel.max():.0f} m, "
          f"16-84 % {np.percentile(wsel, 16):.0f}-{np.percentile(wsel, 84):.0f} m")
    guide, gdesc = guide_curve(a, f, water_km)
    print(f"\n{len(B)} blocks, {t_acc:.2f} h, array {km_lo:.2f}-{km_hi:.2f} km "
          f"(L = {L_m / 1000:.2f} km)")
    print(f"guide: {gdesc}; corridor +-{100 * a.width:.0f} %; k zero-pad x{a.kpad}; k side {a.side}")

    # ------------------------------------------------------------ the pick
    edge, ecorr, ridge, vlim, flag = pick(B.mean(axis=0), f, vg, guide, L_m, a)
    rng = np.random.default_rng(0)
    boot = np.full((a.nboot, len(f)), np.nan)
    booe = np.full((a.nboot, len(f)), np.nan)
    for ib in range(a.nboot):
        idx = rng.integers(0, len(B), len(B))
        pk = pick(B[idx].mean(axis=0), f, vg, guide, L_m, a)
        boot[ib], booe[ib] = pk[2], pk[1]
        if (ib + 1) % 20 == 0:
            print(f"  bootstrap {ib + 1}/{a.nboot}", end="\r", flush=True)
    print()
    lo = np.nanpercentile(boot, 16, axis=0)
    hi = np.nanpercentile(boot, 84, axis=0)
    rel = 0.5 * (hi - lo) / ridge
    elo = np.nanpercentile(booe, 16, axis=0)
    ehi = np.nanpercentile(booe, 84, axis=0)
    erel = 0.5 * (ehi - elo) / ecorr
    eok = {"gauge": np.isfinite(ecorr) & np.isfinite(vlim) & (ecorr > a.clear * vlim),
           "k-res": np.isfinite(ecorr) & (f / ecorr / dk >= a.edge_kmin),
           f"scatter>{a.max_rel:.0%}": erel <= a.max_rel,
           "edge above ridge": np.isfinite(ridge) & (ecorr <= a.edge_max_ratio * ridge),
           "hop": ~branch_hops(f, ecorr, a.hop_width, a.edge_hop_tol)}
    quot_e = np.logical_and.reduce(list(eok.values()))
    b0, b1 = a.edge_bias
    cmeas = ecorr / (0.5 * (b0 + b1))
    # 1-sigma low/high: bootstrap and the systematic range, added in quadrature
    sys_lo, sys_hi = ecorr / b1, ecorr / b0
    st_lo, st_hi = cmeas * elo / ecorr, cmeas * ehi / ecorr
    mlo = cmeas - np.hypot(cmeas - sys_lo, cmeas - st_lo)
    mhi = cmeas + np.hypot(sys_hi - cmeas, st_hi - cmeas)

    def reasons_e(i):
        r = [k for k, v in eok.items() if not v[i]]
        return ", ".join(r) if r else "yes"
    clear = np.isfinite(ridge) & np.isfinite(vlim) & (ridge > a.clear * vlim)
    kres = np.isfinite(ridge) & (f / ridge / dk >= 4)
    hop = branch_hops(f, ridge, a.hop_width, a.hop_tol)
    interior = (flag == "")
    quot = interior & clear & kres & (rel <= a.max_rel) & ~hop

    def reasons(i):
        r = [] if interior[i] else [flag[i]]
        r += [s for s, ok in (("gauge", clear[i]), ("k-res", kres[i]),
                              (f"scatter>{a.max_rel:.0%}", rel[i] <= a.max_rel),
                              ("branch hop", not hop[i])) if not ok]
        return ", ".join(r) if r else "yes"

    conv = {}
    for h in list(a.hours) + [t_acc]:
        mm = btime <= h + 1e-9
        if mm.sum() >= 2 and h <= t_acc + 1e-9:
            conv[h] = pick(B[mm].mean(axis=0), f, vg, guide, L_m, a)[1]

    print(f"\nFUNDAMENTAL in the corridor, {t_acc:.2f} h, bootstrap 16-84 %")
    print(f"{'f Hz':>6} {'guide':>6} {'ridge':>6} {'16%':>6} {'84%':>6} {'+-%':>5} "
          f"{'edge':>6} {'edge_c':>6} {'gauge':>6}  quotable / reason")
    for ft in (0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8):
        i = int(np.argmin(np.abs(f - ft)))
        if abs(f[i] - ft) > 0.02:
            continue
        print(f"{f[i]:6.2f} {guide[i]:6.0f} {ridge[i]:6.0f} {lo[i]:6.0f} {hi[i]:6.0f} "
              f"{100 * rel[i]:5.1f} {edge[i]:6.0f} {ecorr[i]:6.0f} {vlim[i]:6.0f}  "
              f"{reasons(i)}")
    run = longest_run(f[quot], f[1] - f[0])
    print(f"\nquotable: {quot.sum()} of {len(f)} bins"
          + (f"; longest continuous band {run[0]:.2f}-{run[1]:.2f} Hz" if run else ""))
    for name, m in (("two maxima", flag == "two maxima"),
                    ("corridor boundary", flag == "corridor boundary"),
                    ("branch hop", hop)):
        print(f"  {name:18s} {int(m.sum()):4d} bins")
    nk_ = (f / ridge / dk)[quot & (f < 0.6)]
    if nk_.size >= 10:
        print(f"k-grid lock (f < 0.6 Hz, quotable): median |k/dk - nearest integer| = "
              f"{np.median(np.abs(nk_ - np.round(nk_))):.3f}  (0.25 = no lock, 0 = locked)")
    q = quot & np.isfinite(ecorr)
    if q.sum() >= 5:
        r_ = ridge[q] / ecorr[q]
        print(f"ridge / corrected edge over the quotable bins: median {np.median(r_):.3f}"
              f" (16-84 % {np.percentile(r_, 16):.3f}-{np.percentile(r_, 84):.3f})"
              "  -- the size of the open bias question")

    print(f"\nMEASUREMENT (corrected edge / {0.5 * (b0 + b1):.2f}), {quot_e.sum()} quotable bins"
          + (lambda r: f"; longest continuous band {r[0]:.2f}-{r[1]:.2f} Hz" if r else "")(
              longest_run(f[quot_e], f[1] - f[0])))
    print(f"{'f Hz':>6} {'edge_c':>7} {'16%':>6} {'84%':>6} {'c_meas':>7} {'lo':>6} {'hi':>6}  quotable / reason")
    for ft in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4):
        i = int(np.argmin(np.abs(f - ft)))
        if abs(f[i] - ft) > 0.02:
            continue
        print(f"{f[i]:6.2f} {ecorr[i]:7.0f} {elo[i]:6.0f} {ehi[i]:6.0f} {cmeas[i]:7.0f} "
              f"{mlo[i]:6.0f} {mhi[i]:6.0f}  {reasons_e(i)}")
    print("\nconvergence (corrected edge, m/s) vs record length:")
    fq = (0.3, 0.5, 0.65, 0.8, 1.0, 1.2)
    print("  hours " + "".join(f"{x:>8.2f}" for x in fq) + "   Hz")
    for h, c in conv.items():
        row = []
        for ft in fq:
            i = int(np.argmin(np.abs(f - ft)))
            row.append(f"{c[i]:8.0f}" if np.isfinite(c[i]) else "     ---")
        print(f"  {h:5.2f} " + "".join(row))

    # ------------------------------------------------------------ outputs
    rng_km = f"{km_lo:.2f}-{km_hi:.2f}km"
    tg = (f"_{a.tag}" if a.tag else "") + f"_{rng_km}"
    fc = fresh(P.out(f"pubfig_fundamental{tg}_{STAMP}.csv"))
    with open(fc, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"# caches: {'; '.join(info)}"])
        w.writerow([f"# {t_acc:.2f} h, {len(B)} blocks of {a.block} x {a.win:g} s, "
                    f"array {km_lo:.2f}-{km_hi:.2f} km, guide {gdesc}, corridor "
                    f"+-{a.width:g}, kpad {a.kpad}, side {a.side}, G {GAUGE_M:g} m, clear {a.clear:g}"])
        w.writerow(["freq_hz", "guide_ms", "c_ridge_ms", "c_p16", "c_p84",
                    "c_edge_ms", "c_edge_corr_ms", "gauge_limit_ms", "quotable",
                    "reason", "c_edge_corr_p16", "c_edge_corr_p84", "quotable_edge",
                    "c_meas_ms", "c_meas_lo", "c_meas_hi", "reason_edge"])
        for i in range(len(f)):
            w.writerow([f"{f[i]:.4f}", f"{guide[i]:.1f}", f"{ridge[i]:.1f}",
                        f"{lo[i]:.1f}", f"{hi[i]:.1f}", f"{edge[i]:.1f}",
                        f"{ecorr[i]:.1f}", f"{vlim[i]:.1f}", int(quot[i]),
                        reasons(i), f"{elo[i]:.1f}", f"{ehi[i]:.1f}", int(quot_e[i]),
                        f"{cmeas[i]:.1f}", f"{mlo[i]:.1f}", f"{mhi[i]:.1f}",
                        reasons_e(i)])

    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
    Cn = B.mean(axis=0)
    Cn = Cn / np.maximum(Cn.max(axis=0, keepdims=True), 1e-30)
    ax[0].pcolormesh(f, vg, 10 * np.log10(np.maximum(Cn, 1e-3)), shading="auto",
                     cmap="magma", vmin=-20, vmax=0, rasterized=True)
    ax[0].plot(f, guide, color="w", lw=1, label="guide")
    ax[0].plot(f, guide * (1 - a.width), "w:", lw=1)
    ax[0].plot(f, guide * (1 + a.width), "w:", lw=1, label=rf"corridor $\pm${100 * a.width:.0f} %")
    ax[0].plot(f, a.clear * vlim, ":", color="lime", lw=1.2, label=rf"{a.clear:g} $c_g$ (first pass)")
    ax[0].plot(f[quot], ridge[quot], ".", color="cyan", ms=3, label="ridge, in corridor")
    ax[0].plot(f[~quot], ridge[~quot], ".", color="0.6", ms=2, label="ridge, rejected")
    ax[0].set_ylim(a.vmin, min(a.vmax, 2000)); ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_xlabel("frequency (Hz)"); ax[0].set_ylabel("phase velocity (m/s)")
    ax[0].set_title(f"(a) f$-$c power, {t_acc:.0f} h (dB, normalised per frequency)", fontsize=10)

    bm = 0.5 * (b0 + b1)
    ax[1].fill_between(f, np.where(quot_e, mlo, np.nan), np.where(quot_e, mhi, np.nan),
                       color="tab:red", alpha=.25, label="statistical + systematic band")
    ax[1].plot(f, np.where(quot_e, cmeas, np.nan), ".", color="tab:red", ms=3,
               label=rf"$\hat c_e/{bm:.2f}$ (measurement)")
    ax[1].plot(f, np.where(quot_e, ecorr, np.nan), ".", color="0.5", ms=2,
               label=r"$\hat c_e$ (corrected edge)")
    ax[1].plot(f, np.where(quot, ridge, np.nan), ".", color="tab:blue", ms=2,
               label="ridge (diagnostic only)")
    ax[1].plot(f, guide, color="k", lw=0.8, ls="--", label="guide")
    ax[1].set_ylim(a.vmin, 1600); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
    ax[1].set_xlabel("frequency (Hz)"); ax[1].set_ylabel("phase velocity (m/s)")
    ax[1].set_title("(b) corrected edge and measurement", fontsize=10)

    for h, c in conv.items():
        ax[2].plot(f, np.where(quot_e, c, np.nan), ".", ms=2.5, label=f"{h:.0f} h")
    ax[2].set_ylim(a.vmin, 1600); ax[2].grid(alpha=.3)
    ax[2].legend(fontsize=8, markerscale=3, title="data length", title_fontsize=8)
    ax[2].set_xlabel("frequency (Hz)"); ax[2].set_ylabel("phase velocity (m/s)")
    ax[2].set_title("(c) convergence of the corrected edge", fontsize=10)
    fig.tight_layout()
    ff = fresh(P.fig(f"pubfig_fundamental{tg}_{STAMP}.png"))
    fig.savefig(ff, dpi=250)
    print(f"\nwrote {fc}\nwrote {ff}")


if __name__ == "__main__":
    main()
