#!/usr/bin/env python3
"""
PUBLICATION-FIGURE VERSION (pub_v1) of mode_id.py: identical computation; the figure shows only
the f-k panel for the two hypotheses (2 x 1), with publication labels, 250 dpi, named
pubfig_mode_id_*.png.  Two runs (TARGET, DEEP) give the two columns of manuscript Figure 4:
  python3 mode_id_pub_v1.py --cache passive_fk_TARGET_10.49-18.00km_d2_cont.npz --tag TARGET_d2 --name TARGET --letters "a c"
  python3 mode_id_pub_v1.py --cache passive_fk_18-44km_d2_cont.npz --km0 18.20 --km1 43.10 --tag DEEP_d2 --name DEEP --letters "b d"

Muroto DAS -- Task 1, step 4: which observed branch is the fundamental mode?

Both straight limbs show two branches: a FAST one that dominates the
phase-shift transform of the noise correlations, and a SLOW one that carries
the f-k lower edge and appears among the secondary maxima.  The inversion can
only use a branch whose mode number is known.

One constraint needs no model: the fundamental Scholte mode is the SLOWEST
mode at every frequency, and off-azimuth noise only raises apparent velocity.
So a real, coherent branch slower than the fast one rules out the fast one as
the fundamental -- unless the slow one is an artefact.

The model test.  Two hypotheses, each fitted with the same two-parameter
sediment model under a water layer, and each overlaid with modes 0-3 on both
observed panels:

  H_slow  the f-k lower edge is the fundamental.  Consistent if a higher
          mode of the SAME model lands on the fast branch.
  H_fast  the fast phase-shift branch is the fundamental.  Inconsistent if
          the observed lower edge sits below that model's fundamental, which
          no mode can produce.

Model
-----
  water   thickness = median depth_m of the array (geometry table),
          Vp = --vw (1.48 km/s, work1_handover section 7; not in
          muroto_paths), rho 1.03, Vs 0
  sediment Vs(z) = A (z + 5 m)^b, 0-3 km in layers that thicken with depth,
          then a half-space; Vp = max(Brocher 2005 Vp(Vs), 1.52 km/s),
          rho = Brocher 2005 Nafe-Drake rho(Vp)
  A and b are grid-searched; misfit = rms relative velocity error.

This is a mode-identification tool, not the inversion.  The two-parameter
model is deliberately crude: it only has to be good enough to say which mode
is which.  The f-k lower edge is a threshold on the flank of the energy and
sits below the ridge, so H_slow's fit is biased slow by roughly 10 %.

Usage
-----
    python3 mode_id.py --cache passive_fk_18-44km_d2_cont.npz --km0 18.20 --km1 43.10 --tag DEEP_d2
    python3 mode_id.py --cache passive_fk_TARGET_10.49-18.00km_d2_cont.npz --tag TARGET_d2
"""

import argparse
import datetime as dt
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.expanduser("~/Base/JAMSTEC/muroto/common"))
from muroto_paths import P, GAUGE_M  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import passive_fk as pfk          # noqa: E402  f-k exactly as passive_fk.py does it
import passive_dispersion as pds  # noqa: E402  phase shift exactly as passive_dispersion.py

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


# ------------------------------------------------------------------ model
def brocher_vp(vs):
    return (0.9409 + 2.0947 * vs - 0.8206 * vs ** 2 + 0.2683 * vs ** 3
            - 0.0251 * vs ** 4)


def brocher_rho(vp):
    return (1.6612 * vp - 0.4721 * vp ** 2 + 0.0671 * vp ** 3
            - 0.0043 * vp ** 4 + 0.000106 * vp ** 5)


ZB = np.concatenate([np.arange(0.0, 0.1, 0.01), np.arange(0.1, 0.5, 0.025),
                     np.arange(0.5, 1.5, 0.1), np.arange(1.5, 3.0001, 0.25)])


def model(A, b, water_km, vw):
    """(thickness, vp, vs, rho) in km, km/s, g/cc for disba."""
    zm = 0.5 * (ZB[:-1] + ZB[1:])
    th = np.diff(ZB)
    vs = np.minimum(A * (zm * 1000 + 5.0) ** b / 1000.0, 3.0)
    vs_hs = min(A * (ZB[-1] * 1000 + 5.0) ** b / 1000.0, 3.5)
    vs = np.append(vs, vs_hs)
    th = np.append(th, 1.0)                       # half-space thickness ignored
    vp = np.maximum(brocher_vp(vs), 1.52)
    rho = brocher_rho(vp)
    return (np.concatenate([[water_km], th]), np.concatenate([[vw], vp]),
            np.concatenate([[0.0], vs]), np.concatenate([[1.03], rho]))


def modes(mdl, freqs, nmode=4):
    """Phase velocity (m/s) of modes 0..nmode-1 at freqs; NaN where absent."""
    from disba import PhaseDispersion
    per = np.sort(1.0 / np.asarray(freqs))
    out = np.full((nmode, len(freqs)), np.nan)
    pd = PhaseDispersion(*mdl)
    fsort = 1.0 / per
    for m in range(nmode):
        try:
            r = pd(per, mode=m, wave="rayleigh")
        except Exception:
            continue
        if len(r.period) == 0:
            continue
        v = np.interp(per, r.period, r.velocity * 1000.0, left=np.nan, right=np.nan)
        # back to the caller's frequency order
        for i, f in enumerate(freqs):
            j = int(np.argmin(np.abs(fsort - f)))
            out[m, i] = v[j]
    return out


def fit(f_obs, c_obs, water_km, vw, label):
    """Grid search A, b so that mode 0 fits (f_obs, c_obs)."""
    As = np.geomspace(10.0, 400.0, 36)
    bs = np.linspace(0.05, 0.9, 30)
    best = (np.inf, None, None)
    for A in As:
        for b in bs:
            c0 = modes(model(A, b, water_km, vw), f_obs, nmode=1)[0]
            if np.isnan(c0).any():
                continue
            mis = float(np.sqrt(np.mean(((c0 - c_obs) / c_obs) ** 2)))
            if mis < best[0]:
                best = (mis, A, b)
    print(f"  {label}: best A = {best[1]:.1f}, b = {best[2]:.3f}, "
          f"rms misfit {100 * best[0]:.1f} %")
    return best


# --------------------------------------------------------------- observations
def fk_edge(d, fs, a):
    """f-k lower edge exactly as passive_fk.analyse computes it."""
    d = pfk.whiten(d, fs, a.fmin * 0.5, min(a.fmax * 1.5, fs / 2 * 0.9))
    Pk, f, k = pfk.fk_welch(d, fs, TN_STEP, a.win)
    vg = np.linspace(80.0, 2500.0, 400)
    C = pfk.fk_to_fc(Pk, f, k, vg)
    fm = (f >= a.fmin) & (f <= a.fmax)
    Cn = C[:, fm].copy()
    aa = np.pi * f[fm][None, :] * GAUGE_M / vg[:, None]
    gr = np.where(aa > 0, np.sin(aa) / np.maximum(aa, 1e-30), 1.0)
    valid = np.abs(gr) >= 0.5
    Cn[~valid] = 0.0
    vv = np.full(fm.sum(), np.nan)
    for i in range(valid.shape[1]):
        j = np.where(valid[:, i])[0]
        if j.size:
            vv[i] = vg[j[0]]
    mx = Cn.max(axis=0, keepdims=True); mx[mx <= 0] = 1
    Cn /= mx
    ff = f[fm]
    lower = np.full(len(ff), np.nan)
    for i in range(Cn.shape[1]):
        idx = np.where(Cn[:, i] > 0.25)[0]
        if idx.size:
            lower[i] = vg[idx[0]]
    # the slow RIDGE: first local maximum of the column at or above the edge.
    # The edge is a threshold on the flank and sits ~10 % below the ridge;
    # comparing an edge with a phase-shift ridge would mix the two.
    ridge = np.full(len(ff), np.nan)
    for i in range(Cn.shape[1]):
        if not np.isfinite(lower[i]):
            continue
        col = np.convolve(Cn[:, i], np.ones(3) / 3, mode="same")
        j = int(np.argmin(np.abs(vg - lower[i])))
        while j + 1 < len(vg) and col[j + 1] >= col[j]:
            j += 1
        ridge[i] = vg[j]
    dk = abs(k[1] - k[0])
    good = (np.isfinite(lower) & np.isfinite(vv) & (lower > 1.5 * vv)
            & (ff / lower / dk >= 4))
    return ff, vg, Cn, lower, ridge, good


def binned(f, c, lo, hi, width=0.05):
    out_f, out_c = [], []
    for x in np.arange(lo, hi, width):
        m = (f >= x) & (f < x + width) & np.isfinite(c)
        if m.sum() >= 3:
            out_f.append(np.median(f[m])); out_c.append(np.median(c[m]))
    return np.array(out_f), np.array(out_c)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--km0", type=float, default=None)
    ap.add_argument("--km1", type=float, default=None)
    ap.add_argument("--corr", default="", help="correlation cache; default: "
                    "the name passive_dispersion.py gives it")
    ap.add_argument("--win", type=float, default=300.0)
    ap.add_argument("--vs-step", type=int, default=25)
    ap.add_argument("--ram", type=float, default=4.0)
    ap.add_argument("--xmax-m", type=float, default=10000.0)
    ap.add_argument("--fmin", type=float, default=0.08)
    ap.add_argument("--fmax", type=float, default=3.0)
    ap.add_argument("--fast-band", type=float, nargs=2, default=[0.3, 1.0],
                    help="band where the phase-shift maximum is taken as the "
                         "fast branch")
    ap.add_argument("--vw", type=float, default=1.48, help="water Vp, km/s")
    ap.add_argument("--tag", default="")
    ap.add_argument("--name", default="", help="section name in the panel titles")
    ap.add_argument("--letters", default="a c", help="panel letters, top and bottom")
    a = ap.parse_args()

    cache = a.cache if os.path.sep in a.cache else P.cache(a.cache)
    P.require(cache)
    stem = os.path.splitext(os.path.basename(cache))[0]
    z = np.load(cache)
    tn = z["trace_number"].astype(float)
    fs = float(z["fs"])
    k0 = tn[0] / 1000 if a.km0 is None else a.km0
    k1 = tn[-1] / 1000 if a.km1 is None else a.km1
    sel = (tn / 1000 >= k0 - 1e-6) & (tn / 1000 <= k1 + 1e-6)
    d = z["data"][sel].astype(np.float64)
    tn = tn[sel]
    label = f"{tn[0]/1000:.2f}-{tn[-1]/1000:.2f}km"
    amb = str(z["ambient"]) if "ambient" in z.files else "?"
    dtr = str(z["detrend"]) if "detrend" in z.files else "file"
    print(f"cache  : {cache}\nambient: {amb}, detrend {dtr}\narray  : {label}, "
          f"{sel.sum()} channels")

    # water depth from the geometry table, over this array
    import csv
    rows = list(csv.DictReader(open(P.require(P.geometry(
        "muroto_das_channel_geometry.csv")))))
    gk = np.array([float(r["fibre_km"]) for r in rows])
    gd = np.array([float(r["depth_m"]) for r in rows])
    m = (gk >= tn[0] / 1000) & (gk <= tn[-1] / 1000)
    water_km = float(np.median(gd[m])) / 1000.0
    print(f"water  : {water_km * 1000:.0f} m median depth "
          f"({gd[m].min():.0f}-{gd[m].max():.0f} m), Vp {a.vw:g} km/s")

    # observed panel 1: f-k
    ff, vg, Cn, lower, ridge, good = fk_edge(d, fs, a)

    # observed panel 2: phase shift of the cached correlation
    corr = a.corr or P.cache(f"corr_{stem}_{label}_w{a.win:g}_vs{a.vs_step}"
                             f"_ram{a.ram:g}.npz")
    P.require(corr, "run passive_dispersion.py on this cache first")
    zc = np.load(corr)
    cg = np.linspace(120.0, 2000.0, 300)
    ns = argparse.Namespace(fmin=0.15, fmax=2.5, fsmooth=0.04)
    S, f2, _ = pds.phase_shift(zc["Chat"], zc["fr"], zc["xo"], cg, ns, 300.0,
                               min(a.xmax_m, float(zc["xo"][-1])))
    Sn = S / np.maximum(S.max(axis=0, keepdims=True), 1e-30)

    # targets
    f_hi = ff[good].max() if good.any() else 1.2
    f_lo = max(0.25, ff[good].min() if good.any() else 0.25)
    fS, cS = binned(ff[good], ridge[good], f_lo, min(f_hi, 1.7))
    fE, cE = binned(ff[good], lower[good], f_lo, min(f_hi, 1.7))
    fb = (f2 >= a.fast_band[0]) & (f2 <= a.fast_band[1])
    fF, cF = binned(f2[fb], cg[np.argmax(S[:, fb], axis=0)], *a.fast_band)
    print(f"\nH_slow target: slow ridge just above the f-k lower edge, {len(fS)} points "
          f"{fS.min():.2f}-{fS.max():.2f} Hz")
    print(f"H_fast target: phase-shift maximum, {len(fF)} points "
          f"{fF.min():.2f}-{fF.max():.2f} Hz")

    cSF = np.interp(fF, fS, cS, left=np.nan, right=np.nan)
    okr = np.isfinite(cSF)
    if okr.sum() >= 3:
        print(f"fast / slow ridge ratio over {okr.sum()} common points: median "
              f"{np.median(cF[okr] / cSF[okr]):.2f}   (about 1: one branch only, "
              f"the test below cannot separate the hypotheses)")
    print("\ngrid search (first call compiles disba, ~30 s):")
    hyp = {}
    for name, (fo, co) in (("H_slow", (fS, cS)), ("H_fast", (fF, cF))):
        mis, A, b = fit(fo, co, water_km, a.vw, name)
        fgrid = np.linspace(0.15, 2.5, 80)
        hyp[name] = dict(A=A, b=b, mis=mis, f=fgrid,
                         c=modes(model(A, b, water_km, a.vw), fgrid, 4))

    # ------------------------------------------------------------- verdicts
    print("\nCHECKS")
    hs = hyp["H_slow"]
    for mm in range(1, 4):
        cm = np.interp(fF, hs["f"], hs["c"][mm], left=np.nan, right=np.nan)
        ok = np.isfinite(cm)
        if ok.sum() >= 3:
            e = np.median(np.abs(cm[ok] - cF[ok]) / cF[ok])
            print(f"  H_slow: mode {mm} vs the fast branch: median |diff| "
                  f"{100 * e:5.1f} %  over {ok.sum()} points")
    hf = hyp["H_fast"]
    c0 = np.interp(fS, hf["f"], hf["c"][0], left=np.nan, right=np.nan)
    # only where H_fast was fitted -- outside it the model is extrapolated
    ok = np.isfinite(c0) & (fS >= a.fast_band[0]) & (fS <= a.fast_band[1])
    if ok.sum() >= 3:
        rel = (cS[ok] - c0[ok]) / c0[ok]
        print(f"  H_fast: observed slow ridge relative to that model's fundamental, "
              f"{ok.sum()} points in the fitted band: median {100 * np.median(rel):+.1f} %, "
              f"{100 * (rel < -0.15).mean():.0f} % of points more than 15 % below")
        print("          no mode is slower than the fundamental: a median well below "
              "-10 % rules H_fast out; within a few % it cannot")
    else:
        print("  H_fast: too few slow-ridge points inside the fitted band to test")

    # ---------------------------------------------------------------- figure (publication)
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 10.5))
    cols = ["w", "cyan", "lime", "magenta"]
    let = a.letters.split()
    hyp_txt = {"H_slow": "slow ridge as fundamental", "H_fast": "fast branch as fundamental"}
    for r, name in enumerate(("H_slow", "H_fast")):
        h = hyp[name]
        axk = ax[r]
        axk.pcolormesh(ff, vg, Cn, shading="auto", cmap="magma", vmin=0, vmax=1, rasterized=True)
        for mm in range(4):
            axk.plot(h["f"], h["c"][mm], color=cols[mm], lw=1.6,
                     ls="-" if mm == 0 else "--", label=f"mode {mm}")
        axk.plot(fS, cS, "o", mfc="none", mec="yellow", ms=5, label="slow ridge")
        axk.plot(fE, cE, ".", color="0.8", ms=4, label="low-velocity edge")
        axk.plot(fF, cF, "s", mfc="none", mec="orange", ms=5,
                 label="phase-shift maximum (fast branch)")
        axk.set_xlim(0.15, 2.5); axk.set_ylim(120, 2000)
        axk.set_xlabel("frequency (Hz)"); axk.set_ylabel("phase velocity (m/s)")
        axk.set_title(f"({let[r]}) {a.name}, {hyp_txt[name]}: "
                      rf"$V_S={h['A']:.0f}\,(z+5)^{{{h['b']:.2f}}}$, misfit {100 * h['mis']:.0f} %",
                      fontsize=10)
        if r == 0:
            axk.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    tg = f"_{a.tag}" if a.tag else ""
    fo = fresh(P.fig(f"pubfig_mode_id_{label}{tg}_{STAMP}.png"))
    fig.savefig(fo, dpi=250)
    print(f"\nwrote {fo}")


if __name__ == "__main__":
    main()
