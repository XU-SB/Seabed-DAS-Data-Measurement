#!/usr/bin/env python3
"""
Muroto DAS -- Study 1: sensitivity of the inverted Vs to the assumed sediment Vp and density.

v1 perturbed Vp / rho under power-law fits to tabulated medians and reported only the change of
the predicted phase velocity.  v2 uses the inversion itself:
  (1) forward test on the BEST nominal model (beta 1.05) of each sub-array, over its own
      accepted frequencies: max |c_variant / c_base - 1|;
  (2) RE-INVERSION of the same data (same picks, band, clearance 2.0, kbins 8, priors, seed 1,
      beta 1.05 only) with each alternative Vp / rho rule: Vs_variant / Vs_base at 25-400 m,
      reported only within the final kernel range.
Base and variants use identical random numbers (seed 1, beta list [1.05]), so the ratio
contains only the effect of the Vp / rho rule.  The base is also compared with the final
profile as a control.

Variants (Vs unchanged; water layer unchanged):
  vp085 / vp115 / vp130 : Brocher Vp x 0.85 / 1.15 / 1.30, density kept at Brocher rho(Vp_Brocher)
  mudrock               : Vp = max(1.16 Vs + 1.36 km/s, 1.52), density kept
  rho090 / rho110       : Brocher Vp, density x 0.90 / 1.10
In all cases Vp >= 1.5 Vs.

Output (no figure):
  out/vp_sensitivity_v2_<stamp>.csv   one row per sub-array, variant and depth

usage (from study1_passive/code; needs clearance_test_v1.py in the same directory):
  python3 vp_sensitivity_v2.py --list
  nohup python3 vp_sensitivity_v2.py > ../out/vp_sensitivity_v2_$(date +%Y%m%d_%H%M).log 2>&1 &
  all 23 sub-arrays by default (about 15 s per inversion here, 7 inversions per sub-array);
  --only 12.48-17.48 ... restricts the run
"""
import argparse
import csv
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clearance_test_v1 as ct               # noqa: E402  (imports invert_vs_v5 as ct.iv)
from invert_vs_v1 import mode0, fresh        # noqa: E402

iv = ct.iv
ZQ = (25, 50, 100, 150, 200, 300, 400)
VARIANTS = {  # name: (Vp factor, density factor, mudrock)
    "base": (1.0, 1.0, False),
    "vp085": (0.85, 1.0, False),
    "vp115": (1.15, 1.0, False),
    "vp130": (1.30, 1.0, False),
    "mudrock": (1.0, 1.0, True),
    "rho090": (1.0, 0.90, False),
    "rho110": (1.0, 1.10, False),
}
_layered0 = iv.layered


def make_layered(fvp, frho, mud):
    def layered(x, water_km, vw):
        th, vp, vs, rho = _layered0(x, water_km, vw)       # Brocher, Vp >= 1.52
        vp, rho = vp.copy(), rho.copy()
        s = slice(1, None)                                  # sediment layers only
        vp[s] = np.maximum(1.16 * vs[s] + 1.36, 1.52) if mud else vp[s] * fvp
        vp[s] = np.maximum(vp[s], 1.5 * vs[s])
        rho[s] = rho[s] * frho
        return th, vp, vs, rho
    return layered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="sub-array ranges, e.g. 12.48-17.48")
    a = ap.parse_args()

    found = []
    for rng, pat, tag, band in ct.jobs():
        if a.only and rng not in a.only:
            continue
        pk = ct.newest(pat)
        pf = ct.final_profile(pk, rng, tag) if pk else None
        print(f"{rng:12s} {tag:6s} picker: {os.path.basename(pk) if pk else 'MISSING'}  |  "
              f"final: {os.path.basename(pf) if pf else 'MISSING'}")
        found.append((rng, tag, band, pk, pf))
    if a.list:
        return
    if any(x[3] is None or x[4] is None for x in found):
        print("STOP: missing files above"); return

    s = SimpleNamespace(vw=1.48, nsamp=4000, nchain=6000, nstart=4, burn=1500, beta_cons=1.17,
                        A=[3.0, 300.0], b=[0.05, 1.0], z0=[1.0, 400.0], h=[20.0, 400.0], J=2.5)
    zz = np.linspace(0.0, 500.0, 251)
    fc = fresh(iv.P.out(f"vp_sensitivity_v2_{iv.STAMP}.csv"))
    summary = []
    with open(fc, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subarray_km", "scale", "variant", "chi2dof", "fwd_maxabs_dc_pct",
                    "kernel_bottom_final_m", "depth_m", "vs_final_ms", "vs_base_ms", "vs_variant_ms",
                    "ratio_variant_over_base"])
        for rng, tag, band, pk, pf in found:
            d = iv.read_pick(pk)
            fo, co, so = ct.select(d, band, 2.0)
            zf, vf, chif, zkf = ct.read_profile(pf)
            water = d["water"]
            res = {}
            for name, (fvp, frho, mud) in VARIANTS.items():
                iv.layered = make_layered(fvp, frho, mud)
                r = iv.run("pl", s, fo, co, so, water, [1.05], zz, np.random.default_rng(1))[1.05]
                res[name] = r
            iv.layered = _layered0
            # forward test on the best base model
            bx = res["base"]["best"]
            c_base = mode0(_layered0(bx, water / 1000.0, s.vw), fo)
            print(f"\n=== {rng} ({tag}), {len(fo)} points {fo[0]:.2f}-{fo[-1]:.2f} Hz, "
                  f"kernel range 20-{zkf:.0f} m; base chi2/dof {res['base']['chi2'] / res['base']['dof']:.2f} "
                  f"(final {chif:.2f})")
            for name in VARIANTS:
                cv = mode0(make_layered(*VARIANTS[name])(bx, water / 1000.0, s.vw), fo)
                dc = 100.0 * np.nanmax(np.abs(cv / c_base - 1.0))
                r = res[name]
                ratios = []
                for z in ZQ:
                    if z > zkf:
                        continue
                    vb = float(np.interp(z, zz, res["base"]["pc"][1]))
                    vv = float(np.interp(z, zz, r["pc"][1]))
                    vfz = float(np.interp(z, zf, vf))
                    ratios.append((z, vv / vb))
                    w.writerow([rng, tag, name, f"{r['chi2'] / r['dof']:.2f}", f"{dc:.2f}", f"{zkf:.0f}",
                                z, f"{vfz:.0f}", f"{vb:.0f}", f"{vv:.0f}", f"{vv / vb:.4f}"])
                fh.flush()
                summary.append((rng, name, dc, ratios))
                print(f"  {name:8s} fwd max|dc| {dc:5.2f} %   Vs ratio: " +
                      "  ".join(f"{z} m {q:.3f}" for z, q in ratios))
            ctl = [(z, float(np.interp(z, zz, res['base']['pc'][1])) / float(np.interp(z, zf, vf)))
                   for z in ZQ if z <= zkf]
            print("  control base/final: " + "  ".join(f"{z} m {q:.3f}" for z, q in ctl))

    print(f"\nwrote {fc}")
    print("\nSUMMARY (within kernel ranges, 100 m and deeper | all depths)")
    for name in VARIANTS:
        if name == "base":
            continue
        rs = [q for (_, n, _, rr) in summary if n == name for (z, q) in rr]
        rd = [q for (_, n, _, rr) in summary if n == name for (z, q) in rr if z >= 100]
        dcs = [dc for (_, n, dc, _) in summary if n == name]
        print(f"  {name:8s} fwd max|dc| {max(dcs):5.2f} %   Vs ratio >=100 m {min(rd):.3f}-{max(rd):.3f}"
              f"   all {min(rs):.3f}-{max(rs):.3f}")


if __name__ == "__main__":
    main()
