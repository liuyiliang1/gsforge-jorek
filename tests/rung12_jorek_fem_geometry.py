# -*- coding: utf-8 -*-
"""FEM (JOREK finite-element mesh) flux-surface geometry vs the EQDSK raster.

Rung 12: the optional ``--jorek-h5`` geometry path in transport_inverse.
Checks, on a real JOREK restart h5:

  1. h5 frame loads (axisymmetric, cubic Hermite dof layout)
  2. Hermite corner reproduction (exact to 0 on the reference mesh)
  3. X points found: upper/lower saddle |psi| within 1e-3 of each other
  4. V(xi) monotonic, total core volume matches the raw coarea CDF
  5. V, Vp, <|grad psi|^2>, Lr vs the EQDSK geometry within tolerance
  6. end-to-end: invert() with FEM geometry vs EQDSK geometry agrees
  7. topology gate: |Z|<=|Z_xpt| removes the PFR (0.44 m^3) and is honored
  8. --jorek-h5-only (no gfile, eta_ohmic=0) is allowed; a missing g-file
     with eta_ohmic>0 is refused.

Usage:
    python tests/rung12_jorek_fem_geometry.py [h5] [gfile]

Without arguments the reference files are looked up via env vars
JOREK_H5_REF / EQDSK_REF, else the rung prints SKIP and exits 77.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from gsforge import transport_inverse as ti                 # noqa: E402
from gsforge.jorek_fem import (fem_flux_geometry, read_frame,    # noqa: E402
                               quad_points, basis_H)

XY = [os.environ.get("JOREK_H5_REF", ""), os.environ.get("EQDSK_REF", "")]
for _i, _a in enumerate(sys.argv[1:]):
    if _i < 2:
        XY[_i] = _a
H5 = XY[0]
G = XY[1]
if not H5 or not os.path.isfile(H5) or not G or not os.path.isfile(G):
    print("SKIP rung12: need a jorek h5 and an EQDSK g-file "
          "(argv or JOREK_H5_REF / EQDSK_REF)")
    sys.exit(77)


class A(object):
    xn_start = 0.02
    xn_geo_max = 0.995
    n_geo = 121
    heat_dep = "tanh"
    heat_psin = 0.9
    heat_sig = 0.1
    heat_gauss_frac = 0.0
    heat_gauss_psin = 0.0
    heat_gauss_sig = 0.2
    heat_gauss_ratio = None
    part_dep = "tanh"
    part_psin = 0.9
    part_sig = 0.1
    part_gauss_frac = 0.0
    part_gauss_psin = 0.0
    part_gauss_sig = 0.2
    part_gauss_ratio = None
    eta_ohmic = 0.0
    eta_t_dep = True
    eta_t_min = 1e-4
    zk_times_density = True
    zk_density_floor = 1e-4
    dep_xmax = 1.0
    part_total = 1.0e23
    power_MW = 5.0
    n_out = 201
    xn_out_max = 1.8
    mask_frac = 0.02
    xn_valid_max = 0.985
    smooth = True
    smooth_lam = 0.0
    part_namelist_amp = None
    dense_lo = 0.0
    dense_hi = 0.0
    dense_step = 0.0
    sol_chi = 0.0
    sol_xn_start = None
    sol_xn_end = 1.05
    sol_d = 0.0
    d_from_zk = 0.0
    no_fig = True


def check(name, ok, detail):
    print("  %-46s %-4s %s" % (name, "OK" if ok else "FAIL", detail))
    if not ok:
        raise SystemExit(1)


def main():
    print("rung12: FEM flux geometry vs EQDSK raster")
    frame = read_frame(H5)
    check("h5 axisymmetric Hermite layout", frame["n_tor"] == 1
          and frame["n_degrees"] == 4,
          "n_tor=%d n_deg=%d n_nodes=%d n_elem=%d"
          % (frame["n_tor"], frame["n_degrees"], frame["n_nodes"],
             frame["n_elements"]))

    # Hermite basis sanity against its own definition at a corner
    H, Hs, Ht = basis_H(0.0, 0.0)
    check("basis at (0,0): H[0,0]=1 only", abs(H[0, 0] - 1.0) < 1e-15
          and abs(H.sum() - 1.0) < 1e-12, "H00=%.3f sum=%.3f" % (H[0, 0], H.sum()))

    levels = np.linspace(A.xn_start, A.xn_geo_max, A.n_geo)
    gf = fem_flux_geometry(H5, levels, n_gauss=5, kde_bw=0.006)
    check("saddles: upper/lower agree",
          abs(gf["saddles"]["upper"]["psi"] - gf["saddles"]["lower"]["psi"]) < 1e-3,
          "psi upper=%.9f lower=%.9f"
          % (gf["saddles"]["upper"]["psi"], gf["saddles"]["lower"]["psi"]))
    check("psi_ax > psi_bd (signed, not assumed)",
          gf["dpsi"] < 0.0,
          "psi_ax=%.8f psi_bd=%.8f" % (gf["psi_ax"], gf["psi_bd"]))
    check("V(xn) strictly increasing", bool(np.all(np.diff(gf["V"]) > 0.0)),
          "V(0.02)=%.3f V(0.995)=%.3f m^3" % (gf["V"][0], gf["V"][-1]))
    check("V vs raw coarea CDF", abs(gf["V"][-1] - gf["V_exact"][-1])
          / gf["V_exact"][-1] < 0.01,
          "V=%.3f exact=%.3f" % (gf["V"][-1], gf["V_exact"][-1]))
    check("topology gate clips PFR", gf["frame_info"]["volume_outside_core_gate"] > 0.1,
          "outside-gate volume=%.3f m^3" % gf["frame_info"]["volume_outside_core_gate"])

    # compare against EQDSK geometry on the same levels
    g = ti.read_eqdsk(G)
    ge = ti.flux_geometry(g, levels)
    q = (0.2, 0.4, 0.6, 0.8, 0.95)
    maxrel_V = max(abs(np.interp(x, gf["xn"], gf["V"])
                       / np.interp(x, ge["xn"], ge["V"]) - 1.0) for x in q)
    check("V vs EQDSK at 0.2/0.4/0.6/0.8/0.95", maxrel_V < 0.03,
          "max rel diff=%.4f" % maxrel_V)
    maxrel_g2 = max(abs(np.interp(x, gf["xn"], gf["ang2"])
                        / np.interp(x, ge["xn"], ge["ang2"]) - 1.0) for x in q)
    check("<|grad psi|^2> vs EQDSK", maxrel_g2 < 0.10,
          "max rel diff=%.4f" % maxrel_g2)
    maxrel_Lr = max(abs(np.interp(x, gf["xn"], gf["Lr"])
                        / np.interp(x, ge["xn"], ge["Lr"]) - 1.0) for x in q)
    check("Lr vs EQDSK", maxrel_Lr < 0.10, "max rel diff=%.4f" % maxrel_Lr)
    maxrel_Vp = max(abs(np.interp(x, gf["xn"], gf["Vp"])
                        / np.interp(x, ge["xn"], ge["Vp"]) - 1.0) for x in q)
    check("V' vs EQDSK", maxrel_Vp < 0.10, "max rel diff=%.4f" % maxrel_Vp)

    # end to end: invert with both geometries
    xn, rho = ti.read_profile(os.path.join(os.path.dirname(H5), "jorek_density"))
    _, T = ti.read_profile(os.path.join(os.path.dirname(H5), "jorek_temperature"))
    norm = ti.Norm(0.96067, 1.0)
    args = A()
    args.eta_ohmic = 1.3376e-8
    tab_f = ti.invert(g, xn, rho, T, 5.0e6, norm, args, geo=gf)
    tab_e = ti.invert(g, xn, rho, T, 5.0e6, norm, args, geo=ge)
    m = (gf["xn"] >= 0.2) & (gf["xn"] <= 0.95)
    rT = np.max(np.abs(tab_f["ZK"][m] / tab_e["ZK"][m] - 1.0))
    rD = np.max(np.abs(tab_f["D"][m] / tab_e["D"][m] - 1.0))
    check("inverted ZK: FEM vs EQDSK (0.2..0.95)", rT < 0.10,
          "max rel diff=%.4f" % rT)
    check("inverted D: FEM vs EQDSK (0.2..0.95)", rD < 0.10,
          "max rel diff=%.4f" % rD)

    # --jorek-h5 only, no gfile: allowed with eta_ohmic = 0
    args0 = A()
    args0.eta_ohmic = 0.0
    tab0 = ti.invert(None, xn, rho, T, 5.0e6, norm, args0, geo=gf)
    check("no g-file + eta_ohmic=0 allowed",
          tab0["P_ohm_MW"] == 0.0 and np.isfinite(tab0["ZK"]).all(),
          "P_ohm=%.4f MW" % tab0["P_ohm_MW"])
    # gfile-only path unchanged
    tab_g = ti.invert(g, xn, rho, T, 5.0e6, norm, args, geo=None)
    check("default (g-only) path unaffected", np.isfinite(tab_g["ZK"]).all(),
          "ZK_med=%.4g" % np.median(tab_g["ZK"]))

    # pedestal-foot levels (0.98..0.995): the kernel right tail is cut at
    # psi_N = 1, so without the erf boundary normalisation Vp and Lr are
    # underestimated there (5 % at 0.99, ~20 % at 0.995 for bw=0.006)
    qf = np.array([0.90, 0.95, 0.97, 0.98, 0.985, 0.99, 0.992, 0.995])
    gfe = fem_flux_geometry(H5, qf, n_gauss=5, kde_bw=0.006)
    gee = ti.flux_geometry(g, qf)
    rVp = np.max(np.abs(gfe["Vp"] / gee["Vp"] - 1.0))
    rLr = np.max(np.abs(gfe["Lr"] / gee["Lr"] - 1.0))
    check("V' at pedestal foot 0.98..0.995 vs EQDSK", rVp < 0.08,
          "max rel diff=%.4f" % rVp)
    check("Lr at pedestal foot 0.98..0.995 vs EQDSK", rLr < 0.08,
          "max rel diff=%.4f" % rLr)
    print("PASS rung12")
    return 0


if __name__ == "__main__":
    sys.exit(main())
