# -*- coding: utf-8 -*-
"""Parameterised transport / source scan for the JOREK steady-state target.

Given a target temperature T(psi_N) and density rho(psi_N) and one of JOREK's
built-in parameter families, fit the coefficients (and optional source shape)
whose 1-D steady flux balance reproduces the target profiles.

Schema (规划书 v4):

  * outer: Sobol/LHS sample of the 4 source-shape parameters
    (tanh psi0_t / sig_t, Gaussian sig_g / fraction f_g; the Gaussian centre
    is FIXED at psi_N = 0; total amplitude split f_g between the two);
  * inner: for each shape, compute the cumulative source and fit the six
    coefficients ``ZK_perp(1..6)`` (heat side) or ``D_perp(1..6)`` (particle
    side) to the pointwise required coefficient in log space;
  * the best shapes are then refined jointly in 10 dimensions
    (6 coefficients in z-space + 4 shape parameters) with ``least_squares``.

All geometry, deposition and Ohmic-heating machinery is imported from
``gsforge.transport_inverse``; this module only adds the parameter family,
the optimiser and the 1-D forward integrator.

Usage examples::

    python -m gsforge.param_scan --side heat --n-sobol 1024 --out <dir>
    python -m gsforge.param_scan --side particle --n-sobol 1024 --out <dir>

Reference (2026-12-18 pilot, F3 target, 20 MW external heating inside the LCFS,
eta_ohmic=1.2535e-8, use_zkperp_times_density=.true.):

  * fixed F3 source shape (pure tanh @0.92/0.01): ln-RMS 0.2531
  * pure core Gaussian f_g=1, sigma_g=0.30:        ln-RMS 0.11092
"""
from __future__ import print_function

import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

from .transport_inverse import Norm, invert, read_profile
from .gfile_io import read_eqdsk
from .jorek_fem import fem_flux_geometry

# chi_SI [m^2/s] = ZK_param * CHI_PER_PARAM  (model600, use_zkperp_times_density=.t.)
CHI_PER_PARAM = 3.350230341e6
D_SI_PER_PARAM = 2.233486894e6

# JOREK 6-coefficient diffusivity family (models/diffusivities.f90:55-81 /
# 161-188, get_dperp1 / get_zkperp1).  a = ZK_perp(1..6) in code units.
ZK_BOUNDS = np.array([[1e-9, 0.01, -0.2, 0.002, 0.3, 1e-9],
                      [1e-4, 0.999, 0.3, 0.3, 1.02, 1e-4]])
D_BOUNDS = np.array([[1e-8, 0.01, -0.2, 0.003, 0.3, 1e-9],
                     [1e-5, 0.999, 0.3, 0.3, 1.0, 1e-4]])
# F3 namelist starting points
ZK_INIT = np.array([1.21e-7, 0.98, 0.06, 0.01, 0.94, 6e-7])
D_INIT = np.array([1.0e-6, 0.95, 0.02, 0.02, 0.90, 3.31e-6])
# v4 pilot optimum (pure core Gaussian sigma=0.30, 6-coeff fit)
ZK_PILOT = np.array([3.74417174e-7, 0.743460694, 8.2443615e-2,
                     1.39331299e-2, 0.932496149, 1.18591480e-5])

# shape box: tanh_psin, tanh_sig, gauss_sig, gauss_frac
SHAPE_LO = np.array([0.2, 0.005, 0.02, 0.0])
SHAPE_HI = np.array([0.995, 0.3, 0.5, 1.0])


def fam6(a, x):
    """JOREK 6-coefficient diffusivity (code units, i.e. namelist ZK_param/D_param)."""
    a1, a2, a3, a4, a5, a6 = a
    x = np.asarray(x, dtype=float)
    return (a1 * ((1.0 - a2) + a2 * (0.5 - 0.5 * np.tanh((x - a5) / a4)))
            + a6 * a2 * (0.5 - 0.5 * np.tanh((-x + a5 + a3) / a4)))


def a_to_z(a, bounds):
    lo, hi = bounds[0].copy(), bounds[1].copy()
    z = np.array(a, dtype=float).copy()
    for i in (0, 3, 5):                      # log-scaled coefficients
        z[i] = np.log(max(z[i], 1e-30))
        lo[i], hi[i] = np.log(lo[i]), np.log(hi[i])
    z = np.clip(z, lo + 1e-9, hi - 1e-9)
    return z


def z_to_a(z, bounds):
    a = np.array(z, dtype=float).copy()
    for i in (0, 3, 5):
        a[i] = np.exp(a[i])
    return a


def z_bounds(bounds):
    lo, hi = bounds[0].copy(), bounds[1].copy()
    for i in (0, 3, 5):
        lo[i], hi[i] = np.log(lo[i]), np.log(hi[i])
    return lo, hi


def _bounds_for(side):
    return ZK_BOUNDS if side == "heat" else D_BOUNDS


def _init_for(side):
    init = ZK_INIT if side == "heat" else D_INIT
    return a_to_z(init, _bounds_for(side))


def _pilot_for(side):
    return a_to_z(ZK_PILOT, _bounds_for(side)) if side == "heat" else None


# ---------------------------------------------------------------------------
# case loading / argument defaults
# ---------------------------------------------------------------------------
def load_case(inp_dir=None, h5=None, central_density=0.96067):
    """Load target profiles + equilibrium + FEM flux geometry once."""
    inp_dir = inp_dir or r"K:\_scratch\inverse_20261215"
    h5 = h5 or r"K:\_scratch\jorek_mesh_20261215\jorek000000.h5"
    xn, rho = read_profile(os.path.join(inp_dir, "jorek_density"))
    _, T = read_profile(os.path.join(inp_dir, "jorek_temperature"))
    g = read_eqdsk(os.path.join(inp_dir, "eqdsk.dat"))
    norm = Norm(central_density, 1.0)
    geo = fem_flux_geometry(h5, np.linspace(0.02, 1.0, 241))
    return {"xn": xn, "rho": rho, "T": T, "g": g, "norm": norm, "geo": geo}


def base_args(**kw):
    """Common arguments for transport_inverse.invert() + shape fields."""
    d = dict(dep_xmax=1.0, heat_dep="tanh", heat_psin=0.92, heat_sig=0.01,
             heat_gauss_frac=0.0, heat_gauss_psin=0.0, heat_gauss_sig=0.30,
             heat_gauss_ratio=None,
             part_dep="tanh", part_psin=0.9, part_sig=0.1,
             part_gauss_frac=0.0, part_gauss_psin=0.0, part_gauss_sig=0.2,
             part_gauss_ratio=None,
             part_total=1e23, part_namelist_amp=None,
             eta_ohmic=1.2535e-8, eta_t_dep=True, eta_t_min=1e-4,
             mask_frac=0.005, xn_valid_max=1.0,
             zk_times_density=True, zk_density_floor=1e-4, smooth=False)

    class A(object):
        pass

    a = A()
    for k, v in d.items():
        setattr(a, k, v)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def shape_args(side, shape, **kw):
    """shape = (tanh_psin, tanh_sig, gauss_sig, gauss_frac); gauss centre = 0."""
    tp, ts, gs, gf = [float(v) for v in shape]
    if side == "heat":
        return base_args(heat_psin=tp, heat_sig=ts, heat_gauss_sig=gs,
                         heat_gauss_frac=gf, heat_gauss_psin=0.0, **kw)
    return base_args(part_psin=tp, part_sig=ts, part_gauss_sig=gs,
                     part_gauss_frac=gf, part_gauss_psin=0.0, **kw)


def required_table(case, side, shape, power_W=20.0e6):
    """Run the pointwise inversion for one source shape. Returns the invert() table."""
    return invert(case["g"], case["xn"], case["rho"], case["T"], power_W,
                  case["norm"], shape_args(side, shape), geo=case["geo"])


def required_curve(tab, side):
    """Pointwise required coefficient (code units: ZK_param or D_param)."""
    return tab["ZK_raw"] if side == "heat" else tab["D_raw"]


# ---------------------------------------------------------------------------
# inner fit of the six coefficients for one fixed source shape
# ---------------------------------------------------------------------------
def fit_family6(x, y, z_seeds, bounds, rng=None, n_random=4, max_nfev=400):
    """Fit fam6 to y on x (uniform psi_N weights, log residual).

    ``z_seeds``: list of z-space starting points (warm starts).
    Returns (rms, z, a, residual_on_x).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y) & (y > 0) & np.isfinite(x)
    x, y = x[ok], y[ok]
    ly = np.log(y)
    lo, hi = z_bounds(bounds)
    starts = list(z_seeds or [])
    rng = rng or np.random.default_rng(1234)
    for _ in range(n_random):
        starts.append(np.array([rng.uniform(np.log(1e-8), np.log(3e-5)),
                                rng.uniform(0.3, 0.98), rng.uniform(-0.05, 0.15),
                                rng.uniform(np.log(0.006), np.log(0.1)),
                                rng.uniform(0.6, 0.99),
                                rng.uniform(np.log(1e-8), np.log(5e-5))]))
    best = None
    cache = {}

    def fun(z):
        k = z.tobytes()
        if k not in cache:
            cache[k] = np.log(np.maximum(fam6(z_to_a(z, bounds), x), 1e-300)) - ly
        return cache[k]

    for z0 in starts:
        z0 = np.clip(np.asarray(z0, float), lo + 1e-9, hi - 1e-9)
        r = least_squares(fun, z0, bounds=(lo, hi), max_nfev=max_nfev, x_scale="jac")
        c = float(np.sum(r.fun ** 2))
        if best is None or c < best[0]:
            best = (c, r.x.copy(), r.fun.copy())
    a = z_to_a(best[1], bounds)
    return float(np.sqrt(best[0] / len(x))), best[1], a, best[2]


def band_stats(res, x):
    """Band RMS of log residuals: core<=0.8, pedestal (0.8,0.95], edge>0.95."""
    res = np.asarray(res, dtype=float)
    x = np.asarray(x, dtype=float)
    return {
        "rms_total": float(np.sqrt(np.mean(res ** 2))),
        "max_abs": float(np.max(np.abs(res))),
        "argmax_x": float(x[int(np.argmax(np.abs(res)))]),
        "core_le_0.8": float(np.sqrt(np.mean(res[x <= 0.8] ** 2))),
        "ped_0.8_0.95": float(np.sqrt(np.mean(res[x > 0.8][x[x > 0.8] <= 0.95] ** 2))),
        "edge_gt_0.95": float(np.sqrt(np.mean(res[x > 0.95] ** 2))),
    }


# ---------------------------------------------------------------------------
# outer Sobol scan + joint 10-D refinement
# ---------------------------------------------------------------------------
def scan_shapes(case, side, n_sobol=512, seeds=6, warm=True, top_log=None,
                rng_seed=20261218, power_W=20.0e6, progress=None):
    """Sobol scan over the 4 shape parameters; inner 6-coeff fit per shape."""
    from scipy.stats import qmc
    eng = qmc.Sobol(d=4, scramble=True, seed=rng_seed)
    U = eng.random(n_sobol)
    rng = np.random.default_rng(11)
    bounds = _bounds_for(side)
    warm_z = [_init_for(side)]
    if warm and side == "heat":
        warm_z.append(_pilot_for(side))
    out = []
    x = case["geo"]["xn"]
    m = (x >= 0.02) & (x <= 1.0)
    for i, row in enumerate(U):
        shape = SHAPE_LO + (SHAPE_HI - SHAPE_LO) * row
        try:
            tab = required_table(case, side, shape, power_W=power_W)
            req = required_curve(tab, side)
            if not np.all(np.isfinite(req[m])) or np.any(req[m] <= 0):
                continue
            rms, z, a, res = fit_family6(x[m], req[m], warm_z, bounds, rng=rng,
                                         n_random=max(0, seeds - len(warm_z)))
        except Exception:
            continue
        out.append({"rms": rms, "z": z.tolist(), "a": a.tolist(),
                    "shape": [float(v) for v in shape]})
        if progress and (i + 1) % progress == 0:
            print("  scan %4d / %4d  best %.5f" % (i + 1, n_sobol,
                                                  min(o["rms"] for o in out)),
                  flush=True)
    out.sort(key=lambda o: o["rms"])
    if top_log is not None:
        with open(top_log, "w") as fh:
            json.dump(out[:100], fh, indent=1)
    return out


def joint_pack(z6, shape, bounds):
    """10-D parameter vector: 6 z-scaled coefficients + 4 shape parameters."""
    return np.r_[np.asarray(z6, float), np.asarray(shape, float)]


def joint_unpack(p, bounds):
    z6 = np.asarray(p[:6], float)
    shape = np.asarray(p[6:], float)
    return z_to_a(z6, bounds), shape


def joint_bounds(side):
    zlo, zhi = z_bounds(_bounds_for(side))
    return np.r_[zlo, SHAPE_LO], np.r_[zhi, SHAPE_HI]


def joint_residual(p, case, side, bounds, power_W=20.0e6):
    a, shape = joint_unpack(p, bounds)
    try:
        tab = required_table(case, side, shape, power_W=power_W)
    except Exception:
        x = case["geo"]["xn"]
        return np.full(int(((x >= 0.02) & (x <= 1.0)).sum()), 20.0)
    req = required_curve(tab, side)
    x = tab["xg"]
    m = (x >= 0.02) & (x <= 1.0)
    if not np.all(np.isfinite(req[m])) or np.any(req[m] <= 0):
        return np.full(int(m.sum()), 20.0)
    return np.log(np.maximum(fam6(a, x[m]), 1e-300)) - np.log(req[m])


def joint_refine(case, side, p0, max_nfev=2000):
    """Least-squares refinement of the 10-D vector from p0."""
    lb, ub = joint_bounds(side)
    p0 = np.clip(np.asarray(p0, float), lb + 1e-10, ub - 1e-10)
    r = least_squares(joint_residual, p0,
                      args=(case, side, _bounds_for(side)),
                      bounds=(lb, ub), max_nfev=max_nfev, x_scale="jac")
    rms = float(np.sqrt(np.mean(r.fun ** 2)))
    return rms, r.x.copy(), r


def refine_candidates(case, side, candidates, n_start=16, max_nfev=1500):
    """Joint-refine the best distinct shape candidates; return sorted results."""
    bounds = _bounds_for(side)
    seen = []
    res = []
    for c in candidates:
        sh = np.asarray(c["shape"], float)
        if any(np.linalg.norm((sh - s) / (SHAPE_HI - SHAPE_LO)) < 0.04 for s in seen):
            continue
        seen.append(sh)
        p0 = joint_pack(c["z"], sh, bounds)
        rms, p, r = joint_refine(case, side, p0, max_nfev=max_nfev)
        res.append({"rms": rms, "p": p.tolist(), "nfev": int(r.nfev),
                    "status": int(r.status)})
        if len(res) >= n_start:
            break
    res.sort(key=lambda o: o["rms"])
    return res


# ---------------------------------------------------------------------------
# evaluation of one solution (fit metrics, forward closure, namelist values)
# ---------------------------------------------------------------------------
def evaluate(case, side, a, shape, power_W=20.0e6):
    """Full evaluation of one coefficient set + source shape."""
    from scipy.integrate import cumulative_trapezoid
    tab = required_table(case, side, shape, power_W=power_W)
    x = tab["xg"]
    m = (x >= 0.02) & (x <= 1.0)
    req = required_curve(tab, side)
    fit = fam6(a, x)
    res = np.log(np.maximum(fit[m], 1e-300)) - np.log(req[m])
    bands = band_stats(res, x[m])

    geo = case["geo"]
    Vp = geo["Vp"]; ang2 = geo["ang2"]; adp = np.abs(geo["abs_dpsi"])
    if side == "heat":
        denom = Vp * ang2 * np.maximum(tab["rho_g"], 1e-4) * fit
        dT = -tab["Q_tot_g"] * adp / denom
        target = tab["T_g"]
        y0 = target[0]
        pred_fwd = y0 + cumulative_trapezoid(dT, x, initial=0.0)
        # boundary-anchored backward integral:
        #   T(x) = T(1) + int_1^x (dT/dpsi) dpsi   (x runs from 1 down to 0.02)
        pred_bwd = target[-1] + cumulative_trapezoid(dT[::-1], x[::-1], initial=0.0)[::-1]
    else:
        denom = Vp * ang2 * fit
        drho = -(tab["Nfrac"] * tab["N_code"]) * adp / denom
        target = tab["rho_g"]
        y0 = target[0]
        pred_fwd = y0 + cumulative_trapezoid(drho, x, initial=0.0)
        pred_bwd = target[-1] + cumulative_trapezoid(drho[::-1], x[::-1], initial=0.0)[::-1]

    rel_l2 = float(np.sqrt(np.mean((pred_fwd - target) ** 2)) / np.sqrt(np.mean(target ** 2)))
    pts = {}
    for q in (0.5, 0.9, 0.95, 0.99, 1.0):
        vp = float(np.interp(q, x, pred_fwd)); vt = float(np.interp(q, x, target))
        vpf = float(np.interp(q, x, fit)); vr = float(np.interp(q, x, req))
        pts["%.2f" % q] = {"pred": vp, "target": vt,
                           "rel": ((vp - vt) / vt) if vt else None,
                           "fit": vpf, "req": vr, "ratio": vpf / vr}
    return {"tab": tab, "x": x, "m": m, "req": req, "fit": fit, "res": res,
            "bands": bands, "pred_fwd": pred_fwd, "pred_bwd": pred_bwd,
            "target": target, "rel_l2": rel_l2, "points": pts,
            "axis_fwd": float(pred_fwd[0]), "bnd_fwd": float(pred_fwd[-1]),
            # backward integral anchored at the boundary value: endpoints are
            # bnd_bwd (= target[-1], the anchor) and axis_bwd (= prediction at psi=0)
            "bnd_bwd": float(pred_bwd[-1]), "axis_bwd": float(pred_bwd[0]),
            "closure_gap_axis": float(pred_bwd[0] - target[0]),
            "closure_gap_bnd": float(pred_fwd[-1] - target[-1])}


def si_scale(side):
    return CHI_PER_PARAM if side == "heat" else D_SI_PER_PARAM


def solution_record(case, side, a, shape, rms_p):
    ev = evaluate(case, side, a, shape)
    src = ev["tab"]["namelist_sources"]
    rec = {
        "side": side, "rms": ev["bands"]["rms_total"],
        "rms_joint": rms_p,
        "a_code": [float(v) for v in a],
        "a_SI": [float(v) * si_scale(side) for v in a],
        "shape": [float(v) for v in shape],
        "bands": ev["bands"],
        "rel_l2": ev["rel_l2"],
        "points": ev["points"],
        "axis_fwd": ev["axis_fwd"], "bnd_fwd": ev["bnd_fwd"],
        "axis_bwd": ev["axis_bwd"], "bnd_bwd": ev["bnd_bwd"],
        "closure_gap_axis": ev["closure_gap_axis"],
        "closure_gap_bnd": ev["closure_gap_bnd"],
        "source_namelist": {k: float(v) for k, v in src.items()},
        "P_ext_MW": ev["tab"]["P_ext_MW"], "P_ohm_MW": ev["tab"]["P_ohm_MW"],
        "P_tot_MW": ev["tab"]["P_tot_MW"],
        "power_inside_frac": ev["tab"]["power_inside_LCFS_fraction"],
        "part_inside_frac": ev["tab"]["part_inside_LCFS_fraction"],
        "flags": ev["tab"]["flags"],
    }
    return rec, ev


def namelist_text(side, a, shape, src, zk_times_density=True):
    """The namelist keys to paste (only keys that change); gauss slots 2..5 = 0."""
    tp, ts, gs, gf = shape
    lines = []
    if side == "heat":
        lines += ["zk_perp_file = 'none'",
                  "ZK_perp(1) = %.10e" % a[0],
                  "ZK_perp(2) = %.10f" % a[1],
                  "ZK_perp(3) = %.10f" % a[2],
                  "ZK_perp(4) = %.10f" % a[3],
                  "ZK_perp(5) = %.10f" % a[4],
                  "ZK_perp(6) = %.10e" % a[5],
                  "use_zkperp_times_density = .%s." % ("t" if zk_times_density else "f"),
                  "heatsource      = %.10e" % src["heatsource"],
                  "heatsource_psin = %.10f" % tp,
                  "heatsource_sig  = %.10f" % ts,
                  "heatsource_gauss(1)     = %.10e" % src["heatsource_gauss"],
                  "heatsource_gauss_psin(1)= 0.0",
                  "heatsource_gauss_sig(1) = %.10f" % gs,
                  ]
        for i in range(2, 6):
            lines.append("heatsource_gauss(%d)     = 0.0" % i)
    else:
        lines += ["d_perp_file = 'none'",
                  "D_perp(1) = %.10e" % a[0],
                  "D_perp(2) = %.10f" % a[1],
                  "D_perp(3) = %.10f" % a[2],
                  "D_perp(4) = %.10f" % a[3],
                  "D_perp(5) = %.10f" % a[4],
                  "D_perp(6) = %.10e" % a[5],
                  "particlesource      = %.10e" % src["particlesource"],
                  "particlesource_psin = %.10f" % tp,
                  "particlesource_sig  = %.10f" % ts,
                  "particlesource_gauss(1)     = %.10e" % src["particlesource_gauss"],
                  "particlesource_gauss_psin(1)= 0.0",
                  "particlesource_gauss_sig(1) = %.10f" % gs,
                  ]
        for i in range(2, 6):
            lines.append("particlesource_gauss(%d)     = 0.0" % i)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Fit JOREK parameterised transport + source to target profiles (1-D steady state).")
    ap.add_argument("--side", choices=["heat", "particle"], default="heat")
    ap.add_argument("--inp-dir", default=r"K:\_scratch\inverse_20261215")
    ap.add_argument("--h5", default=r"K:\_scratch\jorek_mesh_20261215\jorek000000.h5")
    ap.add_argument("--out", default="param_scan_out")
    ap.add_argument("--n-sobol", type=int, default=512)
    ap.add_argument("--seeds", type=int, default=6, help="inner random starts per shape")
    ap.add_argument("--top", type=int, default=12, help="candidates sent to joint refinement")
    ap.add_argument("--max-nfev", type=int, default=1500)
    ap.add_argument("--power-MW", type=float, default=20.0)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    case = load_case(args.inp_dir, args.h5)
    power_W = args.power_MW * 1e6
    side = args.side
    bounds = _bounds_for(side)
    print("== %s side: Sobol %d shapes, seeds %d ==" % (side, args.n_sobol, args.seeds), flush=True)
    cands = scan_shapes(case, side, n_sobol=args.n_sobol, seeds=args.seeds,
                        rng_seed=20261218 + (0 if side == "heat" else 7),
                        power_W=power_W, progress=128)
    with open(os.path.join(args.out, "scan_%s.json" % side), "w") as fh:
        json.dump(cands[:200], fh, indent=1)
    print("  top scan probe: %.5f  shape %s" % (cands[0]["rms"], cands[0]["shape"]))
    ref = refine_candidates(case, side, cands, n_start=args.top, max_nfev=args.max_nfev)
    print("  joint refined: %d starts, best %.5f" % (len(ref), ref[0]["rms"]))

    best = ref[0]
    a, shape = joint_unpack(best["p"], bounds)
    rec, ev = solution_record(case, side, a, shape, best["rms"])
    with open(os.path.join(args.out, "best_%s.json" % side), "w") as fh:
        json.dump(rec, fh, indent=1)
    with open(os.path.join(args.out, "candidates_%s.json" % side), "w") as fh:
        json.dump(ref, fh, indent=1)
    print(json.dumps({k: rec[k] for k in ("rms", "bands", "rel_l2", "shape", "a_code")}, indent=1))
    print(namelist_text(side, a, shape, rec["source_namelist"]))
    return rec


if __name__ == "__main__":
    main()
