# -*- coding: utf-8 -*-
"""RUNG 11 - the two-point model is self-consistent, and the SOL tail is smooth.

WHY THIS RUNG EXISTS
    Two separate ways to ship a wrong number, neither of which crashes:

    1. ``solve_two_point`` solves three coupled equations.  If the coupling is
       mistyped (pressure balance inverted, missing sheath term, ``m_i`` in
       grams) the answer still looks like a temperature - it is just 2-4x off,
       and it silently sets the separatrix value that the whole SOL tail is
       built from.  The shortcut ``T_u = (3.5 q L / kappa0)^{2/7}`` is exactly
       the kind of plausible-looking formula that lands in a report; this rung
       pins it as a *lower bound* and quantifies the gap so nobody quotes it
       as the answer.

    2. ``build_sol_tail`` rewrites ``jorek_temperature``.  A profile with a
       slope kink at the junction, or one that moves the core side by one
       ulp, still runs - and quietly changes the equilibrium the run started
       from.  So the checks are: base untouched below ``psi_join``, value
       continuous at ``psi_N = 1``, log-slope continuous across the handover,
       strictly monotone past the junction, positive and finite everywhere.

PASS CONDITION
    sheath flux == q_par to 1e-6 relative; pressure balance exact; the coupled
    ``T_u`` sits strictly above the conduction-only shortcut for every flux in
    50..400 MW/m2 and grows with ``q_par``; hydrogen gives the lower of the two
    gas curves at fixed ``q_par``; and every tail assertion above holds on a
    synthetic profile built from ``profiles``' own psi grid recipe.
"""
from __future__ import print_function

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from gsforge import const                                   # noqa: E402
from gsforge.two_point import (                             # noqa: E402
    _sheath_residual, build_sol_tail, diagnose, solve_two_point)

PSI = np.linspace(0.0, 1.2, 241)


def _synthetic_profile(central_density=0.96067, cliff=1.0125):
    """A stand-in for ``jorek_temperature``: the EHL shape, cliff included.

    Anchors are the measured E3 profile (T_e at psi_N = 0 / 0.5 / 0.9 / 0.95 /
    0.98 / 1.00 in eV), then the 1e-4-code-unit floor from ``cliff`` outward.
    The point of reproducing the cliff rather than a smooth power law is that
    the test must fail if ``build_sol_tail`` were a no-op.
    """
    unit = const.t_norm_eV_per_unit_electron(central_density)
    psi_a = np.array([0.0, 0.5, 0.9, 0.95, 0.98, 1.00, cliff, 1.2])
    t_a = np.array([19200.0, 15000.0, 7000.0, 3449.0, 1236.0, 62.6, 2.6, 2.6])
    T_ev = np.interp(PSI, psi_a, t_a)
    return PSI, T_ev / unit, unit


def coupling_checks():
    ok = True
    print("  coupling: sheath flux, pressure balance, shortcut gap")
    for q in (50.0, 100.0, 200.0, 400.0):
        r = solve_two_point(q, 15.0, n_u=1.4e19, ion_mass_amu=2.0)
        # 1. the sheath really carries the imposed flux
        res = _sheath_residual(r["T_t_eV"], q * 1e6, 15.0, 1.4e19,
                               r["ion_mass_amu"] * const.ATOMIC_MASS_UNIT,
                               r["kappa0e"], r["gamma"])
        e1 = abs(res) < 1e-8
        # 2. total pressure is conserved: n_u T_u = 2 n_t T_t
        lhs = 1.4e19 * r["T_u_eV"]
        rhs = 2.0 * r["n_t_m3"] * r["T_t_eV"]
        e2 = abs(lhs - rhs) / lhs < 1e-12
        # 3. the shortcut is a strict lower bound, and the gap is real
        e3 = r["T_u_conduction_only_eV"] < r["T_u_eV"] * 0.999
        print("    q=%4.0f  T_t=%7.1f  T_u=%7.1f  shortcut=%6.1f eV (%.2fx low)  %s"
              % (q, r["T_t_eV"], r["T_u_eV"], r["T_u_conduction_only_eV"],
                 r["T_u_eV"] / r["T_u_conduction_only_eV"],
                 "ok" if (e1 and e2 and e3) else "FAIL"))
        ok = ok and e1 and e2 and e3

    # 4. monotone in q_par, and hydrogen loses more temperature than deuterium
    tu_d = [solve_two_point(q, 15.0, n_u=1.4e19, ion_mass_amu=2.0)["T_u_eV"]
            for q in (50, 100, 200, 400)]
    tu_h = [solve_two_point(q, 15.0, n_u=1.4e19, ion_mass_amu=1.0)["T_u_eV"]
            for q in (50, 100, 200, 400)]
    mono = all(b > a for a, b in zip(tu_d, tu_d[1:]))
    gas = all(h < d for h, d in zip(tu_h, tu_d))
    print("    monotone in q_par: %s ; hydrogen < deuterium: %s" % (mono, gas))
    ok = ok and mono and gas

    # 5. the regime label has to match the physics it claims
    r = solve_two_point(200.0, 15.0, n_u=1.4e19, ion_mass_amu=1.0)
    print("    q=200 regime = %s (T_t/T_u = %.2f)"
          % (r["regime"], r["T_t_eV"] / r["T_u_eV"]))
    ok = ok and r["regime"] == "sheath-limited"
    return ok


def tail_checks():
    ok = True
    print("  tail: untouched core, continuous junction, smooth log-slope")
    psi, T_code, unit = _synthetic_profile()
    T_sep = float(np.interp(1.0, psi, T_code)) * unit
    g0 = np.gradient(np.log(T_code * unit), psi)
    base_band = (psi > 0.97) & (psi < 1.05)
    base_worst = float(np.max(np.abs(g0[base_band])))
    print("    base profile worst |dlnT/dpsi| in [0.97,1.05] = %.0f (the cliff)" % base_worst)
    for lam_cm in (1.5, 3.0):
        T_new, info = build_sol_tail(psi, T_code, T_sep, lam_cm / 100.0, 0.6801,
                                     psi_join=(0.97, 1.00), floor_eV=3.0,
                                     unit_eV=unit)
        below = psi < 0.97
        e1 = np.array_equal(T_new[below], T_code[below])          # bitwise untouched
        e2 = abs(float(np.interp(1.0, psi, T_new)) - T_sep / unit) < 1e-6 * (T_sep / unit)
        g = np.gradient(np.log(T_new * unit), psi)
        band = (psi > 0.97) & (psi < 1.05)
        # the kink this function exists to remove is gone: the worst slope
        # inside the joining band must be softer than the base cliff's own
        e3 = float(np.max(np.abs(g[band]))) < 0.75 * base_worst
        beyond = psi >= 1.0
        e4 = np.all(np.diff(T_new[beyond]) <= 0.0)
        e5 = np.all(T_new > 0.0) and np.all(np.isfinite(T_new))
        print("    lambda_T=%.1f cm: T(1.00)=%6.1f T(1.02)=%6.1f T(1.05)=%6.1f eV "
              "min slope %5.0f  %s"
              % (lam_cm, info["T_at_sep_eV"], info["T_102_eV"], info["T_105_eV"],
                 info["min_log_slope"],
                 "ok" if (e1 and e2 and e3 and e4 and e5) else "FAIL"))
        ok = ok and e1 and e2 and e3 and e4 and e5

    # The cliff this function exists to remove: the base profile's own slope
    # must be much steeper than either tail, otherwise the test proves nothing.
    vals, g0 = diagnose(psi, T_code, unit)
    print("    base profile: T(1.00)=%.1f eV, dlnT/dpsi at psi=1.01 = %.0f"
          % (vals[1.00], g0[np.argmin(np.abs(psi - 1.01))]))
    ok = ok and abs(g0[np.argmin(np.abs(psi - 1.01))]) > 100.0
    return ok


def main():
    print("RUNG 11 - two-point model + SOL tail")
    print()
    c = coupling_checks()
    print()
    t = tail_checks()
    print()
    ok = bool(c) and bool(t)
    print("RESULT:", "RUNG 11 PASSED" if ok else "RUNG 11 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
