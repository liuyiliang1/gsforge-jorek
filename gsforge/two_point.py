# -*- coding: utf-8 -*-
"""Coupled two-point model, and the SOL tail it feeds into ``jorek_temperature``.

Two jobs, one module, because the second is only meaningful once the first has
produced a number:

1. **What should ``T`` be at the separatrix?**  ``solve_two_point`` solves the
   three equations that actually couple the upstream (separatrix) point to the
   target:

       T_u^{7/2} = T_t^{7/2} + (7/2) q_par L_par / kappa0e     (electron conduction)
       n_u T_u   = 2 n_t T_t                                  (total pressure is conserved)
       q_par     = gamma n_t e T_t c_s,  c_s = sqrt(2 e T_t / m_i)   (sheath)

   Dropping ``T_t^{7/2}`` -- the shortcut that is tempting because the
   conduction term dominates in the core-side estimate -- is **wrong by 2-4x**
   in the regime that matters: at ``n_u = 1.4e19`` and ``q_par >= 50 MW/m2``
   the SOL is sheath limited, ``T_t`` is not a small quantity, and the shortcut
   reports 56-110 eV where the coupled system gives 65-240 eV.  ``regime`` in
   the result says which limit you are in, so a report can be qualified rather
   than guessed.

2. **Write that number into the profile file.**  ``build_sol_tail`` replaces the
   SOL segment of ``jorek_temperature`` with an exponential decay
   ``T = T_sep * exp(-(psi_N - 1) / (lambda_T / a_min))``, blended onto the
   untouched base over ``psi_join`` with a smoothstep and clipped by a *soft*
   floor.  Why bother: the profile produced by the naive route holds
   ``T = 1e-4`` (code units, ~2.6 eV here) all the way from ``psi_N ~ 1.01``
   outward, i.e. a **cliff, not a gradient**.  A 20 MW SOL cannot cross a
   2.6 eV boundary layer, and the inverse-transport solver answers that cliff
   with the only thing it can -- a 100 m^2/s plateau and a 0.34 value just
   inside it (a 293x jump inside 1-2 cm).  Fixing the target is what makes the
   inverse well-conditioned; see the README section "The SOL tail".

Both are pure functions of numbers: no g-file, no JOREK run, no I/O unless the
CLI is asked to read/write a profile file.

Units are explicit everywhere: ``T`` in the profile file is **JOREK code units**
of the *total* temperature; the electron temperature in eV is
``T_code * const.t_norm_eV_per_unit_electron(central_density)``, and
``T_tot_eV = 2 * T_e_eV`` for the single-temperature model600.
"""
import argparse
import sys

import numpy as np

from . import const

#: Electron parallel heat conductivity [W m^-1 eV^-3.5] (Spitzer, Z=1).
KAPPA0E = 2000.0
#: Sheath heat transmission coefficient for a deuterium plasma.
GAMMA_SHEATH = 7.0
#: Default upstream density for the EHL boundary, m^-3 (``n_u`` at psi_N ~ 1).
N_U_DEFAULT = 1.4e19


class TwoPointResult(dict):
    """Dictionary with attribute access, so callers can use ``r.T_u_eV``."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(item)


def _sheath_residual(T_t, q, L_par, n_u, mass_ion, kappa0e, gamma):
    """Sheath flux from ``T_t``, divided by the imposed ``q`` -- minus one."""
    T_u = (T_t ** 3.5 + 3.5 * q * L_par / kappa0e) ** (1.0 / 3.5)
    n_t = n_u * T_u / (2.0 * T_t)                      # pressure: n_u T_u = 2 n_t T_t
    c_s = np.sqrt(2.0 * const.E_CHARGE * T_t / mass_ion)
    q_sheath = gamma * n_t * const.E_CHARGE * T_t * c_s
    return q_sheath / q - 1.0


def solve_two_point(q_parallel_mw, L_parallel_m, n_u=N_U_DEFAULT,
                    ion_mass_amu=1.0, kappa0e=KAPPA0E, gamma=GAMMA_SHEATH,
                    T_floor_eV=1.0):
    """Solve the coupled conduction + pressure + sheath system for one point.

    Parameters
    ----------
    q_parallel_mw : float
        Parallel heat flux density at the target [MW/m^2].
    L_parallel_m : float
        Connection length (target to upstream midplane, one leg) [m].
    n_u : float
        Upstream (separatrix) density [m^-3].
    ion_mass_amu : float
        Ion mass in atomic units (1 = hydrogen, 2 = deuterium).
    kappa0e, gamma : float
        Spitzer conductivity [W/m/eV^3.5] and sheath transmission coefficient.

    Returns
    -------
    TwoPointResult with ``T_t_eV``, ``T_u_eV``, ``T_u_conduction_only_eV``,
    ``n_t_m3``, ``regime`` (``"sheath-limited"`` or ``"conduction-limited"``),
    plus the inputs, so a report can quote them without re-deriving.
    """
    q = float(q_parallel_mw) * 1e6
    L_par = float(L_parallel_m)
    mass_ion = float(ion_mass_amu) * const.ATOMIC_MASS_UNIT

    if q <= 0.0:
        raise ValueError("q_parallel must be positive, got %r" % (q_parallel_mw,))
    if L_par <= 0.0:
        raise ValueError("L_parallel must be positive, got %r" % (L_parallel_m,))
    if n_u <= 0.0:
        raise ValueError("n_u must be positive, got %r" % (n_u,))

    # The root lives between the two limits: T_t -> 0 (pure conduction, the
    # sheath would need an infinite density) and the conduction-free value
    # where T_u == T_t.  Bracket generously and let brentq find it.
    lo = 1e-6
    hi = max(10.0, 4.0 * (3.5 * q * L_par / kappa0e) ** (2.0 / 7.0))
    f_lo = _sheath_residual(lo, q, L_par, n_u, mass_ion, kappa0e, gamma)
    f_hi = _sheath_residual(hi, q, L_par, n_u, mass_ion, kappa0e, gamma)
    while f_lo * f_hi > 0.0 and hi < 1e7:
        hi *= 2.0
        f_hi = _sheath_residual(hi, q, L_par, n_u, mass_ion, kappa0e, gamma)
    if f_lo * f_hi > 0.0:
        raise ValueError(
            "no physical solution for q=%.1f MW/m2, L=%.1f m, n_u=%.2e m^-3: "
            "the sheath cannot carry that flux at any target temperature"
            % (q_parallel_mw, L_par, n_u))

    T_t = _brentq(_sheath_residual, lo, hi,
                  args=(q, L_par, n_u, mass_ion, kappa0e, gamma))
    T_u = (T_t ** 3.5 + 3.5 * q * L_par / kappa0e) ** (1.0 / 3.5)
    n_t = n_u * T_u / (2.0 * T_t)
    T_cond_only = (3.5 * q * L_par / kappa0e) ** (2.0 / 7.0)

    regime = "sheath-limited" if T_t ** 3.5 > 0.5 * T_u ** 3.5 else "conduction-limited"

    return TwoPointResult(
        T_t_eV=float(T_t), T_u_eV=float(T_u), T_u_conduction_only_eV=float(T_cond_only),
        n_t_m3=float(n_t), regime=regime,
        q_parallel_mw=float(q_parallel_mw), L_parallel_m=L_par,
        n_u=n_u, ion_mass_amu=ion_mass_amu, kappa0e=kappa0e, gamma=gamma,
    )


def _brentq(f, a, b, args=()):
    """Bisection with fallback, so the module does not require SciPy."""
    fa = f(a, *args)
    fb = f(b, *args)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    for _ in range(200):
        m = 0.5 * (a + b)
        fm = f(m, *args)
        if fm == 0.0 or abs(b - a) < 1e-12 * max(1.0, abs(m)):
            return m
        if fa * fm < 0.0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b)


# --------------------------------------------------------------------------------------
# the SOL tail
# --------------------------------------------------------------------------------------
def _softmax_pow(x, y, p=8.0):
    """Smooth ``max(x, y)``: no slope kink where the floor takes over."""
    return (x ** p + y ** p) ** (1.0 / p)


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_sol_tail(psi, T_code, T_sep_eV, lambda_T_m, amin_m,
                   psi_join=(0.97, 1.00), floor_eV=3.0, unit_eV=None,
                   central_density=None):
    """Replace the SOL segment of a ``jorek_temperature`` array with a decay tail.

    ``psi`` and ``T_code`` are the columns of ``jorek_temperature`` (psi_N and
    JOREK code units of the *total* temperature).  Inside ``psi_join[0]`` the
    base profile is returned **bitwise unchanged**; over ``psi_join`` a
    smoothstep hands over to

        T(psi) = max_soft(T_sep * exp(-(psi - 1) / dpsi), floor),  dpsi = lambda_T / a_min

    and outside psi_N = 1 that tail is the answer.  The floor is a soft
    (p-norm) max so the log-slope stays continuous where the tail meets the
    floor -- a hard ``max`` there is the very kink this function exists to
    remove.  The result is asserted to be finite, positive and non-increasing
    beyond ``psi_join[1]``.

    Parameters
    ----------
    T_sep_eV : float
        Electron temperature at psi_N = 1 [eV].
    lambda_T_m : float
        Radial SOL decay length [m]; ``dpsi = lambda_T / a_min``.
    amin_m : float
        Minor radius [m] -- the psi_N-to-metres conversion.
    unit_eV : float, optional
        eV per code unit.  Default: derived from ``central_density``, else
        ``const``'s EHL default.  This is the *electron* factor; the file holds
        the total temperature, which is why both sides use ``T_sep_eV`` in eV
        and divide by ``unit_eV`` only once.

    Returns
    -------
    (T_new, info) -- the modified code-unit array and a diagnostics dict.
    """
    psi = np.asarray(psi, dtype=float)
    T_code = np.asarray(T_code, dtype=float)
    if psi.shape != T_code.shape:
        raise ValueError("psi and T_code must have the same shape")
    if np.any(np.diff(psi) <= 0.0):
        raise ValueError("psi_N must be strictly increasing")
    if T_sep_eV <= 0.0 or lambda_T_m <= 0.0 or amin_m <= 0.0:
        raise ValueError("T_sep_eV, lambda_T_m and amin_m must all be positive")

    if unit_eV is None:
        if central_density is not None:
            unit_eV = const.t_norm_eV_per_unit_electron(float(central_density))
        else:
            unit_eV = 25900.0

    p0, p1 = float(psi_join[0]), float(psi_join[1])
    if not (0.0 <= p0 < p1):
        raise ValueError("psi_join must satisfy 0 <= psi_join[0] < psi_join[1]")

    dpsi = float(lambda_T_m) / float(amin_m)
    T_sep_code = float(T_sep_eV) / float(unit_eV)
    floor_code = float(floor_eV) / float(unit_eV)

    tail = np.empty_like(psi)
    for k, q in enumerate(psi):
        raw = T_sep_code * np.exp(-(q - 1.0) / dpsi)
        tail[k] = _softmax_pow(raw, floor_code)

    w = _smoothstep((psi - p0) / (p1 - p0))
    T_new = np.where(psi < p0, T_code, (1.0 - w) * T_code + w * tail)

    if np.any(~np.isfinite(T_new)):
        raise ValueError("the new tail produced non-finite values")
    if np.any(T_new <= 0.0):
        raise ValueError("the new tail produced non-positive temperature")
    beyond = psi >= p1
    if beyond.any() and np.any(np.diff(T_new[beyond]) > 0.0):
        raise ValueError("the new tail is not monotonically decreasing in the SOL")

    g = np.gradient(np.log(T_new * float(unit_eV)), psi)
    info = dict(
        T_sep_eV=T_sep_eV, lambda_T_m=lambda_T_m, dpsi=dpsi, unit_eV=unit_eV,
        floor_eV=floor_eV, psi_join=(p0, p1),
        T_at_sep_eV=float(np.interp(1.00, psi, T_new)) * float(unit_eV),
        T_102_eV=float(np.interp(1.02, psi, T_new)) * float(unit_eV),
        T_105_eV=float(np.interp(1.05, psi, T_new)) * float(unit_eV),
        T_110_eV=float(np.interp(1.10, psi, T_new)) * float(unit_eV),
        min_log_slope=float(np.min(g[(psi > p0) & (psi < 1.25)])),
        untouched_below_p0=bool(np.array_equal(T_new[psi < p0], T_code[psi < p0])),
    )
    return T_new, info


def diagnose(psi, T_code, unit_eV, psi_list=(0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10)):
    """Report T_eV and the log-slope at a handful of psi_N values."""
    psi = np.asarray(psi, dtype=float)
    T_ev = np.asarray(T_code, dtype=float) * float(unit_eV)
    g = np.gradient(np.log(T_ev), psi)
    vals = {}
    for q in psi_list:
        vals[q] = float(np.interp(q, psi, T_ev))
    return vals, g


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _fmt_row(r):
    return ("q=%5.0f MW/m2  L=%4.1f m  T_t=%7.1f  T_u=%7.1f eV  "
            "(conduction-only %6.1f eV, %.2fx low)  %s"
            % (r["q_parallel_mw"], r["L_parallel_m"], r["T_t_eV"], r["T_u_eV"],
               r["T_u_conduction_only_eV"],
               r["T_u_eV"] / max(r["T_u_conduction_only_eV"], 1e-9), r["regime"]))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m gsforge.two_point",
        description="Coupled two-point model for the separatrix temperature, and "
                    "the SOL tail writer for jorek_temperature.")
    ap.add_argument("--q", default="50,100,200,400",
                    help="parallel heat flux at the target, MW/m^2 (comma list)")
    ap.add_argument("--L", type=float, default=15.0, help="connection length [m]")
    ap.add_argument("--n", type=float, default=N_U_DEFAULT, help="upstream density [m^-3]")
    ap.add_argument("--gas", default="h", choices=["h", "d", "t"],
                    help="ion species: h mass 1, d mass 2, t mass 3 (EHL is h)")
    ap.add_argument("--kappa0", type=float, default=KAPPA0E)
    ap.add_argument("--gamma", type=float, default=GAMMA_SHEATH)
    ap.add_argument("--profile", default="", help="jorek_temperature to read/write")
    ap.add_argument("--tsep", type=float, default=None,
                    help="T_e at psi_N=1 in eV; omit to keep the file's own value")
    ap.add_argument("--lambda-cm", type=float, default=1.5, help="lambda_T [cm]")
    ap.add_argument("--amin", type=float, default=0.6801, help="minor radius [m]")
    ap.add_argument("--central-density", type=float, default=None,
                    help="JOREK central_density; sets the eV-per-code-unit factor")
    ap.add_argument("--psi-join", default="0.97,1.00")
    ap.add_argument("--floor-ev", type=float, default=3.0)
    ap.add_argument("--out", default="", help="output profile (default: stdout only)")
    ap.add_argument("--report", default="", help="only diagnose this profile")
    args = ap.parse_args(argv)

    mass = {"h": 1.0, "d": 2.0, "t": 3.0}[args.gas]

    if args.profile and not args.report and not args.out:
        rows = []
        if args.tsep is not None:
            print("Fixing T_e(psi_N=1) = %.1f eV (from --tsep)" % args.tsep)
        else:
            from .transport_inverse import read_profile
            psi0, T0 = read_profile(args.profile)
            unit = (const.t_norm_eV_per_unit_electron(args.central_density)
                    if args.central_density else 25900.0)
            Tsep = float(np.interp(1.0, psi0, T0)) * unit
            print("T_e(psi_N=1) in %s = %.1f eV -> reused" % (args.profile, Tsep))
            args.tsep = Tsep
        for q in [float(v) for v in args.q.split(",") if v.strip()]:
            rows.append(_fmt_row(solve_two_point(q, args.L, args.n, mass,
                                                 args.kappa0, args.gamma)))
        print("\n".join(rows))
        print("\n-> pass --tsep <eV> explicitly; the two-point value above assumes a "
              "single q_parallel and a single L_parallel, neither of which the file knows.")
        return 0

    if args.report:
        from .transport_inverse import read_profile
        psi0, T0 = read_profile(args.report)
        unit = (const.t_norm_eV_per_unit_electron(args.central_density)
                if args.central_density else 25900.0)
        vals, g = diagnose(psi0, T0, unit)
        print("%s  (1 code unit = %.0f eV)" % (args.report, unit))
        for q, v in vals.items():
            k = int(np.argmin(np.abs(psi0 - q)))
            print("  psi_N=%.2f  T_e=%8.1f eV   dlnT/dpsi=%7.1f" % (q, v, g[k]))
        return 0

    for q in [float(v) for v in args.q.split(",") if v.strip()]:
        print(_fmt_row(solve_two_point(q, args.L, args.n, mass,
                                       args.kappa0, args.gamma)))

    if args.out:
        from .transport_inverse import read_profile, write_jorek_profile
        if not args.profile:
            ap.error("--out needs --profile to read")
        psi0, T0 = read_profile(args.profile)
        unit = (const.t_norm_eV_per_unit_electron(args.central_density)
                if args.central_density else 25900.0)
        Tsep = args.tsep if args.tsep is not None else \
            float(np.interp(1.0, psi0, T0)) * unit
        pj = tuple(float(v) for v in args.psi_join.split(","))
        T_new, info = build_sol_tail(psi0, T0, Tsep, args.lambda_cm / 100.0,
                                     args.amin, pj, args.floor_ev, unit)
        write_jorek_profile(args.out, psi0, T_new)
        print("\nwrote %s  (T_sep=%.1f eV, lambda_T=%.1f cm)" % (args.out, Tsep, args.lambda_cm))
        print("  T(1.00)=%.1f  T(1.02)=%.1f  T(1.05)=%.1f  T(1.10)=%.1f eV  min slope %.0f"
              % (info["T_at_sep_eV"], info["T_102_eV"], info["T_105_eV"],
                 info["T_110_eV"], info["min_log_slope"]))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
