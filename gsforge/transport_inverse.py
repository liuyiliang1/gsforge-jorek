# -*- coding: utf-8 -*-
"""Inverse transport: which ``D_perp`` / ``ZK_perp`` keep a given profile steady?

Input
-----
* a Grad-Shafranov equilibrium (g-file: ``psirz``, ``ssimag``, ``ssibry``),
* a target density profile ``rho(psi_N)`` (JOREK units, ``n / n0``),
* a target temperature profile ``T(psi_N)`` (JOREK units, **total** T = Te + Ti),
* the total external heating power [W], particle source [1/s], and deposition shapes,
* optional Ohmic heating ``eta_ohmic`` (JOREK code units).

Steady-state, flux-surface-averaged balance in JOREK ``model600``
-----------------------------------------------------------------
Pinned against JOREK Wiki (``normalization.pdf``) and ``jorek_dlut`` source
(``models/model600/mod_elt_matrix_fft.f90:1654-1660, 2002-2025``,
``diagnostics/mod_integrals3D.f90:1535-1536, 2086-2092, 2357-2469``,
``models/constants.f90:17``, ``models/mod_plasma_functions.f90:27-44``):

In JOREK reduced MHD (single-fluid temperature, zero flows/impurities), the
density and pressure equations use **conservative** perpendicular divergence
operators::

    d rho / dt = div( D_prof  grad_perp rho ) + S_rho
    d  p  / dt = div( ZK_prof grad_perp T   ) + S_T + (gamma - 1) eta (j/R)^2

with ``p = rho * T`` (code units), internal energy density ``e = p / (gamma-1)``,
and ``gamma = 5/3``.  On flux surfaces ``rho = rho(psi)``, ``T = T(psi)`` we
have ``grad_perp f = grad f = f'(psi) grad psi``, so Gauss's theorem gives an
exact volume balance inside each closed flux surface ``psi`` even when
``D_prof(psi)`` and ``ZK_prof(psi)`` vary radially::

    int_V div(K grad f) dV = K(psi) * f'(psi) * V'(psi) * <|grad psi|^2>(psi)

where ``V' = dV/d|psi| = oint 2*pi*R dl / |grad psi|`` and
``<|grad psi|^2> = oint 2*pi*R |grad psi| dl / V'``.

Normalization (JOREK Wiki ``normalization.pdf`` & ``mod_integrals3D.f90``)::

    n0       = central_density * 1e20                     [m^-3]
    rho0     = central_mass * ATOMIC_MASS_UNIT * n0       [kg m^-3]
    t0       = sqrt(MU0 * rho0)                           [s]
    p0       = 1 / MU0                                    [Pa]
    q0       = p0 / t0                                    [W / (code p * m^3 / t0)]
    S_T,SI   = S_T / ((gamma - 1) * MU0 * t0)             [W m^-3]
      => P_code = int S_T dV = (gamma - 1) * P_phys / q0
    S_n,SI   = S_rho * n0 / t0                            [m^-3 s^-1]
      => N_code = int S_rho dV = Ndot_phys * t0 / n0
    D_SI     = D_code / t0                                [m^2 s^-1]
    K_SI     = ZK_prof * sqrt(rho0/MU0) / (gamma - 1)     [kg m^-1 s^-1]
    chi_SI   = K_SI / (rho * rho0)
             = ZK_prof / ((gamma - 1) * rho * t0)         [m^2 s^-1]
    kappa_SI = n_SI * chi_SI = n0 * ZK_prof / ((gamma - 1) * t0)  [m^-1 s^-1]

Hence in steady state (for ``use_zkperp_times_density = .false.``)::

    ZK_prof(psi) = Q_tot_code(psi) / [ V' <|grad psi|^2> |dT/dpsi| ]
    D_prof(psi)  = N_tot_code(psi) / [ V' <|grad psi|^2> |d rho/dpsi| ]

If ``use_zkperp_times_density = .true.`` in JOREK (the default from 2026-12 on),
JOREK evaluates ``ZK_prof = get_zkperp(psi_N) * max(rho, zkperp_density_floor)``,
so the table written to ``zkperp.dat`` is ``ZK_prof / max(rho, floor)``.
Because the temperature equation carries rho on the time derivative
(``amat(var_T,var_T)`` holds ``r0_corr``, ``mod_elt_matrix_fft.f90:4202``) while
the conduction term does not, the two factors cancel wherever
``rho > floor``, and the effective

    chi_SI(psi) = ZK_file(psi) * gamma0 / (gamma - 1)

is **independent of rho**.  Below the floor the effective chi is
``ZK_file * floor / rho``, i.e. it is suppressed only in the very edge where
``rho < zkperp_density_floor`` (never in the SOL, where rho ~ 0.01-0.1).

Two units are always written (2026-12-10 user requirement) -- the inversion
gives ONE physical profile, and it is delivered twice:

* ``zkperp.dat`` / ``dperp.dat``  -- JOREK code units, ready for the namelist
  (``zkperp.dat`` already divided by the density when ``use_zkperp_times_density``
  is on, so JOREK reproduces the same physical chi);
* ``zkperp_SI.dat`` / ``dperp_SI.dat`` -- SI, m^2/s, for the physics check.

One physical profile -> two tables; never hand-convert one into the other.

Output files match JOREK's ``readProf`` / ``check_num_prof`` format
(``datatypes/profiles.f90``, ``models/read_num_profiles.f90:198-255``): two
columns ``psi_N value``, no header, no comments, LF line endings, starting at
``0``, strictly increasing past ``1.03``, finite and non-negative.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RectBivariateSpline

from . import const
from .contour import contour_path
from .gfile_io import read_eqdsk


# ---------------------------------------------------------------------------
# JOREK normalisation (JOREK Wiki normalization.pdf & models/constants.f90)
# ---------------------------------------------------------------------------


class Norm(object):
    """Exact SI <-> JOREK code-unit conversions (length unit = 1 m).

    Pinned against JOREK Wiki ``normalization.pdf``, ``models/constants.f90:17``
    (``ATOMIC_MASS_UNIT = 1.660539040d-27``), ``models/mod_plasma_functions.f90``,
    and ``diagnostics/mod_integrals3D.f90:2086,2357-2469``.
    """

    gamma = const.GAMMA_JOREK

    def __init__(self, central_density=0.96067, central_mass=1.0, l0=1.0):
        self.central_density = float(central_density)          # [1e20 m^-3]
        self.central_mass = float(central_mass)                # [AMU]
        self.l0 = float(l0)                                    # [m]
        self.n0 = const.n_norm(central_density)                # [m^-3]
        self.rho0 = self.n0 * self.central_mass * const.ATOMIC_MASS_UNIT  # [kg m^-3]
        self.t0 = float(np.sqrt(const.MU0 * self.rho0))        # [s] (matches h5 t_norm)
        self.p0 = 1.0 / const.MU0                              # [Pa] per code p
        self.q0 = self.p0 * (self.l0 ** 3) / self.t0           # [W] per code p*m^3/t0
        self.v0 = self.l0 / self.t0                            # [m/s] per code v
        self.gamma0 = (self.l0 ** 2) / self.t0                 # [m^2/s] per code D
        self.part0 = self.n0 / self.t0                         # [1/s] per code int S_rho dV
        self.heat0 = self.q0 / (self.gamma - 1.0)              # [W] per code int S_T dV

    def power_code(self, power_W):
        """Physical heating power [W] -> code heat_source volume integral.

        In JOREK ``S_T,SI = S_T / ((gamma - 1) * MU0 * t0) = heat0 * S_T``, so
        ``int S_T dV = (gamma - 1) * P_phys / q0 = P_phys / heat0``.
        """
        return (self.gamma - 1.0) * float(power_W) / self.q0

    def power_SI(self, power_code_val):
        """Code heat_source volume integral -> physical power [W]."""
        return float(power_code_val) * self.heat0

    def particles_code(self, particles_per_s):
        """Physical particle source [1/s] -> code particle_source volume integral."""
        return float(particles_per_s) / self.part0

    def particles_SI(self, part_code_val):
        """Code particle_source volume integral -> physical particles [1/s]."""
        return float(part_code_val) * self.part0

    def D_to_SI(self, D_code):
        """JOREK code D_perp -> physical particle diffusivity D_SI [m^2/s]."""
        return np.asarray(D_code, dtype=float) * self.gamma0

    def ZK_to_chi_SI(self, ZK_code, rho, times_density=False, density_floor=1e-4):
        """JOREK code ZK_perp -> physical thermal diffusivity chi_SI [m^2/s].

        From JOREK Wiki: ``K_SI = K * sqrt(rho0/MU0) / (gamma - 1)`` and
        ``chi_SI = K_SI / (rho * rho0) = K / ((gamma - 1) * rho * t0)``.
        When ``use_zkperp_times_density = .true.``, ``ZK_prof = ZK_file * rho``,
        so ``chi_SI = ZK_file / ((gamma - 1) * t0)``.
        """
        zk = np.asarray(ZK_code, dtype=float)
        if times_density:
            return zk * self.gamma0 / (self.gamma - 1.0)
        r = np.maximum(np.asarray(rho, dtype=float), float(density_floor))
        return zk * self.gamma0 / ((self.gamma - 1.0) * r)

    def ZK_to_kappa_SI(self, ZK_code, rho=None, times_density=False, density_floor=1e-4):
        """JOREK code ZK_perp -> physical thermal conductivity kappa_SI = n*chi [m^-1 s^-1]."""
        zk = np.asarray(ZK_code, dtype=float)
        if times_density:
            if rho is None:
                raise ValueError("rho required for kappa_SI when times_density=True")
            zk = zk * np.maximum(np.asarray(rho, dtype=float), float(density_floor))
        return self.n0 * self.gamma0 * zk / (self.gamma - 1.0)

    def report(self):
        return {
            "central_density[1e20/m3]": self.central_density,
            "central_mass[AMU]": self.central_mass,
            "n0[m^-3]": self.n0,
            "rho0[kg/m3]": self.rho0,
            "t0[s]": self.t0,
            "1/t0[1/s]": 1.0 / self.t0,
            "p0[Pa]": self.p0,
            "power0_pressure[W]": self.q0,
            "power0_energy[W]": self.heat0,
            "P_1MW_in_code_source": self.power_code(1.0e6),
            "D_SI_per_code[m2/s]": self.gamma0,
            "chi_SI_per_code_at_rho1[m2/s]": self.gamma0 / (self.gamma - 1.0),
        }


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------


def read_profile(path):
    """Two-column (psi_N, value) file as written by eqdsk2jorek/writProf."""
    data = np.loadtxt(path, dtype=float, ndmin=2)
    if data.shape[1] < 2:
        raise ValueError("%s: expected >=2 columns, got %d" % (path, data.shape[1]))
    xn = data[:, 0].astype(float)
    y = data[:, 1].astype(float)
    if np.any(np.diff(xn) <= 0.0):
        raise ValueError("%s: psi_N is not strictly increasing" % path)
    if abs(xn[0]) > 1e-6:
        raise ValueError("%s: profile does not start at psi_N=0 (%.3e)"
                         % (path, xn[0]))
    if xn[-1] < 1.03:
        raise ValueError("%s: profile ends at psi_N=%.3f < 1.03" % (path, xn[-1]))
    if not np.all(np.isfinite(y)):
        raise ValueError("%s: non-finite values" % path)
    return xn, y


def _grad(xn, y, xq):
    """d y/d psi_N at xq, central differences, clamped outside."""
    d = np.gradient(y, xn)
    return np.interp(xq, xn, d, left=d[0], right=d[-1])


# ---------------------------------------------------------------------------
# flux geometry
# ---------------------------------------------------------------------------


def _interp2(F, R, Z, pts):
    """Bilinear sample of F[j,i] on the (Z,R) grid at (R,Z) points."""
    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=float)
    F = np.asarray(F, dtype=float)
    r = np.clip(pts[:, 0], R[0], R[-1])
    z = np.clip(pts[:, 1], Z[0], Z[-1])
    i = np.clip(np.searchsorted(R, r) - 1, 0, R.size - 2)
    j = np.clip(np.searchsorted(Z, z) - 1, 0, Z.size - 2)
    tr = (r - R[i]) / (R[i + 1] - R[i])
    tz = (z - Z[j]) / (Z[j + 1] - Z[j])
    return ((1 - tr) * (1 - tz) * F[j, i]
            + tr * (1 - tz) * F[j, i + 1]
            + (1 - tr) * tz * F[j + 1, i]
            + tr * tz * F[j + 1, i + 1])


def flux_geometry(g, xn_levels):
    """Compute V'(|psi|), <|grad psi|^2>, <R^2>, <1/R^2>, and V(psi_N) on closed surfaces."""
    R = np.asarray(g["R"], dtype=float)
    Z = np.asarray(g["Z"], dtype=float)
    F = np.asarray(g["psirz"], dtype=float)
    if F.shape != (Z.size, R.size):
        raise ValueError("psirz must be [nZ,nR]; got %r for %r"
                         % (F.shape, (Z.size, R.size)))
    psi_ax = float(g["ssimag"])
    psi_bd = float(g["ssibry"])
    dpsi = psi_bd - psi_ax
    abs_dpsi = abs(dpsi)
    if abs_dpsi < 1e-14:
        raise ValueError("degenerate flux span: ssimag=%r ssibry=%r" % (psi_ax, psi_bd))

    spl = RectBivariateSpline(Z, R, F, kx=3, ky=3)

    out = {"xn": [], "Vp": [], "ang2": [], "Lr": [], "R2avg": [], "invR2avg": []}
    for xn in xn_levels:
        ring = contour_path(R, Z, F, psi_ax + float(xn) * dpsi)
        if ring is None:
            continue
        seg = np.diff(ring, axis=0)
        dl = np.hypot(seg[:, 0], seg[:, 1])
        mid = 0.5 * (ring[1:] + ring[:-1])
        gx = spl.ev(mid[:, 1], mid[:, 0], dx=0, dy=1)
        gy = spl.ev(mid[:, 1], mid[:, 0], dx=1, dy=0)
        grad = np.hypot(gx, gy)
        ok = grad > 1e-14
        if ok.sum() < 8:
            continue
        Rm = mid[ok, 0]
        w = dl[ok]
        gm = grad[ok]
        dVp = 2.0 * np.pi * Rm * w / gm
        Vp = float(np.sum(dVp))
        if Vp <= 0.0:
            continue
        ang2 = float(2.0 * np.pi * np.sum(Rm * w * gm) / Vp)
        R2avg = float(np.sum(dVp * (Rm ** 2)) / Vp)
        invR2avg = float(np.sum(dVp / (Rm ** 2)) / Vp)
        out["xn"].append(float(xn))
        out["Vp"].append(Vp)
        out["ang2"].append(ang2)
        out["Lr"].append(float(2.0 * np.pi * np.sum(Rm * w)))
        out["R2avg"].append(R2avg)
        out["invR2avg"].append(invR2avg)

    for k in out:
        out[k] = np.asarray(out[k], dtype=float)
    if out["xn"].size < 8:
        raise RuntimeError("flux geometry: only %d usable surfaces"
                           % out["xn"].size)
    out["psi_ax"] = psi_ax
    out["psi_bd"] = psi_bd
    out["dpsi"] = dpsi
    out["abs_dpsi"] = abs_dpsi
    # Volume inside each surface: include core cap [0, xn[0]] where V'(psi) -> Vp[0]
    v0 = out["Vp"][0] * out["xn"][0] * abs_dpsi
    V = v0 + cumulative_trapezoid(out["Vp"] * abs_dpsi, out["xn"], initial=0.0)
    out["V"] = V
    return out


# ---------------------------------------------------------------------------
# deposition shapes & volume integrals
# ---------------------------------------------------------------------------


def dep_shape(xn, kind="tanh", psin=0.9, sig=0.1):
    """Normalised *shape* of a source on the psi_N grid (no amplitude)."""
    xn = np.asarray(xn, dtype=float)
    if kind == "tanh":
        return 0.5 - 0.5 * np.tanh((xn - psin) / max(sig, 1e-6))
    if kind == "gauss":
        return np.exp(-((xn - psin) / max(sig, 1e-6)) ** 2)
    if kind == "edge":
        return 0.5 + 0.5 * np.tanh((xn - psin) / max(sig, 1e-6))
    if kind == "flat":
        return np.ones_like(xn)
    raise ValueError("unknown deposition kind %r" % kind)


def _core_integral_grid(geo, xn, xmax=1.0):
    """Monotone integration grid on [0, xmax] combining xn points and endpoints."""
    xn = np.asarray(xn, dtype=float)
    xmax = float(xmax)
    inner = xn[(xn > 0.0) & (xn < xmax)]
    x_int = np.unique(np.concatenate(([0.0], inner, [xmax])))
    Vp_int = np.interp(x_int, geo["xn"], geo["Vp"],
                       left=geo["Vp"][0], right=geo["Vp"][-1])
    return x_int, Vp_int


def shape_volume_integral(geo, xn, shape, xmax=1.0):
    """Core volume integral ``int_{0}^{xmax} shape(psi_N) dV`` in m^3."""
    xn = np.asarray(xn, dtype=float)
    shape = np.asarray(shape, dtype=float)
    x_int, Vp_int = _core_integral_grid(geo, xn, xmax=xmax)
    s_int = np.interp(x_int, xn, shape, left=shape[0], right=shape[-1])
    abs_dpsi = float(geo.get("abs_dpsi", abs(geo["dpsi"])))
    return float(np.trapezoid(s_int * Vp_int * abs_dpsi, x_int))


def cumulative(geo, xn, shape, xmax=1.0):
    """Fraction of the source deposited inside each psi_N level over [0, xmax].

    Uses exact second-order trapezoidal integration on [0, xmax] (default
    ``xmax = 1.0``, i.e. normalized inside the LCFS rather than leaking onto a
    clamped-V' SOL).  Guarantees ``Q(0) = 0`` and ``Q(psi_N >= xmax) = 1``.

    Returns ``(frac_on_xn, weight_per_dpsiN_on_xn)``.
    """
    xn = np.asarray(xn, dtype=float)
    shape = np.asarray(shape, dtype=float)
    xmax = float(xmax)
    x_int, Vp_int = _core_integral_grid(geo, xn, xmax=xmax)
    s_int = np.interp(x_int, xn, shape, left=shape[0], right=shape[-1])
    w_int = s_int * Vp_int
    Q_int = cumulative_trapezoid(w_int, x_int, initial=0.0)
    tot = float(Q_int[-1])
    if tot <= 0.0:
        raise RuntimeError("deposition has no weight inside psi_N <= %.3f" % xmax)
    frac_int = Q_int / tot
    frac = np.interp(xn, x_int, frac_int, left=0.0, right=1.0)
    Vp_xn = np.interp(xn, geo["xn"], geo["Vp"],
                      left=geo["Vp"][0], right=geo["Vp"][-1])
    w_norm = np.where(xn <= xmax, shape * Vp_xn / tot, 0.0)
    return frac, w_norm


def composite_dep_shape(geo, xn, kind, psin, sig,
                        gauss_frac=0.0, gauss_psin=0.0, gauss_sig=0.2,
                        gauss_ratio=None, xmax=1.0):
    """Build JOREK-compatible composite deposition shape (base + optional Gaussian).

    Returns ``(shape_on_xn, base_amp_per_unit_int, gauss_amp_per_unit_int)``
    where ``base_amp_per_unit_int * S_code_total`` gives the exact JOREK
    namelist amplitude (e.g. ``heatsource`` / ``particlesource``) and
    ``gauss_amp_per_unit_int * S_code_total`` gives ``heatsource_gauss`` /
    ``particlesource_gauss``.
    """
    s_base = dep_shape(xn, kind, psin, sig)
    s_g = dep_shape(xn, "gauss", gauss_psin, gauss_sig)
    V_base = shape_volume_integral(geo, xn, s_base, xmax=xmax)
    V_gauss = shape_volume_integral(geo, xn, s_g, xmax=xmax)

    if gauss_ratio is not None:
        r = float(gauss_ratio)
        if r < 0.0:
            raise ValueError("gauss_ratio must be >= 0, got %r" % r)
        s_tot = s_base + r * s_g
        V_tot = V_base + r * V_gauss
        if V_tot <= 0.0:
            raise RuntimeError("composite source has zero volume integral inside LCFS")
        return s_tot, 1.0 / V_tot, r / V_tot

    gf = float(gauss_frac or 0.0)
    if gf < 0.0 or gf > 1.0:
        raise ValueError("gauss_frac must be in [0, 1], got %r" % gf)
    if gf == 0.0:
        if V_base <= 0.0:
            raise RuntimeError("base source has zero volume integral inside LCFS")
        return s_base, 1.0 / V_base, 0.0
    if gf == 1.0:
        if V_gauss <= 0.0:
            raise RuntimeError("Gaussian source has zero volume integral inside LCFS")
        return s_g, 0.0, 1.0 / V_gauss
    if V_base <= 0.0 or V_gauss <= 0.0:
        raise RuntimeError("cannot mix base and Gaussian sources with zero volume weight")
    a_base = (1.0 - gf) / V_base
    a_gauss = gf / V_gauss
    return a_base * s_base + a_gauss * s_g, a_base, a_gauss


def ohmic_power_profile(g, geo, T_g, eta_ohmic, gamma=const.GAMMA_JOREK,
                        eta_t_dep=True, eta_t_min=1e-4):
    """Flux-surface-averaged JOREK Ohmic heating Q_ohm_code(xg) inside each surface.

    Matches ``models/model600/mod_elt_matrix_fft.f90:2025``:
        S_ohm_code = (gamma - 1) * eta_T_ohm * (zj0 / R)^2
    with ``zj0 / R = -(MU0 * R * p' + FF' / R)`` from the equilibrium g-file.
    """
    xg = geo["xn"]
    eta0 = float(eta_ohmic or 0.0)
    if eta0 <= 0.0:
        return np.zeros_like(xg), 0.0
    if g is None:
        raise ValueError("--eta-ohmic > 0 needs the g-file (dpr/df2 tables): "
                         "jorek-h5-only geometry cannot compute Ohmic heating")

    nr = int(g["nr"])
    xn_g = np.linspace(0.0, 1.0, nr)
    ppr = np.interp(xg, xn_g, np.asarray(g["dpr"], dtype=float))
    ffp = np.interp(xg, xn_g, np.asarray(g["df2"], dtype=float))
    jR2_avg = ((const.MU0 * ppr) ** 2 * geo["R2avg"]
               + 2.0 * const.MU0 * ppr * ffp
               + (ffp ** 2) * geo["invR2avg"])
    jR2_avg = np.maximum(jR2_avg, 0.0)

    if eta_t_dep:
        T0 = max(float(T_g[0]), float(eta_t_min))
        T_eff = np.maximum(np.asarray(T_g, dtype=float), float(eta_t_min))
        eta = eta0 * (T_eff / T0) ** (-1.5)
    else:
        eta = np.full_like(xg, eta0)

    S_ohm = (float(gamma) - 1.0) * eta * jR2_avg
    abs_dpsi = float(geo.get("abs_dpsi", abs(geo["dpsi"])))
    q0_cap = S_ohm[0] * geo["Vp"][0] * xg[0] * abs_dpsi
    Q_ohm = q0_cap + cumulative_trapezoid(S_ohm * geo["Vp"] * abs_dpsi, xg, initial=0.0)
    # Extrapolate total to psi_N = 1.0
    if xg[-1] < 1.0:
        Q_tot = float(Q_ohm[-1] + S_ohm[-1] * geo["Vp"][-1] * (1.0 - xg[-1]) * abs_dpsi)
    else:
        Q_tot = float(Q_ohm[-1])
    return Q_ohm, Q_tot


# ---------------------------------------------------------------------------
# the inversion
# ---------------------------------------------------------------------------


def _whittaker(z, w, lam):
    """Penalised least squares on log(y) with a second-difference penalty.

    JOREK samples the coefficient with piecewise linear interpolation, so a
    jagged table turns into a jagged coefficient field; smoothing in log space
    keeps the result positive and the relative error uniform across decades.
    """
    n = z.size
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i:i + 3] = (1.0, -2.0, 1.0)
    A = np.diag(w) + lam * (D.T @ D)
    return np.linalg.solve(A, w * z)


def _smooth_profile(y, mask, args):
    """Smooth the resolved window; hold the edge values outside it."""
    idx = np.flatnonzero(mask)
    if idx.size < 8:
        return y, None, None
    lo, hi = int(idx[0]), int(idx[-1])
    seg = y[lo:hi + 1]
    w = mask[lo:hi + 1].astype(float)
    z = np.log(np.maximum(seg, 1e-300))

    lam = float(getattr(args, "smooth_lam", 0.0) or 0.0)
    resid = None
    if lam <= 0.0:
        d2 = np.diff(z, 2)
        sigma = np.median(np.abs(d2 - np.median(d2))) / 0.6745 / np.sqrt(6.0)
        best, bestd = 1e2, 1e99
        for L in np.logspace(-2, 9, 23):
            s = _whittaker(z, w, L)
            r = float(np.sqrt(np.mean(w * (z - s) ** 2)))
            if abs(r - sigma) < bestd:
                bestd, best, resid = abs(r - sigma), L, r
        lam = best
    s = _whittaker(z, w, lam)
    if resid is None:
        resid = float(np.sqrt(np.mean(w * (z - s) ** 2)))

    out = y.copy()
    out[lo:hi + 1] = np.exp(s)
    if lo > 0:
        out[:lo] = out[lo]
    out[hi + 1:] = out[hi]
    return out, lam, resid


def invert(g, xn, rho, T, power_W, norm, args, geo=None):
    """Return a dict of tables on the equilibrium's psi_N grid."""
    if geo is None:
        geo = flux_geometry(g, np.linspace(args.xn_start, args.xn_geo_max,
                                           args.n_geo))
    xg = geo["xn"]
    Vp = geo["Vp"]
    ang2 = geo["ang2"]
    abs_dpsi = geo["abs_dpsi"]

    xmax_dep = float(getattr(args, "dep_xmax", 1.0))
    sh_T, h_base_amp, h_gauss_amp = composite_dep_shape(
        geo, xn, args.heat_dep, args.heat_psin, args.heat_sig,
        gauss_frac=float(getattr(args, "heat_gauss_frac", 0.0) or 0.0),
        gauss_psin=float(getattr(args, "heat_gauss_psin", 0.0)),
        gauss_sig=float(getattr(args, "heat_gauss_sig", 0.2)),
        gauss_ratio=getattr(args, "heat_gauss_ratio", None),
        xmax=xmax_dep,
    )
    frac_T, _ = cumulative(geo, xn, sh_T, xmax=xmax_dep)

    sh_n, p_base_amp, p_gauss_amp = composite_dep_shape(
        geo, xn, args.part_dep, args.part_psin, args.part_sig,
        gauss_frac=float(getattr(args, "part_gauss_frac", 0.0) or 0.0),
        gauss_psin=float(getattr(args, "part_gauss_psin", 0.0)),
        gauss_sig=float(getattr(args, "part_gauss_sig", 0.2)),
        gauss_ratio=getattr(args, "part_gauss_ratio", None),
        xmax=xmax_dep,
    )
    frac_n, _ = cumulative(geo, xn, sh_n, xmax=xmax_dep)

    # --- interpolate targets and derivatives onto the geometry grid ---------
    rho_g = np.interp(xg, xn, rho, left=rho[0], right=rho[-1])
    T_g = np.interp(xg, xn, T, left=T[0], right=T[-1])
    drho_g = _grad(xn, rho, xg)
    dT_g = _grad(xn, T, xg)
    Qfrac = np.interp(xg, xn, frac_T, left=0.0, right=1.0)
    Nfrac = np.interp(xg, xn, frac_n, left=0.0, right=1.0)

    P_ext_code = norm.power_code(power_W)
    N_tot_code = norm.particles_code(args.part_total)

    # The particle source may be stated the way JOREK states it: the namelist
    # peak amplitude ``particlesource`` with ``particlesource_psin`` /
    # ``particlesource_sig``.  JOREK's amplitude is the *peak* of the tanh
    # shape, so the volume integral has to be backed out through p_base_amp.
    part_nl_amp = getattr(args, "part_namelist_amp", None)
    if part_nl_amp is not None:
        if p_base_amp <= 0.0:
            raise ValueError("--part-namelist-amp needs a non-zero source shape")
        # ``p_base_amp`` is 1/int(shape)dV (see composite_dep_shape), so this is
        # amplitude x volume-integral -- the quantity ``part0`` turns into
        # particles/s.  JOREK adds ``particlesource`` point-wise to d(rho)/dt.
        N_tot_code = float(part_nl_amp) / p_base_amp

    # Optional Ohmic heating (JOREK model600: +(gamma-1)*eta*(zj/R)^2)
    eta_ohm = float(getattr(args, "eta_ohmic", 0.0) or 0.0)
    eta_t_dep = bool(getattr(args, "eta_t_dep", True))
    eta_t_min = float(getattr(args, "eta_t_min", 1e-4))
    Q_ohm_g, P_ohm_code = ohmic_power_profile(
        g, geo, T_g, eta_ohm, gamma=norm.gamma,
        eta_t_dep=eta_t_dep, eta_t_min=eta_t_min,
    )
    Q_tot_g = Qfrac * P_ext_code + Q_ohm_g
    P_tot_code = P_ext_code + P_ohm_code

    # Outward-decreasing gradients: -df / d|psi| > 0 when profile peaks in core
    grad_T_out = -dT_g / abs_dpsi
    grad_rho_out = -drho_g / abs_dpsi

    den_T = Vp * ang2 * grad_T_out
    den_n = Vp * ang2 * grad_rho_out

    # Mask flat OR reversed (hollow) gradient points where steady diffusive
    # balance is ill-posed (Q/0 or uphill diffusion without a pinch)
    frac = float(args.mask_frac)
    max_gT = float(np.max(grad_T_out)) if grad_T_out.size else 0.0
    max_gn = float(np.max(grad_rho_out)) if grad_rho_out.size else 0.0
    okT = (grad_T_out > frac * max_gT) & (den_T > 0.0) & (Q_tot_g > 0.0)
    okn = (grad_rho_out > frac * max_gn) & (den_n > 0.0) & (Nfrac > 0.0)

    # Beyond the last well-conditioned core surface (default 0.92), parallel
    # SOL / neutral physics dominate over perpendicular conduction
    okT &= xg <= float(args.xn_valid_max)
    okn &= xg <= float(args.xn_valid_max)

    ZK_prof = np.full_like(xg, np.nan)
    D = np.full_like(xg, np.nan)
    ZK_prof[okT] = Q_tot_g[okT] / den_T[okT]
    D[okn] = (Nfrac[okn] * N_tot_code) / den_n[okn]

    zk_times_rho = bool(getattr(args, "zk_times_density", False))
    zk_rho_floor = float(getattr(args, "zk_density_floor", 1e-4))
    if zk_times_rho:
        ZK = ZK_prof / np.maximum(rho_g, zk_rho_floor)
    else:
        ZK = ZK_prof.copy()

    flags = {
        "reversed_T": bool(np.any(dT_g > 0.0)),
        "reversed_rho": bool(np.any(drho_g > 0.0)),
        "ZK_ill": int((~okT).sum()),
        "D_ill": int((~okn).sum()),
        "zk_times_density": zk_times_rho,
    }

    def _fill(y):
        bad = ~np.isfinite(y)
        if bad.all():
            raise RuntimeError("no usable point in inversion")
        if bad.any():
            idx = np.arange(y.size)
            good = idx[~bad]
            y = np.interp(idx, good, y[~bad])
        return y

    ZK = _fill(ZK)
    D = _fill(D)
    ZK_raw, D_raw = ZK.copy(), D.copy()
    lamT = lamn = None
    if getattr(args, "smooth", True):
        ZK, lamT, _ = _smooth_profile(ZK, okT, args)
        D, lamn, _ = _smooth_profile(D, okn, args)

    namelist_sources = {
        "heatsource": float(h_base_amp * P_ext_code),
        "heatsource_gauss": float(h_gauss_amp * P_ext_code),
        "particlesource": float(p_base_amp * N_tot_code),
        "particlesource_gauss": float(p_gauss_amp * N_tot_code),
    }

    return {
        "geo": geo,
        "xg": xg,
        "ZK": ZK,
        "D": D,
        "ZK_raw": ZK_raw,
        "D_raw": D_raw,
        "smooth_lam_T": lamT,
        "smooth_lam_n": lamn,
        "rho_g": rho_g,
        "T_g": T_g,
        "Qfrac": Qfrac,
        "Nfrac": Nfrac,
        "Q_ohm_g": Q_ohm_g,
        "Q_tot_g": Q_tot_g,
        "power_inside_LCFS_fraction": float(np.interp(1.0, xn, frac_T)),
        "part_inside_LCFS_fraction": float(np.interp(1.0, xn, frac_n)),
        "P_ext_code": P_ext_code,
        "P_ohm_code": P_ohm_code,
        "P_code": P_tot_code,
        "P_ext_MW": float(power_W) / 1e6,
        "P_ohm_MW": norm.power_SI(P_ohm_code) / 1e6,
        "P_tot_MW": norm.power_SI(P_tot_code) / 1e6,
        "N_code": N_tot_code,
        "namelist_sources": namelist_sources,
        "zk_times_density": zk_times_rho,
        "zk_density_floor": zk_rho_floor,
        "flags": flags,
    }


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def write_jorek_profile(path, xn, y, fmt="%.12e"):
    """Two columns, no header, LF endings -- what JOREK readProf() expects."""
    xn = np.asarray(xn, dtype=float)
    y = np.asarray(y, dtype=float)
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        for a, b in zip(xn, y):
            fh.write("%.6f " % a + fmt % b + "\n")
    return path


def extend_to(xg, y, xn_out):
    """Hold the last computed value past the geometry range (SOL)."""
    return np.interp(xn_out, xg, y, left=y[0], right=y[-1])


def _sol_blend(xn_out, y, y_sol, x0, x1):
    """C1 ramp from the inverted value at ``x0`` to the SOL plateau ``y_sol``.

    A hard ``np.interp(..., right=y_edge)`` hold is what made the 2026-12-12
    table flat from psi_N=0.93 outward: the 1-D perpendicular balance has no
    information there (parallel conduction + the edge ionisation source take
    over), so the SOL value has to be stated, not inherited.
    """
    if x1 <= x0:
        raise ValueError("--sol-xn-end must be > --sol-xn-start")
    t = np.clip((np.asarray(xn_out, dtype=float) - x0) / (x1 - x0), 0.0, 1.0)
    w = 0.5 * (1.0 - np.cos(np.pi * t))          # 0 -> 1, zero slope at both ends
    return y * (1.0 - w) + float(y_sol) * w


def c2_window(x, lo, hi, sig):
    """C2 plateau window: 1 on ``[lo, hi]``, 0 outside ``[lo-sig, hi+sig]``.

    Both transitions use the quintic smoothstep
    ``6 t^5 - 15 t^4 + 10 t^3``, whose first and second derivatives vanish at
    both ends.  Multiplying the two edges therefore leaves the window and its
    first two derivatives continuous everywhere.  This is a shape function,
    not a physical law: it exists so a pedestal-only multiplier can be applied
    without putting a kink into ``D_perp(psi_N)``.
    """
    x = np.asarray(x, dtype=float)
    lo, hi, sig = float(lo), float(hi), float(sig)
    if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(sig)):
        raise ValueError("D pedestal window bounds and width must be finite")
    if lo < 0.0 or hi <= lo:
        raise ValueError("--d-ped-range must satisfy 0 <= LO < HI")
    if sig <= 0.0:
        raise ValueError("--d-ped-sig must be positive")

    def smooth(t):
        t = np.clip(t, 0.0, 1.0)
        return t * t * t * (6.0 * t * t - 15.0 * t + 10.0)

    return smooth((x - (lo - sig)) / sig) * smooth(((hi + sig) - x) / sig)


def build_output(tab, args, norm):
    """Profile files + tables on a clean psi_N grid."""
    xg = tab["xg"]
    n_out = int(args.n_out)
    xn_out = np.linspace(0.0, float(args.xn_out_max), n_out)
    # Optional fine spacing in the pedestal: the barrier is only ~0.03 wide in
    # psi_N, so the 0.009 uniform step resolves it with a handful of points and
    # JOREK's linear read-back turns that into visible corners.
    _dlo = float(getattr(args, "dense_lo", 0.0) or 0.0)
    _dhi = float(getattr(args, "dense_hi", 0.0) or 0.0)
    _dst = float(getattr(args, "dense_step", 0.0) or 0.0)
    if _dhi > _dlo >= 0.0 and _dst > 0.0:
        _fine = np.arange(_dlo, _dhi + 0.5 * _dst, _dst)
        _fine = _fine[(_fine >= 0.0) & (_fine <= float(args.xn_out_max))]
        # Round before merging: 0.002*9 and 0.009*2 differ in the last bit and
        # would otherwise survive as two rows printing the same psi_N.
        xn_out = np.unique(np.round(np.concatenate([xn_out, _fine]), 6))
    i1 = int(np.searchsorted(xg, 1.0))
    if i1 >= xg.size:
        i1 = xg.size - 1
    zk_edge = tab["ZK"][i1]
    d_edge = tab["D"][i1]
    zk = np.interp(xn_out, xg, tab["ZK"], left=tab["ZK"][0], right=zk_edge)
    dd = np.interp(xn_out, xg, tab["D"], left=tab["D"][0], right=d_edge)

    # ---- SOL: state it, do not inherit it -------------------------------
    sol_x0 = getattr(args, "sol_xn_start", None)
    sol_x0 = float(args.xn_valid_max) if sol_x0 is None else float(sol_x0)
    sol_x1 = float(getattr(args, "sol_xn_end", 1.05))
    chi_per_code = norm.gamma0 / (norm.gamma - 1.0)
    sol_chi = float(getattr(args, "sol_chi", 0.0) or 0.0)
    sol_d = float(getattr(args, "sol_d", 0.0) or 0.0)
    d_from_zk = float(getattr(args, "d_from_zk", 0.0) or 0.0)
    zk_inv = zk.copy()
    if sol_chi > 0.0:
        zk = _sol_blend(xn_out, zk, sol_chi / chi_per_code, sol_x0, sol_x1)
    if d_from_zk > 0.0:
        # Build D from the final chi: the particle balance is ill-posed when the
        # core source is weak, and 1/|dn/dpsi| then spikes.  Deriving D from the
        # (already smooth) chi keeps the barrier at the same place by construction.
        #
        # NOTE the (gamma-1): the ratio is defined in SI (D_SI = ratio * chi_SI),
        # and chi_SI/ZK_code = gamma0/((gamma-1)*t0) while D_SI/D_code = gamma0/t0,
        # so in code units D_code = ratio * ZK_code / (gamma-1).
        # NOTE: derive D from the *inverted* chi (zk_inv), not from the SOL-
        # substituted one -- otherwise the chi ramp to 100 m^2/s multiplies
        # into D and the --sol-d blend leaves a hump (12 m^2/s against a 5
        # m^2/s plateau, 2026-12-15).
        dd = d_from_zk * zk_inv / (norm.gamma - 1.0)
    # Optional pedestal-only multiplier on D.  It is applied after the
    # d_from_zk construction and before the SOL blend, so the coefficient that
    # reaches the SOL remains exactly the stated --sol-d plateau.  scale=1.0
    # skips the arithmetic entirely: the default output is bitwise unchanged.
    ped_scale = float(getattr(args, "d_ped_scale", 1.0))
    ped_meta = None
    if not np.isfinite(ped_scale) or ped_scale <= 0.0:
        raise ValueError("--d-ped-scale must be positive")
    if ped_scale != 1.0:
        ped_range = getattr(args, "d_ped_range", None) or (0.90, 0.98)
        if len(ped_range) != 2:
            raise ValueError("--d-ped-range needs exactly two values: LO HI")
        ped_lo, ped_hi = float(ped_range[0]), float(ped_range[1])
        ped_sig = float(getattr(args, "d_ped_sig", 0.01))
        ped_w = c2_window(xn_out, ped_lo, ped_hi, ped_sig)
        dd = dd * (1.0 + (ped_scale - 1.0) * ped_w)
        ped_meta = {
            "scale": ped_scale,
            "plateau_psi_N": [ped_lo, ped_hi],
            "edge_width_psi_N": ped_sig,
            "ramp_intervals_psi_N": [[ped_lo - ped_sig, ped_lo],
                                     [ped_hi, ped_hi + ped_sig]],
            "window": "C2 quintic; 1 on the plateau, 0 outside plateau+edge",
            "applied_after": "d_from_zk" if d_from_zk > 0.0 else "inversion",
            "applied_before": "sol_d_blend",
        }
    if sol_d > 0.0:
        dd = _sol_blend(xn_out, dd, sol_d / norm.gamma0, sol_x0, sol_x1)
    rho_out = np.interp(xn_out, xg, tab["rho_g"],
                        left=tab["rho_g"][0], right=tab["rho_g"][-1])

    os.makedirs(args.outdir, exist_ok=True)
    p_zk = write_jorek_profile(os.path.join(args.outdir, "zkperp.dat"),
                               xn_out, zk)
    p_d = write_jorek_profile(os.path.join(args.outdir, "dperp.dat"),
                              xn_out, dd)

    times_rho = bool(tab.get("zk_times_density", False))
    rho_floor = float(tab.get("zk_density_floor", 1e-4))
    chi_si = norm.ZK_to_chi_SI(zk, rho_out, times_density=times_rho,
                               density_floor=rho_floor)
    d_si = norm.D_to_SI(dd)

    # SI twins: the same physical profile in m^2/s, for the physics check only.
    p_zk_si = write_jorek_profile(os.path.join(args.outdir, "zkperp_SI.dat"),
                                  xn_out, chi_si, fmt="%.6e")
    p_d_si = write_jorek_profile(os.path.join(args.outdir, "dperp_SI.dat"),
                                 xn_out, d_si, fmt="%.6e")

    sel = (xn_out >= 0.0) & (xn_out <= 1.0)
    selm = (xn_out >= 0.10) & (xn_out <= 0.95)
    summary = {
        "norm": norm.report(),
        "inputs": {
            "gfile": args.gfile,
            "rho_profile": args.rho,
            "T_profile": args.temp,
            "power_MW": args.power_MW,
            "part_total_per_s": args.part_total,
            "heat_dep": [args.heat_dep, args.heat_psin, args.heat_sig],
            "heat_gauss": [float(getattr(args, "heat_gauss_frac", 0.0) or 0.0),
                           float(getattr(args, "heat_gauss_psin", 0.0)),
                           float(getattr(args, "heat_gauss_sig", 0.2)),
                           getattr(args, "heat_gauss_ratio", None)],
            "part_dep": [args.part_dep, args.part_psin, args.part_sig],
            "eta_ohmic": float(getattr(args, "eta_ohmic", 0.0) or 0.0),
            "zk_times_density": times_rho,
        },
        "power_budget_MW": {
            "P_ext_MW": tab["P_ext_MW"],
            "P_ohm_MW": tab["P_ohm_MW"],
            "P_tot_MW": tab["P_tot_MW"],
        },
        "namelist_sources": tab["namelist_sources"],
        "checks": tab["flags"],
        "power_inside_LCFS_fraction": tab["power_inside_LCFS_fraction"],
        "part_inside_LCFS_fraction": tab["part_inside_LCFS_fraction"],
        "ZK_perp": {
            "code_min": float(zk[sel].min()),
            "code_max": float(zk[sel].max()),
            "code_median_0.10_0.95": float(np.median(zk[selm])),
            "code_at_0.5": float(np.interp(0.5, xn_out, zk)),
            "code_at_0.95": float(np.interp(0.95, xn_out, zk)),
            "code_at_edge": float(zk_edge),
            "chi_SI_m2_s_median_0.10_0.95": float(np.median(chi_si[selm])),
            "chi_SI_m2_s_at_0.5": float(np.interp(0.5, xn_out, chi_si)),
            "chi_SI_m2_s_at_0.95": float(np.interp(0.95, xn_out, chi_si)),
            "chi_SI_m2_s_at_edge": float(np.interp(1.0, xn_out, chi_si)),
        },
        "D_perp": {
            "code_min": float(dd[sel].min()),
            "code_max": float(dd[sel].max()),
            "code_median_0.10_0.95": float(np.median(dd[selm])),
            "code_at_0.5": float(np.interp(0.5, xn_out, dd)),
            "SI_m2_s_median_0.10_0.95": float(np.median(d_si[selm])),
            "SI_m2_s_at_0.5": float(np.interp(0.5, xn_out, d_si)),
            "SI_m2_s_at_0.95": float(np.interp(0.95, xn_out, d_si)),
            "SI_m2_s_at_edge": float(np.interp(1.0, xn_out, d_si)),
        },
        "jorek_namelist": {
            "use_zkperp_times_density": times_rho,
            "zkperp_density_floor": rho_floor,
            "ZK_perp_file": "zkperp.dat",
            "D_perp_file": "dperp.dat",
        },
        "sol": {
            "xn_start": sol_x0,
            "xn_end": sol_x1,
            "chi_SI_m2_s": sol_chi,
            "D_SI_m2_s": sol_d,
            "d_from_zk_ratio": d_from_zk,
            "note": "plateau is stated explicitly; the 1-D perpendicular "
                    "balance has no information past xn_valid_max",
        },
        "files": {"zkperp.dat": p_zk, "dperp.dat": p_d,
                  "zkperp_SI.dat": p_zk_si, "dperp_SI.dat": p_d_si},
    }
    if ped_meta is not None:
        summary["pedestal_D"] = ped_meta
    return xn_out, zk, dd, summary


def _figures(tab, xn_out, zk, dd, xn, rho, T, args, norm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xg = tab["xg"]
    rho_out = np.interp(xn_out, xg, tab["rho_g"],
                        left=tab["rho_g"][0], right=tab["rho_g"][-1])
    times_rho = bool(tab.get("zk_times_density", False))
    rho_floor = float(tab.get("zk_density_floor", 1e-4))
    chi_raw = norm.ZK_to_chi_SI(np.interp(xn_out, xg, tab["ZK_raw"]),
                                rho_out, times_density=times_rho,
                                density_floor=rho_floor)
    chi_sm = norm.ZK_to_chi_SI(zk, rho_out, times_density=times_rho,
                               density_floor=rho_floor)

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))

    a = ax[0, 0]
    a.plot(xn, T, "k-", lw=2.2, label="target T (code)")
    a2 = a.twinx()
    a2.plot(xg, _grad(xn, T, xg), "C3--", lw=1.4, label="dT/dpsi_N")
    a.set_xlabel(r"$\psi_N$")
    a.set_ylabel("T [code]")
    a2.set_ylabel(r"$dT/d\psi_N$", color="C3")
    a.set_title("(a) target T and its gradient")
    a.set_xlim(0, float(args.xn_out_max))
    eV = const.t_norm_eV_per_unit(norm.central_density)
    ain = a.inset_axes([0.46, 0.10, 0.40, 0.28])
    ain.plot(xn, T * eV, "k-", lw=1.6)
    ain.set_xlim(0.7, min(1.4, float(args.xn_out_max)))
    ain.set_ylim(0.0, max(50.0, 1.15 * float(np.interp(0.7, xn, T) * eV)))
    ain.tick_params(labelsize=5, pad=1, length=2)
    ain.set_title("edge zoom, T [eV]", fontsize=7, pad=2)
    ain.set_ylabel("eV", fontsize=6)
    a.annotate("T(psi_N=1) = %.1f eV" % float(np.interp(1.0, xn, T) * eV),
               xy=(0.03, 0.55), xycoords="axes fraction", fontsize=8)

    a = ax[0, 1]
    a.plot(xn_out, chi_raw, color="0.75", lw=1.0, label=r"$\chi_\perp$ raw [m$^2$/s]")
    a.plot(xn_out, chi_sm, "C0-", lw=2.2, label=r"$\chi_\perp$ smoothed [m$^2$/s]")
    a.axvline(1.0, color="0.6", ls=":", lw=1)
    a.set_xlabel(r"$\psi_N$")
    a.set_ylabel(r"$\chi_\perp = ZK_\perp / [(\gamma-1)\rho t_0]$ [m$^2$/s]")
    a.set_title("(b) thermal diffusivity (P_tot = %.2f MW)" % tab["P_tot_MW"])
    a.set_yscale("log")
    a.set_xlim(0, float(args.xn_out_max))
    a.legend(fontsize=8, frameon=False)

    a = ax[1, 0]
    a.plot(xn_out, norm.D_to_SI(np.interp(xn_out, xg, tab["D_raw"])),
           color="0.75", lw=1.0, label="raw")
    a.plot(xn_out, norm.D_to_SI(dd), "C2-", lw=2.2, label="smoothed")
    a.axvline(1.0, color="0.6", ls=":", lw=1)
    a.set_xlabel(r"$\psi_N$")
    a.set_ylabel(r"$D_\perp$ [m$^2$/s]")
    a.set_title("(c) particle diffusivity ($\\dot N$ = %.2e /s)" % args.part_total)
    a.set_yscale("log")
    a.set_xlim(0, float(args.xn_out_max))
    a.legend(fontsize=8, frameon=False)

    a = ax[1, 1]
    a.plot(xn, rho, "k-", lw=2.2, label="target rho")
    a.plot(xg, tab["Qfrac"], "C0--", lw=1.6, label="Q_ext(<psi)/P_ext")
    a.plot(xg, tab["Nfrac"], "C2--", lw=1.6, label="N(<psi)/N_tot")
    if tab["P_ohm_MW"] > 0.0:
        a.plot(xg, tab["Q_tot_g"] / max(tab["P_code"], 1e-300),
               "C1:", lw=1.6, label="Q_tot(<psi)/P_tot")
    a.set_xlabel(r"$\psi_N$")
    a.set_ylabel("profile / cumulative fraction")
    a.set_title("(d) density and cumulative source fractions")
    a.legend(fontsize=8, frameon=False)
    a.set_xlim(0, float(args.xn_out_max))

    fig.tight_layout()
    fig.savefig(path, dpi=145)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Invert steady-state D_perp / ZK_perp from a target profile "
                    "(JOREK model600 / Wiki normalization).")
    ap.add_argument("--gfile", default=None,
                    help="EQDSK g-file (required unless --jorek-h5 is given)")
    ap.add_argument("--jorek-h5", default=None,
                    help="JOREK finite-element mesh h5; use it for the flux-surface "
                         "geometry instead of the EQDSK raster")
    ap.add_argument("--jorek-psi-axis", type=float, default=None,
                    help="psi at the magnetic axis in the h5 (default: nodal max)")
    ap.add_argument("--jorek-psi-bnd", type=float, default=None,
                    help="psi at the separatrix in the h5 (default: saddle value)")
    ap.add_argument("--jorek-z-window", type=float, nargs=2, default=None,
                    metavar=("ZMIN", "ZMAX"),
                    help="topology gate for the confined core (default: between "
                         "the two X points found on the mesh)")
    ap.add_argument("--jorek-n-gauss", type=int, default=5,
                    help="Gauss points per direction on the FEM elements")
    ap.add_argument("--jorek-kde-bw", type=float, default=0.006,
                    help="psi_N Gaussian kernel width for the coarea V'(psi_N) "
                         "estimate on the FEM points (default 0.006)")
    ap.add_argument("--rho", required=True, help="jorek_density (psi_N, rho)")
    ap.add_argument("--temp", required=True, help="jorek_temperature (psi_N, T)")
    ap.add_argument("--power-MW", type=float, default=5.0,
                    help="external heating power deposited inside LCFS [MW]")
    ap.add_argument("--part-total", type=float, default=1.0e23,
                    help="total particle source inside LCFS [1/s]; D scales linearly")
    ap.add_argument("--heat-dep", default="tanh",
                    choices=["tanh", "gauss", "edge", "flat"])
    ap.add_argument("--heat-psin", type=float, default=0.9)
    ap.add_argument("--heat-sig", type=float, default=0.1)
    ap.add_argument("--heat-gauss-frac", type=float, default=0.0,
                    help="optional fraction [0..1] of external heating in a core "
                         "Gaussian (matches JOREK heatsource + heatsource_gauss)")
    ap.add_argument("--heat-gauss-psin", type=float, default=0.0)
    ap.add_argument("--heat-gauss-sig", type=float, default=0.2)
    ap.add_argument("--heat-gauss-ratio", type=float, default=None,
                    help="explicit namelist amplitude ratio heatsource_gauss / "
                         "heatsource (overrides --heat-gauss-frac when given)")
    ap.add_argument("--part-dep", default="tanh",
                    choices=["tanh", "gauss", "edge", "flat"])
    ap.add_argument("--part-psin", type=float, default=0.9)
    ap.add_argument("--part-sig", type=float, default=0.1)
    ap.add_argument("--part-namelist-amp", type=float, default=None,
                    help="state the source the way JOREK does: the namelist peak "
                         "amplitude 'particlesource' (with --part-psin/--part-sig). "
                         "Overrides --part-total; the volume integral is backed out "
                         "from the shape's peak factor")
    ap.add_argument("--part-gauss-frac", type=float, default=0.0)
    ap.add_argument("--part-gauss-psin", type=float, default=0.0)
    ap.add_argument("--part-gauss-sig", type=float, default=0.2)
    ap.add_argument("--part-gauss-ratio", type=float, default=None)
    ap.add_argument("--eta-ohmic", type=float, default=0.0,
                    help="optional JOREK code eta_ohmic (e.g. 1.3376e-8) to include "
                         "Ohmic heating (gamma-1)*eta*(j/R)^2 in the energy balance")
    ap.add_argument("--no-eta-t-dep", dest="eta_t_dep", action="store_false",
                    default=True,
                    help="treat --eta-ohmic as spatially constant instead of T^-3/2")
    ap.add_argument("--eta-t-min", type=float, default=1e-4,
                    help="temperature floor [code] for T^-3/2 resistivity scaling")
    ap.add_argument("--zk-times-density", dest="zk_times_density",
                    action="store_true", default=True,
                    help="write zkperp.dat for JOREK use_zkperp_times_density = .true. "
                         "(divides ZK_prof by max(rho, --zk-density-floor)); ON by default")
    ap.add_argument("--no-zk-times-density", dest="zk_times_density",
                    action="store_false",
                    help="write zkperp.dat for use_zkperp_times_density = .false. "
                         "(raw ZK_prof, no density factor)")
    ap.add_argument("--zk-density-floor", type=float, default=1e-4)
    ap.add_argument("--central-density", type=float, default=0.96067,
                    help="JOREK namelist central_density [1e20 m^-3]")
    ap.add_argument("--central-mass", type=float, default=1.0,
                    help="JOREK namelist central_mass [AMU] (1=H/EHL, 2=D)")
    ap.add_argument("--dep-xmax", type=float, default=1.0,
                    help="upper psi_N bound for normalizing source deposition (default 1.0 = LCFS)")
    ap.add_argument("--xn-start", type=float, default=0.02)
    ap.add_argument("--xn-geo-max", type=float, default=0.995)
    ap.add_argument("--n-geo", type=int, default=121)
    ap.add_argument("--mask-frac", type=float, default=0.02,
                    help="mask points whose outward gradient is below this fraction "
                         "of its maximum (inversion is Q/0 or uphill there)")
    ap.add_argument("--xn-valid-max", type=float, default=0.985,
                    help="last psi_N where the perpendicular balance is meaningful "
                         "(default 0.985: keeps the whole pedestal; 0.92 cut the "
                         "barrier off and was the reason the old table had none)")
    ap.add_argument("--sol-chi", type=float, default=0.0,
                    help="SOL plateau chi_perp [m^2/s]; <=0 keeps the old "
                         "hold-last-value behaviour. Blended in over "
                         "[--sol-xn-start, --sol-xn-end]")
    ap.add_argument("--sol-d", type=float, default=0.0,
                    help="SOL plateau D_perp [m^2/s]; <=0 disables the blend")
    ap.add_argument("--sol-xn-start", type=float, default=None,
                    help="psi_N where the SOL ramp starts (default = --xn-valid-max)")
    ap.add_argument("--sol-xn-end", type=float, default=1.05,
                    help="psi_N where the SOL plateau is reached (default 1.05)")
    ap.add_argument("--d-from-zk", type=float, default=0.0,
                    help="build D_perp = ratio * ZK_perp instead of inverting the "
                         "particle balance (needed when there is no core particle "
                         "source: 1/|dn/dpsi| then produces a spurious spike)")
    ap.add_argument("--d-ped-scale", type=float, default=1.0,
                    help="multiply D_perp by this factor inside the pedestal "
                         "window (default 1.0 = disabled, output unchanged)")
    ap.add_argument("--d-ped-range", type=float, nargs=2, default=(0.90, 0.98),
                    metavar=("LO", "HI"),
                    help="psi_N plateau where --d-ped-scale is applied at full "
                         "strength (default 0.90 0.98)")
    ap.add_argument("--d-ped-sig", type=float, default=0.01,
                    help="width of each C2 transition outside --d-ped-range "
                         "(default 0.01; ramps over LO-SIG..LO and HI..HI+SIG)")
    ap.add_argument("--two-point-geometry", default="",
                    help="optional JSON/key=value file with measured n_sep_m3, "
                         "L_parallel_m and A_parallel_m2; writes a read-only "
                         "two-point diagnostic block into the report using this "
                         "run's P_ext+P_ohm")
    ap.add_argument("--smooth", dest="smooth", action="store_true", default=True,
                    help="smooth the resolved window before writing (default)")
    ap.add_argument("--no-smooth", dest="smooth", action="store_false",
                    help="write the raw pointwise inversion instead")
    ap.add_argument("--smooth-lam", type=float, default=0.0,
                    help="Whittaker penalty; <=0 picks it from the 2nd-difference "
                         "noise estimate")
    ap.add_argument("--n-out", type=int, default=201)
    ap.add_argument("--dense-lo", type=float, default=0.0,
                    help="psi_N where the output grid switches to the fine spacing")
    ap.add_argument("--dense-hi", type=float, default=0.0,
                    help="psi_N where the fine output spacing ends (<= dense-lo: off)")
    ap.add_argument("--dense-step", type=float, default=0.0,
                    help="fine psi_N spacing inside [--dense-lo, --dense-hi]")
    ap.add_argument("--xn-out-max", type=float, default=1.8,
                    help="upper psi_N bound of zkperp.dat / dperp.dat (default 1.8 "
                         "covers EHL outer wall psi_N~1.69 without extrapolation)")
    ap.add_argument("--outdir", default="transport_inverse")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args(argv)

    norm = Norm(args.central_density, args.central_mass)
    if args.gfile:
        g = read_eqdsk(args.gfile)
    elif not args.jorek_h5:
        ap.error("one of --gfile or --jorek-h5 is required")
    else:
        g = None
    if g is None and float(args.eta_ohmic or 0.0) > 0.0:
        ap.error("--eta-ohmic > 0 needs --gfile (Ohmic uses the g-file dpr/df2)")
    geo = None
    if args.jorek_h5:
        from .jorek_fem import fem_flux_geometry
        geo = fem_flux_geometry(
            args.jorek_h5,
            np.linspace(args.xn_start, args.xn_geo_max, args.n_geo),
            psi_ax=args.jorek_psi_axis, psi_bnd=args.jorek_psi_bnd,
            n_gauss=args.jorek_n_gauss, kde_bw=args.jorek_kde_bw,
            z_window=tuple(args.jorek_z_window) if args.jorek_z_window else None,
        )
    xn, rho = read_profile(args.rho)
    xn_T, T_raw = read_profile(args.temp)
    if xn_T.shape != xn.shape or not np.allclose(xn_T, xn, rtol=0.0, atol=1e-9):
        T = np.interp(xn, xn_T, T_raw, left=T_raw[0], right=T_raw[-1])
    else:
        T = T_raw
    if np.any(rho <= 0) or np.any(T <= 0):
        raise ValueError("profiles must be strictly positive")

    tab = invert(g, xn, rho, T, args.power_MW * 1e6, norm, args, geo=geo)
    xn_out, zk, dd, summary = build_output(tab, args, norm)
    summary["outputs"] = {"n_points": int(xn_out.size),
                          "psi_N_range": [float(xn_out[0]), float(xn_out[-1])]}
    if getattr(args, "two_point_geometry", ""):
        from .two_point import (diagnose_case, load_case_geometry,
                                KAPPA0E, GAMMA_SHEATH)
        geom = load_case_geometry(args.two_point_geometry)
        summary["two_point"] = diagnose_case(
            tab["P_ext_MW"], tab["P_ohm_MW"],
            geom["n_sep_m3"], geom["L_parallel_m"], geom["A_parallel_m2"],
            power_fraction=geom.get("power_fraction", 1.0),
            ion_mass_amu=geom.get("ion_mass_amu", float(args.central_mass)),
            kappa0e=geom.get("kappa0e", KAPPA0E),
            gamma=geom.get("gamma_sheath", GAMMA_SHEATH),
            T_sep_observed_eV=geom.get("T_sep_observed_eV"))
        summary["two_point"]["geometry_source"] = os.path.abspath(
            args.two_point_geometry)
    if not args.no_fig:
        try:
            summary["figures"] = [_figures(tab, xn_out, zk, dd, xn, rho, T,
                                           args, norm,
                                           os.path.join(args.outdir,
                                                        "transport_inverse.png"))]
        except Exception as exc:               # pragma: no cover
            summary["figures_error"] = repr(exc)
    with open(os.path.join(args.outdir, "transport_inverse.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    print("== normalisation (JOREK Wiki / AMU) ==")
    for k, v in summary["norm"].items():
        print("  %-34s %g" % (k, v))
    print("== power & source budget ==")
    print("  P_ext=%.3f MW  P_ohm=%.3f MW  P_tot=%.3f MW"
          % (tab["P_ext_MW"], tab["P_ohm_MW"], tab["P_tot_MW"]))
    print("  namelist heatsource=%.4e  heatsource_gauss=%.4e"
          % (tab["namelist_sources"]["heatsource"],
             tab["namelist_sources"]["heatsource_gauss"]))
    print("  namelist particlesource=%.4e  particlesource_gauss=%.4e"
          % (tab["namelist_sources"]["particlesource"],
             tab["namelist_sources"]["particlesource_gauss"]))
    print("== checks ==")
    print("  power inside LCFS fraction  %.4f" % tab["power_inside_LCFS_fraction"])
    print("  part  inside LCFS fraction  %.4f" % tab["part_inside_LCFS_fraction"])
    print("  flags                       %s" % tab["flags"])
    if tab["flags"]["reversed_T"] or tab["flags"]["reversed_rho"]:
        print("  WARNING: hollow/reversed gradient detected (masked out; pure diffusion "
              "cannot sustain an uphill gradient without V_pinch)")
    print("== ZK_perp (code & chi_SI [m2/s]) ==")
    for k, v in summary["ZK_perp"].items():
        print("  %-30s %g" % (k, v))
    print("== D_perp (code & SI [m2/s]) ==")
    for k, v in summary["D_perp"].items():
        print("  %-30s %g" % (k, v))
    if "pedestal_D" in summary:
        ped = summary["pedestal_D"]
        print("  pedestal D: x%g on psi_N [%g, %g], C2 edge %.3g"
              % (ped["scale"], ped["plateau_psi_N"][0],
                 ped["plateau_psi_N"][1], ped["edge_width_psi_N"]))
    if "two_point" in summary:
        tp = summary["two_point"]
        print("== two-point diagnostic (read-only) ==")
        print("  P_ext=%.3f MW  P_ohm=%.3f MW  P_SOL=%.3f MW  q_par=%.3f MW/m2"
              % (tp["P_ext_MW"], tp["P_ohm_MW"], tp["P_SOL_MW"],
                 tp["q_parallel_mw"]))
        print("  n_sep=%.4e m^-3  L_par=%.4g m  A_par=%.4g m^2"
              % (tp["n_u_m3"], tp["L_parallel_m"], tp["A_parallel_m2"]))
        print("  T_u=%.1f eV  T_t=%.1f eV  (conduction-only %.1f eV)  %s"
              % (tp["T_u_eV"], tp["T_t_eV"],
                 tp["T_u_conduction_only_eV"], tp["regime"]))
    print("wrote %s" % args.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
