"""Flux-surface geometry on the JOREK finite-element mesh itself.

Why: the EQDSK-based geometry (``transport_inverse.flux_geometry``) has to
interpolate a 129x129 raster (16.4 mm in R, 43.8 mm in Z), which is coarser
than the 2.5-3 mm pedestal width.  JOREK stores the poloidal flux at 17 720
nodes, so the same integrals can be evaluated on the FEM mesh with ~6x
finer resolution.

Layout of ``jorek_restart.h5`` / ``jorek000000.h5`` (verified on
``EHL_ext_fixed_20261212/jorek000000.h5``, jorek_model=600, n_order=3):

* ``values(n_var, n_dof, n_plane, n_nodes)`` -- axis 1 is NOT a Fourier
  index.  For n_order=3 it is the 4 cubic-Hermite dofs of the (single)
  toroidal plane: dof 0 = value, dof 1 = d/ds, dof 2 = d/dt, dof 3 = d2/dsdt.
  var 0 = psi, 4 = rho, 5 = T for model 600.  ``n_tor=1`` / ``n_degrees=4``
  is the axisymmetric file; a different toroidal layout is refused.
* ``x(2, n_dof, n_plane, n_nodes)`` -- same dof layout; axis 0 = (R, Z),
  axis 2 = toroidal plane (0 = the one used here).  Note the HDF5 file is
  written from Fortran with dims (n_nodes, n_plane, n_degrees, n_dim), so
  in python the node axis is last and ``x[0, :, 0, :].T`` is (n_nodes, 4).
* ``size(n_dof, n_vertex, n_elements)`` -- element scaling of the dofs,
  ``size[kf, kv, e]`` (kf = dof, kv = vertex); the matrix is NOT symmetric.
* ``vertex(n_vertex, n_elements)`` -- **1-based** node numbers; vertex order
  (s,t) = (0,0), (1,0), (1,1), (0,1).
* ``boundary(n_nodes)`` -- boundary-type flag per node.

Interpolation (read off JOREK's ``interp_PRZ_0`` in
``elements/mod_interp.f90:77-101``): inside an element, with vertex values
scaled by ``size``,

    f(s,t) = sum_{kv=1..4} sum_{kf=1..4} f_dof(kf, kv) * size(kf, kv)
             * H(kf, kv; s, t)

where ``H`` is JOREK's ``basisfunctions_2D_0``
(``elements/mod_basisfunctions.f90:135-157``); the Fortran array is
H(kf,kv) and the helper :func:`basis_H` returns the transposed view as a
(4,4) ``[kv, kf]`` array.  ``kf=0`` columns are the nodal values; the
others are the s/t derivative dofs.  Corner reproduction is exact to 0.

Geometry is accumulated by a **coarea (thin-shell) estimate**: every
element is sampled at n x n Gauss points; each sample i contributes its
volume dV_i, |grad psi|_i^2, |grad psi|_i, R_i, Z_i with its psi_N_i.
A Gaussian kernel of width ``kde_bw`` in psi_N then gives, at each level,

    V'(psi_N)       = sum_i dV_i K((x - x_i)/bw) / (norm * cdf_mass * abs_dpsi)
    <|grad psi|^2>  = sum_i dV_i |grad psi|_i^2 K / sum_i dV_i K
    Lr              = sum_i dV_i |grad psi|_i K / (norm * cdf_mass * abs_dpsi)
    <R^2>           = sum_i dV_i R_i^2 K / sum_i dV_i K
    <1/R^2>         = sum_i (dV_i / R_i^2) K / sum_i dV_i K

with ``norm = bw*sqrt(2*pi)`` and ``cdf_mass`` the fraction of the Gaussian
kernel that falls inside the sampled domain ``psi_N in [0, 1]`` (the
sample set is hard-cut at the separatrix).  The ``cdf_mass`` factor
(``erf``) matters only for the densities ``V'`` and ``Lr``: without it the
right tail of the kernel has no samples at the pedestal foot and the two
are underestimated by 5 % at 0.99 and ~20 % at 0.995 (bw=0.006); the
weighted means cancel the factor identically because it does not depend on
the sample.

which is the same physical convention as the EQDSK line integrals in
``transport_inverse.flux_geometry``: V' per unit |psi| and Lr = oint 2 pi R dl.
The kernel is a *smoother*, not an approximation of the density: at
bw=0.006 it reproduces the EQDSK Vp of the reference mesh to <1 %; the
coarsest levels are ~1 element wide in psi_N (the pedestal is ~0.03),
hence the need for it.  (A raw histogram of the same samples is 30-100 %
noisy at N=121-201 levels.)  The Gaussian kernel is normalized so that the
integral of V' over xn equals the volume carried by the samples; ``V`` is
then built by trapezoidal integration exactly like the EQDSK path.

Topology: the EHL mesh is double null.  The confined core is the part of
the psi > psi_sep region between the two X points; the private-flux
region sits OUTSIDE both X points (|Z| > |Z_xpt|, psi_N 0.958..1.0 on the
reference mesh, 0.44 m^3 = 2.4 % of the core volume).  A plain
``psi > level`` mask would count it in the core.  The default topology
gate is therefore ``z_lower <= Z <= z_upper`` with z_lower/z_upper the
two saddle points found on the mesh (|Z| ~ 1.3349 on the reference
h5, taken at the refined X point); it may be overridden via
``z_window=(zmin, zmax)``.

The ``psi -> psi_N`` map is affine and stated by the equilibrium, not
fitted::

    xn = (psi - psi_ax) / (psi_bd - psi_ax)

with psi_ax = nodal maximum (0.64935119) and psi_bd = separatrix value at
the X point (0.21587272, identical to the 0.995-surface extrapolation from
``equilibrium.txt`` to 4e-7).  The value is signed: dpsi < 0 here and the
code never assumes psi_bd > psi_ax.  The automatic axis is the nodal
*maximum*; an equilibrium with the opposite psi sign must pass
``psi_ax`` explicitly (the CLI does this through ``--jorek-psi-axis``).
"""

import numpy as np


# ---------------------------------------------------------------------------
# cubic Hermite basis (JOREK basisfunctions_2D_0, n_order = 3)
# ---------------------------------------------------------------------------


def _poly1(x):
    """1-D cubic Hermite basis p[0..3] and derivative dp[0..3]."""
    x = np.asarray(x, float)
    p = np.stack([(1.0 - x) ** 2 * (1.0 + 2.0 * x),
                  3.0 * (1.0 - x) ** 2 * x,
                  x * x * (3.0 - 2.0 * x),
                  3.0 * x * x * (1.0 - x)])
    d = np.stack([-6.0 * x * (1.0 - x),
                  3.0 * (1.0 - x) * (1.0 - 3.0 * x),
                  6.0 * x * (1.0 - x),
                  3.0 * x * (2.0 - 3.0 * x)])
    return p, d


#: (kv, kf) -> (s index, t index) into the 1-D basis arrays.
_TAB = (
    ((0, 0), (1, 0), (0, 1), (1, 1)),
    ((2, 0), (3, 0), (2, 1), (3, 1)),
    ((2, 2), (3, 2), (2, 3), (3, 3)),
    ((0, 2), (1, 2), (0, 3), (1, 3)),
)


def basis_H(s, t):
    """Return ``H, Hs, Ht`` (4, 4) arrays indexed ``[kv, kf]``."""
    s = float(s)
    t = float(t)
    ps, dps = _poly1(s)
    pt, dpt = _poly1(t)
    H = np.zeros((4, 4))
    Hs = np.zeros((4, 4))
    Ht = np.zeros((4, 4))
    for kv in range(4):
        for kf in range(4):
            si, ti = _TAB[kv][kf]
            H[kv, kf] = ps[si] * pt[ti]
            Hs[kv, kf] = dps[si] * pt[ti]
            Ht[kv, kf] = ps[si] * dpt[ti]
    return H, Hs, Ht


# ---------------------------------------------------------------------------
# h5 frame
# ---------------------------------------------------------------------------


def read_frame(path):
    """Read the axisymmetric mesh + nodal values from a JOREK restart h5."""
    import h5py

    with h5py.File(path, "r") as f:
        x = np.asarray(f["x"][:], dtype=float)          # (dim, kf, ntor, nnode)
        v = np.asarray(f["values"][:], dtype=float)     # (nvar, kf, ntor, nnode)
        size = np.asarray(f["size"][:], dtype=float)    # (kf, kv, nelem)
        vertex = np.asarray(f["vertex"][:], dtype=np.int64)   # (4, nelem), 1-based
        bnd = np.asarray(f["boundary"][:]) if "boundary" in f else None
        scal = {}
        for k in ("F0", "central_density", "central_mass", "eta", "t_norm",
                  "t_now", "tstep", "n_order", "n_tor", "n_degrees",
                  "n_elements", "n_nodes", "n_var"):
            if k in f:
                scal[k] = float(np.ravel(f[k][()])[0])
    n_tor = int(round(scal.get("n_tor", 1)))
    n_deg = int(round(scal.get("n_degrees", 4)))
    if n_deg != 4:
        raise ValueError("n_degrees=%d (n_order must be 3): the cubic Hermite "
                         "basis here is 4x4" % n_deg)
    if n_tor != 1:
        raise ValueError("jorek_fem handles the axisymmetric (n_tor=1) layout; "
                         "got n_tor=%d" % n_tor)
    if x.ndim != 4 or x.shape[1] != 4 or v.shape[1] != 4:
        raise ValueError("unexpected values/x dof axis: %r / %r (want 4 Hermite)"
                         % (v.shape, x.shape))
    n_nodes = int(x.shape[3])
    n_elem = int(size.shape[2])
    if vertex.min() < 1 or vertex.max() > n_nodes:
        raise ValueError("vertex indices out of range: [%d,%d] vs %d nodes"
                         % (vertex.min(), vertex.max(), n_nodes))
    if vertex.shape[1] != n_elem or size.shape[0] != 4 or size.shape[1] != 4:
        raise ValueError("size/vertex shapes inconsistent: size=%r vertex=%r"
                         % (size.shape, vertex.shape))
    if bnd is not None and bnd.shape[0] != n_nodes:
        raise ValueError("boundary length %d != n_nodes %d"
                         % (bnd.shape[0], n_nodes))
    return {
        "R": np.ascontiguousarray(x[0, :, 0, :].T),     # (nnode, 4)
        "Z": np.ascontiguousarray(x[1, :, 0, :].T),
        "psi": np.ascontiguousarray(v[0, :, 0, :].T),
        "vals": np.ascontiguousarray(v[:, :, 0, :]),    # (nvar, kf, nnode)
        "size": size,
        "vertex": vertex - 1,
        "boundary": bnd,
        "scalars": scal,
        "n_tor": n_tor,
        "n_degrees": n_deg,
        "n_nodes": n_nodes,
        "n_elements": n_elem,
    }


def _element_dofs(frame):
    """Return ``(e, kv, kf)`` arrays of R, Z, psi scaled by ``size[kf,kv,e]``."""
    ne = frame["n_elements"]
    vertex = frame["vertex"]                      # (4, ne), 0-based
    out = {}
    for name in ("R", "Z", "psi"):
        a = np.empty((ne, 4, 4))                  # [e, kv, kf]
        arr = frame[name]
        for kv in range(4):
            a[:, kv, :] = arr[vertex[kv], :]
        out[name] = a
    S = np.ascontiguousarray(frame["size"].transpose(2, 1, 0))   # (e, kv, kf)
    for k in out:
        out[k] = out[k] * S
    out["size"] = S
    return out


def _corner_check(frame):
    """Max |Hermite reconstruction - nodal value| at the 4 corners.

    Purely a self-check of the dof/size convention; raises on failure.
    """
    dofs = _element_dofs(frame)
    err = 0.0
    for kv, (s, t) in enumerate(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        H, _, _ = basis_H(s, t)
        vertex = frame["vertex"][kv]
        for name in ("R", "Z", "psi"):
            val = np.einsum("ek,k->e", dofs[name][:, kv, :], H[kv, :])
            err = max(err, float(np.max(np.abs(val - frame[name][vertex, 0]))))
    if err > 1e-10:
        raise ValueError("Hermite corner reproduction error %.3e: size/dof "
                         "convention broken" % err)
    return err


# ---------------------------------------------------------------------------
# quadrature over elements
# ---------------------------------------------------------------------------


def quad_points(frame, n_gauss=5):
    """Evaluate R, Z, psi and |grad psi| at all Gauss points of all elements.

    Returns a dict of 1-D arrays over ``n_elements * n_gauss**2`` sample
    points: dV (m^3), R, Z, P (psi), g (|grad psi|), e (element), s, t.
    """
    dofs = _element_dofs(frame)
    ne = frame["n_elements"]
    gx, gw = np.polynomial.legendre.leggauss(n_gauss)
    sg = 0.5 * (gx + 1.0)
    wg = 0.5 * gw
    nq = n_gauss * n_gauss
    names = ("dV", "R", "Z", "P", "g", "e", "s", "t")

    out = {k: np.empty(ne * nq) for k in names}
    q = 0
    for s_, w1 in zip(sg, wg):
        for t_, w2 in zip(sg, wg):
            H, Hs, Ht = basis_H(s_, t_)
            R = np.einsum("ekf,kf->e", dofs["R"], H)
            Z = np.einsum("ekf,kf->e", dofs["Z"], H)
            P = np.einsum("ekf,kf->e", dofs["psi"], H)
            Rs = np.einsum("ekf,kf->e", dofs["R"], Hs)
            Rt = np.einsum("ekf,kf->e", dofs["R"], Ht)
            Zs = np.einsum("ekf,kf->e", dofs["Z"], Hs)
            Zt = np.einsum("ekf,kf->e", dofs["Z"], Ht)
            Pse = np.einsum("ekf,kf->e", dofs["psi"], Hs)
            Pte = np.einsum("ekf,kf->e", dofs["psi"], Ht)
            det = Rs * Zt - Rt * Zs
            if np.any(np.abs(det) < 1e-14):
                e_bad = int(np.argmax(np.abs(det) < 1e-14))
                raise ValueError("degenerate element Jacobian: element %d, "
                                 "s=%.4f t=%.4f det=%.3e" % (e_bad, s_, t_, det[e_bad]))
            gR = (Zt * Pse - Zs * Pte) / det
            gZ = (-Rt * Pse + Rs * Pte) / det
            g = np.hypot(gR, gZ)
            dV = w1 * w2 * 2.0 * np.pi * R * np.abs(det)
            sl = slice(q * ne, (q + 1) * ne)
            out["dV"][sl] = dV
            out["R"][sl] = R
            out["Z"][sl] = Z
            out["P"][sl] = P
            out["g"][sl] = g
            out["e"][sl] = np.arange(ne)
            out["s"][sl] = s_
            out["t"][sl] = t_
            q += 1
    return out


# ---------------------------------------------------------------------------
# axis / X point
# ---------------------------------------------------------------------------


def _psi_window(frame, pts):
    """Search band for the X point: the lower part of the core flux span."""
    psi_ax = float(frame["psi"][:, 0].max())
    psi_min = float(pts["P"].min())
    p_max = max(psi_ax, float(pts["P"].max()))
    dp = p_max - psi_min
    sgn = 1.0 if psi_ax >= 0.5 * (psi_min + p_max) else -1.0
    lo = psi_ax - sgn * 0.95 * dp
    hi = psi_ax - sgn * 0.35 * dp
    return min(lo, hi), max(lo, hi)


def find_saddles(frame, pts=None, z_split=0.3):
    """Upper and lower X points: min-|grad psi| point of each half."""
    if pts is None:
        pts = quad_points(frame, n_gauss=5)
    psi_lo, psi_hi = _psi_window(frame, pts)
    out = {}
    for name, zmask in (("upper", pts["Z"] > z_split),
                        ("lower", pts["Z"] < -z_split)):
        m = zmask & (pts["P"] >= psi_lo) & (pts["P"] <= psi_hi)
        if not np.any(m):
            continue
        g2 = np.where(m, pts["g"] ** 2, np.inf)
        k = int(np.argmin(g2))
        e = int(pts["e"][k])
        psi_ref, R_ref, Z_ref, g_ref, s_ref, t_ref = _refine_saddle(
            frame, e, float(pts["s"][k]), float(pts["t"][k]))
        out[name] = {
            "psi": psi_ref,
            "g": g_ref,
            "R": R_ref,
            "Z": Z_ref,
            "element": e,
            "s": s_ref,
            "t": t_ref,
        }
    return out


def _eval_element(frame, dofs, e, s, t):
    H, Hs, Ht = basis_H(s, t)
    X = dofs["R"][e]
    Z = dofs["Z"][e]
    P = dofs["psi"][e]
    R = float(np.sum(X * H))
    Zq = float(np.sum(Z * H))
    Pq = float(np.sum(P * H))
    Rs = float(np.sum(X * Hs))
    Rt = float(np.sum(X * Ht))
    Zs = float(np.sum(Z * Hs))
    Zt = float(np.sum(Z * Ht))
    Pse = float(np.sum(P * Hs))
    Pte = float(np.sum(P * Ht))
    det = Rs * Zt - Rt * Zs
    gR = (Zt * Pse - Zs * Pte) / det
    gZ = (-Rt * Pse + Rs * Pte) / det
    return R, Zq, Pq, gR, gZ


def _refine_saddle(frame, e, s0, t0):
    from scipy.optimize import minimize
    dofs = _element_dofs(frame)

    def f(st):
        st = np.clip(st, 0.0, 1.0)
        _, _, _, gR, gZ = _eval_element(frame, dofs, e, float(st[0]), float(st[1]))
        return gR * gR + gZ * gZ

    res = minimize(f, [s0, t0], method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-24, "maxiter": 600})
    s, t = np.clip(res.x, 0.0, 1.0)
    R, Z, P, gR, gZ = _eval_element(frame, dofs, e, float(s), float(t))
    return float(P), float(R), float(Z), float(np.hypot(gR, gZ)), float(s), float(t)


def psi_affine(frame, psi_ax=None, psi_bnd=None, pts=None, saddles=None):
    """Return ``(psi_ax, psi_bnd, dpsi)`` for the mesh.

    Defaults: psi_ax = nodal max; psi_bnd = mean of the upper/lower saddle
    values on the mesh.  The sign of dpsi is whatever it is (dpsi<0 here).
    """
    if psi_ax is None:
        psi_ax = float(frame["psi"][:, 0].max())
    if psi_bnd is not None:
        psi_ax = float(psi_ax)
        psi_bnd = float(psi_bnd)
        if abs(psi_bnd - psi_ax) < 1e-12:
            raise ValueError("psi_ax == psi_bnd (%.12g): degenerate flux span"
                             % psi_ax)
        return psi_ax, psi_bnd, psi_bnd - psi_ax
    if saddles is None:
        saddles = find_saddles(frame, pts)
    vals = [v["psi"] for v in saddles.values()]
    if not vals:
        raise RuntimeError("no saddle found on the mesh; pass psi_bnd explicitly")
    psi_bnd = float(np.mean(vals))
    if len(vals) == 2 and abs(vals[0] - vals[1]) > 1e-3:
        raise ValueError("upper/lower saddle psi differ by %.3e: not a clean "
                         "double-null separatrix (%.9g vs %.9g); pass psi_bnd"
                         % (abs(vals[0] - vals[1]), vals[0], vals[1]))
    if abs(psi_bnd - psi_ax) < 1e-12:
        raise ValueError("psi_ax == psi_bnd (%.12g): degenerate flux span"
                         % psi_ax)
    return float(psi_ax), psi_bnd, psi_bnd - psi_ax


# ---------------------------------------------------------------------------
# coarea geometry
# ---------------------------------------------------------------------------


def _kde_all(x, w, g, R, grid, bw, lo=0.0, hi=1.0):
    """Gaussian-kernel coarea quantities at ``grid`` in one K pass.

    Returns ``(Vp_density, ang2_mean, Lr_density, R2_mean, invR2_mean)``.
    The densities are divided by the kernel mass inside ``[lo, hi]`` (the
    sample support ends at the separatrix); the means are ratios, so the
    factor is identical in numerator and denominator and drops out.
    """
    from scipy.special import erf

    x = np.asarray(x, float)
    w = np.asarray(w, float)
    g = np.asarray(g, float)
    R = np.asarray(R, float)
    grid = np.asarray(grid, float)
    n = grid.size
    Vp = np.empty(n)
    ang2 = np.empty(n)
    Lr = np.empty(n)
    R2 = np.empty(n)
    invR2 = np.empty(n)
    norm = bw * np.sqrt(2.0 * np.pi)
    inv_s2 = 1.0 / (np.sqrt(2.0) * bw)
    wg = w * g
    cdf_mass = 0.5 * (erf((hi - grid) * inv_s2) - erf((lo - grid) * inv_s2))
    if np.any(cdf_mass <= 0.0):
        raise RuntimeError("kde kernel mass inside [%g,%g] is zero at %s"
                           % (lo, hi, grid[cdf_mass <= 0.0]))
    denom = norm * cdf_mass
    chunk = 16
    for i0 in range(0, n, chunk):
        gl = grid[i0:i0 + chunk]
        z = (gl[:, None] - x[None, :]) / bw
        K = np.exp(-0.5 * z * z)
        S0 = K @ w
        Vp[i0:i0 + chunk] = S0 / denom[i0:i0 + chunk]
        ang2[i0:i0 + chunk] = (K @ (wg * g)) / S0
        Lr[i0:i0 + chunk] = (K @ wg) / denom[i0:i0 + chunk]
        R2[i0:i0 + chunk] = (K @ (w * R * R)) / S0
        invR2[i0:i0 + chunk] = (K @ (w / (R * R))) / S0
    return Vp, ang2, Lr, R2, invR2


def fem_flux_geometry(h5_path, xn_levels=None, *, psi_ax=None, psi_bnd=None,
                      n_gauss=5, kde_bw=0.006, z_window=None, check=True):
    """Flux-surface geometry from a JOREK restart h5 (see module docstring).

    Returns the same dict as ``transport_inverse.flux_geometry``:
    ``xn, Vp, ang2, Lr, R2avg, invR2avg, psi_ax, psi_bd, dpsi, abs_dpsi, V``.
    Extra keys: ``saddles``, ``z_window``, ``kde_bw``, ``V_exact``,
    ``total_volume``, ``frame_info``.
    """
    from scipy.integrate import cumulative_trapezoid

    frame = read_frame(h5_path)
    if check:
        _corner_check(frame)
    pts = quad_points(frame, n_gauss)
    saddles = find_saddles(frame, pts)
    psi_ax, psi_bd, dpsi = psi_affine(frame, psi_ax, psi_bnd, pts, saddles)
    if np.isnan(dpsi) or abs(dpsi) < 1e-12:
        raise ValueError("degenerate psi span: psi_ax=%r psi_bd=%r"
                         % (psi_ax, psi_bd))
    abs_dpsi = abs(dpsi)

    # topology gate: confined core between the lower and upper X points
    if z_window is None:
        if "upper" in saddles and "lower" in saddles:
            z_window = (saddles["lower"]["Z"], saddles["upper"]["Z"])
        else:
            z_window = None
    if z_window is not None:
        zlo, zhi = float(z_window[0]), float(z_window[1])
        if zlo >= zhi:
            raise ValueError("z_window must be (zmin, zmax); got %r"
                             % (z_window,))
        core = (pts["Z"] >= zlo) & (pts["Z"] <= zhi)
    else:
        core = np.ones(pts["P"].shape, bool)

    xn = (pts["P"] - psi_ax) / dpsi
    keep = core & (xn >= 0.0) & (xn <= 1.0)
    if not np.any(keep):
        raise RuntimeError("no quadrature point inside the separatrix")
    x = xn[keep]
    w = pts["dV"][keep]
    g = pts["g"][keep]
    far = ~core  # for reporting only

    if xn_levels is None:
        xn_levels = np.linspace(0.02, 0.995, 121)
    xn_levels = np.asarray(xn_levels, float)
    if xn_levels.ndim != 1 or xn_levels.size < 2:
        raise ValueError("xn_levels must be a 1-D array with >= 2 points")
    if np.any(np.diff(xn_levels) <= 0.0):
        raise ValueError("xn_levels must be strictly increasing")
    bw = float(kde_bw)
    if bw <= 0.0:
        raise ValueError("kde_bw must be > 0")

    # KDE at the requested levels (one kernel pass for all five quantities)
    R = pts["R"][keep]
    rho0, ang2, Lr0, R2avg, invR2avg = _kde_all(x, w, g, R, xn_levels, bw)
    Vp = rho0 / abs_dpsi
    Lr = Lr0 / abs_dpsi

    if np.any(Vp <= 0.0) or not np.all(np.isfinite(Vp)):
        raise RuntimeError("non-positive V' from coarea estimate at %s"
                           % (xn_levels[Vp <= 0.0],))

    v0 = Vp[0] * xn_levels[0] * abs_dpsi
    V = v0 + cumulative_trapezoid(Vp * abs_dpsi, xn_levels, initial=0.0)

    # exact CDF of the same samples (diagnostic; not used by the inversion)
    order = np.argsort(x)
    xs = x[order]
    cw = np.cumsum(w[order])
    V_exact = np.searchsorted(xs, xn_levels, side="right")
    V_exact = np.where(V_exact > 0, cw[np.maximum(V_exact - 1, 0)], 0.0)

    return {
        "xn": xn_levels.copy(),
        "Vp": Vp,
        "ang2": ang2,
        "Lr": Lr,
        "R2avg": R2avg,
        "invR2avg": invR2avg,
        "psi_ax": float(psi_ax),
        "psi_bd": float(psi_bd),
        "dpsi": float(dpsi),
        "abs_dpsi": float(abs_dpsi),
        "V": V,
        "V_exact": V_exact,
        "total_volume": float(w.sum()),
        "saddles": saddles,
        "z_window": None if z_window is None else (float(z_window[0]), float(z_window[1])),
        "kde_bw": bw,
        "n_gauss": int(n_gauss),
        "frame_info": {
            "n_tor": frame["n_tor"],
            "n_degrees": frame["n_degrees"],
            "n_nodes": frame["n_nodes"],
            "n_elements": frame["n_elements"],
            "n_samples_kept": int(keep.sum()),
            "n_samples_total": int(pts["P"].size),
            "volume_outside_core_gate": float(pts["dV"][far].sum()),
        },
    }
