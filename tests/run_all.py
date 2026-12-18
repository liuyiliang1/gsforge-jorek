# -*- coding: utf-8 -*-
"""Self-checking validation ladder for gsforge.

Each rung checks ONE link of the chain and is independent of the others, so a
failure tells you which link broke instead of "the answer is wrong".

    rung 1  eqdsk read/write round-trip + style self-identification
    rung 2  the Delta* operator converges at O(h^2) on a manufactured solution
    rung 3  the contour extractor matches the matplotlib oracle
    rung 4  conventions (dpr / df2 are dp/dpsi and 0.5 d(F^2)/dpsi)
    rung 5  a solved equilibrium reproduces its OWN profiles (self-consistency)
    rung 6  the written JOREK files satisfy read_num_profiles.f90
    rung 7  the inverse-transport solver recovers the coefficients it was given
    rung 8  the X-point threading stays stable as the mesh is refined
    rung 9  surface statistics close to the LCFS area, and the SOL extension
            is strictly decreasing and C1 at psi_N = 1
    rung 10 the Sauter bootstrap coefficients match JOREK's own Fortran
            (tests/data/bootstrap_coef_ref.txt is the compiled-Fortran oracle)
    rung 11 the two-point model conserves pressure and carries the sheath flux
            it was asked for; the SOL tail leaves the core untouched and joins
            the base profile without a slope kink

Usage:
    python tests/run_all.py [--reference <g-file>] [--quick]

Without ``--reference`` the rungs that need a real g-file are skipped and
counted as SKIP, not as PASS.
"""
from __future__ import print_function

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

RUNGS = [
    ("1  eqdsk round-trip",   "rung1_eqdsk_roundtrip.py", True),
    ("2  Delta* order",       "rung2_operator_order.py",   False),
    ("3  contour parity",     "test_contour_parity.py",    True),
    ("4  conventions",        "rung4_conventions.py",      True),
    ("5  self-consistency",   "rung5_selfconsistency.py",  True),
    ("6  profile files",      "rung6_profile_files.py",    False),
    ("7  inverse transport",  "rung7_transport_inverse.py", True),
    ("8  X-point stability",  "rung8_xpoint_stability.py", True),
    ("9  surface + SOL",      "rung9_surface_sol.py",      True),
    ("10 bootstrap coeffs",   "rung10_bootstrap.py",      False),
    ("11 two-point + SOL",    "rung11_two_point_sol_tail.py", False),
    ("12 JOREK FEM geometry", "rung12_jorek_fem_geometry.py", False),
    ("13 param family + scan", "rung13_param_scan.py", False),
    ("14 diagnostics", "rung14_diagnostics.py", False),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=os.environ.get("EQDSK_REF", ""))
    ap.add_argument("--quick", action="store_true",
                    help="skip the slowest rungs (2 and 5)")
    args = ap.parse_args(argv)

    py = sys.executable
    results = []
    env = dict(os.environ)
    if args.reference:
        env["EQDSK_REF"] = args.reference

    for label, script, needs_ref in RUNGS:
        path = os.path.join(HERE, script)
        if not os.path.isfile(path):
            results.append((label, "MISSING", ""))
            continue
        if needs_ref and not args.reference:
            results.append((label, "SKIP", "no --reference / EQDSK_REF"))
            continue
        if args.quick and script in ("rung2_operator_order.py",
                                     "rung5_selfconsistency.py"):
            results.append((label, "SKIP", "--quick"))
            continue
        p = subprocess.run([py, path], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True)
        tail = [ln for ln in p.stdout.splitlines() if ln.strip()][-1:] or [""]
        if p.returncode == 0:
            status = "PASS"
        elif p.returncode == 77:
            # The rungs exit 77 when they have nothing to check (missing g-file,
            # missing restart file).  That is not a pass and must not read like one.
            status = "SKIP"
        else:
            status = "FAIL"
        results.append((label, status, tail[0].strip()))

    print("=" * 78)
    print("VALIDATION LADDER")
    print("=" * 78)
    nfail = 0
    for label, status, note in results:
        if status == "FAIL":
            nfail += 1
        print("  %-24s %-8s %s" % (label, status, note))
    print("=" * 78)
    nskip = sum(1 for _, s, _ in results if s == "SKIP")
    if nfail:
        print("RESULT: %d rung(s) FAILED, %d skipped" % (nfail, nskip))
        return 1
    if nskip:
        print("RESULT: no failures, but %d of %d links were SKIPPED (not validated)"
              % (nskip, len(results)))
        return 0
    print("RESULT: all %d links passed" % len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
