# -*- coding: utf-8 -*-
"""Rung 14: pedestal D shaping, two-point case mode, profile deviation."""
import contextlib
import io
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from gsforge import transport_inverse as ti  # noqa: E402
from gsforge import two_point as tp  # noqa: E402
from gsforge import profile_deviation as pd  # noqa: E402


def _output_args(outdir, scale=1.0, include_ped_attr=True):
    a = SimpleNamespace(
        outdir=outdir, n_out=201, xn_out_max=1.8,
        dense_lo=0.0, dense_hi=0.0, dense_step=0.0,
        xn_valid_max=0.985, sol_xn_start=None, sol_xn_end=1.05,
        sol_chi=100.0, sol_d=5.0, d_from_zk=0.0,
        d_ped_scale=scale, d_ped_range=(0.90, 0.98), d_ped_sig=0.01,
        gfile="g", rho="rho", temp="T", power_MW=20.0, part_total=1e23,
        heat_dep="tanh", heat_psin=0.92, heat_sig=0.01,
        heat_gauss_frac=0.0, heat_gauss_psin=0.0, heat_gauss_sig=0.2,
        heat_gauss_ratio=None, part_dep="tanh", part_psin=0.9,
        part_sig=0.1, eta_ohmic=0.0,
    )
    if not include_ped_attr:
        del a.d_ped_scale
    return a


def _synthetic_output_tab():
    x = np.linspace(0.0, 1.0, 101)
    return {
        "xg": x,
        "ZK": np.full_like(x, 0.1),
        "D": np.full_like(x, 0.02),
        "rho_g": np.ones_like(x),
        "zk_times_density": False,
        "zk_density_floor": 1e-4,
        "P_ext_MW": 20.0, "P_ohm_MW": 0.0, "P_tot_MW": 20.0,
        "namelist_sources": {"heatsource": 0.0, "heatsource_gauss": 0.0,
                             "particlesource": 0.0, "particlesource_gauss": 0.0},
        "flags": {"reversed_T": False, "reversed_rho": False,
                  "ZK_ill": 0, "D_ill": 0, "zk_times_density": False},
        "power_inside_LCFS_fraction": 1.0,
        "part_inside_LCFS_fraction": 1.0,
    }


def pedestal_window_checks():
    ok = True
    x = np.linspace(0.85, 1.02, 3401)
    w = ti.c2_window(x, 0.90, 0.98, 0.01)
    inside = (x >= 0.90) & (x <= 0.98)
    outside = (x <= 0.89) | (x >= 0.99)
    e1 = bool(np.all(w[inside] == 1.0))
    e2 = bool(np.all(w[outside] == 0.0))
    e3 = bool(np.all(np.isfinite(w)) and np.all(w >= 0.0))
    left = (x > 0.89) & (x < 0.90)
    right = (x > 0.98) & (x < 0.99)
    e4 = bool(np.all(np.diff(w[left]) > 0.0)
              and np.all(np.diff(w[right]) < 0.0))
    e5 = True
    for bad in [((0.90, 0.98), 0.0), ((0.98, 0.90), 0.01), ((-0.1, 0.9), 0.01)]:
        try:
            ti.c2_window(x, bad[0][0], bad[0][1], bad[1])
            e5 = False
        except ValueError:
            pass
    print("    C2 window: plateau/zero/range/monotone/validation",
          e1, e2, e3, e4, e5)
    return ok and e1 and e2 and e3 and e4 and e5


def pedestal_scale_checks():
    with tempfile.TemporaryDirectory(prefix="gsforge_r14_ped_") as td:
        d0, d1, d2 = [os.path.join(td, n) for n in ("base", "default", "half")]
        norm = ti.Norm(0.96067, 1.0)
        tab = _synthetic_output_tab()
        a0 = _output_args(d0, include_ped_attr=False)
        a1 = _output_args(d1, scale=1.0)
        a2 = _output_args(d2, scale=0.5)
        _ = ti.build_output(tab, a0, norm)
        _ = ti.build_output(tab, a1, norm)
        _x2, _zk2, _dd2, s2 = ti.build_output(tab, a2, norm)
        b0 = open(os.path.join(d0, "dperp.dat"), "rb").read()
        b1 = open(os.path.join(d1, "dperp.dat"), "rb").read()
        b2 = open(os.path.join(d2, "dperp.dat"), "rb").read()
        base = np.loadtxt(os.path.join(d0, "dperp.dat"))
        half = np.loadtxt(os.path.join(d2, "dperp.dat"))
        x = base[:, 0]
        ratio = half[:, 1] / base[:, 1]
        plate = (x >= 0.90) & (x <= 0.98)
        left = x <= 0.89
        right = x >= 0.99
        e1 = b0 == b1
        e2 = bool(np.allclose(ratio[plate], 0.5, rtol=1e-12, atol=0.0))
        e3 = bool(np.array_equal(half[left, 1], base[left, 1])
                  and np.array_equal(half[right, 1], base[right, 1]))
        ramp = (x > 0.89) & (x < 0.90)
        e4 = bool(np.all(half[ramp, 1] <= base[ramp, 1])
                  and np.all(half[ramp, 1] >= 0.5 * base[ramp, 1]))
        e5 = bool(np.all(half[:, 1] > 0.0) and np.all(np.isfinite(half[:, 1])))
        e6 = s2["pedestal_D"]["scale"] == 0.5 and "P_tot_MW" not in s2["pedestal_D"]
        print("    D scale: default bytes/plateau/local/nonneg/C2 ramp/meta",
              e1, e2, e3, e4, e5, e6)
        print("      plateau ratio min/max = %.12f / %.12f"
              % (float(np.min(ratio[plate])), float(np.max(ratio[plate]))))
        return all((e1, e2, e3, e4, e5, e6))


def two_point_case_checks():
    with tempfile.TemporaryDirectory(prefix="gsforge_r14_tp_") as td:
        report = os.path.join(td, "transport_inverse.json")
        with open(report, "w", encoding="utf-8") as fh:
            json.dump({"power_budget_MW": {
                "P_ext_MW": 20.0, "P_ohm_MW": 12.5, "P_tot_MW": 32.5}}, fh)
        budget = tp.read_power_budget(report)
        e1 = (abs(budget["P_tot_MW"] - 32.5) < 1e-12
              and abs(budget["P_ohm_MW"] - 12.5) < 1e-12)
        geom = {"n_sep_m3": 1.4e19, "L_parallel_m": 15.0,
                "A_parallel_m2": 0.5, "power_fraction": 0.8,
                "ion_mass_amu": 1.0}
        out = tp.case_from_report(report, geom)
        ref = tp.solve_two_point(32.5 * 0.8 / 0.5, 15.0, n_u=1.4e19,
                                 ion_mass_amu=1.0)
        e2 = (abs(out["P_SOL_MW"] - 26.0) < 1e-12
              and abs(out["q_parallel_mw"] - 52.0) < 1e-12
              and abs(out["T_u_eV"] - ref["T_u_eV"]) < 1e-12
              and out["read_only"] is True)
        geom2 = dict(geom, power_fraction=1.0)
        out2 = tp.diagnose_case(20.0, 22.5, geom2["n_sep_m3"],
                                geom2["L_parallel_m"], geom2["A_parallel_m2"])
        e3 = (out2["q_parallel_mw"] > out["q_parallel_mw"]
              and out2["T_u_eV"] > out["T_u_eV"]
              and out2["regime"] in ("sheath-limited", "conduction-limited"))
        # no hardcoded power: changing only P_ohm changes the answer
        out3 = tp.diagnose_case(20.0, 12.5, 1.4e19, 15.0, 0.5)
        e4 = abs(out3["q_parallel_mw"] - 65.0) < 1e-12 and out3["q_parallel_mw"] != out["q_parallel_mw"]
        e5 = True
        bad_report = os.path.join(td, "bad.json")
        with open(bad_report, "w", encoding="utf-8") as fh:
            json.dump({"power_budget_MW": {
                "P_ext_MW": 20.0, "P_ohm_MW": 12.5, "P_tot_MW": 40.0}}, fh)
        try:
            tp.read_power_budget(bad_report)
            e5 = False
        except ValueError:
            pass
        e6 = True
        try:
            tp.load_case_geometry({"n_sep_m3": 1e19})
            e6 = False
        except ValueError:
            pass
        print("    two-point case: budget/power->T/regime/no-hardcode/validation",
              e1, e2, e3, e4, e5, e6)
        print("      P_ext+P_ohm=32.5 MW, A_par=0.5 m2, f=0.8 -> q=52 MW/m2, "
              "T_u=%.1f T_t=%.1f eV (%s)"
              % (out["T_u_eV"], out["T_t_eV"], out["regime"]))
        return all((e1, e2, e3, e4, e5, e6))


def _write_expr(path, step, psi, ne, Te, reverse=False):
    idx = np.arange(len(psi))
    if reverse:
        idx = idx[::-1]
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("# R Psi_N ne Te pres currdens dprof zkprof\n")
        fh.write("# time step #%06d\n" % step)
        for i in idx:
            fh.write("  1.0  %.12e  %.12e  %.12e  1.0  1.0  1.0  1.0\n"
                     % (psi[i], ne[i], Te[i]))


def profile_deviation_checks():
    with tempfile.TemporaryDirectory(prefix="gsforge_r14_pd_") as td:
        psi_t = np.linspace(0.0, 1.4, 281)
        rho_t = os.path.join(td, "jorek_density")
        temp_t = os.path.join(td, "jorek_temperature")
        ti.write_jorek_profile(rho_t, psi_t, np.ones_like(psi_t))
        ti.write_jorek_profile(temp_t, psi_t, np.full_like(psi_t, 0.1))
        cd = 0.96067
        n_t = 1.0 * ti.const.n_norm(cd)
        Te_t = 0.1 * ti.const.t_norm_eV_per_unit_electron(cd)
        # target range ends at 1.4; the frame reaches 1.45 to exercise exclusion
        psi_f = np.concatenate([[0.01], np.linspace(0.05, 1.45, 141)])
        core = psi_f < 0.90
        ped = (psi_f >= 0.90) & (psi_f < 0.98)
        sep = (psi_f >= 0.98) & (psi_f <= 1.02)
        sol = psi_f > 1.02
        factors = {900: 1.0, 1000: 0.5, 1100: 0.25}
        outer_paths, inner_paths = [], []
        for step in (900, 1000, 1100):
            for side, reverse in (("outer", False), ("inner", True)):
                path = os.path.join(td, "exprs_%s-midplane_s%06d.dat" % (side, step))
                rel = np.empty_like(psi_f)
                rel[core] = 0.01 * factors[step]
                rel[ped] = 0.10 * factors[step]
                rel[sep] = -0.20 * factors[step]
                rel[sol] = 0.30 * factors[step]
                if side == "inner":
                    rel = -0.5 * rel
                _write_expr(path, step, psi_f, n_t * (1.0 + rel),
                            Te_t * (1.0 + rel), reverse=reverse)
                (inner_paths if side == "inner" else outer_paths).append(path)
        # pass the outer list in reverse order on purpose; steps must be sorted
        rep = pd.diagnose(rho_t, temp_t, list(reversed(outer_paths)), inner_paths, cd)
        o = rep["sides"]["outer"]
        i = rep["sides"]["inner"]
        e1 = [f["step"] for f in o["frames"]] == [900, 1000, 1100]
        row1000 = next(r for r in o["rows"]
                       if r["variable"] == "ne" and r["band"] == "pedestal"
                       and r["step"] == 1000)
        e2 = (abs(row1000["signed_median_rel"] - 0.05) < 1e-12
              and abs(row1000["mae_rel"] - 0.05) < 1e-12
              and abs(row1000["max_abs_rel"] - 0.05) < 1e-12)
        inc = next(x for x in o["increments"]
                   if x["variable"] == "ne" and x["band"] == "pedestal"
                   and x["step_to"] == 1100)
        e3 = (abs(inc["mae_rate_per_100steps"] + 0.025) < 1e-12
              and abs(inc["decay_ratio_mae"] - 0.5) < 1e-12)
        # inner is arranged separately, sorted by step, and not averaged with outer
        inner_row = next(r for r in i["rows"]
                         if r["variable"] == "ne" and r["band"] == "pedestal"
                         and r["step"] == 1000)
        e4 = ([f["step"] for f in i["frames"]] == [900, 1000, 1100]
              and abs(inner_row["signed_median_rel"] + 0.025) < 1e-12
              and abs(row1000["signed_median_rel"] - 0.05) < 1e-12
              and "both" not in rep["sides"])
        # outer frame has points past the 1.4 target end; they are excluded, not clamped
        ex = o["frames"][0]["excluded_outside_target"]
        e5 = ex["ne"] > 0 and ex["Te"] > 0
        js = os.path.join(td, "dev.json")
        csvs = os.path.join(td, "dev.csv")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pd.main(["--rho", rho_t, "--temp", temp_t,
                          "--outer", outer_paths[0], outer_paths[-1],
                          "--inner", inner_paths[0], inner_paths[-1],
                          "--central-density", str(cd), "--json-out", js,
                          "--csv-out", csvs])
        text = buf.getvalue()
        e6 = (rc == 0 and "== outer (LFS) ==" in text and "== inner (HFS) ==" in text
              and os.path.isfile(js) and os.path.isfile(csvs)
              and json.load(open(js))["sides"].keys() == {"outer", "inner"})
        # an empty SOL band on the inner branch (psi max = 1.02) used to crash
        # _rates(); its increments must be None while valid bands keep rates.
        psi_no_sol = np.concatenate([[0.01], np.linspace(0.05, 1.02, 60)])
        sol_paths = []
        for step, psi_use in ((1500, psi_f), (1600, psi_no_sol),
                              (1700, psi_no_sol), (1800, psi_f)):
            path = os.path.join(td, "exprs_inner-nosol_s%06d.dat" % step)
            rel = np.zeros_like(psi_use)
            ped_m = (psi_use >= 0.90) & (psi_use < 0.98)
            rel[ped_m] = 0.10 * (1.0 + (step - 1500) / 1000.0)
            sol_m = psi_use > 1.02
            rel[sol_m] = 0.30
            _write_expr(path, step, psi_use, n_t * (1.0 + rel),
                        Te_t * (1.0 + rel), reverse=True)
            sol_paths.append(path)
        rep2 = pd.diagnose(rho_t, temp_t, inner_patterns=sol_paths, central_density=cd)
        rows2 = rep2["sides"]["inner"]["rows"]
        inc2 = rep2["sides"]["inner"]["increments"]
        sol_rows = [r for r in rows2 if r["band"] == "sol" and r["variable"] == "ne"]
        step1600 = next(r for r in sol_rows if r["step"] == 1600)
        sol_incs = [x for x in inc2 if x["band"] == "sol"]
        ped_incs = [x for x in inc2 if x["band"] == "pedestal"
                    and x["variable"] == "ne" and x["step_to"] == 1700]
        e7 = (step1600["n"] == 0 and step1600["signed_median_rel"] is None
              and step1600["mae_rel"] is None
              and all(x["mae_rate_per_100steps"] is None
                      and x["signed_rate_per_100steps"] is None
                      and x["decay_ratio_mae"] is None for x in sol_incs)
              and len(ped_incs) == 1 and ped_incs[0]["mae_rate_per_100steps"] is not None
              and ped_incs[0]["decay_ratio_mae"] is not None)
        fmt2 = pd.format_report(rep2)
        e8 = ("inner (HFS)" in fmt2 and "ne       sol" in fmt2
              and json.dumps(rep2, allow_nan=False).count('"n": 0') >= 2)
        print("    profile deviation: steps/band stats/rates/decay/sides/exclusion/CLI",
              e1, e2, e3, e4, e5, e6, e7, e8)
        print("      pedestal ne step1000: bias=%+.3f MAE=%.3f; "
              "900->1100 rate=%.3f decay=%.3f"
              % (row1000["signed_median_rel"], row1000["mae_rel"],
                 inc["mae_rate_per_100steps"], inc["decay_ratio_mae"]))
        return all((e1, e2, e3, e4, e5, e6, e7, e8))


def main():
    print("RUNG 14 - diagnostics: pedestal D, two-point case, profile deviation")
    ok = True
    for fn in (pedestal_window_checks, pedestal_scale_checks,
               two_point_case_checks, profile_deviation_checks):
        ok = fn() and ok
    print("RESULT:", "RUNG 14 PASSED" if ok else "RUNG 14 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
