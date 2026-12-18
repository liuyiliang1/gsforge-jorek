# -*- coding: utf-8 -*-
"""Profile deviation against the *target* files, outer and inner branches apart.

The diagnostic answers one question: how far has each midplane branch moved
from the profile it is supposed to station at, and are the remaining changes
per 100 steps shrinking?

Inputs
-----
``jorek_density`` / ``jorek_temperature``
    The true target files in JOREK code units.  They are converted with
    ``central_density`` as ``n = rho * n_norm`` and
    ``Te [eV] = T_code * t_norm_eV_per_unit_electron`` (the target temperature
    is the total temperature, so the electron factor carries the 1/2).
``exprs_{outer,inner}-midplane_s*.dat``
    ``jorek2_postproc`` outputs.  Columns are selected by their header names
    (``Psi_N``, ``ne`` in m^-3, ``Te`` in eV); row order is never trusted
    (the inner branch arrives in descending psi_N).

The two branches are always analysed and reported separately.  No outer/inner
mean is ever formed.

Reporting convention
--------------------
At every postproc node the signed relative deviation is
``(frame - target) / target``.  A band reports its median signed deviation
(direction of the error), mean absolute relative deviation (size, without
cancellation) and maximum absolute relative deviation.  Bands are
``core < 0.90``, ``0.90 <= pedestal < 0.98``,
``0.98 <= separatrix <= 1.02`` and ``SOL > 1.02`` by default.

For consecutive frames the change is expressed per 100 steps:
``rate = (metric_now - metric_prev) * 100 / (step_now - step_prev)``.
``decay_ratio_mae = abs(rate_mae_now) / abs(rate_mae_prev)``: below one means
the deviation is still changing, but more slowly; a changing sign is retained
in the signed columns.
"""
from __future__ import print_function

import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

from . import const
from .transport_inverse import read_profile


DEFAULT_BAND_EDGES = (0.90, 0.98, 1.02)
VARIABLE_ORDER = ("ne", "Te")
BAND_ORDER = ("core", "pedestal", "separatrix", "sol")


def read_exprs_table(path):
    """Read one ``jorek2_postproc`` midplane table, keyed by header names."""
    path = os.path.abspath(os.fspath(path))
    columns = None
    step = None
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if not s.startswith("#"):
                break
            m = re.search(r"time\s+step\s*#?\s*(\d+)", s, re.IGNORECASE)
            if m:
                step = int(m.group(1))
            body = s.lstrip("#").strip()
            tokens = body.replace(",", " ").split()
            if "Psi_N" in tokens:
                columns = tokens
    if columns is None:
        raise ValueError("%s: no comment header containing Psi_N" % path)
    if step is None:
        m = re.search(r"_s(\d+)(?=\.[^.]*$|$)", os.path.basename(path))
        if m:
            step = int(m.group(1))
    if step is None:
        raise ValueError("%s: cannot find the time step in header or filename" % path)
    if "ne" not in columns and "Te" not in columns:
        raise ValueError("%s: header has neither ne nor Te" % path)

    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.size == 0:
        raise ValueError("%s: empty postproc table" % path)
    if data.shape[1] != len(columns):
        raise ValueError("%s: %d columns of data but header lists %d"
                         % (path, data.shape[1], len(columns)))
    if not np.all(np.isfinite(data)):
        raise ValueError("%s: non-finite values in postproc table" % path)

    psi = data[:, columns.index("Psi_N")]
    order = np.argsort(psi, kind="stable")
    psi = psi[order]
    data = data[order]
    if np.any(np.diff(psi) <= 0.0):
        raise ValueError("%s: duplicate Psi_N values in postproc table" % path)
    series = {name: data[:, k].copy() for k, name in enumerate(columns)}
    return {
        "path": path,
        "step": int(step),
        "columns": list(columns),
        "psi_N": psi.copy(),
        "series": series,
    }


def expand_frame_paths(patterns):
    """Expand globs and explicit paths, preserving a deterministic order."""
    if isinstance(patterns, (str, os.PathLike)):
        patterns = [patterns]
    found = []
    seen = set()
    for pattern in patterns or []:
        pattern = os.fspath(pattern)
        matches = glob.glob(pattern)
        if not matches and os.path.isfile(pattern):
            matches = [pattern]
        if not matches:
            raise FileNotFoundError("no postproc frame matches %r" % pattern)
        for path in sorted(matches):
            ap = os.path.abspath(path)
            if ap not in seen:
                seen.add(ap)
                found.append(ap)
    if not found:
        raise FileNotFoundError("no postproc frames supplied")
    return found


def parse_band_edges(value):
    """Turn ``'0.90,0.98,1.02'`` or a sequence into three increasing edges."""
    if isinstance(value, str):
        edges = tuple(float(v) for v in value.split(",") if v.strip())
    else:
        edges = tuple(float(v) for v in value)
    if len(edges) != 3 or not all(np.isfinite(edges)):
        raise ValueError("--band-edges needs three finite values: e0,e1,e2")
    if not (0.0 < edges[0] < edges[1] < edges[2]):
        raise ValueError("--band-edges must satisfy 0 < e0 < e1 < e2")
    return edges


def band_masks(psi, edges=DEFAULT_BAND_EDGES):
    """Boolean masks for the four disjoint reporting bands."""
    psi = np.asarray(psi, dtype=float)
    e0, e1, e2 = edges
    return {
        "core": psi < e0,
        "pedestal": (psi >= e0) & (psi < e1),
        "separatrix": (psi >= e1) & (psi <= e2),
        "sol": psi > e2,
    }


def band_stats(relative_deviation):
    """Unweighted signed-median / MAE / max statistics for one band."""
    rel = np.asarray(relative_deviation, dtype=float)
    if rel.size == 0:
        return {"n": 0, "signed_median_rel": None, "mae_rel": None,
                "max_abs_rel": None, "p90_abs_rel": None}
    a = np.abs(rel)
    return {
        "n": int(rel.size),
        "signed_median_rel": float(np.median(rel)),
        "mae_rel": float(np.mean(a)),
        "max_abs_rel": float(np.max(a)),
        "p90_abs_rel": float(np.percentile(a, 90.0)),
    }


def load_targets(rho_target, temp_target, central_density=0.96067):
    """Read target files and convert them to postproc units (m^-3, eV)."""
    psi_rho, rho = read_profile(rho_target)
    psi_T, T_code = read_profile(temp_target)
    if np.any(rho <= 0.0) or np.any(T_code <= 0.0):
        raise ValueError("target profiles must be strictly positive")
    n_norm = const.n_norm(float(central_density))
    unit_eV = const.t_norm_eV_per_unit_electron(float(central_density))
    return {
        "central_density": float(central_density),
        "n_norm_m3": float(n_norm),
        "electron_eV_per_code_unit": float(unit_eV),
        "density": {"psi_N": psi_rho, "value": rho * n_norm,
                    "path": os.path.abspath(rho_target), "unit": "m^-3"},
        "temperature": {"psi_N": psi_T, "value": T_code * unit_eV,
                        "path": os.path.abspath(temp_target), "unit": "eV"},
    }


def _deviation_against_target(frame_psi, frame_value, target_psi, target_value):
    """Signed relative deviation at the frame nodes; never extrapolates.

    Nodes outside the target file's psi_N range are returned as NaN and
    excluded from all band statistics (the caller records their count).  A
    frame with no overlap at all is an error.
    """
    target_psi = np.asarray(target_psi, dtype=float)
    target_value = np.asarray(target_value, dtype=float)
    tol = 1e-9 * max(1.0, float(np.max(np.abs(target_psi))))
    inside = (frame_psi >= target_psi[0] - tol) & (frame_psi <= target_psi[-1] + tol)
    if not np.any(inside):
        raise ValueError(
            "postproc Psi_N range [%.6g, %.6g] does not overlap target range "
            "[%.6g, %.6g]" % (float(np.min(frame_psi)), float(np.max(frame_psi)),
                               float(target_psi[0]), float(target_psi[-1])))
    tv = np.interp(frame_psi[inside], target_psi, target_value)
    if np.any(tv <= 0.0):
        raise ValueError("interpolated target profile is non-positive")
    rel = np.full(frame_psi.shape, np.nan, dtype=float)
    rel[inside] = (np.asarray(frame_value, dtype=float)[inside] - tv) / tv
    return rel, inside


def _rates(rows):
    """Attach per-100-step increments and MAE decay ratios to band rows."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["variable"], row["band"]), []).append(row)
    increments = []
    for key in sorted(grouped):
        seq = sorted(grouped[key], key=lambda r: r["step"])
        prev_row = None
        prev_mae_rate = None
        prev_signed_rate = None
        for row in seq:
            if prev_row is not None:
                dt = row["step"] - prev_row["step"]
                if dt <= 0:
                    raise ValueError("profile frames must have increasing steps")
                # A band can be empty at a given step (n == 0): its metrics are
                # None.  There is then no increment to report.  Do not carry a
                # stale rate across the gap into the decay ratio either.
                valid = (prev_row.get("n", 0) > 0 and row.get("n", 0) > 0 and
                         prev_row.get("signed_median_rel") is not None and
                         row.get("signed_median_rel") is not None and
                         prev_row.get("mae_rel") is not None and
                         row.get("mae_rel") is not None)
                inc = {
                    "variable": row["variable"], "band": row["band"],
                    "step_from": prev_row["step"], "step_to": row["step"],
                    "dt_steps": int(dt),
                    "delta_signed_median_rel": None,
                    "delta_mae_rel": None,
                    "signed_rate_per_100steps": None,
                    "mae_rate_per_100steps": None,
                    "decay_ratio_mae": None,
                    "decay_ratio_signed": None,
                }
                if valid:
                    delta_signed = (row["signed_median_rel"]
                                    - prev_row["signed_median_rel"])
                    delta_mae = row["mae_rel"] - prev_row["mae_rel"]
                    inc["delta_signed_median_rel"] = delta_signed
                    inc["delta_mae_rel"] = delta_mae
                    inc["signed_rate_per_100steps"] = delta_signed * 100.0 / dt
                    inc["mae_rate_per_100steps"] = delta_mae * 100.0 / dt
                    if prev_mae_rate not in (None, 0.0):
                        inc["decay_ratio_mae"] = (
                            abs(inc["mae_rate_per_100steps"]) / abs(prev_mae_rate))
                    if prev_signed_rate not in (None, 0.0):
                        inc["decay_ratio_signed"] = (
                            abs(inc["signed_rate_per_100steps"]) / abs(prev_signed_rate))
                    prev_mae_rate = inc["mae_rate_per_100steps"]
                    prev_signed_rate = inc["signed_rate_per_100steps"]
                else:
                    prev_mae_rate = None
                    prev_signed_rate = None
                increments.append(inc)
            prev_row = row
    return increments


def analyze_side(side, patterns, targets, band_edges=DEFAULT_BAND_EDGES):
    """Analyse one midplane branch only; ``side`` is 'outer' or 'inner'."""
    if side not in ("outer", "inner"):
        raise ValueError("side must be 'outer' or 'inner'")
    paths = expand_frame_paths(patterns)
    tables = [read_exprs_table(p) for p in paths]
    tables.sort(key=lambda t: t["step"])
    steps = [t["step"] for t in tables]
    if len(set(steps)) != len(steps):
        raise ValueError("%s branch has duplicate time steps: %r" % (side, steps))

    rows = []
    frames_meta = []
    for table in tables:
        psi = table["psi_N"]
        masks = band_masks(psi, band_edges)
        excluded = {}
        for variable in VARIABLE_ORDER:
            if variable not in table["series"]:
                continue
            if variable == "ne":
                target = targets["density"]
            else:
                target = targets["temperature"]
            rel, inside = _deviation_against_target(
                psi, table["series"][variable],
                target["psi_N"], target["value"])
            excluded[variable] = int((~inside).sum())
            for band in BAND_ORDER:
                stats = band_stats(rel[masks[band] & inside])
                row = {
                    "variable": variable, "band": band,
                    "step": table["step"],
                }
                row.update(stats)
                rows.append(row)
        frames_meta.append({
            "step": table["step"],
            "path": table["path"],
            "excluded_outside_target": excluded,
        })
    increments = _rates(rows)
    return {
        "side": side,
        "frames": frames_meta,
        "rows": rows,
        "increments": increments,
    }


def diagnose(rho_target, temp_target, outer_patterns=None, inner_patterns=None,
             central_density=0.96067, band_edges=DEFAULT_BAND_EDGES):
    """Return the full, strictly two-sided profile deviation report."""
    if not outer_patterns and not inner_patterns:
        raise ValueError("provide at least one of outer_patterns / inner_patterns")
    edges = parse_band_edges(band_edges)
    targets = load_targets(rho_target, temp_target, central_density)
    sides = {}
    if outer_patterns:
        sides["outer"] = analyze_side("outer", outer_patterns, targets, edges)
    if inner_patterns:
        sides["inner"] = analyze_side("inner", inner_patterns, targets, edges)
    return {
        "targets": {
            "density_file": targets["density"]["path"],
            "temperature_file": targets["temperature"]["path"],
            "central_density": targets["central_density"],
            "n_norm_m3": targets["n_norm_m3"],
            "electron_eV_per_code_unit": targets["electron_eV_per_code_unit"],
        },
        "band_edges_psi_N": list(edges),
        "sides": sides,
    }


def _fmt(value, fmt="%.2f", missing="-"):  # pragma: no cover - formatting helper
    return missing if value is None else fmt % value


def format_report(report):
    """Human-readable tables; outer and inner never share a row."""
    lines = []
    for side in ("outer", "inner"):
        part = report["sides"].get(side)
        if part is None:
            continue
        label = "LFS" if side == "outer" else "HFS"
        lines.append("")
        lines.append("== %s (%s) ==" % (side, label))
        lines.append("  step variable band         n   bias_med%    MAE%    max%  "
                     "d(bias)/100  d(MAE)/100  decay(MAE)")
        inc = {(x["variable"], x["band"], x["step_to"]): x
               for x in part["increments"]}
        for row in part["rows"]:
            x = inc.get((row["variable"], row["band"], row["step"]))
            lines.append(
                "  %4d %-8s %-10s %4d %11s %7s %7s %12s %11s %11s"
                % (row["step"], row["variable"], row["band"], row["n"],
                   _fmt(None if row["signed_median_rel"] is None
                         else 100.0 * row["signed_median_rel"], "%10.3f"),
                   _fmt(None if row["mae_rel"] is None
                         else 100.0 * row["mae_rel"], "%6.3f"),
                   _fmt(None if row["max_abs_rel"] is None
                         else 100.0 * row["max_abs_rel"], "%6.3f"),
                   _fmt(None if x is None or
                        x["signed_rate_per_100steps"] is None else
                        100.0 * x["signed_rate_per_100steps"], "%11.3f"),
                   _fmt(None if x is None or
                        x["mae_rate_per_100steps"] is None else
                        100.0 * x["mae_rate_per_100steps"], "%10.3f"),
                   _fmt(None if x is None else x["decay_ratio_mae"], "%10.3f")))
    return "\n".join(lines)


def write_csv(path, report):
    """Flat CSV, one row per side/variable/band/frame."""
    fields = ["side", "variable", "band", "step", "n", "signed_median_rel",
              "mae_rel", "max_abs_rel", "p90_abs_rel", "step_from", "dt_steps",
              "signed_rate_per_100steps", "mae_rate_per_100steps",
              "decay_ratio_mae", "decay_ratio_signed"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for side in ("outer", "inner"):
            part = report["sides"].get(side)
            if part is None:
                continue
            inc = {(x["variable"], x["band"], x["step_to"]): x
                   for x in part["increments"]}
            for row in part["rows"]:
                x = inc.get((row["variable"], row["band"], row["step"]), {})
                out = {"side": side}
                out.update(row)
                out.pop("quantity", None)
                out["step_from"] = x.get("step_from", "")
                out["dt_steps"] = x.get("dt_steps", "")
                out["signed_rate_per_100steps"] = x.get(
                    "signed_rate_per_100steps", "")
                out["mae_rate_per_100steps"] = x.get(
                    "mae_rate_per_100steps", "")
                out["decay_ratio_mae"] = x.get("decay_ratio_mae", "")
                out["decay_ratio_signed"] = x.get("decay_ratio_signed", "")
                w.writerow({k: ("" if out.get(k) is None else out.get(k))
                            for k in fields})
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m gsforge.profile_deviation",
        description="Compare outer/inner midplane postproc frames with the true "
                    "target files and report per-band, per-100-step decay.")
    ap.add_argument("--rho-target", "--rho", dest="rho_target", required=True,
                    help="true target jorek_density (JOREK code units)")
    ap.add_argument("--temp-target", "--temp", dest="temp_target", required=True,
                    help="true target jorek_temperature (total T, code units)")
    ap.add_argument("--outer", nargs="+", default=None,
                    help="outer/LFS postproc exprs file(s) or glob(s)")
    ap.add_argument("--inner", nargs="+", default=None,
                    help="inner/HFS postproc exprs file(s) or glob(s)")
    ap.add_argument("--central-density", type=float, default=0.96067,
                    help="JOREK central_density [1e20 m^-3] (default 0.96067)")
    ap.add_argument("--band-edges", default="0.90,0.98,1.02",
                    help="comma-separated core/pedestal/separatrix/SOL cut points")
    ap.add_argument("--json-out", default="", help="write the full report JSON")
    ap.add_argument("--csv-out", default="", help="write a flat CSV")
    args = ap.parse_args(argv)
    if not args.outer and not args.inner:
        ap.error("at least one of --outer / --inner is required")
    report = diagnose(args.rho_target, args.temp_target, args.outer, args.inner,
                      args.central_density, args.band_edges)
    print(format_report(report))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2, sort_keys=True, allow_nan=False)
        print("\nwrote %s" % args.json_out)
    if args.csv_out:
        write_csv(args.csv_out, report)
        print("wrote %s" % args.csv_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
