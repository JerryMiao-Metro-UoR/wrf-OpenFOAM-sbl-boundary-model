"""Post-calibration hourly momentum budgets with freshly fitted coefficients.

``run(settings, package_root)`` uses both calibration metadata JSON files.  It
reinitialises every one-hour replay from WRF, exactly like the fitted protocol.
All five slices are diagnosed irrespective of calibration eligibility.  CSVs
contain actual-step mean budgets, endpoint checks and final model profiles;
there are no per-minute budgets, binary replay dumps or archived fit defaults.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


FIELDS = ("c1_shear", "c2_buoyancy", "c3_tke_transport", "c4_destruction",
          "c_epsilon_transport")
FORCING_METHOD = "wrf_horizontal_pressure_gradient"


def _load(name, path):
    path = Path(path).resolve()
    existing = sys.modules.get(name)
    if existing is not None and Path(existing.__file__).resolve() == path:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def load_fitted_coefficients(settings, base):
    """Reject mixed-run, proxy-forced and incomplete calibration products."""
    reference = float(settings.get("geostrophic_reference_height_m", 400.0))
    routes = settings.get("routes", ["qnse_fit", "wrf_fit"])
    if not routes or len(routes) != len(set(routes)):
        raise ValueError("Momentum routes must be a nonempty list without duplicates.")
    mapping = {"qnse_fit": "qnse_parameters_file", "wrf_fit": "direct_parameters_file"}
    coefficients, provenance = {}, {}
    run_ids = set()
    for route in routes:
        if route not in mapping:
            raise ValueError(f"Unknown momentum route: {route}")
        path = Path(settings[mapping[route]]).resolve()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        identity = data.get("forcing_identity", {})
        height = identity.get("reference_height_agl_m", np.nan)
        if (identity.get("method") != FORCING_METHOD
                or identity.get("height_independent") is not True
                or not np.isfinite(height)
                or not np.isclose(float(height), reference, rtol=0, atol=1e-9)):
            raise ValueError(f"{path}: forcing identity does not match this pressure-gradient rerun.")
        run_id = data.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError(f"{path}: missing rerun identity.")
        if settings.get("run_id") is not None and run_id != settings["run_id"]:
            raise ValueError(f"{path}: coefficients belong to a different rerun.")
        run_ids.add(run_id)
        values = data.get("primary_final_candidate", {})
        if not isinstance(values, dict) or not all(name in values for name in FIELDS):
            raise ValueError(f"{path}: primary_final_candidate must contain the five coefficient fields.")
        vector = {name: float(values[name]) for name in FIELDS}
        if not all(np.isfinite(value) for value in vector.values()):
            raise ValueError(f"{path}: fitted coefficients must be finite.")
        coefficients[route] = replace(base.ORIGINAL_COEFFICIENTS,
                                      case_name=route, **vector)
        provenance[route] = {"parameters_file": str(path),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "run_id": run_id, "forcing_identity": identity,
                             "coefficients": asdict(coefficients[route])}
    if len(run_ids) != 1:
        raise ValueError("QNSE and direct-WRF fitted vectors must come from the same rerun.")
    return coefficients, provenance


def _state_recorder(core, config, grid):
    """Add passive means of the states/fluxes to the existing budget recorder."""
    class StateRecorder(core.MomentumRecorder):
        def __init__(self):
            super().__init__(config, grid)
            self.primary_sums = None
            self.secondary_sums = None
            self.ustar_integral = 0.0

        def wrap(self, original):
            observe = super().wrap(original)

            def observed(u, v, theta, k, epsilon, *args):
                flux = observe(u, v, theta, k, epsilon, *args)
                # compute_fluxes applies the model's turbulence boundary
                # conditions in place. These are the states used by this RHS.
                if self.calls <= self.n:
                    primary = np.stack((u, v, np.hypot(u, v), theta))
                    secondary = np.stack((k, epsilon, flux["Km"], flux["Kh"]))
                    if self.primary_sums is None:
                        self.primary_sums = np.zeros_like(primary)
                        self.secondary_sums = np.zeros_like(secondary)
                    self.primary_sums += self.dt * primary
                    self.secondary_sums += self.dt * secondary
                    self.ustar_integral += self.dt * float(flux["ustar"])
                return flux

            return observed

    return StateRecorder()


def _observed_replay(core, base, real, config, coefficients, inputs, rc):
    recorder = _state_recorder(core, config, base.build_grid(config))
    original = base.compute_fluxes
    base.compute_fluxes = recorder.wrap(original)
    try:
        output = real.run_kepsilon_real(config, coefficients, inputs, rc)
    finally:
        base.compute_fluxes = original
    return output, recorder, recorder.finish()


def _profile_frames(context, output, recorder):
    primary = pd.DataFrame({"z_m": output["z_primary"]})
    secondary = pd.DataFrame({"z_m": output["z_secondary"]})
    for frame, fields, means in (
        (primary, ("u", "v", "U", "theta"), recorder.primary_sums / recorder.duration),
        (secondary, ("k", "epsilon", "Km", "Kh"), recorder.secondary_sums / recorder.duration),
    ):
        for i, field in enumerate(fields):
            values = np.asarray(output[field])
            frame[field + "_initial"] = values[0]
            frame[field + "_final"] = values[-1]
            frame[field + "_time_mean"] = means[i]
        for key, value in context.items():
            frame[key] = value
    primary["prescribed_surface_boundary"] = np.arange(len(primary)) == 0
    secondary["boundary_level"] = ((np.arange(len(secondary)) == 0)
                                   | (np.arange(len(secondary)) == len(secondary)-1))
    return primary, secondary


def _band_rows(core, context, recorder, budget, output):
    rows = core.band_statistics(recorder, budget)
    zp = np.asarray(output["z_primary"])
    zs = np.asarray(output["z_secondary"])
    pmean = recorder.primary_sums / recorder.duration
    smean = recorder.secondary_sums / recorder.duration
    for row in rows:
        lo, hi = row["requested_lower_m"], row["requested_upper_m"]
        pmask = (zp >= lo) & (zp <= hi) & (np.arange(len(zp)) > 0)
        smask = ((zs >= lo) & (zs <= hi) & (np.arange(len(zs)) > 0)
                 & (np.arange(len(zs)) < len(zs)-1))
        for i, field in enumerate(("u", "v", "U", "theta")):
            row[field + "_space_time_mean"] = float(np.mean(pmean[i, pmask]))
        for i, field in enumerate(("k", "epsilon", "Km", "Kh")):
            row[field + "_space_time_mean"] = (float(np.mean(smean[i, smask]))
                                                if smask.any() else np.nan)
            row[field + "_final_space_mean"] = (float(np.mean(output[field][-1, smask]))
                                                 if smask.any() else np.nan)
        row["secondary_levels_excluding_boundary"] = int(smask.sum())
        row["ustar_time_mean_m_s"] = recorder.ustar_integral / recorder.duration
        row["ustar_final_m_s"] = float(output["ustar"][-1])
    return [{**context, **row} for row in rows]


def run(settings, package_root):
    """Produce S1–S5 budgets for each requested date/hour and fresh fitted route.

    Required settings: cases=[{date, wrf, hours}], era5_mnth, era5_moda,
    qnse_parameters_file, direct_parameters_file, output_directory. Optional:
    run_id, routes, segments, geostrophic_reference_height_m, preflight_done.
    Paths should already be resolved by the package entry point. Dates/hours
    default to each supplied case's 17–22 UTC window (five one-hour replays).
    Returns the artifact directory and the generated figure paths.
    """
    settings = dict(settings)
    settings["cases"] = [{**case, "hours": case.get("hours", list(range(17, 22)))}
                         for case in settings["cases"]]
    settings.setdefault("segments", [1, 2, 3, 4, 5])
    settings.setdefault("routes", ["qnse_fit", "wrf_fit"])
    settings.setdefault("geostrophic_reference_height_m", 400.0)
    if (not settings["segments"] or len(settings["segments"]) != len(set(settings["segments"]))
            or not set(settings["segments"]).issubset(range(1, 6))):
        raise ValueError("Momentum segments must be unique integers selected from 1–5.")
    modules = Path(package_root).resolve() / "modules"
    core = _load("momentum_core", modules / "momentum_core.py")
    base, real = core.load_models(modules)
    plot = _load("plot_momentum_budget", modules / "plot_momentum_budget.py")
    coefficients, provenance = load_fitted_coefficients(settings, base)
    root = Path(settings["output_directory"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not settings.get("preflight_done", False):
        reports = core.validate_wrf_inputs(settings, real)
        (root / "input_checks.json").write_text(
            json.dumps(reports, indent=2, default=_json_default), encoding="utf-8")
    real.install_real_case_surface_layer()
    edges = np.linspace(47.2, 51.7, 6)
    tables = {key: [] for key in ("budget_profiles", "mean_state_profiles",
              "turbulence_profiles", "band_summary", "shear_budget",
              "pressure_forcing", "pressure_forcing_cells")}
    figures, checks = [], []
    for job in settings["cases"]:
        for hour in job["hours"]:
            start = datetime.strptime(job["date"], "%Y-%m-%d") + timedelta(hours=hour)
            end = start + timedelta(hours=1)
            plot_cases = {route: [] for route in coefficients}
            for segment in settings["segments"]:
                rc = replace(real.REAL_CASE,
                    wrf_file=str(Path(job["wrf"]).resolve()),
                    era5_mnth_roughness_file=str(Path(settings["era5_mnth"]).resolve()),
                    era5_moda_roughness_file=str(Path(settings["era5_moda"]).resolve()),
                    start_utc=str(start), end_utc=str(end), target_lat_deg=20.0,
                    lon_min_deg=float(edges[segment-1]) + (1e-7 if segment > 1 else 0.0),
                    lon_max_deg=float(edges[segment]), lat_half_width_cells=1,
                    large_scale_wind_reference_height_m=float(settings["geostrophic_reference_height_m"]),
                    save_interval_s=60.0, show_figures=False)
                config, inputs = real.prepare_real_case(rc)
                times = pd.to_datetime(inputs.forcing_time_utc, utc=True)
                if (times[0] != pd.Timestamp(start, tz="UTC")
                        or times[-1] != pd.Timestamp(end, tz="UTC")
                        or not np.isclose(config.total_time_s, 3600.0)):
                    raise ValueError("Momentum replay requires exact one-hour WRF endpoint coverage.")
                common = {"date_utc": job["date"], "hour_start": hour,
                          "segment_id": segment, "forcing_source": "pressure_gradient"}
                for record in inputs.metadata["geostrophic_pressure_gradient_records"]:
                    tables["pressure_forcing"].append(
                        {**common, **{key: value for key, value in record.items() if key != "cells"}})
                    for cell in record["cells"]:
                        tables["pressure_forcing_cells"].append(
                            {**common, "time_utc": record["time_utc"],
                             "time_s": record["time_s"], **cell})
                for route, coeff in coefficients.items():
                    print(f"[momentum] {job['date']} {hour:02d}–{hour+1:02d} UTC S{segment} {route}", flush=True)
                    output, recorder, budget = _observed_replay(
                        core, base, real, config, coeff, inputs, rc)
                    context = {**common, "route": route}
                    profile = pd.DataFrame(budget).assign(**context)
                    tables["budget_profiles"].append(profile)
                    primary, secondary = _profile_frames(context, output, recorder)
                    tables["mean_state_profiles"].append(primary)
                    tables["turbulence_profiles"].append(secondary)
                    tables["band_summary"].extend(_band_rows(core, context, recorder, budget, output))
                    tables["shear_budget"].append(recorder.shear_frame().assign(**context))
                    checks.append({**context, "integration_steps": recorder.n,
                                   "diagnostic_flux_calls": recorder.calls,
                                   "max_step_closure_residual_m_s2": recorder.step_residual_max,
                                   "selected_cell_count": inputs.selected_cell_count})
                    plot_cases[route].append({**context, **budget})
            for route, cases in plot_cases.items():
                stem = root / "figures" / f"momentum_{job['date']}_{hour:02d}_{hour+1:02d}_{route}"
                figures.extend(plot.plot_budget(cases, stem,
                    f"{job['date']} | {hour:02d}:00–{hour+1:02d}:00 UTC | {route.replace('_', ' ')} | pressure-gradient forcing"))
    for name, frames in tables.items():
        if not frames:
            continue
        frame = (pd.concat(frames, ignore_index=True) if isinstance(frames[0], pd.DataFrame)
                 else pd.DataFrame(frames))
        frame.to_csv(root / (name + ".csv"), index=False)
    metadata = {"coefficients": provenance, "run_id": next(iter(provenance.values()))["run_id"],
        "cases": settings["cases"], "segments": settings["segments"],
        "forcing_identity": next(iter(provenance.values()))["forcing_identity"],
        "coefficient_search_performed_in_this_stage": False,
        "coefficients_recalibrated_for_pressure_gradient": True,
        "coefficient_application": "each route's newly fitted primary arithmetic-mean vector is frozen for every diagnostic hour; these are post-calibration replays, not next-hour forecasts",
        "all_requested_segments_diagnosed_without_reference_quality_filter": True,
        "time_average": "actual Euler left endpoints; dt weighted; final call excluded",
        "tendency_units": "m s^-2", "source_of_tendency": "column model, not native WRF",
        "primary_boundary": "index 0 is prescribed and excluded from budget/band diagnostics",
        "secondary_boundary": "first and last levels excluded from turbulence band statistics",
        "integration_checks": checks,
        "source_sha256": {Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                           for module in (base, real, core, sys.modules["wrf_pressure_gradient"])}}
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8")
    return {"output_directory": str(root), "figures": [str(path) for path in figures],
            "integrations": len(checks)}
