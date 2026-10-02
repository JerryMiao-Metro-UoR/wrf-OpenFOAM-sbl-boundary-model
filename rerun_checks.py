"""Input checks and compact, non-computational output index."""
from __future__ import annotations
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd


def preflight(settings, package_root):
    import WRF_case_trimodel_v4 as real
    import wrf_multislice_walkforward_calibration as legacy
    from wrf_direct_targets import extract_target
    from momentum_core import validate_wrf_inputs
    output = Path(settings["result_directory"]) / "checks"
    output.mkdir(parents=True, exist_ok=True)
    reports = validate_wrf_inputs(dict(settings, segments=[1, 2, 3, 4, 5]), real)
    for job in settings["cases"]:
        with real.xr.open_dataset(job["wrf"], decode_times=False, mask_and_scale=True) as ds:
            missing = [name for name in ("LANDMASK", "HFX") if name not in ds]
            if "UST" not in ds and "USTM" not in ds:
                missing.append("UST (or USTM)")
            if missing:
                raise ValueError(f"{job['wrf']}: fields needed by the full experiment are missing: {missing}")
    (output / "wrf_layout.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    real.REAL_CASE = replace(real.REAL_CASE,
        era5_mnth_roughness_file=settings["era5_mnth"],
        era5_moda_roughness_file=settings["era5_moda"])
    rows, forcing, cells = [], [], []
    seen = set()
    for job in settings["cases"]:
        real.REAL_CASE = replace(real.REAL_CASE, wrf_file=job["wrf"])
        cfg = replace(legacy.WF, **settings["walk_forward"], date_utc=job["date"],
                      output_directory=str(output))
        for hour, end in legacy.hour_windows(cfg):
            for segment, west, east in legacy.longitude_segments(cfg):
                rc = replace(real.REAL_CASE,
                    start_utc=legacy.utc_string(cfg, hour), end_utc=legacy.utc_string(cfg, end),
                    target_lat_deg=cfg.target_lat_deg, lon_min_deg=west, lon_max_deg=east,
                    lat_half_width_cells=cfg.lat_half_width_cells,
                    save_interval_s=cfg.search_save_interval_s, show_figures=False)
                model, data = real.prepare_real_case(rc)
                if data.metadata.get("large_scale_forcing_source") != "pressure_gradient":
                    raise ValueError("Non-pressure forcing reached the full-rerun pipeline.")
                for key in ("initial_u", "initial_v", "initial_theta", "initial_k",
                            "initial_epsilon", "surface_theta_k", "ug_proxy_m_s", "vg_proxy_m_s", "z0_m"):
                    if not np.all(np.isfinite(getattr(data, key))):
                        raise ValueError(f"{job['date']} S{segment} {hour}: non-finite {key}")
                stable, reason = legacy.wrf_stability_gate(data, cfg)
                target_valid, target_reason, target_levels = False, "", 0
                try:
                    target = extract_target(SimpleNamespace(rc=rc, config=model))
                    target_valid, target_levels = True, len(target.native_z)
                except (ValueError, KeyError, RuntimeError) as exc:
                    target_reason = str(exc)
                rows.append(dict(date=job["date"], hour_start=hour, segment_id=segment,
                    cell_count=data.selected_cell_count, stable_gate=stable, gate_reason=reason,
                    direct_target_valid=target_valid, direct_target_reason=target_reason,
                    direct_scored_native_levels=target_levels,
                    f_cor_s_1=model.f_cor, theta_ref_K=model.theta_ref,
                    theta_initial_min_K=float(np.min(data.initial_theta)),
                    theta_initial_max_K=float(np.max(data.initial_theta))))
                for time, record in zip(data.forcing_time_utc,
                                       data.metadata["geostrophic_pressure_gradient_records"]):
                    key = (job["date"], segment, str(time))
                    if key in seen:
                        continue
                    seen.add(key)
                    flat = {k: v for k, v in record.items() if not isinstance(v, (list, dict))}
                    forcing.append({"date": job["date"], "segment_id": segment, "time_utc": str(time), **flat})
                    for cell in record.get("cell_records", record.get("cells", [])):
                        cells.append(dict(date=job["date"], segment_id=segment, time_utc=str(time), **cell))
                print(f"Prepared {job['date']} {hour:02d}-{end:02d} S{segment}: PG valid, gate={stable}, WRF target={target_valid}", flush=True)
    if len(rows) != 50:
        raise ValueError(f"Expected all 50 one-hour slice inputs, got {len(rows)}.")
    case_table = pd.DataFrame(rows)
    case_table.to_csv(output / "input_cases.csv", index=False)
    for (date, hour), group in case_table.groupby(["date", "hour_start"]):
        count = int((group.stable_gate & group.direct_target_valid).sum())
        if count < settings["walk_forward"]["min_valid_segments"]:
            raise ValueError(f"{date} {hour}: only {count} valid direct-WRF targets; see checks/input_cases.csv")
    pd.DataFrame(forcing).to_csv(output / "pressure_geostrophic_forcing.csv", index=False)
    if cells:
        pd.DataFrame(cells).to_csv(output / "pressure_gradient_cells.csv", index=False)
    (output / "preflight_summary.json").write_text(json.dumps({
        "completed": True, "input_cases": len(rows), "forcing_records": len(forcing),
        "pressure_cell_records": len(cells), "model_integrations": 0,
        "theta_reconstruction": "WRF T + 300 K", "missing_pressure_fallback": False,
        "reference_height_agl_m": 400.0}, indent=2), encoding="utf-8")


def collect(settings, package_root):
    root = Path(settings["result_directory"])
    records = []
    for p in sorted(root.rglob("*.png")):
        records.append({"group": p.relative_to(root).parts[0],
                        "figure": p.relative_to(root).as_posix(),
                        "pdf": p.with_suffix(".pdf").relative_to(root).as_posix() if p.with_suffix(".pdf").exists() else ""})
    if not records:
        raise RuntimeError("No figures produced.")
    pd.DataFrame(records).to_csv(root / "figure_index.csv", index=False)
    coeffs = []
    for route in ("qnse", "direct"):
        data = json.loads((root / route / "day1/frozen_parameters.json").read_text())
        if data.get("run_id") != settings["run_id"]:
            raise ValueError(f"{route}: coefficients do not belong to this run")
        coeffs.append(dict(route=route, **data["primary_final_candidate"]))
    pd.DataFrame(coeffs).to_csv(root / "new_frozen_coefficients.csv", index=False)
    # These are existing results, merely indexed together; no score or model is recomputed.
    scores = []
    for route, day, filename in (("direct", "day1", "frozen_first_file_segment_scores.csv"),
                                 ("direct", "day2", "external_validation_segment_scores.csv")):
        path = root / route / day / filename
        frame = pd.read_csv(path)
        frame["date"] = settings["cases"][int(day[-1])-1]["date"]
        scores.append(frame)
    pd.concat(scores, ignore_index=True).to_csv(root / "wrf_target_slice_scores.csv", index=False)
    print(f"Indexed {len(records)} figures. Frozen coefficients and per-slice WRF scores collected.")
