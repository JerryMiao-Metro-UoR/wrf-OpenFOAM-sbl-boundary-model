"""Direct-WRF calibration and frozen evaluation; QNSE is never a score target.

The existing local pattern search and physical integrators are reused. This
module owns preparation, the replacement evaluator, temporal roles and export.
Run run_all.py in either experiment package, not a preserved helper module.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import somrath_cuxart_three_model_full_time_comparison as base
import WRF_case_trimodel_v4 as real
import wrf_multislice_walkforward_calibration as legacy
from wrf_direct_targets import SCORE_SPEC, SCORE_VERSION, extract_target, score_candidate

BAD_CANDIDATE_SCORE = 1.0e6
MODEL_FILES = (
    "somrath_cuxart_three_model_full_time_comparison.py",
    "WRF_case_trimodel_v4.py",
    "wrf_pressure_gradient.py",
    "wrf_multislice_walkforward_calibration.py",
    "wrf_direct_targets.py",
    "wrf_direct_runtime.py",
    "wrf_direct_plots.py",
)
def forcing_identity() -> dict[str, Any]:
    """Identity of the one forcing shared by calibration, evaluation and plots."""
    return {
        "method": "wrf_horizontal_pressure_gradient",
        "reference_height_agl_m": float(real.REAL_CASE.large_scale_wind_reference_height_m),
        "height_independent": True,
        "time_varying": bool(real.REAL_CASE.time_varying_large_scale_wind),
        "pressure_interpolation": "linear log(P+PB) at a common MSL height in each stencil",
        "spatial_reduction": "mean pressure acceleration divided by segment Coriolis parameter",
    }


def load_qnse_coefficients(settings: dict, root: Path) -> tuple[Any, dict]:
    """Require this rerun's QNSE fit; a legacy proxy fit is never a baseline."""
    if not settings.get("qnse_parameters_file"):
        raise ValueError("qnse_parameters_file must name the NEW pressure-gradient QNSE calibration export.")
    path = local_path(settings["qnse_parameters_file"], root)
    if not path.is_file():
        raise FileNotFoundError(f"Run the pressure-gradient QNSE calibration first: {path}")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not settings.get("run_id") or metadata.get("run_id") != settings["run_id"]:
        raise ValueError("QNSE calibration export belongs to a different rerun (run_id mismatch).")
    identity = metadata.get("forcing_identity", {})
    expected = forcing_identity()
    for key in ("method", "reference_height_agl_m", "height_independent"):
        if identity.get(key) != expected[key]:
            raise ValueError(f"QNSE calibration forcing mismatch for {key}: {identity.get(key)!r}")
    hashes = metadata.get("source_hashes", {})
    current = file_hashes()
    for name in ("somrath_cuxart_three_model_full_time_comparison.py",
                 "WRF_case_trimodel_v4.py", "wrf_pressure_gradient.py"):
        if hashes.get(name) != current[name]:
            raise ValueError(f"QNSE baseline source does not match this rerun: {name}")
    raw = metadata.get("primary_final_candidate")
    if not isinstance(raw, dict):
        raise ValueError("QNSE export lacks primary_final_candidate.")
    coefficients = base.EpsilonCoefficients(**raw)
    if not all(math.isfinite(float(v)) for k, v in asdict(coefficients).items() if k != "case_name"):
        raise ValueError("QNSE coefficient vector contains non-finite values.")
    provenance = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "coefficients": asdict(coefficients), "forcing_identity": identity}
    return coefficients, provenance


def json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    default=json_value, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=json_value, allow_nan=False)


def file_hashes() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest()
            for name in MODEL_FILES}


def local_path(value: str, root: Path) -> Path:
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def output_directory(settings: dict[str, Any], root: Path) -> Path:
    output = local_path(settings.get("output_directory", "outputs"), root)
    # The pipeline allocates a unique run root. Reusing this declared stage
    # path is required when resuming a failed stage and for frozen-file handoff.
    output.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output}", flush=True)
    return output


def configure_inputs(settings: dict[str, Any], root: Path, require_files: bool) -> None:
    names = ("wrf_file", "era5_mnth_roughness_file", "era5_moda_roughness_file")
    resolved = {}
    for name in names:
        if not settings.get(name):
            raise ValueError(f"experiment_config.json requires {name}")
        path = local_path(settings[name], root)
        if require_files and not path.is_file():
            raise FileNotFoundError(f"Input missing: {path}. Edit experiment_config.json or copy the file here.")
        resolved[name] = str(path)
    reference_height = float(settings.get("geostrophic_reference_height_agl_m", 400.0))
    if not math.isfinite(reference_height) or reference_height <= 0:
        raise ValueError("geostrophic_reference_height_agl_m must be finite and positive.")
    real.REAL_CASE = replace(real.REAL_CASE, **resolved, show_figures=False,
                            large_scale_wind_reference_height_m=reference_height)
    if float(real._t00_value(None)) != 300.0:
        raise RuntimeError("The WRF adapter must reconstruct theta as T + 300 K.")
    real.install_real_case_surface_layer()


def make_config(raw: dict[str, Any], output: Path, quick: bool = False) -> legacy.WalkForwardConfig:
    allowed = {f.name for f in fields(legacy.WalkForwardConfig)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown walk_forward settings: {sorted(unknown)}")
    values = dict(raw)
    for name in ("c1_bounds", "c2_bounds", "c3_bounds", "c4_bounds", "ceps_bounds"):
        if name in values:
            values[name] = tuple(values[name])
    values["output_directory"] = str(output)
    # These legacy fields are stored for compatibility only. Direct-WRF scoring
    # has four endpoint errors and no process group or trailing-time average.
    values.update(output_group_fraction=1.0, process_group_fraction=0.0,
                  score_tail_minutes=0.0, search_save_interval_s=300.0)
    cfg = replace(legacy.WF, **values)
    if quick:
        cfg = replace(cfg, search_levels=1, max_coordinate_sweeps_per_level=1)
    if not (0 <= cfg.first_hour_utc < cfg.final_hour_utc <= 23):
        raise ValueError("Require 0 <= first_hour_utc < final_hour_utc <= 23.")
    if cfg.final_hour_utc - cfg.first_hour_utc < 2:
        raise ValueError("At least one training hour and one following evaluation hour are required.")
    if not cfg.require_wrf_stable:
        raise ValueError("This SBL experiment retains the WRF meteorological stability gate.")
    if cfg.n_longitude_segments < cfg.min_valid_segments or cfg.min_valid_segments < 1:
        raise ValueError("Invalid segment-count settings.")
    if cfg.lon_min_deg >= cfg.lon_max_deg or cfg.spatial_std_penalty < 0:
        raise ValueError("Invalid longitude range or spatial penalty.")
    for name, limits in legacy.coefficient_bounds(cfg).items():
        if len(limits) != 2 or not all(math.isfinite(float(x)) for x in limits) or limits[0] > limits[1]:
            raise ValueError(f"Invalid bounds for {name}: {limits}")
    if cfg.search_levels < 1 or cfg.max_coordinate_sweeps_per_level < 1:
        raise ValueError("Search levels and coordinate sweeps must be positive.")
    return cfg


def case_key(case: legacy.PreparedHourSegment) -> tuple[int, int]:
    return case.hour_start, case.segment_id


def prepare_targets(cfg: legacy.WalkForwardConfig, output: Path) -> tuple[dict, dict]:
    prepared = legacy.prepare_all_cases(cfg)
    expected_keys = {(hour, sid) for hour, _ in legacy.hour_windows(cfg)
                     for sid, _, _ in legacy.longitude_segments(cfg)}
    missing_keys = expected_keys - set(prepared)
    if missing_keys:
        raise RuntimeError(f"Full S1-S5 HX coverage requires every prepared input; missing {sorted(missing_keys)}")
    forcing_rows = []
    for (hour, sid), case in sorted(prepared.items()):
        if case.real_input.metadata.get("large_scale_forcing_source") != "pressure_gradient":
            raise ValueError(f"H{hour:02d} S{sid}: input is not pressure-gradient forced.")
        for record in case.real_input.metadata["geostrophic_pressure_gradient_records"]:
            forcing_rows.append(dict(hour_start=hour, segment_id=sid,
                                **{key: value for key, value in record.items() if key != "cells"}))
    pd.DataFrame(forcing_rows).to_csv(output / "pressure_gradient_forcing.csv", index=False)
    legacy.save_segment_definition(prepared, output / "wrf_input_qc.csv")
    targets, rows, profile_rows, surface_rows, target_records = {}, [], [], [], []
    segments = legacy.longitude_segments(cfg)
    for hour, _ in legacy.hour_windows(cfg):
        for sid, lon_min, lon_max in segments:
            key = (hour, sid)
            case = prepared.get(key)
            row = dict(hour_start=hour, hour_end=hour + 1, segment_id=sid,
                       lon_min=lon_min, lon_max=lon_max, target_valid=False,
                       included_in_objective=False, calibration_weight=0.0,
                       qnse_used_for_qc=False)
            if case is None:
                row["reason"] = "WRF/ERA5 preparation failed; see console"
            elif not case.stable_gate:
                row["reason"] = case.stable_gate_reason
            else:
                try:
                    target = extract_target(case)
                    targets[key] = target
                    case.wrf_direct_target = target
                    row.update(target_valid=True, included_in_objective=True,
                               calibration_weight=1.0, reason="WRF meteorology and target data accepted",
                               end_time_utc=target.end_time_utc,
                               native_levels_scored=len(target.native_z),
                               native_height_min_m=float(np.min(target.native_z)),
                               native_height_max_m=float(np.max(target.native_z)))
                    target_records.append(dict(hour_start=hour, segment_id=sid, **asdict(target)))
                    for z, u, theta in zip(target.native_z, target.native_U, target.native_theta):
                        profile_rows.append(dict(hour_start=hour, segment_id=sid, z_m=z,
                                                 U_m_s=u, theta_K=theta))
                    for t, us, heat, tau in zip(target.time_s, target.surface_ustar,
                                              target.surface_wtheta, target.surface_momentum_flux):
                        surface_rows.append(dict(hour_start=hour, segment_id=sid, time_s=t,
                                                 ustar_m_s=us, wtheta_K_m_s=heat,
                                                 momentum_flux_m2_s2=tau))
                except (ValueError, KeyError, RuntimeError) as exc:
                    row["reason"] = f"Invalid WRF target: {exc}"
                    print(f"[TARGET REJECTED] H{hour} S{sid}: {exc}", flush=True)
            rows.append(row)
    write_json(output / "wrf_targets.json", target_records)
    pd.DataFrame(rows).to_csv(output / "wrf_target_qc.csv", index=False)
    pd.DataFrame(profile_rows).to_csv(output / "wrf_endpoint_targets.csv", index=False)
    pd.DataFrame(surface_rows).to_csv(output / "wrf_surface_records.csv", index=False)
    for hour, _ in legacy.hour_windows(cfg):
        n = sum(h == hour for h, _ in targets)
        if n < cfg.min_valid_segments:
            raise RuntimeError(f"H{hour:02d}: only {n} valid WRF targets; need {cfg.min_valid_segments}. See wrf_target_qc.csv.")
    return prepared, targets


class DirectEvaluator:
    def __init__(self, targets: dict):
        self.targets = targets

    def __call__(self, coefficients, cases, cfg):
        rows, scores, by_segment = [], [], {}
        for case in cases:
            target = self.targets[case_key(case)]
            row = dict(hour_start=case.hour_start, hour_end=case.hour_end,
                       segment_id=case.segment_id, lon_min=case.lon_min, lon_max=case.lon_max,
                       **legacy.coeff_dict(coefficients), score_target="WRF",
                       score_version=SCORE_VERSION, calibration_weight=1.0,
                       included_in_objective=True, simulation_failed=False)
            try:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    out = real.run_kepsilon_real(case.config, coefficients, case.real_input, case.rc)
                metrics = score_candidate(out, target, case.config, cfg)
                if not math.isfinite(float(metrics["score_total"])):
                    raise ValueError("Non-finite direct-WRF score")
                row.update(metrics)
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                # Failed candidates remain in the same objective sample with a
                # large failure score. They must never disappear from averaging.
                row.update(score_total=BAD_CANDIDATE_SCORE, simulation_failed=True,
                           failure_reason=str(exc), numerical_penalty=BAD_CANDIDATE_SCORE)
            score = float(row["score_total"])
            scores.append(score)
            by_segment[case.segment_id] = score
            rows.append(row)
        if len(scores) < cfg.min_valid_segments:
            raise RuntimeError("Insufficient fixed WRF targets for candidate evaluation")
        mean, std = float(np.mean(scores)), float(np.std(scores))
        return legacy.CandidateResult(coefficients, mean + cfg.spatial_std_penalty * std,
                                      mean, std, by_segment, rows)


def cases_at(prepared: dict, targets: dict, hour: int) -> list:
    return [prepared[key] for key in sorted(targets) if key[0] == hour]


def comparison_sets(new_coeff, qnse_coeff) -> dict:
    return {"direct_wrf_fit": new_coeff,
            "qnse_fit": qnse_coeff,
            "somrath_original": base.ORIGINAL_COEFFICIENTS,
            "ideal_fit": base.COEFFICIENTS}


def summary_row(hour: int, label: str, result, role: str) -> dict:
    return dict(hour_start=hour, hour_end=hour + 1, model=label, temporal_role=role,
                robust_score=result.robust_score, mean_score=result.mean_score,
                std_score=result.std_score, segments=len(result.segment_scores),
                score_target="WRF", score_version=SCORE_VERSION)


def protocol(cfg) -> dict:
    raw = asdict(cfg)
    raw.pop("date_utc")
    raw.pop("output_directory")
    return raw


def write_score_plot(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, group in frame.groupby("model", sort=False):
        ax.plot(group.hour_start + 1, group.robust_score, marker="o", label=name.replace("_", " "))
    ax.set(xlabel="Ending hour (UTC)", ylabel="Direct WRF endpoint score (lower is better)")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def generate_hx(prepared, targets, coeff, qnse_coeff, cfg, settings, output):
    from wrf_direct_plots import make_hx_for_hour
    hours = settings.get("hx_hours", "all")
    if hours == "all":
        hours = list(range(cfg.first_hour_utc, cfg.final_hour_utc))
    reports = []
    for hour in hours:
        hour = int(hour)
        if not cfg.first_hour_utc <= hour < cfg.final_hour_utc:
            raise ValueError(f"Invalid HX hour: {hour}")
        cases = [prepared[key] for key in sorted(prepared) if key[0] == hour]
        expected_ids = set(range(1, cfg.n_longitude_segments + 1))
        missing_ids = expected_ids - {case.segment_id for case in cases}
        if missing_ids:
            raise RuntimeError(f"Cannot generate complete HX slices for H{hour}: missing {sorted(missing_ids)}")
        reports.append(make_hx_for_hour(
            cases, coeff, output / "hx", qnse_coefficients=qnse_coeff,
            include_qnse=settings.get("include_qnse_in_hx", True),
            scored_segment_ids={sid for h, sid in targets if h == hour}))
    write_json(output / "hx_report.json", reports)
    pd.DataFrame([row for report in reports for row in report["dimensional_surface_comparison"]]).to_csv(
        output / "surface_absolute_errors.csv", index=False)


def input_provenance(settings, root):
    out = {}
    for key in ("wrf_file", "era5_mnth_roughness_file", "era5_moda_roughness_file"):
        p = local_path(settings[key], root)
        st = p.stat()
        out[key] = dict(path=str(p), size_bytes=st.st_size, mtime_ns=st.st_mtime_ns)
    return out


def run_first(settings: dict, root: Path, quick: bool = False, make_plots: bool = True) -> Path:
    configure_inputs(settings, root, True)
    qnse_coeff, qnse_provenance = load_qnse_coefficients(settings, root)
    output = output_directory(settings, root)
    cfg = make_config(settings.get("walk_forward", {}), output, quick)
    prepared, targets = prepare_targets(cfg, output)
    evaluator = DirectEvaluator(targets)
    legacy.evaluate_candidate_on_cases = evaluator
    cache = legacy.EvaluationCache()
    hourly, forward_rows, forward_segments, bests = [], [], [], []
    seed = base.ORIGINAL_COEFFICIENTS
    print("TARGET: native WRF ending profiles and WRF surface diagnostics; QNSE is not used for selection.", flush=True)
    for hour in range(cfg.first_hour_utc, cfg.final_hour_utc - 1):
        print(f"\nTRAIN {hour:02d}--{hour+1:02d} UTC", flush=True)
        best = legacy.local_pattern_search(hour, cases_at(prepared, targets, hour), seed, cfg, cache)
        if any(row["simulation_failed"] for row in best.segment_rows):
            raise RuntimeError("Best candidate still fails in a retained segment; no frozen vector exported.")
        bests.append(best.coefficients)
        seed = best.coefficients
        hourly.append(dict(hour_start=hour, hour_end=hour + 1,
                           **legacy.coeff_dict(best.coefficients), train_robust_score=best.robust_score))
        for label, coeff in comparison_sets(best.coefficients, qnse_coeff).items():
            result = legacy.evaluate_cached(hour + 1, coeff, cases_at(prepared, targets, hour + 1),
                                            cfg, cache, "next_hour")
            forward_rows.append(summary_row(hour + 1, label, result, f"coefficients_fitted_on_{hour:02d}_{hour+1:02d}"))
            forward_segments.extend(dict(row, model=label, trained_on_hour=hour) for row in result.segment_rows)
        pd.DataFrame(hourly).to_csv(output / "hourly_optimal_coefficients.csv", index=False)
        pd.DataFrame(forward_rows).to_csv(output / "forward_validation_summary.csv", index=False)
        pd.DataFrame(forward_segments).to_csv(output / "forward_validation_segment_scores.csv", index=False)
        pd.DataFrame(cache.all_rows).to_csv(output / "all_candidate_segment_scores.csv", index=False)

    final = legacy.arithmetic_mean_coefficients(bests, "direct_wrf_arithmetic_mean")
    frozen = dict(schema_version=1, score_version=SCORE_VERSION, score_target="WRF",
                  score_spec=SCORE_SPEC, primary_final_candidate=asdict(final),
                  first_file_date=cfg.date_utc, protocol=protocol(cfg),
                  training_hours=list(range(cfg.first_hour_utc, cfg.final_hour_utc - 1)),
                  internal_evaluation_hour=cfg.final_hour_utc - 1,
                  coefficient_construction="Arithmetic mean of training-hour optima; no endpoint/second-file selection",
                  source_hashes=file_hashes(), forcing_identity=forcing_identity(),
                  run_id=settings.get("run_id"), qnse_baseline=qnse_provenance, quick_run=bool(quick),
                  input_provenance=input_provenance(settings, root))
    # Export before optional plots, so a plotting problem never loses calibration.
    write_json(output / "frozen_parameters.json", frozen)
    rows, segments = [], []
    for hour in range(cfg.first_hour_utc, cfg.final_hour_utc):
        role = "internal_ending_hour" if hour == cfg.final_hour_utc - 1 else "training_hours_diagnostic"
        for label, coeff in comparison_sets(final, qnse_coeff).items():
            result = legacy.evaluate_cached(hour, coeff, cases_at(prepared, targets, hour), cfg, cache, "frozen_mean_diagnostic")
            rows.append(summary_row(hour, label, result, role))
            segments.extend(dict(row, model=label, temporal_role=role) for row in result.segment_rows)
    pd.DataFrame(rows).to_csv(output / "frozen_first_file_scores.csv", index=False)
    pd.DataFrame(segments).to_csv(output / "frozen_first_file_segment_scores.csv", index=False)
    pd.DataFrame(cache.all_rows).to_csv(output / "all_candidate_segment_scores.csv", index=False)
    write_json(output / "experiment_metadata.json", dict(frozen, settings=settings,
               walk_forward_config=asdict(cfg), coefficient_search_performed=True,
               reference_qc="WRF input/target validity only; no QNSE collapse gate",
               inference_scope="Targeted sensitivity; the two datasets were already inspected"))
    if make_plots:
        write_score_plot(forward_rows, output / "forward_wrf_scores.png")
        if settings.get("make_hx", True):
            generate_hx(prepared, targets, final, qnse_coeff, cfg, settings, output)
    print(f"\nDONE. New direct-WRF coefficients: {output / 'frozen_parameters.json'}", flush=True)
    return output


def load_frozen(settings, root):
    path = local_path(settings.get("frozen_parameters_file", "frozen_parameters.json"), root)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the first-file package and copy its NEW frozen_parameters.json here. No old-coefficient fallback is allowed.")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if not settings.get("run_id") or frozen.get("run_id") != settings["run_id"]:
        raise ValueError("Frozen direct-WRF coefficients belong to a different rerun (run_id mismatch).")
    if canonical(frozen.get("forcing_identity")) != canonical(forcing_identity()):
        raise ValueError("Frozen direct-WRF forcing differs from this pressure-gradient rerun.")
    if frozen.get("score_target") != "WRF" or frozen.get("score_version") != SCORE_VERSION:
        raise ValueError("This is not a matching direct-WRF parameter export; old QNSE files cannot be used.")
    if canonical(frozen.get("score_spec")) != canonical(SCORE_SPEC):
        raise ValueError("First/second-file scoring definitions differ.")
    if frozen.get("source_hashes") != file_hashes():
        raise ValueError("The solver/scoring/search sources differ from the first-file export. Use the same delivered common modules in both packages.")
    if settings.get("date_utc", "2024-01-02") == frozen.get("first_file_date"):
        raise ValueError("Second-file date must differ from the calibration date.")
    raw = frozen["primary_final_candidate"]
    coeff = base.EpsilonCoefficients(**raw)
    if not all(math.isfinite(float(v)) for k, v in asdict(coeff).items() if k != "case_name"):
        raise ValueError("Frozen coefficient vector contains non-finite values.")
    return frozen, coeff, path


def run_second(settings: dict, root: Path, quick: bool = False, make_plots: bool = True) -> Path:
    if quick:
        raise ValueError("Second-file evaluation has no search and no quick mode.")
    configure_inputs(settings, root, True)
    frozen, coeff, parameter_path = load_frozen(settings, root)
    qnse_coeff, qnse_provenance = load_qnse_coefficients(settings, root)
    if frozen.get("qnse_baseline", {}).get("sha256") != qnse_provenance["sha256"]:
        raise ValueError("First- and second-day direct runs must compare with the same new QNSE calibration export.")
    output = output_directory(settings, root)
    raw_cfg = dict(frozen["protocol"], date_utc=settings.get("date_utc", "2024-01-02"))
    cfg = make_config(raw_cfg, output)
    prepared, targets = prepare_targets(cfg, output)
    evaluator = DirectEvaluator(targets)
    rows, segments = [], []
    print("SECOND FILE: frozen direct-WRF coefficients; coefficient search DISABLED.", flush=True)
    for hour in range(cfg.first_hour_utc, cfg.final_hour_utc):
        print(f"FROZEN EVALUATION {hour:02d}--{hour+1:02d} UTC", flush=True)
        for label, c in comparison_sets(coeff, qnse_coeff).items():
            result = evaluator(c, cases_at(prepared, targets, hour), cfg)
            rows.append(summary_row(hour, label, result, "frozen_cross_file_sensitivity"))
            segments.extend(dict(row, model=label) for row in result.segment_rows)
        pd.DataFrame(rows).to_csv(output / "external_validation_summary.csv", index=False)
        pd.DataFrame(segments).to_csv(output / "external_validation_segment_scores.csv", index=False)
    write_json(output / "experiment_metadata.json", dict(
        schema_version=1, score_target="WRF", score_version=SCORE_VERSION, score_spec=SCORE_SPEC,
        coefficient_search_performed=False, primary_final_candidate=asdict(coeff),
        frozen_parameters_file=str(parameter_path),
        frozen_parameters_sha256=hashlib.sha256(parameter_path.read_bytes()).hexdigest(),
        source_hashes=file_hashes(), forcing_identity=forcing_identity(), run_id=settings.get("run_id"),
        qnse_baseline=qnse_provenance, settings=settings, walk_forward_config=asdict(cfg),
        input_provenance=input_provenance(settings, root),
        reference_qc="WRF validity only; no QNSE gate; all accepted S1-S5 retained",
        inference_scope="Cross-file sensitivity; previously inspected second day is not independent external validation",
        first_file_quick_run=frozen.get("quick_run", False)))
    if make_plots:
        write_score_plot(rows, output / "external_wrf_scores.png")
        if settings.get("make_hx", True):
            generate_hx(prepared, targets, coeff, qnse_coeff, cfg, settings, output)
    print(f"\nDONE. Frozen WRF scores and diagnostics: {output}", flush=True)
    return output


def run_cli(root: Path) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiment_config.json")
    parser.add_argument("--dry-run", action="store_true", help="Check configuration/protocol without opening NetCDF data")
    parser.add_argument("--check-data", action="store_true", help="Prepare WRF targets and QC only; no model integration")
    parser.add_argument("--quick", action="store_true", help="First file only: reduced search; clearly marked in metadata")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    settings = json.loads(local_path(args.config, root).read_text(encoding="utf-8"))
    mode = settings.get("mode")
    if mode not in ("first_file", "second_file"):
        raise ValueError("mode must be first_file or second_file")
    if args.dry_run or args.check_data:
        configure_inputs(settings, root, args.check_data)
        if mode == "first_file":
            raw = settings.get("walk_forward", {})
        else:
            if args.dry_run and not local_path(settings.get("frozen_parameters_file", "frozen_parameters.json"), root).exists():
                print("Second-file setup ready; run first-file package and copy frozen_parameters.json before evaluation.")
                print("No QNSE-derived coefficient fallback; no coefficient search.")
                return
            frozen, _, _ = load_frozen(settings, root)
            raw = dict(frozen["protocol"], date_utc=settings.get("date_utc", "2024-01-02"))
        out = output_directory(settings, root) if args.check_data else local_path(settings.get("output_directory", "outputs"), root)
        cfg = make_config(raw, out, args.quick)
        print(json.dumps(dict(mode=mode, score_target="WRF", score_version=SCORE_VERSION,
                              score_spec=SCORE_SPEC, protocol=asdict(cfg)), indent=2, default=json_value))
        if args.check_data:
            prepare_targets(cfg, out)
        return
    runner = run_first if mode == "first_file" else run_second
    runner(settings, root, quick=args.quick, make_plots=not args.no_plots)


def run_stage(settings: dict, package_root: Path, stage: str) -> Path:
    """Pipeline API; all paths/settings are explicit, and every fit is newly read."""
    runners = {"first_file": run_first, "second_file": run_second}
    if stage not in runners:
        raise ValueError(f"Unknown direct-WRF stage {stage!r}")
    return runners[stage](settings, Path(package_root), quick=bool(settings.get("quick", False)),
                          make_plots=bool(settings.get("make_plots", True)))
