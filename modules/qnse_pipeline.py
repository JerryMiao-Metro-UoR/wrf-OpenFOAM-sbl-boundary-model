"""Full QNSE-referenced rerun with newly calibrated pressure-gradient forcing.

The score, highest-active-height reference gate and pattern search are the
archived final protocol. Only the WRF forcing and parameter handoff differ.
Entrypoints are run_first(settings, root) and run_second(settings, root).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import somrath_cuxart_three_model_full_time_comparison as base
import WRF_case_trimodel_v4 as real
import wrf_multislice_walkforward_calibration as legacy
import wrf_multislice_walkforward_category_balanced as balanced
import wrf_second_file_frozen_evaluation as frozen_tools

SCORE_VERSION = "category-balanced-v1"
FORCING_IDENTITY = {
    "method": "wrf_horizontal_pressure_gradient",
    "reference_height_agl_m": 400,
    "height_independent": True,
}
MODEL_FILES = (
    "somrath_cuxart_three_model_full_time_comparison.py", "WRF_case_trimodel_v4.py",
    "wrf_pressure_gradient.py", "wrf_multislice_walkforward_calibration.py",
    "wrf_multislice_walkforward_category_balanced.py", "qnse_pipeline.py",
    "wrf_second_file_frozen_evaluation.py",
)
_PREPARE_ALL_CASES = legacy.prepare_all_cases


def local_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_hashes() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in MODEL_FILES}


def protocol(cfg: legacy.WalkForwardConfig) -> dict:
    result = asdict(cfg)
    result.pop("date_utc")
    result.pop("output_directory")
    return result


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def make_config(raw: dict, output: Path) -> legacy.WalkForwardConfig:
    allowed = {field.name for field in fields(legacy.WalkForwardConfig)}
    if set(raw) - allowed:
        raise ValueError(f"Unknown walk_forward settings: {sorted(set(raw) - allowed)}")
    values = dict(raw)
    for name in ("c1_bounds", "c2_bounds", "c3_bounds", "c4_bounds", "ceps_bounds"):
        if name in values:
            values[name] = tuple(values[name])
    cfg = replace(legacy.WF, **dict(values, output_directory=str(output)))
    if not (0 <= cfg.first_hour_utc < cfg.final_hour_utc <= 23):
        raise ValueError("Require 0 <= first_hour_utc < final_hour_utc <= 23.")
    if cfg.final_hour_utc - cfg.first_hour_utc < 2:
        raise ValueError("Require at least one training hour and the final evaluation hour.")
    if cfg.n_longitude_segments != 5:
        raise ValueError("This rerun requires all five S1-S5 slices.")
    fixed = {
        "output_group_fraction": .85, "process_group_fraction": .15,
        "score_tail_minutes": 20., "spatial_std_penalty": .25,
        "search_save_interval_s": 300., "final_plot_save_interval_s": 60.,
        "min_valid_segments": 2, "require_wrf_stable": True,
        "min_theta2_minus_surface_k": 0., "max_mean_hfx_w_m2": 0.,
    }
    for key, expected in fixed.items():
        if getattr(cfg, key) != expected:
            raise ValueError(f"The retained QNSE protocol requires {key}={expected!r}.")
    return cfg


def configure_inputs(settings: dict, root: Path) -> None:
    names = ("wrf_file", "era5_mnth_roughness_file", "era5_moda_roughness_file")
    paths = {name: local_path(settings[name], root) for name in names}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")
    if not settings.get("run_id"):
        raise ValueError("A run_id is required to keep calibration and evaluation from the same rerun.")
    real.REAL_CASE = replace(real.REAL_CASE, **{key: str(value) for key, value in paths.items()},
                             large_scale_wind_reference_height_m=400., show_figures=False)
    balanced.POLICY = "reference-qc"
    balanced.REFERENCE_K_FLOOR_FRACTION_THRESHOLD = .50
    balanced.REFERENCE_PBLH_DZ_THRESHOLD = 2.
    balanced.REFERENCE_QC.clear()
    balanced.validate_theta_reconstruction()
    balanced.install_category_balanced_revision()
    frozen_tools.assert_frozen_implementation()
    real.install_real_case_surface_layer()


def prepare_all_slices(cfg: legacy.WalkForwardConfig) -> dict:
    prepared = _PREPARE_ALL_CASES(cfg)
    expected = {(hour, sid) for hour, _ in legacy.hour_windows(cfg)
                for sid in range(1, cfg.n_longitude_segments + 1)}
    if set(prepared) != expected:
        raise RuntimeError(f"Required WRF slices failed preparation: {sorted(expected - set(prepared))}. "
                           "The rerun does not silently omit a slice.")
    return prepared


def hx_args(cfg: legacy.WalkForwardConfig, settings: dict) -> argparse.Namespace:
    value = settings.get("hx_hours", "all")
    if isinstance(value, list):
        value = ",".join(str(int(hour)) for hour in value)
    return argparse.Namespace(date=cfg.date_utc, first_hour=cfg.first_hour_utc,
                              final_hour=cfg.final_hour_utc, hx_hours=str(value), skip_hx=False)


def save_forcing(prepared: dict, path: Path) -> None:
    rows = []
    for (hour, sid), case in sorted(prepared.items()):
        inp = case.real_input
        for timestamp, ug, vg in zip(inp.forcing_time_utc, inp.ug_proxy_m_s, inp.vg_proxy_m_s):
            rows.append({"date_utc": case.rc.start_utc[:10], "hour_start": hour,
                         "segment_id": sid, "time_utc": str(timestamp),
                         "ug_m_s": float(ug), "vg_m_s": float(vg),
                         "reference_height_agl_m": 400., "forcing_method": FORCING_IDENTITY["method"]})
    pd.DataFrame(rows).to_csv(path, index=False)


def run_first(settings: dict, root: Path) -> Path:
    root = Path(root).resolve()
    configure_inputs(settings, root)
    output = local_path(settings["output_directory"], root)
    output.mkdir(parents=True, exist_ok=True)
    cfg = make_config(settings.get("walk_forward", {}), output)
    captured: dict = {}

    def capture_cases(run_cfg):
        prepared = prepare_all_slices(run_cfg)
        captured.update(prepared)
        return prepared

    previous_prepare = legacy.prepare_all_cases
    previous_extra_plots = legacy.generate_holdout_segment_plots
    legacy.prepare_all_cases = capture_cases
    # These redundant old process/profile figures are superseded by the
    # all-hour endpoint HX figures. The search and summary plots are untouched.
    legacy.generate_holdout_segment_plots = lambda *args, **kwargs: None
    try:
        legacy.run_experiment(cfg, quick=False)
    finally:
        legacy.prepare_all_cases = previous_prepare
        legacy.generate_holdout_segment_plots = previous_extra_plots
    balanced.save_revision_metadata(output, cfg)
    metadata_path = output / "experiment_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(schema_version=1, score_target="QNSE", score_version=SCORE_VERSION,
                    run_id=settings["run_id"], forcing_identity=FORCING_IDENTITY,
                    source_hashes=file_hashes(), protocol=protocol(cfg), first_file_date=cfg.date_utc,
                    coefficient_search_performed=True, quick_run=False,
                    reference_layer_metric="highest-active-TKE-level",
                    hx_profile_statistic="exact endpoint; scoring remains final 20 minutes")
    write_json(metadata_path, metadata)
    frozen = dict(metadata)
    frozen["coefficient_construction"] = "Arithmetic mean of training-hour optima; no final-hour or second-day selection"
    parameter_path = output / "frozen_parameters.json"
    write_json(parameter_path, frozen)
    # Only the just-created export can supply plotted or downstream coefficients.
    frozen_tools.load_and_validate_calibration_metadata(str(parameter_path))
    coefficients = frozen_tools.coefficient_object()
    save_forcing(captured, output / "geostrophic_forcing.csv")
    hx = frozen_tools.generate_hx_outputs(hx_args(cfg, settings), captured, cfg, coefficients, output)
    metadata["hx_diagnostics"] = hx
    write_json(metadata_path, metadata)
    (output / "RUN_COMPLETE.txt").write_text("QNSE pressure-gradient calibration and requested S1-S5 endpoint HX figures complete.\n", encoding="utf-8")
    return output


def load_frozen(settings: dict, root: Path) -> tuple[dict, base.EpsilonCoefficients, Path]:
    path = local_path(settings["frozen_parameters_file"], root)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("forcing_identity") != FORCING_IDENTITY:
        raise ValueError("The frozen QNSE export is not from this pressure-gradient experiment.")
    if not settings.get("run_id") or data.get("run_id") != settings["run_id"]:
        raise ValueError("Frozen QNSE coefficients must come from the same run_id.")
    if data.get("source_hashes") != file_hashes():
        raise ValueError("QNSE calibration/evaluation sources differ; use the unchanged common modules.")
    if data.get("reference_layer_metric") != "highest-active-TKE-level":
        raise ValueError("QNSE reference-quality height definition changed since calibration.")
    if data.get("quick_run") is not False:
        raise ValueError("A full-search QNSE export is required.")
    frozen_tools.load_and_validate_calibration_metadata(str(path))
    return data, frozen_tools.coefficient_object(), path


def run_second(settings: dict, root: Path) -> Path:
    root = Path(root).resolve()
    configure_inputs(settings, root)
    frozen, coefficients, parameter_path = load_frozen(settings, root)
    output = local_path(settings["output_directory"], root)
    output.mkdir(parents=True, exist_ok=True)
    date = settings.get("date_utc", settings.get("walk_forward", {}).get("date_utc", "2024-01-02"))
    if date == frozen["first_file_date"]:
        raise ValueError("Second-file evaluation requires a different date from calibration.")
    cfg = make_config(dict(frozen["protocol"], date_utc=date), output)
    if settings.get("walk_forward"):
        requested = make_config(dict(settings["walk_forward"], date_utc=date), output)
        if _canonical(protocol(requested)) != _canonical(protocol(cfg)):
            raise ValueError("Second-file settings changed the frozen first-file protocol.")
    prepared = prepare_all_slices(cfg)
    frozen_tools.write_segment_hour_qc(prepared, output / "external_segment_hour_qc.csv")
    summaries, segment_rows, qc_rows = [], [], []
    for hour, _ in legacy.hour_windows(cfg):
        cases = legacy.valid_cases_for_hour(prepared, hour, cfg)
        hour_summary, hour_segments, hour_qc = frozen_tools.evaluate_hour(hour, cases, cfg, coefficients)
        summaries.extend(hour_summary)
        segment_rows.extend(hour_segments)
        qc_rows.extend(hour_qc)
        frozen_tools.write_csv(summaries, output / "external_validation_summary.csv")
        frozen_tools.write_csv(segment_rows, output / "external_validation_segment_scores.csv")
        frozen_tools.write_csv(qc_rows, output / "reference_target_qc.csv")
    frozen_tools.add_overall_rows(summaries, segment_rows, cfg)
    frozen_tools.add_improvements(summaries)
    frozen_tools.write_csv(summaries, output / "external_validation_summary.csv")
    frozen_tools.plot_scores(summaries, output / "external_validation_score_comparison.png")
    save_forcing(prepared, output / "geostrophic_forcing.csv")
    hx = frozen_tools.generate_hx_outputs(hx_args(cfg, settings), prepared, cfg, coefficients, output)
    valid = any(row["status"] == "ok" for row in summaries)
    metadata = dict(schema_version=1, score_target="QNSE", score_version=SCORE_VERSION,
                    run_id=settings["run_id"], forcing_identity=FORCING_IDENTITY,
                    coefficient_search_performed=False, primary_final_candidate=asdict(coefficients),
                    frozen_parameters_file=str(parameter_path),
                    frozen_parameters_sha256=hashlib.sha256(parameter_path.read_bytes()).hexdigest(),
                    source_hashes=file_hashes(), protocol=protocol(cfg), walk_forward_config=asdict(cfg),
                    reference_layer_metric="highest-active-TKE-level", hx_diagnostics=hx,
                    aggregate_score_available=valid,
                    inference_scope="Frozen cross-file sensitivity; previously screened second day is not independent validation")
    write_json(output / "external_validation_metadata.json", metadata)
    write_json(output / "experiment_metadata.json", metadata)
    note = "" if valid else "No hour retained sufficient QNSE references; scores remain unavailable and all slice diagnostics are retained.\n"
    (output / "RUN_COMPLETE.txt").write_text("Frozen QNSE pressure-gradient evaluation and requested S1-S5 endpoint HX figures complete.\n" + note, encoding="utf-8")
    return output


def run_stage(settings: dict, package_root: Path, stage: str) -> Path:
    if stage in ("first_file", "first", "day1"):
        return run_first(settings, package_root)
    if stage in ("second_file", "second", "day2"):
        return run_second(settings, package_root)
    raise ValueError(f"Unknown QNSE stage: {stage}")
