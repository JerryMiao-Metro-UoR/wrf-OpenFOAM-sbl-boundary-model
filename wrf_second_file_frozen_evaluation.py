"""QNSE frozen evaluation helpers and exact-endpoint four-model HX plots.

The orchestration entrypoint is qnse_pipeline.py, called by the package runner.
Coefficients must be loaded from the new pressure-gradient frozen_parameters.json;
there is no embedded proxy-era fitted vector. All S1-S5 slices are plotted at
all requested hours, including meteorological/reference-QC scoring exclusions.
The main aggregate retains the original meteorological and highest-active-TKE
reference gate. Profile plots show exact endpoints; the scoring tail window is
unchanged. Native WRF theta points and independent surface flux markers retain
the established 2-by-4 thesis layout.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import argparse
import hashlib
import json
import math
import platform
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import somrath_cuxart_three_model_full_time_comparison as base
import WRF_case_trimodel_v4 as real
import wrf_multislice_walkforward_calibration as legacy
import wrf_multislice_walkforward_category_balanced as balanced


SCORE_VERSION = "category-balanced-v1"
# Set only after a new pressure-gradient calibration export is validated.
# There is intentionally no archived-proxy coefficient fallback.
FINAL_COEFFICIENTS: dict[str, float] | None = None
OUTPUT_GROUP_FRACTION = 0.85
PROCESS_GROUP_FRACTION = 0.15
SPATIAL_STD_PENALTY = 0.25
SCORE_TAIL_MINUTES = 20.0
REFERENCE_K_FLOOR_FRACTION_THRESHOLD = 0.50
REFERENCE_PBLH_DZ_THRESHOLD = 2.0
SEGMENT_POLICY = "reference-qc"

EXPECTED_OUTPUT_CATEGORIES = {
    "turbulent_state": ("k", "Km", "Kh"),
    "surface_exchange": ("ustar", "wtheta"),
    "mean_state": ("U", "theta"),
}
EXPECTED_PROCESS_TERMS = ("S", "B", "T")

MODEL_LABELS = {
    "category_balanced_final": "Frozen category-balanced mean",
    "somrath_original": "Somrath original",
    "modified_ideal_fit": "Previous ideal-case fit",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrf", required=True, help="Second WRF NetCDF file.")
    parser.add_argument(
        "--era5-mnth", required=True,
        help="ERA5 monthly-mean-by-hour roughness NetCDF file.",
    )
    parser.add_argument(
        "--era5-moda", required=True,
        help="ERA5 monthly mean-of-daily-means roughness QC/fallback file.",
    )
    parser.add_argument(
        "--date", default="2024-01-02",
        help="UTC date in the WRF archive; default: 2024-01-02.",
    )
    parser.add_argument("--first-hour", type=int, default=17)
    parser.add_argument(
        "--final-hour", type=int, default=22,
        help="Exclusive UTC end hour; default evaluates 17--22 UTC.",
    )
    parser.add_argument("--target-lat", type=float, default=20.0)
    parser.add_argument("--lon-min", type=float, default=47.2)
    parser.add_argument("--lon-max", type=float, default=51.7)
    parser.add_argument("--segments", type=int, default=5)
    parser.add_argument("--lat-half-width-cells", type=int, default=1)
    parser.add_argument(
        "--calibration-metadata",
        required=True,
        help="New pressure-gradient QNSE frozen_parameters.json; coefficients are loaded from it.",
    )
    parser.add_argument(
        "--output-directory",
        default="wrf_second_file_frozen_category_balanced",
    )
    parser.add_argument(
        "--hx-hours", default="all",
        help="HX plots for 'all' (default), 'last', or comma-separated UTC start hours.",
    )
    parser.add_argument(
        "--skip-hx", action="store_true",
        help="Skip the additional HX integrations and retain the original score-only outputs.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate the frozen code/protocol and print the run plan only.",
    )
    parser.add_argument(
        "--allow-training-date", action="store_true",
        help="Allow 2024-01-01 for debugging; such a run is not cross-file.",
    )
    args = parser.parse_args()

    if not 0 <= args.first_hour < args.final_hour <= 24:
        parser.error("Require 0 <= first-hour < final-hour <= 24.")
    if args.segments < 2:
        parser.error("--segments must be at least 2.")
    if args.lon_max <= args.lon_min:
        parser.error("--lon-max must exceed --lon-min.")
    if args.lat_half_width_cells < 0:
        parser.error("--lat-half-width-cells must be non-negative.")
    if args.date == "2024-01-01" and not args.allow_training_date:
        parser.error(
            "2024-01-01 is the coefficient-development file. Use the second "
            "date, or pass --allow-training-date only for debugging."
        )
    try:
        selected_hx_hours(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def close(a: float, b: float, atol: float = 1.0e-12) -> bool:
    return bool(np.isclose(float(a), float(b), rtol=0.0, atol=atol))


def assert_frozen_implementation() -> None:
    """Reject an accidentally mixed or legacy module chain before data access."""

    if not close(real.WRF_THETA_REFERENCE_K, 300.0):
        raise RuntimeError("WRF potential temperature must be reconstructed as T + 300 K.")
    if not close(real._t00_value(None), 300.0):
        raise RuntimeError("The adapter still appears to depend on dataset T00.")
    if not close(base.QNSE.ah4, 2.44):
        raise RuntimeError("QNSE AH4 must match the executable WRF value 2.44.")
    if dict(balanced.CATEGORY_OUTPUTS) != EXPECTED_OUTPUT_CATEGORIES:
        raise RuntimeError("The output-category definition is not the frozen final version.")
    if tuple(balanced.SCORED_PROCESS_TERMS) != EXPECTED_PROCESS_TERMS:
        raise RuntimeError("The process-score definition is not the frozen final version.")
    if not close(legacy.WF.c3_bounds[0], 0.20):
        raise RuntimeError("The widened c3 lower bound (0.20) is absent from the code chain.")
    if not close(legacy.WF.ceps_bounds[0], 0.10):
        raise RuntimeError(
            "The widened epsilon-transport lower bound (0.10) is absent from the code chain."
        )


def coefficient_object() -> base.EpsilonCoefficients:
    if FINAL_COEFFICIENTS is None:
        raise RuntimeError("Load the new QNSE calibration export before requesting coefficients.")
    return replace(
        base.ORIGINAL_COEFFICIENTS,
        case_name="frozen_category_balanced_arithmetic_mean",
        **FINAL_COEFFICIENTS,
    )


def load_and_validate_calibration_metadata(path_text: str | None) -> dict[str, Any]:
    global FINAL_COEFFICIENTS
    FINAL_COEFFICIENTS = None
    if path_text is None:
        raise ValueError("The new QNSE calibration export is required; no archived coefficients are available.")

    path = Path(path_text).expanduser().resolve()
    with path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    expected_forcing = {
        "method": "wrf_horizontal_pressure_gradient",
        "reference_height_agl_m": float(real.REAL_CASE.large_scale_wind_reference_height_m),
        "height_independent": True,
    }
    if metadata.get("forcing_identity") != expected_forcing:
        raise ValueError("Calibration forcing does not match the pressure-gradient column forcing.")
    if metadata.get("score_target") != "QNSE":
        raise ValueError("Expected the QNSE calibration export, not a direct-WRF or archived-proxy export.")

    revision = metadata.get("category_balanced_revision")
    if not isinstance(revision, dict):
        raise ValueError("Calibration metadata lacks category_balanced_revision.")
    if revision.get("score_version") != SCORE_VERSION:
        raise ValueError(
            f"Expected score version {SCORE_VERSION!r}, got "
            f"{revision.get('score_version')!r}."
        )

    expected_revision = {
        "policy": SEGMENT_POLICY,
        "reference_k_floor_fraction_threshold": (
            REFERENCE_K_FLOOR_FRACTION_THRESHOLD
        ),
        "reference_pblh_dz_threshold": REFERENCE_PBLH_DZ_THRESHOLD,
        "output_group_fraction": OUTPUT_GROUP_FRACTION,
        "process_group_fraction": PROCESS_GROUP_FRACTION,
    }
    for key, expected in expected_revision.items():
        actual = revision.get(key)
        if isinstance(expected, float):
            ok = actual is not None and close(actual, expected)
        else:
            ok = actual == expected
        if not ok:
            raise ValueError(
                f"Calibration metadata has {key}={actual!r}; expected {expected!r}."
            )

    raw = metadata.get("primary_final_candidate")
    if not isinstance(raw, dict):
        raise ValueError("Calibration metadata lacks primary_final_candidate.")
    candidate = base.EpsilonCoefficients(**raw)
    selected = {key: float(getattr(candidate, key)) for key in legacy.PARAM_FIELDS}
    if not all(math.isfinite(value) for value in selected.values()):
        raise ValueError("Calibration coefficients must all be finite.")
    for key in ("ck", "cm", "ch"):
        if hasattr(candidate, key) and not close(getattr(candidate, key), getattr(base.ORIGINAL_COEFFICIENTS, key)):
            raise ValueError(f"Calibration changed the fixed closure coefficient {key}.")
    FINAL_COEFFICIENTS = selected

    return {
        "provided": True,
        "path": str(path),
        "sha256": sha256_file(path),
        "score_version": revision["score_version"],
        "candidate_verified": True,
        "forcing_identity": metadata["forcing_identity"],
        "run_id": metadata.get("run_id"),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_run(args: argparse.Namespace) -> legacy.WalkForwardConfig:
    """Install the frozen protocol and point the adapter at the second file."""

    real.REAL_CASE = replace(
        real.REAL_CASE,
        wrf_file=args.wrf,
        era5_mnth_roughness_file=args.era5_mnth,
        era5_moda_roughness_file=args.era5_moda,
        target_lat_deg=args.target_lat,
        lon_min_deg=args.lon_min,
        lon_max_deg=args.lon_max,
        lat_half_width_cells=args.lat_half_width_cells,
        show_figures=False,
    )

    balanced.POLICY = SEGMENT_POLICY
    balanced.S2_WEIGHT = 0.10
    balanced.REFERENCE_K_FLOOR_FRACTION_THRESHOLD = (
        REFERENCE_K_FLOOR_FRACTION_THRESHOLD
    )
    balanced.REFERENCE_PBLH_DZ_THRESHOLD = REFERENCE_PBLH_DZ_THRESHOLD
    balanced.REFERENCE_QC.clear()
    balanced.validate_theta_reconstruction()
    balanced.install_category_balanced_revision()

    return replace(
        legacy.WF,
        date_utc=args.date,
        first_hour_utc=args.first_hour,
        final_hour_utc=args.final_hour,
        target_lat_deg=args.target_lat,
        lon_min_deg=args.lon_min,
        lon_max_deg=args.lon_max,
        n_longitude_segments=args.segments,
        lat_half_width_cells=args.lat_half_width_cells,
        score_tail_minutes=SCORE_TAIL_MINUTES,
        spatial_std_penalty=SPATIAL_STD_PENALTY,
        output_group_fraction=OUTPUT_GROUP_FRACTION,
        process_group_fraction=PROCESS_GROUP_FRACTION,
        require_wrf_stable=True,
        min_theta2_minus_surface_k=0.0,
        max_mean_hfx_w_m2=0.0,
        min_valid_segments=2,
        output_directory=args.output_directory,
    )


def case_audit(case: legacy.PreparedHourSegment) -> dict[str, Any]:
    expected_f = 2.0 * 7.2921159e-5 * math.sin(
        math.radians(float(case.real_input.actual_lat_mean_deg))
    )
    if not close(case.config.f_cor, expected_f):
        raise RuntimeError(
            "Coriolis audit failed: the model configuration does not match "
            "2*Omega*sin(actual selected mean latitude)."
        )
    return {
        "date_utc": case.rc.start_utc.split()[0],
        "actual_lat_mean_deg": float(case.real_input.actual_lat_mean_deg),
        "actual_lon_min_deg": float(case.real_input.actual_lon_min_deg),
        "actual_lon_max_deg": float(case.real_input.actual_lon_max_deg),
        "selected_cell_count": int(case.real_input.selected_cell_count),
        "f_cor_s-1": float(case.config.f_cor),
        "expected_f_cor_s-1": expected_f,
        "theta_ref_k": float(case.config.theta_ref),
        "wrf_theta_offset_k": float(real.WRF_THETA_REFERENCE_K),
        "epsilon_initialization": case.real_input.metadata.get(
            "epsilon_initialization_used"
        ),
    }


def enrich_segment_rows(
    rows: list[dict[str, Any]],
    cases: list[legacy.PreparedHourSegment],
    model: str,
) -> list[dict[str, Any]]:
    by_segment = {case.segment_id: case for case in cases}
    enriched: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        case = by_segment[int(row["segment_id"])]
        row.update(case_audit(case))
        row["model"] = model
        row["model_label"] = MODEL_LABELS[model]
        enriched.append(row)
    return enriched


def reference_qc_rows(
    cases: list[legacy.PreparedHourSegment],
    cfg: legacy.WalkForwardConfig,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    positive = 0
    for case in cases:
        legacy.ensure_reference_outputs(case)
        weight, qc = balanced.calibration_weight(case, cfg)
        row = dict(qc)
        row.update(case_audit(case))
        row["calibration_weight"] = weight
        row["included_in_objective"] = bool(weight > 0.0)
        row["segment_policy"] = SEGMENT_POLICY
        rows.append(row)
        positive += int(weight > 0.0)
    return rows, positive


def write_segment_hour_qc(
    prepared: dict[tuple[int, int], legacy.PreparedHourSegment],
    path: Path,
) -> None:
    """Write the meteorological gate plus explicit theta/Coriolis provenance."""

    rows: list[dict[str, Any]] = []
    for key in sorted(prepared):
        case = prepared[key]
        rows.append({
            "hour_start": case.hour_start,
            "hour_end": case.hour_end,
            "segment_id": case.segment_id,
            "requested_lon_min": case.lon_min,
            "requested_lon_max": case.lon_max,
            "stable_gate": case.stable_gate,
            "stable_gate_reason": case.stable_gate_reason,
            "z0_mean_m": float(np.nanmean(case.real_input.z0_m)),
            "theta2_minus_surface_mean_k": float(np.nanmean(
                case.real_input.wrf_theta2_k - case.real_input.surface_theta_k
            )),
            "hfx_mean_w_m2": float(np.nanmean(case.real_input.wrf_hfx_w_m2)),
            **case_audit(case),
        })
    write_csv(rows, path)


def summary_row(
    model: str,
    hour_start: int | None,
    robust_score: float,
    mean_score: float,
    std_score: float,
    included_segments: int,
    total_segments: int,
    status: str = "ok",
) -> dict[str, Any]:
    return {
        "scope": "hour" if hour_start is not None else "all_segment_hours",
        "hour_start": "" if hour_start is None else hour_start,
        "hour_end": "" if hour_start is None else hour_start + 1,
        "model": model,
        "model_label": MODEL_LABELS[model],
        "robust_score": robust_score,
        "mean_score": mean_score,
        "std_score": std_score,
        "included_segments": included_segments,
        "total_stable_segments": total_segments,
        "status": status,
    }


def evaluate_hour(
    hour_start: int,
    cases: list[legacy.PreparedHourSegment],
    cfg: legacy.WalkForwardConfig,
    coefficients: base.EpsilonCoefficients,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    qc_rows, positive = reference_qc_rows(cases, cfg)
    if positive < cfg.min_valid_segments:
        print(
            f"[SKIP] {hour_start:02d}-{hour_start + 1:02d} UTC: only "
            f"{positive} positive-weight reference segments remain."
        )
        rows = [
            summary_row(
                model, hour_start, np.nan, np.nan, np.nan,
                positive, len(cases), status="insufficient_reference_segments",
            )
            for model in MODEL_LABELS
        ]
        return rows, [], qc_rows

    print(f"[EVAL] {hour_start:02d}-{hour_start + 1:02d} UTC")
    final = balanced.robust_evaluate_candidate_on_cases(coefficients, cases, cfg)
    original = balanced.robust_aggregate_precomputed_baseline(cases, "original", cfg)
    modified = balanced.robust_aggregate_precomputed_baseline(cases, "modified", cfg)

    summaries = [
        summary_row(
            "category_balanced_final", hour_start,
            final.robust_score, final.mean_score, final.std_score,
            positive, len(cases),
        ),
        summary_row(
            "somrath_original", hour_start,
            original[0], original[1], original[2], positive, len(cases),
        ),
        summary_row(
            "modified_ideal_fit", hour_start,
            modified[0], modified[1], modified[2], positive, len(cases),
        ),
    ]
    segments = []
    segments.extend(
        enrich_segment_rows(final.segment_rows, cases, "category_balanced_final")
    )
    segments.extend(enrich_segment_rows(original[3], cases, "somrath_original"))
    segments.extend(enrich_segment_rows(modified[3], cases, "modified_ideal_fit"))
    return summaries, segments, qc_rows


def add_overall_rows(
    summaries: list[dict[str, Any]],
    segment_rows: list[dict[str, Any]],
    cfg: legacy.WalkForwardConfig,
) -> None:
    for model in MODEL_LABELS:
        rows = [row for row in segment_rows if row["model"] == model]
        if not rows:
            continue
        scores = [float(row["score_total"]) for row in rows]
        weights = [float(row["calibration_weight"]) for row in rows]
        robust, mean, std = balanced.weighted_robust_statistics(scores, weights, cfg)
        summaries.append(
            summary_row(
                model, None, robust, mean, std,
                int(np.count_nonzero(np.asarray(weights) > 0.0)), len(rows),
            )
        )


def add_improvements(summaries: list[dict[str, Any]]) -> None:
    groups: dict[tuple[Any, Any], dict[str, dict[str, Any]]] = {}
    for row in summaries:
        key = (row["scope"], row["hour_start"])
        groups.setdefault(key, {})[row["model"]] = row
    for members in groups.values():
        original = members.get("somrath_original")
        if original is None or not np.isfinite(original["robust_score"]):
            continue
        denominator = float(original["robust_score"])
        for row in members.values():
            if np.isfinite(row["robust_score"]) and denominator != 0.0:
                row["improvement_vs_somrath_pct"] = (
                    100.0 * (denominator - float(row["robust_score"])) / denominator
                )


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_scores(summaries: list[dict[str, Any]], path: Path) -> None:
    frame = pd.DataFrame(summaries)
    frame = frame[(frame["scope"] == "hour") & (frame["status"] == "ok")]
    if frame.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    for model, label in MODEL_LABELS.items():
        subset = frame[frame["model"] == model].sort_values("hour_start")
        ax.plot(
            subset["hour_start"], subset["robust_score"], marker="o", label=label
        )
    hours = sorted(int(value) for value in frame["hour_start"].unique())
    ax.set_xticks(hours, [f"{h:02d}-{h + 1:02d}" for h in hours])
    ax.set_xlabel("independently reinitialised hour (UTC)")
    ax.set_ylabel("category-balanced robust score (lower is better)")
    ax.set_title("Second-file cross-file sensitivity: frozen coefficients")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)



# Four-model HX diagnostics; no optimiser or coefficient fallback is used.
@dataclass(frozen=True)
class Segment:
    segment_id: int
    lon_min_deg: float
    lon_max_deg: float


@dataclass
class SegmentResult:
    hour_start: int
    segment: Segment
    actual_lat_mean_deg: float
    actual_lon_min_deg: float
    actual_lon_max_deg: float
    z_primary: np.ndarray
    z_secondary: np.ndarray
    final_comparison: "FinalComparison"


@dataclass
class WRFFinalReference:
    time_h: np.ndarray
    ustar: np.ndarray | None
    U: np.ndarray
    theta_z_native: np.ndarray
    theta: np.ndarray
    theta_surface: float
    theta_2m: float
    theta_2m_source: str
    k: np.ndarray
    epsilon: np.ndarray | None
    Km: np.ndarray | None
    surface_wtheta: np.ndarray | None
    surface_momentum_flux: np.ndarray | None
    hfx_w_m2: np.ndarray
    epsilon_source: str
    km_source: str
    end_time_utc: str


@dataclass
class FinalComparison:
    time_h: np.ndarray
    model_ustar: dict[str, np.ndarray]
    model_surface_series: dict[str, dict[str, np.ndarray]]
    model_profiles: dict[str, dict[str, np.ndarray]]
    wrf: WRFFinalReference


def _extract_generic_wrf_profile(
    ds: Any,
    candidates: tuple[str, ...],
    time_index: int,
    sel: dict[str, Any],
    h_agl: np.ndarray,
    target_z: np.ndarray,
    spatial_method: str,
) -> tuple[np.ndarray | None, str]:
    """Extract a supported WRF 3-D diagnostic on the common model grid."""
    for name in candidates:
        if name not in ds.variables:
            continue
        da = ds[name]
        indexers: dict[str, Any] = {}
        if "Time" in da.dims:
            indexers["Time"] = int(time_index)
        if "south_north" in da.dims:
            indexers["south_north"] = slice(sel["j0"], sel["j1"])
        if "west_east" in da.dims:
            indexers["west_east"] = slice(sel["i0"], sel["i1"])
        if "south_north" not in da.dims or "west_east" not in da.dims:
            continue

        selected = da.isel(**indexers)
        vertical_dims = [dim for dim in selected.dims if "bottom_top" in dim]
        if len(vertical_dims) != 1:
            continue
        vertical_axis = selected.dims.index(vertical_dims[0])
        values = np.moveaxis(
            np.asarray(selected.values, dtype=float),
            vertical_axis,
            0,
        )
        if values.ndim != 3 or values.shape[-2:] != sel["mask2d"].shape:
            continue

        heights = np.asarray(h_agl, dtype=float)
        if values.shape[0] == heights.shape[0] + 1:
            values = 0.5 * (values[:-1] + values[1:])
        elif values.shape[0] != heights.shape[0]:
            common = min(values.shape[0], heights.shape[0])
            values = values[:common]
            heights = heights[:common]

        profile = real.interpolate_spatial_profile(
            heights,
            values,
            sel["mask2d"],
            target_z,
            spatial_method,
        )
        units = str(da.attrs.get("units", "")).strip()
        source = name if not units else f"{name} [{units}]"
        return np.asarray(profile, dtype=float), source
    return None, "unavailable"


def extract_wrf_final_reference(
    rc: real.RealCaseConfig,
    z_primary: np.ndarray,
    z_secondary: np.ndarray,
) -> WRFFinalReference:
    """Read the ending WRF state for a like-time final comparison."""
    wrf_path = real.resolve_input_path(rc.wrf_file)
    with real.xr.open_dataset(
        wrf_path,
        decode_times=False,
        mask_and_scale=True,
    ) as ds:
        times = real.decode_wrf_times(ds)
        time_indices = real.selected_time_indices(times, rc)
        selected_times = times[time_indices]
        if selected_times[0] != real._utc_timestamp(rc.start_utc) or selected_times[-1] != real._utc_timestamp(rc.end_utc):
            raise ValueError("HX requires WRF records at both the exact model start and end times.")
        sel = real.wrf_spatial_selection(ds, rc)
        spatial_method = rc.atmospheric_spatial_statistic
        end_index = int(time_indices[-1])
        state = real.extract_wrf_mass_state(ds, end_index, sel)

        h_agl = np.asarray(state["h_agl"], dtype=float)
        u_3d = np.asarray(state["u"], dtype=float)
        v_3d = np.asarray(state["v"], dtype=float)
        theta_3d = np.asarray(state["theta"], dtype=float)
        mask2d = sel["mask2d"]

        u10, v10 = real.extract_rotated_u10_v10(
            ds,
            np.array([end_index], dtype=int),
            sel,
            spatial_method,
        )
        u10_field = np.full(mask2d.shape, float(u10[0]))
        v10_field = np.full(mask2d.shape, float(v10[0]))
        u_profile = np.zeros_like(z_primary, dtype=float)
        v_profile = np.zeros_like(z_primary, dtype=float)
        u_profile[1:] = real.interpolate_spatial_profile(
            h_agl,
            u_3d,
            mask2d,
            z_primary[1:],
            spatial_method,
            surface_anchor=u10_field,
            surface_anchor_height_m=10.0,
        )
        v_profile[1:] = real.interpolate_spatial_profile(
            h_agl,
            v_3d,
            mask2d,
            z_primary[1:],
            spatial_method,
            surface_anchor=v10_field,
            surface_anchor_height_m=10.0,
        )
        speed_profile = np.hypot(u_profile, v_profile)

        one_index = np.array([end_index], dtype=int)
        tsk_2d = real.extract_surface_2d(ds, "TSK", one_index, sel)[0]
        psfc_2d = real.extract_surface_2d(ds, "PSFC", one_index, sel)[0]
        t2_2d = real.extract_surface_2d(ds, "T2", one_index, sel)[0]
        theta_surface_2d = real.surface_potential_temperature(tsk_2d, psfc_2d)
        if "TH2" in ds.variables:
            theta2_2d = real.extract_surface_2d(ds, "TH2", one_index, sel)[0]
            theta_2m_source = "TH2"
        else:
            theta2_2d = real.surface_potential_temperature(t2_2d, psfc_2d)
            theta_2m_source = "T2 converted with PSFC (TH2 unavailable)"
        theta_z_native, theta_profile = real.native_spatial_profile(
            h_agl,
            theta_3d,
            mask2d,
            spatial_method,
        )
        theta_surface = float(
            real._spatial_reduce(theta_surface_2d, mask2d, spatial_method)
        )
        theta_2m = float(
            real._spatial_reduce(theta2_2d, mask2d, spatial_method)
        )

        if state["tke"] is None:
            k_profile = np.full_like(z_secondary, np.nan, dtype=float)
        else:
            tke_3d = np.asarray(state["tke"], dtype=float)
            k_profile = real.interpolate_spatial_profile(
                h_agl[: tke_3d.shape[0]],
                tke_3d,
                mask2d,
                z_secondary,
                spatial_method,
            )
            k_profile = np.maximum(k_profile, 0.0)

        epsilon_profile, epsilon_source = _extract_generic_wrf_profile(
            ds,
            ("EPSILON", "EPS_PBL", "DISSIPATION", "EPS"),
            end_index,
            sel,
            h_agl,
            z_secondary,
            spatial_method,
        )
        if epsilon_profile is None and state["tke"] is not None and state["el"] is not None:
            tke_3d = np.asarray(state["tke"], dtype=float)
            el_3d = np.asarray(state["el"], dtype=float)
            common = min(tke_3d.shape[0], el_3d.shape[0], h_agl.shape[0])
            valid_el = np.isfinite(el_3d[:common]) & (el_3d[:common] > 0.0)
            epsilon_3d = np.full_like(el_3d[:common], np.nan, dtype=float)
            epsilon_3d[valid_el] = (
                np.maximum(tke_3d[:common][valid_el], 0.0) ** 1.5
                / el_3d[:common][valid_el]
            )
            epsilon_profile = real.interpolate_spatial_profile(
                h_agl[:common],
                epsilon_3d,
                mask2d,
                z_secondary,
                spatial_method,
            )
            epsilon_source = "proxy k^(3/2)/EL_PBL"

        km_profile, km_source = _extract_generic_wrf_profile(
            ds,
            ("EXCH_M", "KM_PBL", "KVM"),
            end_index,
            sel,
            h_agl,
            z_secondary,
            spatial_method,
        )

        ustar = None
        surface_momentum_flux = None
        for ustar_name in ("UST", "USTM"):
            if ustar_name in ds.variables:
                ustar_2d_t = real.extract_surface_2d(
                    ds, ustar_name, time_indices, sel
                )
                ustar = np.asarray(
                    real._spatial_reduce(
                        ustar_2d_t, mask2d, spatial_method
                    ),
                    dtype=float,
                )
                surface_momentum_flux = np.asarray(
                    real._spatial_reduce(
                        ustar_2d_t**2, mask2d, spatial_method
                    ),
                    dtype=float,
                )
                if not np.any(np.isfinite(surface_momentum_flux)):
                    surface_momentum_flux = None
                break

        hfx_2d_t = real.extract_surface_2d(ds, "HFX", time_indices, sel)
        hfx_w_m2 = np.asarray(
            real._spatial_reduce(hfx_2d_t, mask2d, spatial_method),
            dtype=float,
        )
        t2_2d_t = real.extract_surface_2d(ds, "T2", time_indices, sel)
        psfc_2d_t = real.extract_surface_2d(ds, "PSFC", time_indices, sel)
        exner_2d_t = (psfc_2d_t / 100000.0) ** (287.0 / 1004.0)
        rho_2d_t = psfc_2d_t / (287.0 * t2_2d_t)
        with np.errstate(divide="ignore", invalid="ignore"):
            surface_wtheta_2d_t = hfx_2d_t / (
                rho_2d_t * 1004.0 * exner_2d_t
            )
        surface_wtheta = np.asarray(
            real._spatial_reduce(
                surface_wtheta_2d_t, mask2d, spatial_method
            ),
            dtype=float,
        )
        if not np.any(np.isfinite(surface_wtheta)):
            surface_wtheta = None
        time_h = np.asarray(
            [
                (timestamp - selected_times[0]).total_seconds() / 3600.0
                for timestamp in selected_times
            ],
            dtype=float,
        )

    return WRFFinalReference(
        time_h=time_h,
        ustar=None if ustar is None else np.asarray(ustar, dtype=float),
        U=np.asarray(speed_profile, dtype=float),
        theta_z_native=np.asarray(theta_z_native, dtype=float),
        theta=np.asarray(theta_profile, dtype=float),
        theta_surface=theta_surface,
        theta_2m=theta_2m,
        theta_2m_source=theta_2m_source,
        k=np.asarray(k_profile, dtype=float),
        epsilon=None if epsilon_profile is None else np.asarray(epsilon_profile, dtype=float),
        Km=None if km_profile is None else np.asarray(km_profile, dtype=float),
        surface_wtheta=surface_wtheta,
        surface_momentum_flux=surface_momentum_flux,
        hfx_w_m2=hfx_w_m2,
        epsilon_source=epsilon_source,
        km_source=km_source,
        end_time_utc=selected_times[-1].isoformat(),
    )


def build_final_comparison(
    outputs: dict[str, dict[str, Any]],
    rc: real.RealCaseConfig,
) -> FinalComparison:
    profile_keys = ("U", "theta", "wtheta", "momentum_flux", "k", "epsilon", "Km")
    reference = outputs["somrath"]
    model_profiles = {
        model_key: {
            key: np.asarray(out[key][-1], dtype=float).copy()
            for key in profile_keys
        }
        for model_key, out in outputs.items()
    }
    model_ustar = {
        model_key: np.asarray(out["ustar"], dtype=float).copy()
        for model_key, out in outputs.items()
    }
    model_surface_series = {
        model_key: {
            "wtheta": np.asarray(out["wtheta"][:, 0], dtype=float).copy(),
            "momentum_flux": np.asarray(
                out["momentum_flux"][:, 0], dtype=float
            ).copy(),
        }
        for model_key, out in outputs.items()
    }
    wrf_reference = extract_wrf_final_reference(
        rc,
        np.asarray(reference["z_primary"], dtype=float),
        np.asarray(reference["z_secondary"], dtype=float),
    )
    return FinalComparison(
        time_h=np.asarray(reference["time_h"], dtype=float),
        model_ustar=model_ustar,
        model_surface_series=model_surface_series,
        model_profiles=model_profiles,
        wrf=wrf_reference,
    )


def _mean_optional_arrays(arrays: list[np.ndarray | None]) -> np.ndarray | None:
    present = [np.asarray(item, dtype=float) for item in arrays if item is not None]
    if len(present) != len(arrays):
        return None
    return np.nanmean(np.stack(present, axis=0), axis=0)


def _mean_finite_scalars(values: list[float]) -> float:
    finite = np.asarray(values, dtype=float)
    return float(np.nanmean(finite)) if np.any(np.isfinite(finite)) else np.nan


def _mean_native_theta_profiles(
    comparisons: list[FinalComparison],
) -> tuple[np.ndarray, np.ndarray]:
    """Average like-index WRF native levels without adding surface anchors."""
    common = min(
        min(len(item.wrf.theta_z_native), len(item.wrf.theta))
        for item in comparisons
    )
    z_stack = np.stack(
        [item.wrf.theta_z_native[:common] for item in comparisons],
        axis=0,
    )
    theta_stack = np.stack(
        [item.wrf.theta[:common] for item in comparisons],
        axis=0,
    )
    return np.nanmean(z_stack, axis=0), np.nanmean(theta_stack, axis=0)


def aggregate_final_comparisons(results: list[SegmentResult]) -> FinalComparison:
    comparisons = [item.final_comparison for item in results]
    first = comparisons[0]
    model_ustar = {
        model_key: np.nanmean(
            np.stack([item.model_ustar[model_key] for item in comparisons], axis=0),
            axis=0,
        )
        for model_key in MODEL_STYLE
    }
    model_profiles = {
        model_key: {
            key: np.nanmean(
                np.stack([item.model_profiles[model_key][key] for item in comparisons], axis=0),
                axis=0,
            )
            for key in ("U", "theta", "wtheta", "momentum_flux", "k", "epsilon", "Km")
        }
        for model_key in MODEL_STYLE
    }
    model_surface_series = {
        model_key: {
            key: np.nanmean(
                np.stack(
                    [
                        item.model_surface_series[model_key][key]
                        for item in comparisons
                    ],
                    axis=0,
                ),
                axis=0,
            )
            for key in ("wtheta", "momentum_flux")
        }
        for model_key in MODEL_STYLE
    }
    epsilon_sources = sorted({item.wrf.epsilon_source for item in comparisons})
    km_sources = sorted({item.wrf.km_source for item in comparisons})
    theta_2m_sources = sorted(
        {item.wrf.theta_2m_source for item in comparisons}
    )
    theta_z_native, theta_native = _mean_native_theta_profiles(comparisons)
    wrf = WRFFinalReference(
        time_h=first.wrf.time_h.copy(),
        ustar=_mean_optional_arrays([item.wrf.ustar for item in comparisons]),
        U=np.nanmean(np.stack([item.wrf.U for item in comparisons], axis=0), axis=0),
        theta_z_native=theta_z_native,
        theta=theta_native,
        theta_surface=_mean_finite_scalars(
            [item.wrf.theta_surface for item in comparisons]
        ),
        theta_2m=_mean_finite_scalars(
            [item.wrf.theta_2m for item in comparisons]
        ),
        theta_2m_source="; ".join(theta_2m_sources),
        k=np.nanmean(np.stack([item.wrf.k for item in comparisons], axis=0), axis=0),
        epsilon=_mean_optional_arrays([item.wrf.epsilon for item in comparisons]),
        Km=_mean_optional_arrays([item.wrf.Km for item in comparisons]),
        surface_wtheta=_mean_optional_arrays(
            [item.wrf.surface_wtheta for item in comparisons]
        ),
        surface_momentum_flux=_mean_optional_arrays(
            [item.wrf.surface_momentum_flux for item in comparisons]
        ),
        hfx_w_m2=np.nanmean(
            np.stack([item.wrf.hfx_w_m2 for item in comparisons], axis=0),
            axis=0,
        ),
        epsilon_source="; ".join(epsilon_sources),
        km_source="; ".join(km_sources),
        end_time_utc=first.wrf.end_time_utc,
    )
    return FinalComparison(
        time_h=first.time_h.copy(),
        model_ustar=model_ustar,
        model_surface_series=model_surface_series,
        model_profiles=model_profiles,
        wrf=wrf,
    )


# HX utilities below are integrated into the second-file runner at build time.

HX_MODEL_STYLE = {
    "somrath": {"label": "Somrath original", "color": "#1f77b4", "linestyle": "--"},
    "modified": {"label": "Modified (ideal-case fit)", "color": "#d62728", "linestyle": "-."},
    "walkforward": {"label": "Frozen category-balanced mean", "color": "#2ca02c", "linestyle": "-"},
    "qnse": {"label": "QNSE", "color": "#9467bd", "linestyle": ":"},
}
# The aggregation helpers use this key order, never the old HX fallback vector.
MODEL_STYLE = HX_MODEL_STYLE


def selected_hx_hours(args: argparse.Namespace) -> list[int]:
    """Select independently initialised one-hour cases without changing scoring."""
    if args.skip_hx:
        return []
    value = args.hx_hours.strip().lower()
    if value == "last":
        return [args.final_hour - 1]
    if value == "all":
        return list(range(args.first_hour, args.final_hour))
    try:
        hours = sorted({int(part.strip()) for part in value.split(",")})
    except ValueError as exc:
        raise ValueError("--hx-hours must be last, all, or UTC start hours such as 19,20,21.") from exc
    if not hours or any(h < args.first_hour or h >= args.final_hour for h in hours):
        raise ValueError("Every --hx-hours start must be inside [--first-hour, --final-hour).")
    return hours


def validate_hx_outputs(outputs: dict[str, dict[str, Any]]) -> None:
    """Refuse to overlay different times or grids as if they were coincident."""
    reference = outputs["somrath"]
    for model in HX_MODEL_STYLE:
        out = outputs[model]
        for key in ("time_h", "z_primary", "z_secondary"):
            a, b = np.asarray(out[key]), np.asarray(reference[key])
            if a.shape != b.shape or not np.allclose(a, b, rtol=0.0, atol=1.0e-9):
                raise ValueError(f"HX {model}: {key} does not match the other models.")
        nt = len(reference["time_h"])
        for key in ("U", "theta", "wtheta", "momentum_flux", "k", "epsilon", "Km"):
            values = np.asarray(out[key], dtype=float)
            nz = len(reference["z_primary" if key in ("U", "theta") else "z_secondary"])
            if values.shape != (nt, nz) or not np.all(np.isfinite(values)):
                raise ValueError(f"HX {model}: invalid/non-finite {key} output.")
        if np.asarray(out["ustar"]).shape != (nt,) or not np.all(np.isfinite(out["ustar"])):
            raise ValueError(f"HX {model}: invalid friction-velocity series.")


def validate_hx_aggregation(results: list[SegmentResult]) -> None:
    if not results:
        raise ValueError("Cannot average an empty set of HX segments.")
    first = results[0]
    for item in results[1:]:
        if item.hour_start != first.hour_start:
            raise ValueError("HX averages cannot mix different hours.")
        for a, b in (
            # z_primary[0] is each segment's own roughness boundary z0.
            # The prognostic levels above it, and the secondary grid, coincide.
            (item.z_primary[1:], first.z_primary[1:]),
            (item.z_secondary, first.z_secondary),
            (item.final_comparison.time_h, first.final_comparison.time_h),
            (item.final_comparison.wrf.time_h, first.final_comparison.wrf.time_h),
        ):
            if a.shape != b.shape or not np.allclose(a, b, rtol=0.0, atol=1.0e-9):
                raise ValueError("HX segments must share the same grids and sample times.")
        if item.final_comparison.wrf.end_time_utc != first.final_comparison.wrf.end_time_utc:
            raise ValueError("HX segments have different WRF ending times.")


def plot_hx_comparison(
    comparison: FinalComparison,
    z_primary: np.ndarray,
    z_secondary: np.ndarray,
    height_max_m: float,
    title: str,
    path: Path,
) -> None:
    """The thesis first-file layout: u* series and seven final-height profiles.

    WRF surface fluxes are separate markers at z=0, not profile boundary values.
    All four model curves remain visible when a WRF counterpart is absent.
    """
    fig, axes = plt.subplots(2, 4, figsize=(19.5, 9.5))
    wrf = comparison.wrf
    wrf_style = dict(color="#111111", linestyle="-", marker="o", linewidth=2.0, markersize=3.5)
    ax = axes[0, 0]
    for model, style in HX_MODEL_STYLE.items():
        ax.plot(comparison.time_h, comparison.model_ustar[model], linewidth=1.9, **style)
    if wrf.ustar is not None and np.any(np.isfinite(wrf.ustar)):
        ax.plot(wrf.time_h, wrf.ustar, label="WRF surface series", **wrf_style)
    else:
        ax.text(0.03, 0.05, "WRF UST unavailable", transform=ax.transAxes, fontsize=9)
    ax.set(title="Friction velocity", xlabel="Time since hour start (h)", ylabel=r"$u_*$ (m s$^{-1}$)")

    panels = (
        (axes[0, 1], "U", z_primary, z_primary, wrf.U, r"$U$ (m s$^{-1}$)", "Final wind speed"),
        (axes[0, 2], "theta", z_primary, wrf.theta_z_native, wrf.theta, r"$\theta$ (K)", "Final potential temperature"),
        (axes[0, 3], "wtheta", z_secondary, None, None, r"$w'\theta'$ (K m s$^{-1}$)", "Final heat flux"),
        (axes[1, 0], "momentum_flux", z_secondary, None, None, r"$|\tau|$ (m$^2$ s$^{-2}$)", "Final momentum flux"),
        (axes[1, 1], "k", z_secondary, z_secondary, wrf.k, r"$k$ (m$^2$ s$^{-2}$)", "Final TKE"),
        (axes[1, 2], "epsilon", z_secondary, z_secondary, wrf.epsilon, r"$\epsilon$ (m$^2$ s$^{-3}$)", "Final dissipation"),
        (axes[1, 3], "Km", z_secondary, z_secondary, wrf.Km, r"$K_m$ (m$^2$ s$^{-1}$)", "Final momentum diffusivity"),
    )
    for ax, key, model_z, wrf_z, wrf_values, xlabel, title_text in panels:
        mask = (model_z >= 0.0) & (model_z <= height_max_m)
        for model, style in HX_MODEL_STYLE.items():
            ax.plot(comparison.model_profiles[model][key][mask], model_z[mask], linewidth=1.9, **style)
        if key in ("wtheta", "momentum_flux"):
            series = wrf.surface_wtheta if key == "wtheta" else wrf.surface_momentum_flux
            if series is not None and np.isfinite(series[-1]):
                ax.scatter([series[-1]], [0.0], color="#111111", marker="X", s=65,
                           label="WRF surface field", zorder=5, clip_on=False)
            else:
                ax.text(0.03, 0.05, "WRF surface diagnostic unavailable", transform=ax.transAxes, fontsize=8)
        elif wrf_values is not None and np.any(np.isfinite(wrf_values)):
            valid = np.isfinite(wrf_z) & np.isfinite(wrf_values) & (wrf_z >= 0.0) & (wrf_z <= height_max_m)
            if key == "theta":
                ax.scatter(wrf_values[valid], wrf_z[valid], color="#111111", s=23,
                           label=r"WRF native $\theta$", zorder=4)
            else:
                ax.plot(wrf_values[valid], wrf_z[valid], label="WRF end-time field",
                        markevery=max(1, int(np.count_nonzero(valid)) // 12), **wrf_style)
        else:
            ax.text(0.03, 0.05, "WRF diagnostic unavailable", transform=ax.transAxes, fontsize=9)
        if key == "epsilon" and wrf.epsilon is not None:
            ax.text(0.03, 0.97, f"WRF source: {wrf.epsilon_source}", transform=ax.transAxes, va="top", fontsize=8)
        if key == "Km" and wrf.Km is not None:
            ax.text(0.03, 0.97, f"WRF source: {wrf.km_source}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set(title=title_text, xlabel=xlabel, ylabel="Height h (m AGL)", ylim=(0.0, height_max_m))
        if key in ("wtheta", "momentum_flux", "epsilon"):
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
    for ax in axes.flat:
        ax.grid(True, alpha=0.25)
    unique = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        unique.update(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper center", bbox_to_anchor=(0.5, 0.997),
               ncol=4, frameon=False, fontsize=10)
    fig.suptitle(title, y=0.925, fontsize=12)
    fig.text(0.5, 0.008,
             "WRF surface markers are independent diagnostics; model flux profiles start at the first secondary level. "
             "WRF native potential temperature is shown as points.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.88))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_hx_data(
    comparison: FinalComparison,
    z_primary: np.ndarray,
    z_secondary: np.ndarray,
    path: Path,
) -> None:
    """Save every plotted value, including QC-excluded model results."""
    rows = []
    for model in HX_MODEL_STYLE:
        for time_h, value in zip(comparison.time_h, comparison.model_ustar[model]):
            rows.append(dict(model=model, variable="ustar", kind="time_series", time_h=time_h, z_m=np.nan, value=value))
        for key, values in comparison.model_profiles[model].items():
            z = z_primary if key in ("U", "theta") else z_secondary
            for height, value in zip(z, values):
                rows.append(dict(model=model, variable=key, kind="final_profile", time_h=comparison.time_h[-1], z_m=height, value=value))
    wrf = comparison.wrf
    for key, z, values in (("U", z_primary, wrf.U), ("theta", wrf.theta_z_native, wrf.theta),
                           ("k", z_secondary, wrf.k), ("epsilon", z_secondary, wrf.epsilon), ("Km", z_secondary, wrf.Km)):
        if values is not None:
            for height, value in zip(z, values):
                rows.append(dict(model="WRF", variable=key, kind="final_profile", time_h=wrf.time_h[-1], z_m=height, value=value))
    for key, values in (("ustar", wrf.ustar), ("wtheta", wrf.surface_wtheta), ("momentum_flux", wrf.surface_momentum_flux)):
        if values is not None:
            for time_h, value in zip(wrf.time_h, values):
                rows.append(dict(model="WRF", variable=key, kind="surface_series", time_h=time_h, z_m=0.0, value=value))
    write_csv(rows, path)


def generate_hx_outputs(
    args: argparse.Namespace,
    prepared: dict[tuple[int, int], legacy.PreparedHourSegment],
    cfg: legacy.WalkForwardConfig,
    coefficients: base.EpsilonCoefficients,
    output_dir: Path,
) -> dict[str, Any]:
    """Plot fixed coefficients after scoring; plot sampling never changes scores."""
    hours = selected_hx_hours(args)
    manifest: dict[str, Any] = {
        "enabled": bool(hours), "hour_starts_utc": hours,
        "date_utc": args.date, "coefficient_search_performed": False,
        "frozen_coefficients": asdict(coefficients),
        "original_coefficients": asdict(base.ORIGINAL_COEFFICIENTS),
        "idealised_state_coefficients": asdict(base.COEFFICIENTS),
        "plot_save_interval_s": float(cfg.final_plot_save_interval_s),
        "score_save_interval_s": float(cfg.search_save_interval_s),
        "reference_qc_source": "cached original scoring integrations; not recomputed from plot sampling",
        "spatial_mean": "equal weights across all S1-S5; eligibility never removes a diagnostic slice",
        "reference_qc_mean": "equal weights across meteorologically accepted positive reference-QC segments",
        "profile_statistic": "exact integration endpoint; the final-20-minute scoring window is unchanged",
        "surface_flux_conversion": "cellwise UST**2 and HFX/(rho*cp*Exner), then spatial reduction; rho=PSFC/(Rd*T2)",
        "wrf_theta": "T+300 K at native mass levels; surface and 2-m diagnostics not joined to the profile",
        "mean_primary_boundary_height_m": 0.0,
        "mean_primary_boundary_note": "segment-specific z0 boundary values are averaged and shown at the common surface; interior primary levels are unchanged",
        "artifacts": [], "segments": [],
    }
    if not hours:
        return manifest
    root = output_dir / "hx"
    root.mkdir(parents=True, exist_ok=True)
    for hour in hours:
        cases = sorted((case for (h, _), case in prepared.items() if h == hour),
                       key=lambda case: case.segment_id)
        expected_ids = list(range(1, cfg.n_longitude_segments + 1))
        if [case.segment_id for case in cases] != expected_ids:
            raise RuntimeError(f"HX hour {hour}: all configured slices are required; no missing-slice mean is allowed.")
        hour_dir = root / f"{hour:02d}_{hour + 1:02d}UTC"
        hour_dir.mkdir(parents=True, exist_ok=True)
        results, retained = [], []
        height_max = None
        for case in cases:
            # The key is scoped to this configured run; do not infer QC from plots.
            reference_weight, _ = balanced.calibration_weight(case, cfg)
            weight = reference_weight if case.stable_gate else 0.0
            plot_config = replace(case.config, save_interval_s=cfg.final_plot_save_interval_s, show_figures=False)
            rc_plot = replace(case.rc, save_interval_s=cfg.final_plot_save_interval_s, show_figures=False)
            if height_max is None:
                height_max = plot_config.diagnostic_height_max_m
            elif not close(height_max, plot_config.diagnostic_height_max_m):
                raise ValueError("HX segments use inconsistent diagnostic height limits.")
            print(f"[HX] {args.date} {hour:02d}-{hour + 1:02d} UTC S{case.segment_id}: four frozen models")
            outputs = {
                "somrath": real.run_kepsilon_real(plot_config, base.ORIGINAL_COEFFICIENTS, case.real_input, rc_plot),
                "modified": real.run_kepsilon_real(plot_config, base.COEFFICIENTS, case.real_input, rc_plot),
                "walkforward": real.run_kepsilon_real(plot_config, coefficients, case.real_input, rc_plot),
                "qnse": real.run_qnse_real(plot_config, base.QNSE, case.real_input, rc_plot),
            }
            validate_hx_outputs(outputs)
            comparison = build_final_comparison(outputs, rc_plot)
            result = SegmentResult(
                hour_start=hour, segment=Segment(case.segment_id, case.lon_min, case.lon_max),
                actual_lat_mean_deg=case.real_input.actual_lat_mean_deg,
                actual_lon_min_deg=case.real_input.actual_lon_min_deg,
                actual_lon_max_deg=case.real_input.actual_lon_max_deg,
                z_primary=np.asarray(outputs["somrath"]["z_primary"], dtype=float),
                z_secondary=np.asarray(outputs["somrath"]["z_secondary"], dtype=float),
                final_comparison=comparison,
            )
            results.append(result)
            if weight > 0.0:
                retained.append(result)
            stem = hour_dir / f"four_models_with_wrf_S{case.segment_id}"
            qc_label = ("included in QNSE scoring" if weight > 0.0 else
                        "meteorological gate excluded" if not case.stable_gate else "reference-QC excluded")
            title = (f"Frozen QNSE-fit comparison | {args.date} {hour:02d}-{hour+1:02d} UTC | "
                     f"S{case.segment_id}: {result.actual_lon_min_deg:.3f}-{result.actual_lon_max_deg:.3f} E | {qc_label}")
            plot_hx_comparison(comparison, result.z_primary, result.z_secondary, height_max, title, stem.with_suffix(".png"))
            save_hx_data(comparison, result.z_primary, result.z_secondary, stem.with_suffix(".csv"))
            manifest["artifacts"].append({"figure": str(stem.with_suffix(".png").relative_to(output_dir)),
                                          "table": str(stem.with_suffix(".csv").relative_to(output_dir)),
                                          "scope": "segment", "hour_start": hour, "segment_ids": [case.segment_id]})
            manifest["segments"].append({"hour_start": hour, "segment_id": case.segment_id,
                                         "reference_qc_weight": float(weight), **case_audit(case),
                                         "epsilon_source": comparison.wrf.epsilon_source,
                                         "km_source": comparison.wrf.km_source})
            del outputs
        for name, members, description in (
            ("spatial_mean", results, "all S1-S5, including scoring exclusions"),
            ("reference_qc_mean", retained, "meteorological and reference-QC accepted segments only"),
        ):
            if not members:
                print(f"[HX] {hour:02d}: no positive reference-QC segments; reference_qc_mean omitted.")
                continue
            validate_hx_aggregation(members)
            comparison = aggregate_final_comparisons(members)
            first = members[0]
            mean_z_primary = first.z_primary.copy()
            mean_z_primary[0] = 0.0
            ids = [item.segment.segment_id for item in members]
            stem = hour_dir / f"four_models_with_wrf_{name}"
            title = (f"Frozen QNSE-fit comparison | {args.date} {hour:02d}-{hour+1:02d} UTC\n"
                     f"Equal-segment mean: {', '.join('S'+str(i) for i in ids)} | {description}")
            plot_hx_comparison(comparison, mean_z_primary, first.z_secondary, height_max, title, stem.with_suffix(".png"))
            save_hx_data(comparison, mean_z_primary, first.z_secondary, stem.with_suffix(".csv"))
            manifest["artifacts"].append({"figure": str(stem.with_suffix(".png").relative_to(output_dir)),
                                          "table": str(stem.with_suffix(".csv").relative_to(output_dir)),
                                          "scope": name, "hour_start": hour, "segment_ids": ids})
    with (root / "hx_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    return manifest


def code_hashes() -> dict[str, str]:
    # Hash the files actually imported, including when Spyder uses PYTHONPATH.
    sources = {Path(__file__).name: Path(__file__).resolve()}
    for module in (balanced, legacy, real, base):
        sources[module.__name__ + ".py"] = Path(module.__file__).resolve()
    return {name: sha256_file(path) for name, path in sources.items()}


def print_plan(args: argparse.Namespace, cfg: legacy.WalkForwardConfig) -> None:
    print("FROZEN SECOND-FILE CATEGORY-BALANCED EVALUATION")
    print("  interpretation : cross-file sensitivity (not independent external validation)")
    print(f"  WRF file       : {args.wrf}")
    print(f"  UTC window     : {args.date} {args.first_hour:02d}-{args.final_hour:02d}")
    print(f"  spatial domain : ~{args.target_lat:g} N, {args.lon_min:g}-{args.lon_max:g} E")
    print(f"  segments       : {args.segments}")
    print(f"  coefficients   : {FINAL_COEFFICIENTS}")
    print(f"  score          : {SCORE_VERSION}; {OUTPUT_GROUP_FRACTION:.2f}/{PROCESS_GROUP_FRACTION:.2f}")
    print(f"  reference gate : {SEGMENT_POLICY}")
    print(f"  Coriolis       : computed separately from actual latitude in every slice")
    hours = selected_hx_hours(args)
    print(f"  HX hours       : {hours if hours else 'disabled'} (UTC starts; profiles at each hour end)")
    print("  HX models      : original / idealised fit / frozen final mean / QNSE + WRF")
    print(f"  output         : {Path(cfg.output_directory).resolve()}")


def main() -> None:
    args = parse_args()
    assert_frozen_implementation()
    calibration_provenance = load_and_validate_calibration_metadata(
        args.calibration_metadata
    )
    cfg = configure_run(args)
    print_plan(args, cfg)
    if args.dry_run:
        print("DRY RUN PASSED: no data were opened and no model was integrated.")
        return

    real.install_real_case_surface_layer()
    out_dir = Path(args.output_directory).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # A failed rerun must not inherit the previous run's success marker.
    (out_dir / "RUN_COMPLETE.txt").unlink(missing_ok=True)

    print("\nPreparing second-file segment-hours ...")
    prepared = legacy.prepare_all_cases(cfg)
    write_segment_hour_qc(prepared, out_dir / "external_segment_hour_qc.csv")

    coefficients = coefficient_object()
    summaries: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []

    for hour_start in range(cfg.first_hour_utc, cfg.final_hour_utc):
        cases = legacy.valid_cases_for_hour(prepared, hour_start, cfg)
        hour_summary, hour_segments, hour_qc = evaluate_hour(
            hour_start, cases, cfg, coefficients
        )
        summaries.extend(hour_summary)
        segment_rows.extend(hour_segments)
        qc_rows.extend(hour_qc)
        write_csv(summaries, out_dir / "external_validation_summary.csv")
        if segment_rows:
            write_csv(
                segment_rows, out_dir / "external_validation_segment_scores.csv"
            )
        write_csv(qc_rows, out_dir / "reference_target_qc.csv")

    if not any(row["status"] == "ok" for row in summaries):
        raise RuntimeError(
            "No hour retained enough positive-weight reference segments for a "
            "valid frozen score. Partial QC files were preserved; RUN_COMPLETE "
            "was not written."
        )

    add_overall_rows(summaries, segment_rows, cfg)
    add_improvements(summaries)
    write_csv(summaries, out_dir / "external_validation_summary.csv")
    if segment_rows:
        write_csv(segment_rows, out_dir / "external_validation_segment_scores.csv")
    write_csv(qc_rows, out_dir / "reference_target_qc.csv")
    plot_scores(summaries, out_dir / "external_validation_score_comparison.png")

    hx_metadata = generate_hx_outputs(args, prepared, cfg, coefficients, out_dir)

    metadata = {
        "hx_diagnostics": hx_metadata,
        "experiment_type": "configuration-consistent cross-file sensitivity",
        "independent_external_validation": False,
        "reason_not_independent": (
            "The second WRF archive previously contributed to spatial screening."
        ),
        "coefficient_search_performed": False,
        "protocol_revision_allowed_after_run": False,
        "score_version": SCORE_VERSION,
        "frozen_coefficients": asdict(coefficients),
        "frozen_protocol": {
            "output_group_fraction": OUTPUT_GROUP_FRACTION,
            "process_group_fraction": PROCESS_GROUP_FRACTION,
            "output_categories": {
                key: list(value) for key, value in EXPECTED_OUTPUT_CATEGORIES.items()
            },
            "process_terms": list(EXPECTED_PROCESS_TERMS),
            "score_tail_minutes": SCORE_TAIL_MINUTES,
            "spatial_std_penalty": SPATIAL_STD_PENALTY,
            "segment_policy": SEGMENT_POLICY,
            "reference_k_floor_fraction_threshold": (
                REFERENCE_K_FLOOR_FRACTION_THRESHOLD
            ),
            "reference_pblh_dz_threshold": REFERENCE_PBLH_DZ_THRESHOLD,
            "wrf_theta_reconstruction": "T + 300 K",
            "coriolis": "2*Omega*sin(actual selected mean latitude)",
        },
        "input_configuration": {
            "wrf": str(real.resolve_input_path(args.wrf)),
            "era5_mnth": str(real.resolve_input_path(args.era5_mnth)),
            "era5_moda": str(real.resolve_input_path(args.era5_moda)),
            "date_utc": args.date,
            "first_hour_utc": args.first_hour,
            "final_hour_utc_exclusive": args.final_hour,
            "target_lat_deg": args.target_lat,
            "lon_min_deg": args.lon_min,
            "lon_max_deg": args.lon_max,
            "n_longitude_segments": args.segments,
            "lat_half_width_cells": args.lat_half_width_cells,
        },
        "calibration_metadata_provenance": calibration_provenance,
        "software": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "command": [sys.executable, *sys.argv],
            "code_sha256": code_hashes(),
        },
    }
    with (out_dir / "external_validation_metadata.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)

    (out_dir / "RUN_COMPLETE.txt").write_text(
        "Frozen second-file evaluation and requested HX outputs completed successfully.\n"
        "Interpret as cross-file sensitivity, not independent external validation.\n",
        encoding="utf-8",
    )
    print(f"\nCompleted successfully: {out_dir}")


if __name__ == "__main__":
    main()
