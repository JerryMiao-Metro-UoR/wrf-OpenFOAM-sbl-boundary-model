# -*- coding: utf-8 -*-
"""
WRF multi-slice walk-forward calibration for the prognostic k-epsilon closure
=============================================================================

Purpose
-------
This program tests whether one coefficient set can transfer across both time
and nearby real-WRF SBL slices without tuning on the hour that is being
predicted.

The experiment is deliberately different from a single 5-h calibration:

1. Split ~20 N, 47.2--51.7 E into several longitude segments.
2. Re-initialise every one-hour experiment from WRF at the beginning of that
   hour.  This removes accumulated state error from previous hours.
3. For a training hour (17--18, then 18--19, ...), find one k-epsilon
   coefficient set that performs robustly across all valid longitude segments
   against the fixed QNSE target.
4. Freeze that coefficient set and forecast the NEXT hour.  The next-hour
   score is out-of-sample with respect to that coefficient fit.
5. Repeat sequentially.  The previous-hour optimum is used as the starting
   point of the next local search, but the next-hour forecast is never used to
   alter the coefficient set that produced it.
6. Form arithmetic-mean and median coefficient candidates from the four
   training-hour optima (17--21 UTC) and evaluate them on 21--22 UTC.  The
   arithmetic mean is the pre-declared primary aggregate candidate; the median
   is reported only as a sensitivity check.

Important
---------
- QNSE remains a calibration/reference target, not observational truth.
- WRF supplies the real initial/forcing state for each one-hour experiment.
- The code reuses WRF_case_trimodel_v4.py and
  somrath_cuxart_three_model_full_time_comparison.py.  Keep those files beside
  this script.
- The WRF theta reconstruction pathway is inherited from WRF_case_trimodel_v4
  so results remain directly comparable with the existing hreal-case figures.
  If that input reconstruction is revised, rerun BOTH the old comparison and
  this walk-forward experiment using the same revision.

Normal use
----------
    python wrf_multislice_walkforward_calibration.py

Quick structural check without opening any data:
    python wrf_multislice_walkforward_calibration.py --dry-run

A lighter trial search:
    python wrf_multislice_walkforward_calibration.py --quick
"""

from __future__ import annotations

from dataclasses import dataclass, replace, asdict
from pathlib import Path
from typing import Any, Iterable
import argparse
import csv
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import somrath_cuxart_three_model_full_time_comparison as base
import WRF_case_trimodel_v4 as real


# =============================================================================
# 1. EXPERIMENT CONFIGURATION
# =============================================================================

@dataclass(frozen=True)
class WalkForwardConfig:
    # Real-data domain.
    target_lat_deg: float = 20.0
    lon_min_deg: float = 47.2
    lon_max_deg: float = 51.7
    n_longitude_segments: int = 5
    lat_half_width_cells: int = 1

    # Time: 17--22 UTC -> four training hours + final 21--22 holdout.
    date_utc: str = "2024-01-01"
    first_hour_utc: int = 17
    final_hour_utc: int = 22

    # Search integrations save only every 5 min.  The underlying explicit
    # time step stays 0.2 s, as in the v4 real-WRF experiment.
    search_save_interval_s: float = 300.0
    final_plot_save_interval_s: float = 60.0
    score_tail_minutes: float = 20.0

    # Skip a segment/hour from calibration if the WRF forcing is not stable.
    require_wrf_stable: bool = True
    min_theta2_minus_surface_k: float = 0.0
    max_mean_hfx_w_m2: float = 0.0
    min_valid_segments: int = 2

    # Robust aggregation across longitude segments:
    # J_robust = mean(J_segment) + lambda * std(J_segment).
    spatial_std_penalty: float = 0.25

    # Pattern-search controls.  Search is local and sequential to keep the
    # computational cost tractable for 0.2-s one-hour integrations.
    search_levels: int = 2
    max_coordinate_sweeps_per_level: int = 2
    step_shrink: float = 0.5
    min_improvement: float = 1.0e-4

    # Coefficient bounds.  ck, cm and ch remain fixed at the base-model values.
    c1_bounds: tuple[float, float] = (1.20, 1.85)
    c2_bounds: tuple[float, float] = (0.00, 0.65)
    c3_bounds: tuple[float, float] = (0.20, 1.55)
    c4_bounds: tuple[float, float] = (1.55, 2.05)
    ceps_bounds: tuple[float, float] = (0.10, 1.05)

    c1_step: float = 0.10
    c2_step: float = 0.10
    c3_step: float = 0.10
    c4_step: float = 0.10
    ceps_step: float = 0.10

    # Include two important interaction directions after coordinate moves.
    scan_c1_c4_interaction: bool = True
    scan_c3_ceps_interaction: bool = True

    # Score definition.  This deliberately stays closer to the earlier
    # 85%-output / 15%-process unified score than to the later T-heavy
    # structure score, because the present goal is temporal/spatial transfer.
    output_group_fraction: float = 0.85
    process_group_fraction: float = 0.15

    # Numerical safety penalties.
    cap_fraction_tolerance: float = 0.01
    active_floor_fraction_tolerance: float = 0.01

    output_directory: str = "wrf_multislice_walkforward_calibration"


WF = WalkForwardConfig()

# Raw within-group weights.  They are normalized inside each group.
OUTPUT_WEIGHTS = {
    "ustar": 1.00,
    "k": 1.50,
    "Km": 1.50,
    "momentum_flux": 1.25,
    "PBLH": 0.75,
    "Kh": 0.75,
    "wtheta": 0.75,
    "U": 0.25,
    "theta": 0.25,
    "epsilon": 0.10,
}
PROCESS_WEIGHTS = {
    "S": 1.00,
    "B": 0.50,
    "T": 1.00,
    "dk_dt": 1.00,
}

PARAM_FIELDS = (
    "c1_shear",
    "c2_buoyancy",
    "c3_tke_transport",
    "c4_destruction",
    "c_epsilon_transport",
)


# =============================================================================
# 2. SMALL DATA CONTAINERS
# =============================================================================

@dataclass
class PreparedHourSegment:
    hour_start: int
    hour_end: int
    segment_id: int
    lon_min: float
    lon_max: float
    rc: real.RealCaseConfig
    config: base.PhysicalNumericalConfig
    real_input: real.RealCaseInput
    stable_gate: bool
    stable_gate_reason: str
    qnse_out: dict[str, Any] | None = None
    original_out: dict[str, Any] | None = None
    modified_out: dict[str, Any] | None = None


@dataclass
class CandidateResult:
    coefficients: base.EpsilonCoefficients
    robust_score: float
    mean_score: float
    std_score: float
    segment_scores: dict[int, float]
    segment_rows: list[dict[str, Any]]


# =============================================================================
# 3. SEGMENTS / HOURS
# =============================================================================

def longitude_segments(cfg: WalkForwardConfig) -> list[tuple[int, float, float]]:
    edges = np.linspace(cfg.lon_min_deg, cfg.lon_max_deg, cfg.n_longitude_segments + 1)
    segments: list[tuple[int, float, float]] = []
    for i in range(cfg.n_longitude_segments):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        # Avoid double-counting an exact WRF longitude on shared boundaries.
        if i > 0:
            lo += 1.0e-7
        segments.append((i + 1, lo, hi))
    return segments


def hour_windows(cfg: WalkForwardConfig) -> list[tuple[int, int]]:
    return [(h, h + 1) for h in range(cfg.first_hour_utc, cfg.final_hour_utc)]


def utc_string(cfg: WalkForwardConfig, hour: int) -> str:
    return f"{cfg.date_utc} {hour:02d}:00:00"


# =============================================================================
# 4. PREPARE ALL REAL-WRF ONE-HOUR CASES ONCE
# =============================================================================

def wrf_stability_gate(
    real_input: real.RealCaseInput,
    cfg: WalkForwardConfig,
) -> tuple[bool, str]:
    dtheta = np.asarray(real_input.wrf_theta2_k) - np.asarray(real_input.surface_theta_k)
    hfx = np.asarray(real_input.wrf_hfx_w_m2)

    mean_dtheta = float(np.nanmean(dtheta))
    mean_hfx = float(np.nanmean(hfx))

    stable = (
        mean_dtheta >= cfg.min_theta2_minus_surface_k
        and mean_hfx <= cfg.max_mean_hfx_w_m2
    )
    reason = (
        f"mean(theta2-theta_s)={mean_dtheta:.3f} K; "
        f"mean HFX={mean_hfx:.3f} W m^-2"
    )
    return bool(stable), reason


def prepare_all_cases(
    cfg: WalkForwardConfig,
) -> dict[tuple[int, int], PreparedHourSegment]:
    prepared: dict[tuple[int, int], PreparedHourSegment] = {}

    for hour_start, hour_end in hour_windows(cfg):
        for segment_id, lon_min, lon_max in longitude_segments(cfg):
            rc = replace(
                real.REAL_CASE,
                start_utc=utc_string(cfg, hour_start),
                end_utc=utc_string(cfg, hour_end),
                target_lat_deg=cfg.target_lat_deg,
                lon_min_deg=lon_min,
                lon_max_deg=lon_max,
                lat_half_width_cells=cfg.lat_half_width_cells,
                save_interval_s=cfg.search_save_interval_s,
                show_figures=False,
                output_directory=str(
                    Path(cfg.output_directory)
                    / f"prep_{hour_start:02d}_{hour_end:02d}_S{segment_id}"
                ),
            )

            try:
                model_config, real_input = real.prepare_real_case(rc)
                stable, reason = wrf_stability_gate(real_input, cfg)
                if not cfg.require_wrf_stable:
                    stable = True
                    reason += "; stability gate disabled"

                case = PreparedHourSegment(
                    hour_start=hour_start,
                    hour_end=hour_end,
                    segment_id=segment_id,
                    lon_min=lon_min,
                    lon_max=lon_max,
                    rc=rc,
                    config=model_config,
                    real_input=real_input,
                    stable_gate=stable,
                    stable_gate_reason=reason,
                )
                prepared[(hour_start, segment_id)] = case

                status = "USE" if stable else "SKIP"
                print(
                    f"[{status}] {hour_start:02d}-{hour_end:02d} UTC S{segment_id}: "
                    f"{real_input.actual_lon_min_deg:.3f}-{real_input.actual_lon_max_deg:.3f} E; "
                    f"cells={real_input.selected_cell_count}; {reason}"
                )
            except Exception as exc:
                raise RuntimeError(
                    f"WRF input preparation failed at {hour_start:02d}-{hour_end:02d} UTC "
                    f"S{segment_id} ({lon_min:.3f}-{lon_max:.3f} E): {exc}. "
                    "Every configured slice is required; input failures cannot be silently dropped."
                ) from exc

    return prepared


def valid_cases_for_hour(
    prepared: dict[tuple[int, int], PreparedHourSegment],
    hour_start: int,
    cfg: WalkForwardConfig,
) -> list[PreparedHourSegment]:
    cases = [
        case
        for (h, _), case in prepared.items()
        if h == hour_start and case.stable_gate
    ]
    cases.sort(key=lambda c: c.segment_id)
    if len(cases) < cfg.min_valid_segments:
        raise RuntimeError(
            f"Hour {hour_start:02d}-{hour_start+1:02d} UTC has only "
            f"{len(cases)} valid SBL segments; need at least {cfg.min_valid_segments}."
        )
    return cases


# =============================================================================
# 5. REFERENCE OUTPUT CACHE
# =============================================================================

def ensure_reference_outputs(case: PreparedHourSegment) -> None:
    if case.qnse_out is None:
        case.qnse_out = real.run_qnse_real(
            case.config, base.QNSE, case.real_input, case.rc
        )
    if case.original_out is None:
        case.original_out = real.run_kepsilon_real(
            case.config, base.ORIGINAL_COEFFICIENTS, case.real_input, case.rc
        )
    if case.modified_out is None:
        case.modified_out = real.run_kepsilon_real(
            case.config, base.COEFFICIENTS, case.real_input, case.rc
        )


# =============================================================================
# 6. SCORE FUNCTIONS
# =============================================================================

def rms(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    return float(np.sqrt(np.nanmean(arr * arr)))


def normalized_weighted_average(
    values: dict[str, float],
    weights: dict[str, float],
) -> float:
    denom = float(sum(weights.values()))
    return float(sum(weights[k] * values[k] for k in weights) / denom)


def tail_indices(out: dict[str, Any], cfg: WalkForwardConfig) -> np.ndarray:
    t = np.asarray(out["time_s"], dtype=float)
    tail_s = cfg.score_tail_minutes * 60.0
    start = max(float(t[-1]) - tail_s, float(t[0]))
    idx = np.where(t >= start - 1.0e-9)[0]
    if idx.size == 0:
        idx = np.array([len(t) - 1], dtype=int)
    return idx


def active_secondary_mask(
    ke: dict[str, Any],
    qnse: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    ti: int,
) -> np.ndarray:
    z = np.asarray(ke["z_secondary"], dtype=float)
    base_mask = base.interior_height_mask(z, config.diagnostic_height_max_m)
    if not np.any(base_mask):
        return np.ones_like(z, dtype=bool)

    k_a = np.asarray(ke["k"][ti], dtype=float)
    k_b = np.asarray(qnse["k"][ti], dtype=float)

    max_a = float(np.nanmax(k_a[base_mask])) if np.any(base_mask) else 0.0
    max_b = float(np.nanmax(k_b[base_mask])) if np.any(base_mask) else 0.0
    thr_a = max(10.0 * config.k_floor, 0.01 * max(max_a, 0.0))
    thr_b = max(10.0 * config.k_floor, 0.01 * max(max_b, 0.0))
    active = base_mask & ((k_a > thr_a) | (k_b > thr_b))
    if np.count_nonzero(active) < 3:
        active = base_mask
    return active


def symmetric_profile_error(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    aa = np.asarray(a, dtype=float)[mask]
    bb = np.asarray(b, dtype=float)[mask]
    num = rms(aa - bb)
    den = rms(aa) + rms(bb)
    return float(num / max(den, 1.0e-30))


def relative_profile_error(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    aa = np.asarray(a, dtype=float)[mask]
    bb = np.asarray(b, dtype=float)[mask]
    return float(rms(aa - bb) / max(rms(bb), 1.0e-30))


def numerical_penalty(
    ke: dict[str, Any],
    idx: np.ndarray,
    cfg: WalkForwardConfig,
) -> float:
    cap = 0.0
    for key in ("Km_cap_fraction", "Kepsilon_cap_fraction"):
        if key in ke:
            cap = max(cap, float(np.nanmax(np.asarray(ke[key])[idx])))

    floor = 0.0
    if "epsilon_floor_fraction" in ke:
        floor = float(np.nanmax(np.asarray(ke["epsilon_floor_fraction"])[idx]))

    p_cap = 10.0 * max(0.0, cap - cfg.cap_fraction_tolerance)
    p_floor = 2.0 * max(0.0, floor - cfg.active_floor_fraction_tolerance)
    return float(p_cap + p_floor)


def score_ke_vs_qnse(
    ke: dict[str, Any],
    qnse: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    cfg: WalkForwardConfig,
) -> dict[str, float]:
    if not np.allclose(ke["time_s"], qnse["time_s"]):
        raise ValueError("KE and QNSE saved times do not match.")

    idx = tail_indices(ke, cfg)
    z_primary = np.asarray(ke["z_primary"], dtype=float)
    primary = z_primary <= config.diagnostic_height_max_m

    out_acc: dict[str, list[float]] = {k: [] for k in OUTPUT_WEIGHTS}
    proc_acc: dict[str, list[float]] = {k: [] for k in PROCESS_WEIGHTS}

    h_ke = real._model_pblh(ke, config)
    h_q = real._model_pblh(qnse, config)

    for ti in idx:
        sec = active_secondary_mask(ke, qnse, config, int(ti))

        # Surface / bulk quantities.
        ustar_scale = max(abs(float(qnse["ustar"][ti])), 0.02)
        out_acc["ustar"].append(
            abs(float(ke["ustar"][ti] - qnse["ustar"][ti])) / ustar_scale
        )

        q_u = np.asarray(qnse["U"][ti], dtype=float)[primary]
        k_u = np.asarray(ke["U"][ti], dtype=float)[primary]
        out_acc["U"].append(rms(k_u - q_u) / max(rms(q_u), 1.0))

        q_th = np.asarray(qnse["theta"][ti], dtype=float)[primary]
        k_th = np.asarray(ke["theta"][ti], dtype=float)[primary]
        theta_scale = max(float(np.nanmax(q_th) - np.nanmin(q_th)), 1.0)
        out_acc["theta"].append(rms(k_th - q_th) / theta_scale)

        out_acc["PBLH"].append(
            abs(float(h_ke[ti] - h_q[ti])) / max(abs(float(h_q[ti])), config.dz_m)
        )

        # State/flux profile errors.  Symmetric form is used for epsilon and
        # near-zero fluxes; k/Km use target-relative error to preserve the
        # calibration sensitivity of the earlier unified score.
        out_acc["k"].append(relative_profile_error(ke["k"][ti], qnse["k"][ti], sec))
        out_acc["Km"].append(relative_profile_error(ke["Km"][ti], qnse["Km"][ti], sec))
        out_acc["Kh"].append(relative_profile_error(ke["Kh"][ti], qnse["Kh"][ti], sec))
        out_acc["momentum_flux"].append(
            symmetric_profile_error(
                ke["momentum_flux"][ti], qnse["momentum_flux"][ti], sec
            )
        )
        out_acc["wtheta"].append(
            symmetric_profile_error(ke["wtheta"][ti], qnse["wtheta"][ti], sec)
        )
        out_acc["epsilon"].append(
            symmetric_profile_error(ke["epsilon"][ti], qnse["epsilon"][ti], sec)
        )

        # Process metrics use the bounded symmetric form.
        for key in PROCESS_WEIGHTS:
            proc_acc[key].append(
                symmetric_profile_error(ke[key][ti], qnse[key][ti], sec)
            )

    output = {k: rms(np.asarray(v)) for k, v in out_acc.items()}
    process = {k: rms(np.asarray(v)) for k, v in proc_acc.items()}
    output_score = normalized_weighted_average(output, OUTPUT_WEIGHTS)
    process_score = normalized_weighted_average(process, PROCESS_WEIGHTS)
    penalty = numerical_penalty(ke, idx, cfg)
    total = (
        cfg.output_group_fraction * output_score
        + cfg.process_group_fraction * process_score
        + penalty
    )

    row: dict[str, float] = {
        "score_total": float(total),
        "score_output": float(output_score),
        "score_process": float(process_score),
        "numerical_penalty": float(penalty),
    }
    row.update({f"E_{k}": float(v) for k, v in output.items()})
    row.update({f"P_{k}": float(v) for k, v in process.items()})
    return row


# =============================================================================
# 7. COEFFICIENT HELPERS
# =============================================================================

def coeff_tuple(c: base.EpsilonCoefficients, ndigits: int = 6) -> tuple[float, ...]:
    return tuple(round(float(getattr(c, field)), ndigits) for field in PARAM_FIELDS)


def coeff_dict(c: base.EpsilonCoefficients) -> dict[str, float]:
    return {field: float(getattr(c, field)) for field in PARAM_FIELDS}


def coefficient_bounds(cfg: WalkForwardConfig) -> dict[str, tuple[float, float]]:
    return {
        "c1_shear": cfg.c1_bounds,
        "c2_buoyancy": cfg.c2_bounds,
        "c3_tke_transport": cfg.c3_bounds,
        "c4_destruction": cfg.c4_bounds,
        "c_epsilon_transport": cfg.ceps_bounds,
    }


def initial_steps(cfg: WalkForwardConfig) -> dict[str, float]:
    return {
        "c1_shear": cfg.c1_step,
        "c2_buoyancy": cfg.c2_step,
        "c3_tke_transport": cfg.c3_step,
        "c4_destruction": cfg.c4_step,
        "c_epsilon_transport": cfg.ceps_step,
    }


def clip_value(field: str, value: float, cfg: WalkForwardConfig) -> float:
    lo, hi = coefficient_bounds(cfg)[field]
    return float(np.clip(value, lo, hi))


def moved_coefficients(
    c: base.EpsilonCoefficients,
    moves: dict[str, float],
    cfg: WalkForwardConfig,
    name: str,
) -> base.EpsilonCoefficients:
    kwargs: dict[str, Any] = {"case_name": name}
    for field, delta in moves.items():
        kwargs[field] = clip_value(field, float(getattr(c, field)) + float(delta), cfg)
    return replace(c, **kwargs)


def arithmetic_mean_coefficients(
    coeffs: Iterable[base.EpsilonCoefficients],
    name: str,
) -> base.EpsilonCoefficients:
    values = list(coeffs)
    if not values:
        raise ValueError("No coefficient sets supplied.")
    kwargs = {
        field: float(np.mean([getattr(c, field) for c in values]))
        for field in PARAM_FIELDS
    }
    return replace(values[0], case_name=name, **kwargs)


def median_coefficients(
    coeffs: Iterable[base.EpsilonCoefficients],
    name: str,
) -> base.EpsilonCoefficients:
    values = list(coeffs)
    if not values:
        raise ValueError("No coefficient sets supplied.")
    kwargs = {
        field: float(np.median([getattr(c, field) for c in values]))
        for field in PARAM_FIELDS
    }
    return replace(values[0], case_name=name, **kwargs)


# =============================================================================
# 8. CANDIDATE EVALUATION ACROSS ALL LONGITUDE SEGMENTS
# =============================================================================

def evaluate_candidate_on_cases(
    coefficients: base.EpsilonCoefficients,
    cases: list[PreparedHourSegment],
    cfg: WalkForwardConfig,
) -> CandidateResult:
    segment_scores: dict[int, float] = {}
    segment_rows: list[dict[str, Any]] = []

    for case in cases:
        ensure_reference_outputs(case)
        assert case.qnse_out is not None
        ke_out = real.run_kepsilon_real(
            case.config,
            coefficients,
            case.real_input,
            case.rc,
        )
        metrics = score_ke_vs_qnse(ke_out, case.qnse_out, case.config, cfg)
        score = float(metrics["score_total"])
        segment_scores[case.segment_id] = score

        row: dict[str, Any] = {
            "hour_start": case.hour_start,
            "hour_end": case.hour_end,
            "segment_id": case.segment_id,
            "lon_min": case.lon_min,
            "lon_max": case.lon_max,
            **coeff_dict(coefficients),
            **metrics,
        }
        segment_rows.append(row)

    scores = np.asarray(list(segment_scores.values()), dtype=float)
    mean_score = float(np.nanmean(scores))
    std_score = float(np.nanstd(scores))
    robust_score = mean_score + cfg.spatial_std_penalty * std_score

    return CandidateResult(
        coefficients=coefficients,
        robust_score=float(robust_score),
        mean_score=mean_score,
        std_score=std_score,
        segment_scores=segment_scores,
        segment_rows=segment_rows,
    )


class EvaluationCache:
    def __init__(self) -> None:
        self.data: dict[tuple[int, tuple[float, ...]], CandidateResult] = {}
        self.all_rows: list[dict[str, Any]] = []

    def get(self, hour_start: int, c: base.EpsilonCoefficients) -> CandidateResult | None:
        return self.data.get((hour_start, coeff_tuple(c)))

    def put(self, hour_start: int, result: CandidateResult, stage: str) -> None:
        key = (hour_start, coeff_tuple(result.coefficients))
        self.data[key] = result
        for row in result.segment_rows:
            r = dict(row)
            r["stage"] = stage
            r["robust_score"] = result.robust_score
            r["mean_segment_score"] = result.mean_score
            r["std_segment_score"] = result.std_score
            self.all_rows.append(r)


def evaluate_cached(
    hour_start: int,
    coefficients: base.EpsilonCoefficients,
    cases: list[PreparedHourSegment],
    cfg: WalkForwardConfig,
    cache: EvaluationCache,
    stage: str,
) -> CandidateResult:
    hit = cache.get(hour_start, coefficients)
    if hit is not None:
        return hit

    t0 = time.perf_counter()
    result = evaluate_candidate_on_cases(coefficients, cases, cfg)
    elapsed = time.perf_counter() - t0
    cache.put(hour_start, result, stage)
    values = coeff_dict(coefficients)
    print(
        f"    J={result.robust_score:.5f} "
        f"(mean={result.mean_score:.5f}, std={result.std_score:.5f}) "
        f"c=[{values['c1_shear']:.3f}, {values['c2_buoyancy']:.3f}, "
        f"{values['c3_tke_transport']:.3f}, {values['c4_destruction']:.3f}, "
        f"{values['c_epsilon_transport']:.3f}]  {elapsed:.1f}s"
    )
    return result


# =============================================================================
# 9. SEQUENTIAL LOCAL PATTERN SEARCH
# =============================================================================

def unique_candidates(candidates: Iterable[base.EpsilonCoefficients]) -> list[base.EpsilonCoefficients]:
    out: list[base.EpsilonCoefficients] = []
    seen: set[tuple[float, ...]] = set()
    for c in candidates:
        key = coeff_tuple(c)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def local_pattern_search(
    hour_start: int,
    cases: list[PreparedHourSegment],
    seed: base.EpsilonCoefficients,
    cfg: WalkForwardConfig,
    cache: EvaluationCache,
) -> CandidateResult:
    # Always compare the sequential seed with the two important anchors.
    anchors = unique_candidates([
        replace(seed, case_name=f"seed_{hour_start:02d}"),
        replace(base.ORIGINAL_COEFFICIENTS, case_name=f"somrath_anchor_{hour_start:02d}"),
        replace(base.COEFFICIENTS, case_name=f"modified_anchor_{hour_start:02d}"),
    ])

    best: CandidateResult | None = None
    print("  Anchor evaluations:")
    for c in anchors:
        r = evaluate_cached(hour_start, c, cases, cfg, cache, "anchor")
        if best is None or r.robust_score < best.robust_score:
            best = r
    assert best is not None

    steps = initial_steps(cfg)

    for level in range(cfg.search_levels):
        print(f"  Search level {level + 1}/{cfg.search_levels}; steps={steps}")

        # Coordinate sweeps.  Restart a sweep from the best point found so far.
        for sweep in range(cfg.max_coordinate_sweeps_per_level):
            improved_in_sweep = False
            print(f"    coordinate sweep {sweep + 1}")
            for field in PARAM_FIELDS:
                candidates: list[base.EpsilonCoefficients] = []
                for sign in (-1.0, 1.0):
                    candidates.append(
                        moved_coefficients(
                            best.coefficients,
                            {field: sign * steps[field]},
                            cfg,
                            name=f"H{hour_start}_{field}_{sign:+.0f}_L{level}",
                        )
                    )
                for c in unique_candidates(candidates):
                    r = evaluate_cached(hour_start, c, cases, cfg, cache, "coordinate")
                    if r.robust_score < best.robust_score - cfg.min_improvement:
                        best = r
                        improved_in_sweep = True
                        print(f"      -> improved by {field}: J={best.robust_score:.5f}")

            # Important interaction directions from the earlier sensitivity study.
            interaction_specs: list[tuple[str, str]] = []
            if cfg.scan_c1_c4_interaction:
                interaction_specs.append(("c1_shear", "c4_destruction"))
            if cfg.scan_c3_ceps_interaction:
                interaction_specs.append(("c3_tke_transport", "c_epsilon_transport"))

            for f1, f2 in interaction_specs:
                candidates = []
                for s1 in (-1.0, 1.0):
                    for s2 in (-1.0, 1.0):
                        candidates.append(
                            moved_coefficients(
                                best.coefficients,
                                {f1: s1 * steps[f1], f2: s2 * steps[f2]},
                                cfg,
                                name=f"H{hour_start}_{f1}_{f2}_{s1:+.0f}_{s2:+.0f}_L{level}",
                            )
                        )
                for c in unique_candidates(candidates):
                    r = evaluate_cached(hour_start, c, cases, cfg, cache, "interaction")
                    if r.robust_score < best.robust_score - cfg.min_improvement:
                        best = r
                        improved_in_sweep = True
                        print(f"      -> interaction improvement: J={best.robust_score:.5f}")

            if not improved_in_sweep:
                break

        steps = {k: v * cfg.step_shrink for k, v in steps.items()}

    return best


# =============================================================================
# 10. FORWARD VALIDATION AND BASELINES
# =============================================================================

def aggregate_precomputed_baseline(
    cases: list[PreparedHourSegment],
    which: str,
    cfg: WalkForwardConfig,
) -> tuple[float, float, float, list[dict[str, Any]]]:
    scores: list[float] = []
    rows: list[dict[str, Any]] = []
    for case in cases:
        ensure_reference_outputs(case)
        assert case.qnse_out is not None
        if which == "original":
            assert case.original_out is not None
            out = case.original_out
        elif which == "modified":
            assert case.modified_out is not None
            out = case.modified_out
        else:
            raise ValueError(which)

        metrics = score_ke_vs_qnse(out, case.qnse_out, case.config, cfg)
        scores.append(float(metrics["score_total"]))
        rows.append({
            "hour_start": case.hour_start,
            "hour_end": case.hour_end,
            "segment_id": case.segment_id,
            "model": which,
            **metrics,
        })

    arr = np.asarray(scores)
    mean_score = float(np.mean(arr))
    std_score = float(np.std(arr))
    robust = mean_score + cfg.spatial_std_penalty * std_score
    return robust, mean_score, std_score, rows


def forward_validate(
    coefficients: base.EpsilonCoefficients,
    next_hour: int,
    prepared: dict[tuple[int, int], PreparedHourSegment],
    cfg: WalkForwardConfig,
) -> CandidateResult:
    cases = valid_cases_for_hour(prepared, next_hour, cfg)
    return evaluate_candidate_on_cases(coefficients, cases, cfg)


# =============================================================================
# 11. OUTPUT TABLES / PLOTS
# =============================================================================

def save_dataframe(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_coefficients_by_hour(hourly_rows: list[dict[str, Any]], path: Path) -> None:
    df = pd.DataFrame(hourly_rows)
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), squeeze=False)
    labels = {
        "c1_shear": r"$c_1$",
        "c2_buoyancy": r"$c_2$",
        "c3_tke_transport": r"$c_3$",
        "c4_destruction": r"$c_4$",
        "c_epsilon_transport": r"$c_\epsilon$",
    }
    x = np.arange(len(df))
    xt = [f"{int(a):02d}-{int(b):02d}" for a, b in zip(df.hour_start, df.hour_end)]
    for ax, field in zip(axes.flat, PARAM_FIELDS):
        ax.plot(x, df[field], marker="o", label="hourly optimum")
        ax.axhline(getattr(base.ORIGINAL_COEFFICIENTS, field), linestyle="--", label="Somrath")
        ax.axhline(getattr(base.COEFFICIENTS, field), linestyle=":", label="previous modified")
        ax.set_xticks(x, xt)
        ax.set_xlabel("training hour (UTC)")
        ax.set_ylabel(labels[field])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle("Walk-forward hourly optimum coefficients")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_forward_scores(validation_rows: list[dict[str, Any]], path: Path) -> None:
    df = pd.DataFrame(validation_rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(df))
    xt = [f"{int(h):02d}-{int(h)+1:02d}" for h in df.validation_hour]
    ax.plot(x, df["forecast_robust_score"], marker="o", label="previous-hour optimum -> next hour")
    ax.plot(x, df["original_robust_score"], marker="o", label="Somrath original")
    ax.plot(x, df["modified_robust_score"], marker="o", label="previous modified")
    ax.set_xticks(x, xt)
    ax.set_xlabel("validation hour (UTC)")
    ax.set_ylabel("robust score (lower is better)")
    ax.set_title("Out-of-sample one-hour forward validation")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_segment_score_matrix(
    forward_segment_rows: list[dict[str, Any]],
    path: Path,
) -> None:
    df = pd.DataFrame(forward_segment_rows)
    if df.empty:
        return
    pivot = df.pivot_table(
        index="validation_hour",
        columns="segment_id",
        values="score_total",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(pivot.values, aspect="auto", origin="lower")
    ax.set_xticks(np.arange(len(pivot.columns)), [f"S{x}" for x in pivot.columns])
    ax.set_yticks(
        np.arange(len(pivot.index)),
        [f"{int(h):02d}-{int(h)+1:02d}" for h in pivot.index],
    )
    ax.set_xlabel("longitude segment")
    ax.set_ylabel("forward-validation hour (UTC)")
    ax.set_title("Previous-hour optimum: segment-wise next-hour score")
    fig.colorbar(im, ax=ax, label="score")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_holdout_candidates(holdout_rows: list[dict[str, Any]], path: Path) -> None:
    df = pd.DataFrame(holdout_rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(np.arange(len(df)), df["robust_score"])
    ax.set_xticks(np.arange(len(df)), df["candidate"], rotation=20, ha="right")
    ax.set_ylabel("21-22 UTC robust score")
    ax.set_title("Final temporal holdout: pre-declared aggregate candidates and baselines")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_segment_definition(prepared: dict[tuple[int, int], PreparedHourSegment], path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for key in sorted(prepared):
        case = prepared[key]
        rows.append({
            "hour_start": case.hour_start,
            "hour_end": case.hour_end,
            "segment_id": case.segment_id,
            "requested_lon_min": case.lon_min,
            "requested_lon_max": case.lon_max,
            "actual_lon_min": case.real_input.actual_lon_min_deg,
            "actual_lon_max": case.real_input.actual_lon_max_deg,
            "actual_lat_mean": case.real_input.actual_lat_mean_deg,
            "selected_cell_count": case.real_input.selected_cell_count,
            "stable_gate": case.stable_gate,
            "stable_gate_reason": case.stable_gate_reason,
            "z0_mean_m": float(np.nanmean(case.real_input.z0_m)),
            "theta2_minus_surface_mean_k": float(
                np.nanmean(case.real_input.wrf_theta2_k - case.real_input.surface_theta_k)
            ),
            "hfx_mean_w_m2": float(np.nanmean(case.real_input.wrf_hfx_w_m2)),
        })
    pd.DataFrame(rows).to_csv(path, index=False)




def plot_holdout_pairwise_gap_dynamic(
    original_out: dict[str, Any],
    aggregate_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    start_hour: int,
    path: Path,
) -> None:
    pairs = {
        "Somrath vs aggregate": real.pairwise_gap_metrics(
            original_out, aggregate_out, config, base.QNSE
        ),
        "Somrath vs QNSE": real.pairwise_gap_metrics(
            original_out, qnse_out, config, base.QNSE
        ),
        "aggregate vs QNSE": real.pairwise_gap_metrics(
            aggregate_out, qnse_out, config, base.QNSE
        ),
    }
    panels = (
        ("ustar", r"$|\Delta u_*|$ (m s$^{-1}$)", "Friction velocity"),
        ("U", r"RMSE $U$ (m s$^{-1}$)", "Wind speed"),
        ("theta", r"RMSE $\theta$ (K)", "Potential temperature"),
        ("k", "Symmetric L2", "TKE"),
        ("epsilon", "Symmetric L2", "Dissipation"),
        ("Km", "Symmetric L2", r"$K_m$"),
        ("Kh", "Symmetric L2", r"$K_h$"),
        ("momentum_flux", "Symmetric L2", "Momentum flux"),
        ("wtheta", "Symmetric L2", "Heat flux"),
        ("PBLH", "Absolute difference (m)", "Turbulent-layer height"),
    )
    time_h = np.asarray(aggregate_out["time_h"])
    fig, axes = plt.subplots(2, 5, figsize=(19, 7), squeeze=False)
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        for label, metrics in pairs.items():
            ax.plot(time_h, metrics[key], label=label)
        ax.set_xlabel(f"Hours since {start_hour:02d}:00 UTC")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Final holdout pairwise gaps: Somrath / walk-forward mean / QNSE")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_holdout_process_gap_dynamic(
    original_out: dict[str, Any],
    aggregate_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    start_hour: int,
    path: Path,
) -> None:
    z = np.asarray(aggregate_out["z_secondary"])
    mask = base.interior_height_mask(z, config.diagnostic_height_max_m)
    pairs = (
        ("Somrath vs aggregate", original_out, aggregate_out),
        ("Somrath vs QNSE", original_out, qnse_out),
        ("aggregate vs QNSE", aggregate_out, qnse_out),
    )
    terms = (("S", r"$S$"), ("B", r"$B$"), ("T", r"$T$"), ("dk_dt", r"$\partial k/\partial t$"))
    time_h = np.asarray(aggregate_out["time_h"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), squeeze=False)
    for ax, (key, title) in zip(axes.flat, terms):
        for pair_label, a, b in pairs:
            error = base._symmetric_profile_error(a[key], b[key], mask)
            ax.plot(time_h, error, label=pair_label)
        ax.set_xlabel(f"Hours since {start_hour:02d}:00 UTC")
        ax.set_ylabel("Symmetric profile error")
        ax.set_ylim(bottom=0.0)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Final holdout TKE-process gaps")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 12. FINAL SAME-FRAME HOLDOUT PLOTS FOR THE PRIMARY MEAN CANDIDATE
# =============================================================================

def generate_holdout_segment_plots(
    coefficients: base.EpsilonCoefficients,
    prepared: dict[tuple[int, int], PreparedHourSegment],
    cfg: WalkForwardConfig,
    output_dir: Path,
) -> None:
    holdout_hour = cfg.final_hour_utc - 1
    cases = valid_cases_for_hour(prepared, holdout_hour, cfg)

    for case in cases:
        ensure_reference_outputs(case)
        assert case.original_out is not None
        assert case.qnse_out is not None

        # Rerun the primary aggregate candidate with 1-min output for figures.
        rc_plot = replace(case.rc, save_interval_s=cfg.final_plot_save_interval_s)
        plot_config, plot_input = real.prepare_real_case(rc_plot)
        aggregate_out = real.run_kepsilon_real(
            plot_config,
            coefficients,
            plot_input,
            rc_plot,
        )
        original_out = real.run_kepsilon_real(
            plot_config,
            base.ORIGINAL_COEFFICIENTS,
            plot_input,
            rc_plot,
        )
        qnse_out = real.run_qnse_real(
            plot_config,
            base.QNSE,
            plot_input,
            rc_plot,
        )

        seg_dir = output_dir / f"holdout_S{case.segment_id}"
        seg_dir.mkdir(parents=True, exist_ok=True)

        plot_holdout_pairwise_gap_dynamic(
            original_out,
            aggregate_out,
            qnse_out,
            plot_config,
            case.hour_start,
            seg_dir / "pairwise_gap_mean_candidate.png",
        )
        plot_holdout_process_gap_dynamic(
            original_out,
            aggregate_out,
            qnse_out,
            plot_config,
            case.hour_start,
            seg_dir / "process_gap_mean_candidate.png",
        )
        real.plot_three_model_hourly_profiles_real(
            original_out,
            aggregate_out,
            qnse_out,
            plot_config,
            seg_dir / "hourly_profiles_mean_candidate.png",
        )
        real.plot_three_model_hourly_process_profiles_real(
            original_out,
            aggregate_out,
            qnse_out,
            plot_config,
            seg_dir / "hourly_process_profiles_mean_candidate.png",
        )


# =============================================================================
# 13. MAIN WALK-FORWARD EXPERIMENT
# =============================================================================

def run_experiment(cfg: WalkForwardConfig, quick: bool = False) -> Path:
    if quick:
        cfg = replace(
            cfg,
            search_levels=1,
            max_coordinate_sweeps_per_level=1,
            n_longitude_segments=min(3, cfg.n_longitude_segments),
        )

    out_dir = Path(cfg.output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    real.install_real_case_surface_layer()

    print("=" * 80)
    print("WRF MULTI-SLICE WALK-FORWARD k-epsilon CALIBRATION")
    print("=" * 80)
    print(f"Latitude: ~{cfg.target_lat_deg:.1f} N")
    print(f"Longitude: {cfg.lon_min_deg:.1f}-{cfg.lon_max_deg:.1f} E")
    print(f"Segments: {cfg.n_longitude_segments}")
    print(f"Hours: {cfg.first_hour_utc:02d}-{cfg.final_hour_utc:02d} UTC")
    print(f"Tail scoring window: final {cfg.score_tail_minutes:.0f} min of each hour")
    print(
        "Spatial objective: mean(segment score) + "
        f"{cfg.spatial_std_penalty:g} * std(segment score)"
    )
    print()

    prepared = prepare_all_cases(cfg)
    save_segment_definition(prepared, out_dir / "segment_hour_qc.csv")

    # Prepare reference outputs once so later comparisons are consistent.
    print("\nPrecomputing QNSE / original / previous-modified references ...")
    for h, _ in hour_windows(cfg):
        for case in valid_cases_for_hour(prepared, h, cfg):
            ensure_reference_outputs(case)

    cache = EvaluationCache()
    hourly_best: list[CandidateResult] = []
    hourly_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    forward_segment_rows: list[dict[str, Any]] = []

    # Start from the original Somrath set; the modified set is always evaluated
    # as an anchor.  Each later hour starts from the previous-hour optimum.
    seed = base.ORIGINAL_COEFFICIENTS

    training_hours = list(range(cfg.first_hour_utc, cfg.final_hour_utc - 1))

    for hour_start in training_hours:
        print("\n" + "=" * 80)
        print(f"TRAIN {hour_start:02d}-{hour_start+1:02d} UTC")
        print("=" * 80)
        cases = valid_cases_for_hour(prepared, hour_start, cfg)

        best = local_pattern_search(
            hour_start,
            cases,
            seed,
            cfg,
            cache,
        )
        hourly_best.append(best)
        seed = replace(best.coefficients, case_name=f"seed_from_{hour_start:02d}")

        row = {
            "hour_start": hour_start,
            "hour_end": hour_start + 1,
            **coeff_dict(best.coefficients),
            "train_robust_score": best.robust_score,
            "train_mean_segment_score": best.mean_score,
            "train_std_segment_score": best.std_score,
        }
        for seg_id, score in best.segment_scores.items():
            row[f"train_S{seg_id}_score"] = score
        hourly_rows.append(row)

        # Strict next-hour forward validation.  The result is reported but is
        # NOT fed back into the coefficient set that produced it.
        validation_hour = hour_start + 1
        print(f"\n  FORWARD VALIDATE {validation_hour:02d}-{validation_hour+1:02d} UTC")
        validation_cases = valid_cases_for_hour(prepared, validation_hour, cfg)
        forecast = evaluate_candidate_on_cases(best.coefficients, validation_cases, cfg)
        orig_r, orig_mean, orig_std, _ = aggregate_precomputed_baseline(
            validation_cases, "original", cfg
        )
        mod_r, mod_mean, mod_std, _ = aggregate_precomputed_baseline(
            validation_cases, "modified", cfg
        )

        validation_rows.append({
            "trained_on_hour": hour_start,
            "validation_hour": validation_hour,
            **coeff_dict(best.coefficients),
            "forecast_robust_score": forecast.robust_score,
            "forecast_mean_segment_score": forecast.mean_score,
            "forecast_std_segment_score": forecast.std_score,
            "original_robust_score": orig_r,
            "modified_robust_score": mod_r,
            "original_mean_score": orig_mean,
            "modified_mean_score": mod_mean,
            "original_std_score": orig_std,
            "modified_std_score": mod_std,
        })
        for seg_row in forecast.segment_rows:
            forward_segment_rows.append({
                **seg_row,
                "trained_on_hour": hour_start,
                "validation_hour": validation_hour,
            })

        print(
            f"  next-hour J: forecast={forecast.robust_score:.5f}, "
            f"Somrath={orig_r:.5f}, previous-modified={mod_r:.5f}"
        )

        # Checkpoint every hour.
        save_dataframe(cache.all_rows, out_dir / "all_candidate_segment_scores.csv")
        save_dataframe(hourly_rows, out_dir / "hourly_optimal_coefficients.csv")
        save_dataframe(validation_rows, out_dir / "forward_validation_summary.csv")
        save_dataframe(forward_segment_rows, out_dir / "forward_validation_segment_scores.csv")

    # Aggregate candidates from the four training-hour optima.
    coeff_list = [r.coefficients for r in hourly_best]
    mean_c = arithmetic_mean_coefficients(coeff_list, "walkforward_arithmetic_mean")
    median_c = median_coefficients(coeff_list, "walkforward_median")
    last_c = replace(coeff_list[-1], case_name="last_training_hour_optimum")

    aggregate_rows = [
        {"candidate": "arithmetic_mean", **coeff_dict(mean_c)},
        {"candidate": "median", **coeff_dict(median_c)},
        {"candidate": "last_hour_optimum", **coeff_dict(last_c)},
        {"candidate": "Somrath_original", **coeff_dict(base.ORIGINAL_COEFFICIENTS)},
        {"candidate": "previous_modified", **coeff_dict(base.COEFFICIENTS)},
    ]
    save_dataframe(aggregate_rows, out_dir / "aggregate_coefficient_candidates.csv")

    # Final 21--22 UTC temporal holdout.  Arithmetic mean is the pre-declared
    # primary candidate.  Do not select a new coefficient set after seeing this.
    holdout_hour = cfg.final_hour_utc - 1
    holdout_cases = valid_cases_for_hour(prepared, holdout_hour, cfg)
    holdout_rows: list[dict[str, Any]] = []

    print("\n" + "=" * 80)
    print(f"FINAL HOLDOUT {holdout_hour:02d}-{holdout_hour+1:02d} UTC")
    print("=" * 80)

    candidate_map = {
        "arithmetic_mean_PRIMARY": mean_c,
        "median_sensitivity": median_c,
        "last_hour_optimum": last_c,
    }
    for name, coeff in candidate_map.items():
        result = evaluate_candidate_on_cases(coeff, holdout_cases, cfg)
        holdout_rows.append({
            "candidate": name,
            **coeff_dict(coeff),
            "robust_score": result.robust_score,
            "mean_segment_score": result.mean_score,
            "std_segment_score": result.std_score,
        })
        print(f"  {name:28s} J={result.robust_score:.5f}")

    for name, which in (("Somrath_original", "original"), ("previous_modified", "modified")):
        r, m, s, _ = aggregate_precomputed_baseline(holdout_cases, which, cfg)
        holdout_rows.append({
            "candidate": name,
            **coeff_dict(
                base.ORIGINAL_COEFFICIENTS if which == "original" else base.COEFFICIENTS
            ),
            "robust_score": r,
            "mean_segment_score": m,
            "std_segment_score": s,
        })
        print(f"  {name:28s} J={r:.5f}")

    save_dataframe(holdout_rows, out_dir / "final_holdout_21_22_scores.csv")

    # Summary plots.
    plot_coefficients_by_hour(hourly_rows, out_dir / "hourly_optimum_coefficients.png")
    plot_forward_scores(validation_rows, out_dir / "forward_validation_scores.png")
    plot_segment_score_matrix(
        forward_segment_rows,
        out_dir / "forward_validation_segment_matrix.png",
    )
    plot_holdout_candidates(holdout_rows, out_dir / "final_holdout_candidates.png")

    # Same-frame detailed plots for the PRIMARY arithmetic-mean candidate.
    print("\nGenerating 21-22 UTC same-frame holdout plots for arithmetic mean candidate ...")
    generate_holdout_segment_plots(mean_c, prepared, cfg, out_dir)

    metadata = {
        "walk_forward_config": asdict(cfg),
        "output_weights": OUTPUT_WEIGHTS,
        "process_weights": PROCESS_WEIGHTS,
        "primary_final_candidate": asdict(mean_c),
        "median_sensitivity_candidate": asdict(median_c),
        "hourly_optima": [asdict(r.coefficients) for r in hourly_best],
        "method_note": (
            "Each one-hour run is reinitialised from WRF. Candidate coefficients "
            "are fit on one hour across multiple longitude segments, then frozen "
            "for the next-hour forecast. The final arithmetic-mean candidate is "
            "formed only from 17-21 UTC training-hour optima and evaluated on "
            "21-22 UTC."
        ),
    }
    with (out_dir / "experiment_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Outputs: {out_dir.resolve()}")
    return out_dir


# =============================================================================
# 14. CLI
# =============================================================================

def dry_run(cfg: WalkForwardConfig, quick: bool = False) -> None:
    if quick:
        cfg = replace(cfg, n_longitude_segments=min(3, cfg.n_longitude_segments), search_levels=1)
    print("Longitude segments:")
    for sid, lo, hi in longitude_segments(cfg):
        print(f"  S{sid}: {lo:.4f}--{hi:.4f} E")
    print("\nHour windows:")
    for h0, h1 in hour_windows(cfg):
        role = "FINAL HOLDOUT" if h0 == cfg.final_hour_utc - 1 else "training/forward-validation"
        print(f"  {h0:02d}-{h1:02d} UTC: {role}")
    print("\nCoefficient bounds:")
    for field, bounds in coefficient_bounds(cfg).items():
        print(f"  {field}: {bounds}")
    print("\nPrimary final aggregate: arithmetic mean of 17-18, 18-19, 19-20, 20-21 optima")
    print("Final temporal holdout: 21-22 UTC")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print experiment layout only; do not open data.")
    parser.add_argument("--quick", action="store_true", help="Use 3 segments and one search level for a faster trial.")
    args = parser.parse_args()

    if args.dry_run:
        dry_run(WF, quick=args.quick)
        return
    run_experiment(WF, quick=args.quick)


if __name__ == "__main__":
    raise SystemExit("This file supplies the preserved pattern-search helper. Run run_all.py for the direct-WRF experiment.")
