"""Direct WRF endpoint targets shared by calibration and frozen evaluation.

WRF supplies both the forcing and the *separate* ending reference fields.  No
reference-column integration or reference-column quality gate is consulted here.
Targets are extracted once per hour/segment before any coefficient is evaluated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import somrath_cuxart_three_model_full_time_comparison as base
import WRF_case_trimodel_v4 as real


SCORE_VERSION = "wrf-direct-endpoint-v1"
SCORE_SPEC = {
    "version": SCORE_VERSION,
    "target": "WRF native ending fields and instantaneous ending surface fields",
    "scored_times": "The exact end UTC record only; start/intermediate records are diagnostic only.",
    "surface_terms": {
        "E_ustar": "abs(model_ustar - WRF_ustar) / max(abs(WRF_ustar), 0.02 m/s)",
        "E_surface_wtheta": "abs(model_wtheta0 - WRF_wtheta0) / max(abs(model_wtheta0) + abs(WRF_wtheta0), 1e-30 K m/s)",
    },
    "mean_state_terms": {
        "E_U": "RMS(model_U - WRF_U) / max(RMS(WRF_U), 1 m/s)",
        "E_theta": "RMS(model_theta - WRF_theta) / max(max(WRF_theta)-min(WRF_theta), 1 K)",
    },
    "score_output": "0.25 * (E_ustar + E_surface_wtheta + E_U + E_theta)",
    "score_surface": "0.5 * (E_ustar + E_surface_wtheta)",
    "score_mean_state": "0.5 * (E_U + E_theta)",
    "numerical_penalty": "10 * max(0, max_over_all_saved_times(Km_cap_fraction, Kepsilon_cap_fraction) - cap_fraction_tolerance); fractions use solver interior diagnostic levels",
    "score_total": "score_output + numerical_penalty",
    "profile_sampling": "Equal weight for each retained native WRF mass level; linearly interpolate the model to those heights without extrapolation or inserted 2 m target anchors.",
    "profile_mask": "One target-only mask: all selected cells finite in h/u/v/theta, native mean/median AGL height > 0, within model primary support and diagnostic_height_max_m; at least two retained levels.",
    "surface_validity": "UST (or USTM only if UST is absent), HFX, PSFC and T2 must be finite at every selected land cell and every actual record; UST >= 0, PSFC > 0 and T2 > 0. Reject invalid targets.",
    "surface_conversion": "Per cell: rho=PSFC/(287*T2), Exner=(PSFC/100000)^(287/1004), wtheta0=HFX/(rho*1004*Exner); reduce only after conversion.",
    "momentum_diagnostic": "WRF spatial statistic of UST^2; model ustar^2. Not an additional scored term.",
    "wind_reduction": "Destagger and rotate WRF components, spatially reduce u and v separately on native levels, then U=hypot(u,v).",
    "excluded_targets": ["QNSE output", "k", "epsilon", "Km", "Kh", "S", "B", "T", "PBL height", "momentum flux"],
    "qnse_gate": False,
    "missing_data_policy": "Never substitute a reference-model output, omit a failed model point, or replace a missing target by zero.",
    "collapse_diagnostic": "Duration with ustar < 1e-5 m/s from linear interpolation between saved model records; fraction = duration / complete integration duration. Diagnostic only.",
    "floor_diagnostic": "Time-weighted mean and maximum of solver interior floor fractions; diagnostic only, no floor penalty.",
    "limitations": "WRF is a mesoscale model reference, not an observation. Surface conversion uses dry-air density and local pressure, as in the plotting adapter; no native WRF turbulent-profile target is inferred from surface fields.",
}


@dataclass
class WRFHourTarget:
    end_time_utc: str
    time_s: np.ndarray
    surface_ustar: np.ndarray
    surface_wtheta: np.ndarray
    surface_momentum_flux: np.ndarray
    native_z: np.ndarray
    native_U: np.ndarray
    native_theta: np.ndarray
    metadata: dict[str, Any]


def _require_finite(name: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} is empty or contains non-finite values.")
    return arr


def extract_target(case: Any) -> WRFHourTarget:
    """Extract one target from ``case.rc`` and ``case.config`` without running a model.

    A complete selected-cell mask is required for surface targets. Native levels
    with missing atmospheric target data are excluded *before* any simulation,
    with coverage recorded in metadata. The mask never depends on a candidate.
    """
    rc, config = case.rc, case.config
    start = real._utc_timestamp(rc.start_utc)
    end = real._utc_timestamp(rc.end_utc)
    if end <= start:
        raise ValueError("WRF target end must be later than its start.")
    duration = float((end - start).total_seconds())
    if not np.isclose(duration, config.total_time_s, rtol=0.0, atol=1e-7):
        raise ValueError("WRF target duration differs from the model integration duration.")
    grid = base.build_grid(config)
    z_model = _require_finite("model primary grid", grid.z_primary)
    path = real.resolve_input_path(rc.wrf_file)
    with real.xr.open_dataset(path) as ds:
        times = real.decode_wrf_times(ds)
        if times.has_duplicates or not times.is_monotonic_increasing:
            raise ValueError("WRF times must be unique and strictly increasing.")
        start_idx = np.flatnonzero(times == start)
        end_idx = np.flatnonzero(times == end)
        if start_idx.size != 1 or end_idx.size != 1:
            raise ValueError(f"Exact WRF records are required at {start} and {end}; no nearest-time target is accepted.")
        indices = np.arange(int(start_idx[0]), int(end_idx[0]) + 1)
        relative_times = np.asarray((times[indices] - start).total_seconds(), dtype=float)
        sel = real.wrf_spatial_selection(ds, rc)
        mask = np.asarray(sel["mask2d"], dtype=bool)
        cells = int(np.count_nonzero(mask))
        if cells == 0:
            raise ValueError("No selected WRF land cells.")

        ustar_name = "UST" if "UST" in ds.variables else "USTM"
        required = (ustar_name, "HFX", "PSFC", "T2")
        missing = [name for name in required if name not in ds.variables]
        if missing:
            raise ValueError("Required direct WRF target fields are missing: " + ", ".join(missing))
        fields = {
            name: real.extract_surface_2d(ds, name, indices, sel)
            for name in required
        }
        for name, field in fields.items():
            _require_finite(f"selected WRF {name}", np.asarray(field)[..., mask])
        if np.any(fields[ustar_name][..., mask] < 0):
            raise ValueError("WRF friction velocity must be nonnegative at every selected cell.")
        for name in ("PSFC", "T2"):
            if np.any(fields[name][..., mask] <= 0):
                raise ValueError(f"WRF {name} must be positive at every selected cell.")

        # Restrict calculations to selected cells as nonselected rectangle cells
        # may contain fill values and do not belong to this target.
        ustar_cells = np.asarray(fields[ustar_name], dtype=float)[..., mask]
        p_cells = np.asarray(fields["PSFC"], dtype=float)[..., mask]
        t_cells = np.asarray(fields["T2"], dtype=float)[..., mask]
        hfx_cells = np.asarray(fields["HFX"], dtype=float)[..., mask]
        rho_cells = p_cells / (287.0 * t_cells)
        exner_cells = (p_cells / 100000.0) ** (287.0 / 1004.0)
        heat_cells = hfx_cells / (rho_cells * 1004.0 * exner_cells)
        method = rc.atmospheric_spatial_statistic
        if method not in ("mean", "median"):
            raise ValueError("Target spatial statistic must be mean or median.")
        reducer = np.mean if method == "mean" else np.median
        ustar = _require_finite("WRF surface ustar", reducer(ustar_cells, axis=-1))
        heat = _require_finite("WRF surface wtheta", reducer(heat_cells, axis=-1))
        tau = _require_finite("WRF surface momentum flux", reducer(ustar_cells ** 2, axis=-1))

        state = real.extract_wrf_mass_state(ds, int(end_idx[0]), sel)
        h, u, v, theta = [np.asarray(state[name], dtype=float) for name in ("h_agl", "u", "v", "theta")]
        if not (h.shape == u.shape == v.shape == theta.shape):
            raise ValueError("WRF native height/u/v/theta shapes do not agree.")
        complete_levels = np.ones(h.shape[0], dtype=bool)
        for field in (h, u, v, theta):
            complete_levels &= np.all(np.isfinite(field[:, mask]), axis=1)
        if np.count_nonzero(complete_levels) < 2:
            raise ValueError("Fewer than two WRF native levels have complete selected-cell data.")
        h_valid = h[complete_levels]
        native_z, native_u = real.native_spatial_profile(h_valid, u[complete_levels], mask, method)
        native_z_v, native_v = real.native_spatial_profile(h_valid, v[complete_levels], mask, method)
        native_z_theta, native_theta = real.native_spatial_profile(h_valid, theta[complete_levels], mask, method)
        if not (np.array_equal(native_z, native_z_v) and np.array_equal(native_z, native_z_theta)):
            raise ValueError("WRF native profiles have inconsistent height masks.")
        keep = (
            (native_z > 0.0)
            & (native_z >= z_model[0])
            & (native_z <= min(float(config.diagnostic_height_max_m), float(z_model[-1])))
        )
        level_indices = np.flatnonzero(complete_levels)[keep]
        native_z = _require_finite("WRF target heights", native_z[keep])
        native_U = _require_finite("WRF target wind speed", np.hypot(native_u[keep], native_v[keep]))
        native_theta = _require_finite("WRF target theta", native_theta[keep])
        if native_z.size < 2 or np.any(np.diff(native_z) <= 0):
            raise ValueError("At least two strictly increasing WRF native target heights must lie within model support.")

        metadata = {
            "score_version": SCORE_VERSION,
            "wrf_file": str(path.resolve()),
            "start_time_utc": start.isoformat(),
            "end_time_utc": end.isoformat(),
            "actual_record_times_utc": [t.isoformat() for t in times[indices]],
            "selected_cell_count": cells,
            "surface_coverage_fraction": 1.0,
            "atmospheric_spatial_statistic": method,
            "native_total_level_count": int(h.shape[0]),
            "native_incomplete_level_count": int(np.count_nonzero(~complete_levels)),
            "native_retained_level_indices": level_indices.tolist(),
            "native_retained_level_count": int(native_z.size),
            "native_target_height_min_m": float(native_z[0]),
            "native_target_height_max_m": float(native_z[-1]),
            "model_primary_support_m": [float(z_model[0]), float(z_model[-1])],
            "ustar_variable": ustar_name,
            "potential_temperature_source": "WRF T + 300 K",
            "surface_heat_source": "HFX/(rho*1004*Exner), converted per cell before reduction",
            "wind_rotation_available": bool("COSALPHA" in ds.variables and "SINALPHA" in ds.variables),
            "target_quality_reason": "Exact times, complete valid surface data, and supported fixed native atmospheric levels.",
        }
    return WRFHourTarget(end.isoformat(), relative_times, ustar, heat, tau, native_z, native_U, native_theta, metadata)


def _time_mean(values: np.ndarray, times: np.ndarray) -> float:
    return float(np.sum(0.5 * (values[:-1] + values[1:]) * np.diff(times)) / (times[-1] - times[0]))


def _below_threshold_duration(values: np.ndarray, times: np.ndarray, threshold: float) -> float:
    """Integrate the below-threshold portion of each linear saved-time segment."""
    duration = 0.0
    for a, b, dt in zip(values[:-1], values[1:], np.diff(times)):
        if a < threshold and b < threshold:
            duration += float(dt)
        elif (a < threshold) != (b < threshold):
            fraction_to_crossing = float((threshold - a) / (b - a))
            duration += float(dt) * (fraction_to_crossing if a < threshold else 1.0 - fraction_to_crossing)
    return float(duration)


def score_candidate(out: dict[str, Any], target: WRFHourTarget, config: Any, cfg: Any) -> dict[str, float]:
    """Score one completed integration against the frozen native WRF endpoint.

    Invalid candidates raise ValueError for the caller to mark as failed; no
    candidate-dependent point omission or silent numerical replacement occurs.
    """
    times = _require_finite("model saved times", out["time_s"])
    if times.ndim != 1 or times.size < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Model times must contain at least two increasing records.")
    if not np.isclose(times[0], 0.0, rtol=0, atol=1e-7) or not np.isclose(times[-1], target.time_s[-1], rtol=0, atol=1e-7):
        raise ValueError("Model integration must start at zero and end exactly at the WRF target record.")
    if not np.isclose(times[-1], config.total_time_s, rtol=0, atol=1e-7):
        raise ValueError("Model endpoint does not match configured duration.")
    z = _require_finite("model primary heights", out["z_primary"])
    if z.ndim != 1 or np.any(np.diff(z) <= 0):
        raise ValueError("Model primary heights must be strictly increasing.")
    if target.native_z[0] < z[0] or target.native_z[-1] > z[-1]:
        raise ValueError("WRF target heights are outside model interpolation support.")
    ustar = _require_finite("model ustar", out["ustar"])
    if ustar.shape != times.shape or np.any(ustar < 0):
        raise ValueError("Model ustar must be nonnegative and match saved times.")
    fields = {}
    for name in ("u", "v", "theta", "wtheta", "k", "epsilon"):
        field = _require_finite(f"model {name}", out[name])
        if field.ndim != 2 or field.shape[0] != times.size:
            raise ValueError(f"Model {name} must have dimensions saved-time x height.")
        fields[name] = field
    if any(fields[name].shape[1] != z.size for name in ("u", "v", "theta")):
        raise ValueError("Model mean-state arrays do not match primary heights.")
    model_U = np.interp(target.native_z, z, np.hypot(fields["u"][-1], fields["v"][-1]))
    model_theta = np.interp(target.native_z, z, fields["theta"][-1])
    model_ustar = float(ustar[-1])
    model_heat = float(fields["wtheta"][-1, 0])
    wrf_ustar, wrf_heat = float(target.surface_ustar[-1]), float(target.surface_wtheta[-1])
    rms = lambda values: float(np.sqrt(np.mean(np.asarray(values) ** 2)))
    e_ustar = abs(model_ustar - wrf_ustar) / max(abs(wrf_ustar), 0.02)
    e_heat = abs(model_heat - wrf_heat) / max(abs(model_heat) + abs(wrf_heat), 1.0e-30)
    e_U = rms(model_U - target.native_U) / max(rms(target.native_U), 1.0)
    e_theta = rms(model_theta - target.native_theta) / max(float(np.ptp(target.native_theta)), 1.0)
    score_surface = 0.5 * (e_ustar + e_heat)
    score_mean = 0.5 * (e_U + e_theta)
    score_output = 0.5 * (score_surface + score_mean)

    cap = 0.0
    for name in ("Km_cap_fraction", "Kepsilon_cap_fraction"):
        if name in out:
            values = _require_finite(name, out[name])
            if values.shape != times.shape or np.any((values < 0) | (values > 1)):
                raise ValueError(f"{name} must contain valid fractions at every saved time.")
            cap = max(cap, float(np.max(values)))
    cap_tolerance = float(cfg.cap_fraction_tolerance)
    if not 0 <= cap_tolerance <= 1:
        raise ValueError("cap_fraction_tolerance must lie within [0, 1].")
    penalty = 10.0 * max(0.0, cap - cap_tolerance)
    collapse_seconds = _below_threshold_duration(ustar, times, 1e-5)
    metrics = {
        "score_total": score_output + penalty,
        "score_output": score_output,
        "score_surface": score_surface,
        "score_mean_state": score_mean,
        "numerical_penalty": penalty,
        "E_ustar": e_ustar,
        "E_surface_wtheta": e_heat,
        "E_U": e_U,
        "E_theta": e_theta,
        "model_ustar": model_ustar,
        "WRF_ustar": wrf_ustar,
        "model_surface_wtheta": model_heat,
        "WRF_surface_wtheta": wrf_heat,
        "model_surface_momentum_flux": model_ustar ** 2,
        "WRF_surface_momentum_flux": float(target.surface_momentum_flux[-1]),
        "ustar_absolute_error": abs(model_ustar - wrf_ustar),
        "surface_wtheta_absolute_error": abs(model_heat - wrf_heat),
        "U_RMSE_m_s": rms(model_U - target.native_U),
        "theta_RMSE_K": rms(model_theta - target.native_theta),
        "native_target_level_count": float(target.native_z.size),
        "cap_fraction_max": cap,
        "collapse_fraction": collapse_seconds / float(times[-1] - times[0]),
        "collapse_duration_s": collapse_seconds,
        "collapse_duration_min": collapse_seconds / 60.0,
        "ustar_min": float(np.min(ustar)),
    }
    secondary = _require_finite("model secondary heights", out["z_secondary"])
    floor_mask = (secondary > 0) & (secondary <= config.diagnostic_height_max_m)
    floor_mask[0] = False
    floor_mask[-1] = False
    if not np.any(floor_mask):
        raise ValueError("No interior secondary levels are available for floor diagnostics.")
    for name, field_name, threshold in (("k_floor_fraction", "k", config.k_floor), ("epsilon_floor_fraction", "epsilon", config.epsilon_floor)):
        if fields[field_name].shape[1] != secondary.size:
            raise ValueError(f"Model {field_name} array does not match secondary heights.")
        fractions = np.mean(fields[field_name][:, floor_mask] <= threshold * (1 + 1e-12), axis=1)
        metrics[name] = _time_mean(fractions, times)
        metrics[name + "_max"] = float(np.max(fractions))
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Candidate metrics contain non-finite values.")
    return {name: float(value) for name, value in metrics.items()}
