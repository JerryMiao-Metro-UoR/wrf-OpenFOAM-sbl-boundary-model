"""Exact discrete momentum recorder and WRF preflight for the full rerun.

Numerical integration remains in the unchanged column-model solver.
No archived fitted coefficient vectors or standalone experiment defaults live here.
"""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIELDS = ("c1_shear", "c2_buoyancy", "c3_tke_transport",
          "c4_destruction", "c_epsilon_transport")


def load_local_module(name, path):
    """Resolve bundled modules by file path, also under Spyder's runfile."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing bundled module: {path}. Extract the complete ZIP folder.")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_models(directory=HERE):
    """Load the solver, pressure-gradient helper and adapter; no search runner."""
    modules = []
    for name in ("wrf_pressure_gradient", "somrath_cuxart_three_model_full_time_comparison", "WRF_case_trimodel_v4"):
        path = Path(directory) / (name + ".py")
        modules.append(load_local_module(name, path))
    base, real = modules[-2:]
    class Dummy:
        variables = {}
        attrs = {"T00": 290.0}
    if not np.isclose(real._t00_value(Dummy()), 300.0):
        raise RuntimeError("The WRF adapter must use T + 300 K, independently of T00.")
    return base, real


class MomentumRecorder:
    """Observe the original flux calls, leaving their inputs and return untouched.

    Calls 0..N-1 supply the N left-endpoint Euler RHS values. Call N supplies
    the final state but is excluded from the time average. Primary index 0
    is a prescribed boundary; all actual prognostic wind levels are index 1:.
    """
    def __init__(self, config, grid):
        self.dt = float(config.dt_s)
        self.n = int(round(config.total_time_s / self.dt))
        if not np.isclose(self.n * self.dt, config.total_time_s, rtol=0, atol=1e-8):
            raise ValueError("The replay duration must be an integer number of timesteps.")
        self.duration = self.n * self.dt
        self.z = np.asarray(grid.z_primary[1:]).copy()
        self.sums = np.zeros((4, len(self.z)))
        self.squares = np.zeros_like(self.sums)
        self.calls = 0
        self.previous_state = self.previous_rhs = None
        self.initial = self.final = None
        self.step_residual_max = 0.0
        self.rhs_max = 0.0
        self.shear_work = np.zeros((3, len(self.z) - 1))
        self.bin_every = max(1, int(round(config.save_interval_s / self.dt)))
        self.bin_sum = np.zeros_like(self.sums)
        self.bins = []
        self.bin_start = 0
        self.bin_initial = None
        self.first_f = float(config.f_cor)

    def wrap(self, original):
        def observed(u, v, theta, k, epsilon, ustar_prev, theta_star_prev,
                     config, coefficients, grid):
            result = original(u, v, theta, k, epsilon, ustar_prev, theta_star_prev,
                              config, coefficients, grid)
            state = np.stack((np.asarray(u)[1:], np.asarray(v)[1:])).copy()
            if state.shape != (2, len(self.z)) or not np.all(np.isfinite(state)):
                raise RuntimeError("Invalid prognostic wind state in momentum recorder.")
            if self.calls > self.n:
                raise RuntimeError("Unexpected extra flux evaluation; solver interface changed.")
            if not np.isclose(config.dt_s, self.dt, rtol=0, atol=1e-14):
                raise RuntimeError("Variable time step requires a different recorder.")
            if self.previous_state is not None:
                actual = (state - self.previous_state) / self.dt
                residual = actual - self.previous_rhs
                self.step_residual_max = max(self.step_residual_max, float(np.max(np.abs(residual))))
            else:
                self.initial = state.copy()
                self.bin_initial = state.copy()
            if self.calls and (self.calls % self.bin_every == 0 or self.calls == self.n):
                duration = (self.calls - self.bin_start) * self.dt
                self.bins.append((self.bin_start * self.dt, self.calls * self.dt,
                                  self.bin_sum / duration,
                                  (state - self.bin_initial) / duration))
                self.bin_sum.fill(0.0)
                self.bin_initial = state.copy()
                self.bin_start = self.calls
            if self.calls == self.n:
                self.final = state.copy()
                self.calls += 1
                return result
            # These are precisely the stencils used in run_kepsilon_real.
            terms = np.stack((
                config.f_cor * (state[1] - config.vg),
                -config.f_cor * (state[0] - config.ug),
                -np.diff(np.asarray(result["uw"])) / config.dz_m,
                -np.diff(np.asarray(result["vw"])) / config.dz_m,
            ))
            if not np.all(np.isfinite(terms)):
                raise RuntimeError("Non-finite momentum terms.")
            rhs = terms[:2] + terms[2:]
            self.sums += self.dt * terms
            self.squares += self.dt * terms**2
            self.bin_sum += self.dt * terms
            self.rhs_max = max(self.rhs_max, float(np.max(np.abs(rhs))))
            # Adjacent-height shear budget: common forcing cancels. The third
            # contribution is the exact finite-step Euler energy increment.
            delta = np.diff(state, axis=1)
            dc = np.diff(terms[:2], axis=1)
            dturb = np.diff(terms[2:], axis=1)
            self.shear_work[0] += 2 * self.dt * np.sum(delta * dc, axis=0)
            self.shear_work[1] += 2 * self.dt * np.sum(delta * dturb, axis=0)
            self.shear_work[2] += self.dt**2 * np.sum((dc + dturb)**2, axis=0)
            self.previous_state = state
            self.previous_rhs = rhs
            self.calls += 1
            return result
        return observed

    def finish(self):
        if self.calls != self.n + 1 or self.final is None:
            raise RuntimeError("Incomplete replay: cannot report a full-hour mean.")
        mean = self.sums / self.duration
        mean2 = self.squares / self.duration
        endpoint = (self.final - self.initial) / self.duration
        rhs = mean[:2] + mean[2:]
        residual = endpoint - rhs
        tolerance = 1e-9 + 1e-8 * self.rhs_max
        if self.step_residual_max > tolerance or np.max(np.abs(residual)) > tolerance:
            raise RuntimeError("Momentum budget does not close against actual solver updates: "
                               f"max step residual={self.step_residual_max:.3e} m s^-2. "
                               "Inspect the solver version/stencil before interpreting the plot.")
        profile = {"z_m": self.z}
        for i, key in enumerate(("Cu", "Cv", "Tu", "Tv")):
            profile["mean_" + key] = mean[i]
            profile["time_rms_" + key] = np.sqrt(mean2[i])
        for i, comp in enumerate(("u", "v")):
            profile["mean_RHS" + comp] = rhs[i]
            profile["endpoint_d" + comp + "_dt"] = endpoint[i]
            profile["residual_" + comp] = residual[i]
            profile[comp + "_initial"] = self.initial[i]
            profile[comp + "_final"] = self.final[i]
        return profile

    def shear_frame(self):
        a = np.sum(np.diff(self.initial, axis=1)**2, axis=0)
        b = np.sum(np.diff(self.final, axis=1)**2, axis=0)
        return pd.DataFrame({
            "lower_z_m": self.z[:-1], "upper_z_m": self.z[1:],
            "initial_wind_difference_squared_m2_s2": a,
            "final_wind_difference_squared_m2_s2": b,
            "coriolis_integrated_shear_work_m2_s2": self.shear_work[0],
            "turbulent_integrated_shear_work_m2_s2": self.shear_work[1],
            "euler_finite_step_increment_m2_s2": self.shear_work[2],
            "shear_budget_residual_m2_s2": b - a - self.shear_work.sum(axis=0),
        })

    def bin_frame(self):
        frames = []
        for start, end, mean, actual in self.bins:
            data = {"z_m": self.z, "start_s": start, "end_s": end}
            for i, key in enumerate(("Cu", "Cv", "Tu", "Tv")):
                data["mean_" + key] = mean[i]
            for i, key in enumerate(("u", "v")):
                data["endpoint_d" + key + "_dt"] = actual[i]
                data["residual_" + key] = actual[i] - mean[i] - mean[i + 2]
            frames.append(pd.DataFrame(data))
        return pd.concat(frames, ignore_index=True)


def run_observed(base, real, config, coefficients, real_input, rc):
    recorder = MomentumRecorder(config, base.build_grid(config))
    original = base.compute_fluxes
    base.compute_fluxes = recorder.wrap(original)
    try:
        output = real.run_kepsilon_real(config, coefficients, real_input, rc)
    finally:
        base.compute_fluxes = original
    profile = recorder.finish()
    return output, recorder, profile


def band_statistics(recorder, profile):
    rows = []
    for lo, hi in ((0.0, 100.0), (30.0, 100.0), (100.0, 400.0)):
        mask = (recorder.z >= lo) & (recorder.z <= hi)
        if not mask.any():
            continue
        mean = recorder.sums[:, mask] / recorder.duration
        mean2 = recorder.squares[:, mask] / recorder.duration
        rms_c = float(np.sqrt(np.mean(mean2[0] + mean2[1])))
        rms_t = float(np.sqrt(np.mean(mean2[2] + mean2[3])))
        signed_c = float(np.sqrt(np.mean(mean[0]**2 + mean[1]**2)))
        signed_t = float(np.sqrt(np.mean(mean[2]**2 + mean[3]**2)))
        rows.append({
            "requested_lower_m": lo, "requested_upper_m": hi,
            "actual_lower_m": float(recorder.z[mask].min()),
            "actual_upper_m": float(recorder.z[mask].max()), "n_levels": int(mask.sum()),
            "space_time_vector_rms_C_m_s2": rms_c,
            "space_time_vector_rms_T_m_s2": rms_t,
            "space_time_rms_T_over_C": rms_t / rms_c if rms_c > 0 else np.nan,
            "signed_mean_profile_rms_T_over_C": signed_t / signed_c if signed_c > 0 else np.nan,
            "max_mean_closure_residual_m_s2": float(max(np.max(np.abs(profile["residual_u"][mask])),
                                                        np.max(np.abs(profile["residual_v"][mask])))),
            "max_step_closure_residual_m_s2": recorder.step_residual_max,
        })
    return rows


def check_wind_coordinates(ds, real, sel):
    """Require earth-referenced winds to match the diagnosed pressure force."""
    available = [name in ds for name in ("COSALPHA", "SINALPHA")]
    if any(available) and not all(available):
        raise ValueError("Wind rotation requires both COSALPHA and SINALPHA; only one is present.")
    if all(available):
        for name in ("COSALPHA", "SINALPHA"):
            if set(ds[name].dims) - {"Time"} != {"south_north", "west_east"}:
                raise ValueError(f"{name} must use horizontal mass-grid dimensions.")
        cos_a, sin_a = real._rotation_fields(ds, sel)
        norm2 = (cos_a**2 + sin_a**2)[sel["mask2d"]]
        if not np.all(np.isfinite(norm2)) or not np.allclose(norm2, 1, rtol=0, atol=1e-3):
            raise ValueError("Invalid COSALPHA/SINALPHA values on selected wind cells.")
        return {"method": "COSALPHA/SINALPHA"}

    # The original adapter uses identity rotation when both fields are absent.
    # Permit that only when actual local grid directions are aligned with east/north.
    lat = real._first_2d(ds, "XLAT")
    lon = real._first_2d(ds, "XLONG")
    jj, ii = (np.argwhere(sel["mask2d"]) + [sel["j0"], sel["i0"]]).T
    cos_lat = np.cos(np.deg2rad(lat[jj, ii]))
    wrap = lambda delta: (delta + 180.0) % 360.0 - 180.0
    ei = cos_lat * wrap(lon[jj, ii+1] - lon[jj, ii-1])
    ni = lat[jj, ii+1] - lat[jj, ii-1]
    ej = cos_lat * wrap(lon[jj+1, ii] - lon[jj-1, ii])
    nj = lat[jj+1, ii] - lat[jj-1, ii]
    with np.errstate(divide="ignore", invalid="ignore"):
        deviations = np.concatenate((np.abs(ni) / np.hypot(ei, ni),
                                     np.abs(ej) / np.hypot(ej, nj)))
    if (not np.all(np.isfinite(deviations)) or not np.all(ei > 0)
            or not np.all(nj > 0) or np.max(deviations) > 1e-3):
        raise ValueError("COSALPHA/SINALPHA are absent and the selected grid is not aligned "
                         "with east/north. Retain these rotation fields in the WRF file; "
                         "grid-relative winds cannot be combined with earth-relative pressure forcing.")
    return {"method": "identity; grid alignment checked from XLAT/XLONG",
            "max_axis_deviation_sine": float(np.max(deviations)),
            "alignment_tolerance_sine": 1e-3}


def check_selected_wind_faces(ds, sel, segment):
    """Check the actual U/V slices used by extract_wrf_mass_state.

    Cropping can remove outer faces without removing the corresponding mass
    dimension. Interior cells are still usable if both bracketing faces remain.
    As in the original adapter, mass and staggered indices must share the same
    crop origin. Equal dimension lengths do NOT mean winds are destaggered.
    """
    i0, i1 = int(sel["i0"]), int(sel["i1"])
    j0, j1 = int(sel["j0"]), int(sel["j1"])
    nu = int(ds["U"].sizes["west_east_stag"])
    nv = int(ds["V"].sizes["south_north_stag"])
    if i1 + 1 > nu:
        raise ValueError(
            f"S{segment}: U faces are insufficient for mass columns [{i0}:{i1}). "
            f"Need west_east_stag indices {i0} through {i1} inclusive, "
            f"but length={nu} (last index={nu-1}). Retain the missing face "
            "in the cropped WRF file; no padding or extrapolation is applied.")
    if j1 + 1 > nv:
        raise ValueError(
            f"S{segment}: V faces are insufficient for mass rows [{j0}:{j1}). "
            f"Need south_north_stag indices {j0} through {j1} inclusive, "
            f"but length={nv} (last index={nv-1}). Retain the missing face "
            "in the cropped WRF file; no padding or extrapolation is applied.")
    return {"mass_i_slice": [i0, i1], "mass_j_slice": [j0, j1],
            "u_face_i_slice": [i0, i1+1], "v_face_j_slice": [j0, j1+1],
            "slice_stop_exclusive": True,
            "crop_origin_assumption": "mass and staggered index origins remain aligned"}


def validate_wrf_inputs(settings, real):
    """Check the supplied WRF layout and requested records before any replay.

    Dimensions are read by name; 39/40 levels and 101 x 111 cells are supported
    without hard-coding them. Actual finite-value and vertical-stencil checks
    remain in the original input preparation / pressure-gradient calculation.
    """
    mass = {"bottom_top", "south_north", "west_east"}
    interface = {"bottom_top_stag", "south_north", "west_east"}
    horizontal = {"south_north", "west_east"}
    required = {
        "P": mass, "PB": mass, "T": mass,
        "PH": interface, "PHB": interface,
        "HGT": horizontal, "XLAT": horizontal, "XLONG": horizontal,
        "U": {"bottom_top", "south_north", "west_east_stag"},
        "V": {"bottom_top", "south_north_stag", "west_east"},
        "U10": horizontal, "V10": horizontal,
        "TSK": horizontal, "T2": horizontal, "PSFC": horizontal,
    }
    edges = np.linspace(47.2, 51.7, 6)
    reports = []
    for job in settings["cases"]:
        with real.xr.open_dataset(job["wrf"], decode_times=False, mask_and_scale=True) as ds:
            missing = [name for name in (*required, "TKE_PBL") if name not in ds]
            if missing:
                raise ValueError(f"{Path(job['wrf']).name}: missing WRF inputs {missing}.")
            for name, dims in required.items():
                found = set(ds[name].dims) - {"Time"}
                if found != dims:
                    raise ValueError(f"{name}: expected dimensions {sorted(dims)} with optional Time; got {ds[name].dims}.")
            if "QVAPOR" in ds and set(ds["QVAPOR"].dims) - {"Time"} != mass:
                raise ValueError("QVAPOR must use the WRF mass-level dimensions.")
            if set(ds["TKE_PBL"].dims) - {"Time"} not in (mass, interface):
                raise ValueError("TKE_PBL must use mass or interface vertical levels.")
            sizes = ds.sizes
            # Full-column heights use all vertical interfaces, so +1 remains
            # necessary vertically. Horizontally only selected U/V faces are
            # read; cropped files need not satisfy a domain-wide +1 rule.
            if sizes["bottom_top_stag"] != sizes["bottom_top"] + 1:
                raise ValueError("WRF dimension bottom_top_stag must have one more point than "
                                 f"bottom_top; got {sizes['bottom_top_stag']} and {sizes['bottom_top']}.")
            times = real.decode_wrf_times(ds)
            if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
                raise ValueError("WRF timestamps must be finite, unique and increasing.")
            for hour in job["hours"]:
                start = pd.Timestamp(job["date"], tz="UTC") + pd.Timedelta(hours=hour)
                if start not in times or start + pd.Timedelta(hours=1) not in times:
                    raise ValueError(f"{job['date']} {hour:02d} UTC: exact start/end records are required.")
            segments = []
            for segment in settings["segments"]:
                rc = replace(real.REAL_CASE, target_lat_deg=20.0, lat_half_width_cells=1,
                             lon_min_deg=float(edges[segment-1]) + (1e-7 if segment > 1 else 0),
                             lon_max_deg=float(edges[segment]))
                sel = real.wrf_spatial_selection(ds, rc)
                wind_faces = check_selected_wind_faces(ds, sel, segment)
                centres = np.argwhere(sel["mask2d"]) + [sel["j0"], sel["i0"]]
                if ((centres[:, 0] == 0) | (centres[:, 0] == sizes["south_north"]-1)
                        | (centres[:, 1] == 0) | (centres[:, 1] == sizes["west_east"]-1)).any():
                    raise ValueError(f"S{segment} reaches the file boundary; pressure gradients need one neighbour on every side.")
                rotation = check_wind_coordinates(ds, real, sel)
                segments.append({"segment_id": segment, "cell_count": len(centres),
                                 "wind_coordinates": rotation, "wind_face_coverage": wind_faces})
            report = {"wrf_file": str(job["wrf"]), "date": job["date"],
                      "dimensions": dict(sizes), "qvapor_present": "QVAPOR" in ds,
                      "requested_hours": job["hours"], "segments": segments,
                      "checks": "field dimensions, vertical interfaces, timestamp coverage, selected U/V faces, selected-cell pressure neighbours, wind coordinates"}
            reports.append(report)
            print(f"[WRF OK] {Path(job['wrf']).name}: {len(times)} times, "
                  f"{sizes['bottom_top']}/{sizes['bottom_top_stag']} mass/interface levels, "
                  f"{sizes['south_north']} x {sizes['west_east']} cells, "
                  f"QVAPOR={'yes' if 'QVAPOR' in ds else 'no (dry density)'}. "
                  f"Requested hours: {job['hours']}", flush=True)
            print(f"  Wind-face coverage: west_east_stag={sizes['west_east_stag']}, "
                  f"south_north_stag={sizes['south_north_stag']}; selected U/V slices checked.", flush=True)
            print("  Wind coordinates: " + "; ".join(
                f"S{s['segment_id']}: {s['wind_coordinates']['method']}" for s in segments), flush=True)
    return reports

