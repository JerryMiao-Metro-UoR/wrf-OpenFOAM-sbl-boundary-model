# -*- coding: utf-8 -*-
"""
Three-model real-WRF SBL comparison
===================================

This file keeps the turbulence closures in
    somrath_cuxart_three_model_full_time_comparison.py
unchanged, and replaces only the idealised GABLS1 input/forcing entry with a
real WRF-derived SBL case.

Target real case
----------------
WRF source:
    wrfout_d01_2024-01-01_00_00_00_trimmed.nc

Spatial slice:
    target latitude ~20 deg N
    longitude 47.2--48.3 deg E
    default latitude corridor = nearest WRF row to 20 N +/- 1 row

UTC interval:
    2024-01-01 17:00 UTC -- 22:00 UTC
    This is UTC, NOT local time.

ERA5 roughness:
    data_stream-mnth_stepType-avgua.nc
        monthly mean by hour of day; used as the time-varying z0 source
        for 17--22 UTC.
    data_stream-moda_stepType-avgua.nc
        monthly mean of daily means; used as a reference/QC value and as
        fallback if an mnth hourly value is invalid.

Three turbulence routes
-----------------------
1. "k-e"      : original Somrath Table 3.1 coefficients
2. "modified" : calibrated coefficients
3. "QNSE"     : fixed QNSE closure

The three routes receive exactly the same:
    - WRF-derived initial u, v, theta and TKE profiles
    - real-case latitude/Coriolis parameter
    - WRF-derived surface-potential-temperature forcing
    - ERA5 surface roughness forcing
    - WRF pressure-gradient-derived geostrophic forcing

Important interpretation
------------------------
This diagnostic revision obtains the geostrophic forcing from WRF pressure
gradients at the configured reference height (default: 400 m AGL). Each local
horizontal stencil is evaluated on one common MSL height, not along terrain-
following levels. The segment-mean pressure acceleration defines u_g/v_g;
the resulting forcing remains height independent within the reduced column.

The WRF file is not embedded in this script.  Edit REAL_CASE below if your
local paths differ.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Any
import json
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

try:
    import h5py
except Exception:  # optional fallback for ERA5 HDF5/netCDF4 files
    h5py = None

import somrath_cuxart_three_model_full_time_comparison as base
from wrf_pressure_gradient import diagnose_geostrophic


# =============================================================================
# 1. REAL-CASE ENTRY POINT -- NORMAL EDITS SHOULD BE MADE HERE
# =============================================================================

@dataclass(frozen=True)
class RealCaseConfig:
    wrf_file: str = (
        r"C:\Users\zaish\Desktop\dissertation\WRF"
        r"\wrfout_d01_2024-01-01_00_00_00_trimmed.nc"
    )

    era5_mnth_roughness_file: str = (
        r"C:\Users\zaish\Desktop\dissertation\WRF"
        r"\data_stream-mnth_stepType-avgua.nc"
    )
    era5_moda_roughness_file: str = (
        r"C:\Users\zaish\Desktop\dissertation\WRF"
        r"\data_stream-moda_stepType-avgua.nc"
    )

    start_utc: str = "2024-01-01 17:00:00"
    end_utc: str = "2024-01-01 22:00:00"

    target_lat_deg: float = 20.0
    lon_min_deg: float = 47.2
    lon_max_deg: float = 48.3

    # Mirrors the earlier 3-row macro slice: nearest 20-N row +/- 1 WRF row.
    lat_half_width_cells: int = 1

    # The reduced column remains 400 m deep so the calibrated coefficients are
    # not simultaneously exposed to a new grid/domain calibration.
    domain_height_m: float = 400.0
    dz_m: float = 6.25
    # Real WRF profiles can keep diffusivities near the 24 m2/s cap.
    # With dz=6.25 m, dt=0.8 s gives K*dt/dz^2=0.49152, almost the
    # explicit-diffusion stability limit 0.5. Use 0.2 s for this case.
    dt_s: float = 0.2
    save_interval_s: float = 60.0
    diagnostic_height_max_m: float = 400.0

    # Diagnose WRF pressure gradients at this AGL reference height. Stencil
    # neighbours are sampled at the center cell's MSL height, then the mean
    # pressure acceleration defines the height-independent column u_g/v_g.
    large_scale_wind_reference_height_m: float = 400.0
    time_varying_large_scale_wind: bool = True

    # WRF TSK+PSFC is converted to surface potential temperature and used
    # directly instead of the idealised constant -0.25 K h^-1 cooling.
    time_varying_surface_theta: bool = True

    # mnth gives the hour-of-day roughness; moda remains QC/fallback.
    time_varying_roughness: bool = True

    # Spatial statistics.
    atmospheric_spatial_statistic: str = "mean"   # "mean" or "median"
    roughness_spatial_statistic: str = "median"   # "mean" or "median"

    # Initial epsilon for the two k-epsilon integrations.
    # Default to the same Blackadar-form estimate used during calibration.
    # WRF EL_PBL can still be selected as a sensitivity test, but EL_PBL
    # is not epsilon and may contain zero/small scheme-boundary values.
    epsilon_initialization: str = "blackadar"

    output_directory: str = "three_model_real_wrf_sbl_comparison_v4"
    show_figures: bool = False


REAL_CASE = RealCaseConfig()


# =============================================================================
# 2. DATA CONTAINERS
# =============================================================================

@dataclass
class RealCaseInput:
    forcing_time_s: np.ndarray
    forcing_time_utc: np.ndarray

    surface_theta_k: np.ndarray
    z0_m: np.ndarray
    z0_moda_reference_m: float

    # Legacy attribute names retained for compatibility with the integrator;
    # these arrays now contain pressure-gradient geostrophic winds.
    ug_proxy_m_s: np.ndarray
    vg_proxy_m_s: np.ndarray

    wrf_u10_m_s: np.ndarray
    wrf_v10_m_s: np.ndarray
    wrf_hfx_w_m2: np.ndarray
    wrf_pblh_m: np.ndarray
    wrf_tsk_k: np.ndarray
    wrf_t2_k: np.ndarray
    wrf_theta2_k: np.ndarray

    initial_u: np.ndarray
    initial_v: np.ndarray
    initial_theta: np.ndarray
    initial_k: np.ndarray
    initial_epsilon: np.ndarray
    initial_theta_surface: float

    actual_lat_mean_deg: float
    actual_lat_min_deg: float
    actual_lat_max_deg: float
    actual_lon_min_deg: float
    actual_lon_max_deg: float
    selected_cell_count: int

    initial_native_height_m: np.ndarray
    initial_native_u_m_s: np.ndarray
    initial_native_v_m_s: np.ndarray
    initial_native_theta_k: np.ndarray
    initial_native_tke_m2_s2: np.ndarray
    initial_native_el_m: np.ndarray

    metadata: dict[str, Any]


# =============================================================================
# 3. FILE / TIME / COORDINATE HELPERS
# =============================================================================

def resolve_input_path(configured_path: str) -> Path:
    """Resolve a configured path, then try basename beside this script/CWD."""
    configured = Path(configured_path)
    candidates = [
        configured,
        Path.cwd() / configured.name,
        Path(__file__).resolve().parent / configured.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Input file not found. Tried:\n  "
        + "\n  ".join(str(candidate) for candidate in candidates)
    )


def _first_2d(ds: xr.Dataset, name: str) -> np.ndarray:
    arr = ds[name]
    if "Time" in arr.dims:
        arr = arr.isel(Time=0)
    return np.asarray(arr.values, dtype=np.float64)


def decode_wrf_times(ds: xr.Dataset) -> pd.DatetimeIndex:
    """Decode the standard WRF Times variable and treat it explicitly as UTC."""
    if "Times" in ds.variables:
        raw = np.asarray(ds["Times"].values)
        strings: list[str] = []

        if raw.ndim == 2:
            for row in raw:
                chars = []
                for value in row:
                    if isinstance(value, (bytes, np.bytes_)):
                        chars.append(value.decode("utf-8"))
                    else:
                        chars.append(str(value))
                strings.append("".join(chars).strip())
        elif raw.ndim == 1:
            for value in raw:
                if isinstance(value, (bytes, np.bytes_)):
                    strings.append(value.decode("utf-8").strip())
                else:
                    strings.append(str(value).strip())
        else:
            raise ValueError("Unsupported WRF Times array shape.")

        times = pd.to_datetime(
            strings,
            format="%Y-%m-%d_%H:%M:%S",
            utc=True,
            errors="raise",
        )
        return pd.DatetimeIndex(times)

    if "XTIME" in ds.variables:
        xtime = np.asarray(ds["XTIME"].values, dtype=float)
        start = ds.attrs.get("SIMULATION_START_DATE")
        if start is None:
            raise ValueError(
                "WRF XTIME exists but SIMULATION_START_DATE is missing."
            )
        start_ts = pd.Timestamp(
            str(start).replace("_", " "),
            tz="UTC",
        )
        return pd.DatetimeIndex(
            start_ts + pd.to_timedelta(xtime, unit="m")
        )

    raise KeyError("Neither WRF Times nor XTIME was found.")


def _utc_timestamp(text: str) -> pd.Timestamp:
    ts = pd.Timestamp(text)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def selected_time_indices(
    times: pd.DatetimeIndex,
    rc: RealCaseConfig,
) -> np.ndarray:
    start = _utc_timestamp(rc.start_utc)
    end = _utc_timestamp(rc.end_utc)

    indices = np.where((times >= start) & (times <= end))[0]
    if indices.size < 2:
        raise ValueError(
            f"Need at least two WRF times in {start}--{end}; "
            f"found {indices.size}."
        )

    first_delta = abs((times[indices[0]] - start).total_seconds())
    last_delta = abs((times[indices[-1]] - end).total_seconds())
    if first_delta > 1800 or last_delta > 1800:
        raise ValueError(
            "WRF timestamps do not adequately cover the requested "
            "17--22 UTC window."
        )
    return indices


def wrf_spatial_selection(
    ds: xr.Dataset,
    rc: RealCaseConfig,
) -> dict[str, Any]:
    lat = _first_2d(ds, "XLAT")
    lon = _first_2d(ds, "XLONG")
    lon = np.where(lon > 180.0, lon - 360.0, lon)

    row_lat = np.nanmedian(lat, axis=1)
    center_j = int(np.nanargmin(np.abs(row_lat - rc.target_lat_deg)))
    j0 = max(0, center_j - rc.lat_half_width_cells)
    j1 = min(lat.shape[0], center_j + rc.lat_half_width_cells + 1)

    row_lon = lon[j0:j1, :]
    candidate_columns = np.where(
        np.any(
            (row_lon >= rc.lon_min_deg)
            & (row_lon <= rc.lon_max_deg),
            axis=0,
        )
    )[0]
    if candidate_columns.size == 0:
        raise ValueError(
            "No WRF grid columns fall inside the requested longitude range "
            f"{rc.lon_min_deg}--{rc.lon_max_deg} E."
        )

    i0 = int(candidate_columns.min())
    i1 = int(candidate_columns.max()) + 1

    lat_sub = lat[j0:j1, i0:i1]
    lon_sub = lon[j0:j1, i0:i1]
    mask = (
        (lon_sub >= rc.lon_min_deg)
        & (lon_sub <= rc.lon_max_deg)
    )

    if "LANDMASK" in ds.variables:
        land = _first_2d(ds, "LANDMASK")[j0:j1, i0:i1] >= 0.5
        mask &= land

    if np.count_nonzero(mask) == 0:
        raise ValueError("The requested WRF slice contains no selected land cells.")

    return {
        "center_j": center_j,
        "j0": j0,
        "j1": j1,
        "i0": i0,
        "i1": i1,
        "mask2d": mask,
        "lat_sub": lat_sub,
        "lon_sub": lon_sub,
        "actual_lat_mean_deg": float(np.nanmean(lat_sub[mask])),
        "actual_lat_min_deg": float(np.nanmin(lat_sub[mask])),
        "actual_lat_max_deg": float(np.nanmax(lat_sub[mask])),
        "actual_lon_min_deg": float(np.nanmin(lon_sub[mask])),
        "actual_lon_max_deg": float(np.nanmax(lon_sub[mask])),
        "selected_cell_count": int(np.count_nonzero(mask)),
    }


def _spatial_reduce(
    array: np.ndarray,
    mask2d: np.ndarray,
    method: str,
) -> np.ndarray:
    """Reduce the last two dimensions using the same 2-D selection mask."""
    values = np.asarray(array, dtype=np.float64)
    if values.shape[-2:] != mask2d.shape:
        raise ValueError(
            f"Spatial shape mismatch: array {values.shape[-2:]}, "
            f"mask {mask2d.shape}."
        )
    flat = values[..., mask2d]
    if method == "mean":
        return np.nanmean(flat, axis=-1)
    if method == "median":
        return np.nanmedian(flat, axis=-1)
    raise ValueError("Spatial statistic must be 'mean' or 'median'.")


def _rotation_fields(
    ds: xr.Dataset,
    sel: dict[str, Any],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if "COSALPHA" not in ds.variables or "SINALPHA" not in ds.variables:
        return None, None
    cos_a = _first_2d(ds, "COSALPHA")[
        sel["j0"]:sel["j1"], sel["i0"]:sel["i1"]
    ]
    sin_a = _first_2d(ds, "SINALPHA")[
        sel["j0"]:sel["j1"], sel["i0"]:sel["i1"]
    ]
    return cos_a, sin_a


def rotate_grid_to_earth(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    cos_a: np.ndarray | None,
    sin_a: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if cos_a is None or sin_a is None:
        return u_grid, v_grid
    while cos_a.ndim < u_grid.ndim:
        cos_a = cos_a[None, ...]
        sin_a = sin_a[None, ...]
    u_earth = u_grid * cos_a - v_grid * sin_a
    v_earth = v_grid * cos_a + u_grid * sin_a
    return u_earth, v_earth


# def _t00_value(ds: xr.Dataset) -> float:
#     if "T00" in ds.variables:
#         values = np.asarray(ds["T00"].values, dtype=np.float64)
#         return float(np.nanmean(values))
#     return float(ds.attrs.get("T00", 300.0))

WRF_THETA_REFERENCE_K = 300.0


def _t00_value(ds: xr.Dataset) -> float:
    """WRF T is perturbation potential temperature relative to 300 K."""
    return WRF_THETA_REFERENCE_K


# =============================================================================
# 4. WRF VERTICAL/SURFACE EXTRACTION
# =============================================================================

def extract_wrf_mass_state(
    ds: xr.Dataset,
    time_index: int,
    sel: dict[str, Any],
) -> dict[str, np.ndarray | None]:
    j0, j1 = sel["j0"], sel["j1"]
    i0, i1 = sel["i0"], sel["i1"]

    ph = np.asarray(
        ds["PH"].isel(
            Time=time_index,
            south_north=slice(j0, j1),
            west_east=slice(i0, i1),
        ).values,
        dtype=np.float64,
    )
    phb = np.asarray(
        ds["PHB"].isel(
            Time=time_index,
            south_north=slice(j0, j1),
            west_east=slice(i0, i1),
        ).values,
        dtype=np.float64,
    )
    z_w = (ph + phb) / 9.81
    z_msl = 0.5 * (z_w[:-1] + z_w[1:])

    hgt = _first_2d(ds, "HGT")[j0:j1, i0:i1]
    h_agl = z_msl - hgt[None, :, :]

    theta = np.asarray(
        ds["T"].isel(
            Time=time_index,
            south_north=slice(j0, j1),
            west_east=slice(i0, i1),
        ).values,
        dtype=np.float64,
    ) + _t00_value(ds)

    # U destagger in west_east.
    u_stag = np.asarray(
        ds["U"].isel(
            Time=time_index,
            south_north=slice(j0, j1),
            west_east_stag=slice(i0, i1 + 1),
        ).values,
        dtype=np.float64,
    )
    u_grid = 0.5 * (u_stag[..., :-1] + u_stag[..., 1:])

    # V destagger in south_north.
    v_stag = np.asarray(
        ds["V"].isel(
            Time=time_index,
            south_north_stag=slice(j0, j1 + 1),
            west_east=slice(i0, i1),
        ).values,
        dtype=np.float64,
    )
    v_grid = 0.5 * (v_stag[..., :-1, :] + v_stag[..., 1:, :])

    cos_a, sin_a = _rotation_fields(ds, sel)
    u_earth, v_earth = rotate_grid_to_earth(
        u_grid, v_grid, cos_a, sin_a
    )

    tke = None
    if "TKE_PBL" in ds.variables:
        raw = np.asarray(
            ds["TKE_PBL"].isel(
                Time=time_index,
                south_north=slice(j0, j1),
                west_east=slice(i0, i1),
            ).values,
            dtype=np.float64,
        )
        # The user's screening code shows TKE_PBL on bottom_top_stag.
        if raw.shape[0] == h_agl.shape[0] + 1:
            tke = 0.5 * (raw[:-1] + raw[1:])
        else:
            tke = raw[: h_agl.shape[0]]

    el = None
    if "EL_PBL" in ds.variables:
        raw = np.asarray(
            ds["EL_PBL"].isel(
                Time=time_index,
                south_north=slice(j0, j1),
                west_east=slice(i0, i1),
            ).values,
            dtype=np.float64,
        )
        if raw.shape[0] == h_agl.shape[0] + 1:
            el = 0.5 * (raw[:-1] + raw[1:])
        else:
            el = raw[: h_agl.shape[0]]

    return {
        "h_agl": h_agl,
        "theta": theta,
        "u": u_earth,
        "v": v_earth,
        "tke": tke,
        "el": el,
    }


def extract_surface_2d(
    ds: xr.Dataset,
    name: str,
    time_indices: np.ndarray,
    sel: dict[str, Any],
) -> np.ndarray:
    """Return a WRF surface field on the selected rectangle without reduction."""
    if name not in ds.variables:
        return np.full(
            (
                len(time_indices),
                sel["j1"] - sel["j0"],
                sel["i1"] - sel["i0"],
            ),
            np.nan,
            dtype=float,
        )
    return np.asarray(
        ds[name].isel(
            Time=time_indices,
            south_north=slice(sel["j0"], sel["j1"]),
            west_east=slice(sel["i0"], sel["i1"]),
        ).values,
        dtype=np.float64,
    )


def extract_surface_field(
    ds: xr.Dataset,
    name: str,
    time_indices: np.ndarray,
    sel: dict[str, Any],
    method: str,
) -> np.ndarray:
    if name not in ds.variables:
        return np.full(time_indices.size, np.nan)
    arr = np.asarray(
        ds[name].isel(
            Time=time_indices,
            south_north=slice(sel["j0"], sel["j1"]),
            west_east=slice(sel["i0"], sel["i1"]),
        ).values,
        dtype=np.float64,
    )
    return np.asarray(
        _spatial_reduce(arr, sel["mask2d"], method),
        dtype=np.float64,
    )


def extract_rotated_u10_v10(
    ds: xr.Dataset,
    time_indices: np.ndarray,
    sel: dict[str, Any],
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    u10 = np.asarray(
        ds["U10"].isel(
            Time=time_indices,
            south_north=slice(sel["j0"], sel["j1"]),
            west_east=slice(sel["i0"], sel["i1"]),
        ).values,
        dtype=np.float64,
    )
    v10 = np.asarray(
        ds["V10"].isel(
            Time=time_indices,
            south_north=slice(sel["j0"], sel["j1"]),
            west_east=slice(sel["i0"], sel["i1"]),
        ).values,
        dtype=np.float64,
    )
    cos_a, sin_a = _rotation_fields(ds, sel)
    u10, v10 = rotate_grid_to_earth(u10, v10, cos_a, sin_a)
    return (
        np.asarray(_spatial_reduce(u10, sel["mask2d"], method)),
        np.asarray(_spatial_reduce(v10, sel["mask2d"], method)),
    )


def surface_potential_temperature(
    tsk_k: np.ndarray,
    psfc_pa: np.ndarray,
) -> np.ndarray:
    """Convert WRF skin temperature to a potential-temperature boundary."""
    rd_over_cp = 287.0 / 1004.0
    result = np.asarray(tsk_k, dtype=float).copy()
    valid = (
        np.isfinite(tsk_k)
        & np.isfinite(psfc_pa)
        & (psfc_pa > 1000.0)
    )
    result[valid] = (
        tsk_k[valid]
        * (100000.0 / psfc_pa[valid]) ** rd_over_cp
    )
    return result


# =============================================================================
# 5. PROFILE INTERPOLATION TO THE 1-D MODEL GRID
# =============================================================================

def _column_interp(
    heights: np.ndarray,
    values: np.ndarray,
    target_z: np.ndarray,
    anchor_z: np.ndarray | None = None,
    anchor_values: np.ndarray | None = None,
) -> np.ndarray:
    z = np.asarray(heights, dtype=float)
    x = np.asarray(values, dtype=float)

    valid = np.isfinite(z) & np.isfinite(x)
    z = z[valid]
    x = x[valid]

    if anchor_z is not None and anchor_values is not None:
        az = np.asarray(anchor_z, dtype=float)
        av = np.asarray(anchor_values, dtype=float)
        good = np.isfinite(az) & np.isfinite(av)
        z = np.concatenate([az[good], z])
        x = np.concatenate([av[good], x])

    if z.size < 2:
        return np.full_like(target_z, np.nan, dtype=float)

    order = np.argsort(z)
    z = z[order]
    x = x[order]

    unique_z, unique_index = np.unique(z, return_index=True)
    x = x[unique_index]
    z = unique_z

    if z.size < 2:
        return np.full_like(target_z, x[0], dtype=float)

    return np.interp(
        target_z,
        z,
        x,
        left=x[0],
        right=x[-1],
    )


def interpolate_spatial_profile(
    heights_3d: np.ndarray,
    field_3d: np.ndarray,
    mask2d: np.ndarray,
    target_z: np.ndarray,
    spatial_method: str,
    surface_anchor: np.ndarray | float | None = None,
    surface_anchor_height_m: float = 0.0,
) -> np.ndarray:
    profiles = []
    for jj, ii in zip(*np.where(mask2d)):
        if surface_anchor is None:
            anchor_z = None
            anchor_x = None
        else:
            anchor_z = np.array([surface_anchor_height_m], dtype=float)
            if np.ndim(surface_anchor) == 0:
                value = float(surface_anchor)
            else:
                value = float(np.asarray(surface_anchor)[jj, ii])
            anchor_x = np.array([value], dtype=float)

        profiles.append(
            _column_interp(
                heights_3d[:, jj, ii],
                field_3d[:, jj, ii],
                target_z,
                anchor_z,
                anchor_x,
            )
        )

    stack = np.stack(profiles, axis=0)
    if spatial_method == "mean":
        return np.nanmean(stack, axis=0)
    if spatial_method == "median":
        return np.nanmedian(stack, axis=0)
    raise ValueError("Spatial statistic must be 'mean' or 'median'.")


def interpolate_theta_with_surface_and_2m(
    heights_3d: np.ndarray,
    theta_3d: np.ndarray,
    mask2d: np.ndarray,
    target_z: np.ndarray,
    spatial_method: str,
    theta_surface_2d: np.ndarray,
    theta2_2d: np.ndarray,
) -> np.ndarray:
    """Interpolate WRF theta using the observed near-surface 0 m and 2 m anchors.

    The earlier adapter used only TSK-derived theta at z=0 plus the first WRF
    mass level.  That can erase a shallow stable inversion because the first
    WRF mass level may be tens of metres AGL.  The SBL screening itself used
    T2-TSK, so the model input must retain the T2 information.
    """
    profiles = []
    for jj, ii in zip(*np.where(mask2d)):
        anchor_z = np.array([0.0, 2.0], dtype=float)
        anchor_x = np.array(
            [
                float(theta_surface_2d[jj, ii]),
                float(theta2_2d[jj, ii]),
            ],
            dtype=float,
        )
        profiles.append(
            _column_interp(
                heights_3d[:, jj, ii],
                theta_3d[:, jj, ii],
                target_z,
                anchor_z=anchor_z,
                anchor_values=anchor_x,
            )
        )

    stack = np.stack(profiles, axis=0)
    if spatial_method == "mean":
        return np.nanmean(stack, axis=0)
    if spatial_method == "median":
        return np.nanmedian(stack, axis=0)
    raise ValueError("Spatial statistic must be 'mean' or 'median'.")


def native_spatial_profile(
    heights_3d: np.ndarray,
    field_3d: np.ndarray,
    mask2d: np.ndarray,
    spatial_method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a compact native-level mean/median profile for input plotting."""
    h = _spatial_reduce(
        np.moveaxis(heights_3d, 0, 0),
        mask2d,
        spatial_method,
    )
    x = _spatial_reduce(
        np.moveaxis(field_3d, 0, 0),
        mask2d,
        spatial_method,
    )
    valid = np.isfinite(h) & np.isfinite(x)
    return np.asarray(h[valid]), np.asarray(x[valid])


# =============================================================================
# 6. ERA5 ROUGHNESS
# =============================================================================

def _read_era5_arrays(path: Path) -> dict[str, np.ndarray]:
    """Read latitude, longitude, fsr, valid_time using xarray or h5py."""
    try:
        with xr.open_dataset(path) as ds:
            result = {
                "latitude": np.asarray(ds["latitude"].values, dtype=float),
                "longitude": np.asarray(ds["longitude"].values, dtype=float),
                "fsr": np.asarray(ds["fsr"].values, dtype=float),
            }
            if "valid_time" in ds.variables:
                result["valid_time"] = np.asarray(ds["valid_time"].values)
            return result
    except Exception as exc:
        if h5py is None:
            raise RuntimeError(
                f"Could not read ERA5 roughness with xarray: {path}"
            ) from exc

        with h5py.File(path, "r") as handle:
            result = {
                "latitude": np.asarray(handle["latitude"][:], dtype=float),
                "longitude": np.asarray(handle["longitude"][:], dtype=float),
                "fsr": np.asarray(handle["fsr"][:], dtype=float),
            }
            if "valid_time" in handle:
                result["valid_time"] = np.asarray(handle["valid_time"][:])
            return result


def _roughness_reduce(values: np.ndarray, method: str) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return np.nan
    if method == "median":
        return float(np.nanmedian(finite))
    if method == "mean":
        return float(np.nanmean(finite))
    raise ValueError("roughness_spatial_statistic must be 'mean' or 'median'.")


def extract_era5_roughness(
    mnth_path: Path,
    moda_path: Path,
    forcing_times_utc: pd.DatetimeIndex,
    selected_extent: dict[str, float],
    rc: RealCaseConfig,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    mnth = _read_era5_arrays(mnth_path)
    moda = _read_era5_arrays(moda_path)

    def subset(dataset: dict[str, np.ndarray]) -> np.ndarray:
        lat = dataset["latitude"]
        lon = dataset["longitude"]
        lon = np.where(lon > 180.0, lon - 360.0, lon)

        lat_min = selected_extent["actual_lat_min_deg"]
        lat_max = selected_extent["actual_lat_max_deg"]
        lon_min = selected_extent["actual_lon_min_deg"]
        lon_max = selected_extent["actual_lon_max_deg"]

        lat_mask = (lat >= lat_min) & (lat <= lat_max)
        lon_mask = (lon >= lon_min) & (lon <= lon_max)

        # ERA5 is 0.25 degree.  If the WRF three-row corridor happens to fall
        # between ERA5 latitude centers, expand to the nearest ERA5 latitude.
        if not np.any(lat_mask):
            center = 0.5 * (lat_min + lat_max)
            nearest = int(np.argmin(np.abs(lat - center)))
            lat_mask[nearest] = True
        if not np.any(lon_mask):
            center = 0.5 * (lon_min + lon_max)
            nearest = int(np.argmin(np.abs(lon - center)))
            lon_mask[nearest] = True

        fsr = np.asarray(dataset["fsr"], dtype=float)
        return fsr[..., lat_mask, :][..., lon_mask]

    mnth_sub = subset(mnth)
    moda_sub = subset(moda)

    moda_reference = _roughness_reduce(
        moda_sub,
        rc.roughness_spatial_statistic,
    )

    # CDS mnth file has 24 records, one for each UTC hour of the mean day.
    # Prefer decoded valid_time hours when possible, otherwise record index
    # 0--23 is the hour.
    if mnth_sub.shape[0] != 24:
        raise ValueError(
            "Expected 24 hourly records in ERA5 mnth roughness file; "
            f"found {mnth_sub.shape[0]}."
        )

    hourly_by_hour = np.array(
        [
            _roughness_reduce(
                mnth_sub[h],
                rc.roughness_spatial_statistic,
            )
            for h in range(24)
        ],
        dtype=float,
    )

    result = []
    for timestamp in forcing_times_utc:
        value = hourly_by_hour[int(timestamp.hour)]
        if not np.isfinite(value) or value <= 0.0:
            value = moda_reference
        result.append(value)

    z0 = np.asarray(result, dtype=float)
    if not np.all(np.isfinite(z0)) or np.any(z0 <= 0.0):
        raise ValueError("ERA5 roughness contains invalid non-positive values.")

    metadata = {
        "mnth_hourly_roughness_m": hourly_by_hour.tolist(),
        "moda_reference_roughness_m": float(moda_reference),
        "roughness_method": (
            "mnth hour-of-day as primary; moda monthly mean as QC/fallback"
        ),
    }
    return z0, float(moda_reference), metadata


# =============================================================================
# 7. PREPARE THE REAL CASE
# =============================================================================

def prepare_real_case(
    rc: RealCaseConfig,
) -> tuple[base.PhysicalNumericalConfig, RealCaseInput]:
    wrf_path = resolve_input_path(rc.wrf_file)
    mnth_path = resolve_input_path(rc.era5_mnth_roughness_file)
    moda_path = resolve_input_path(rc.era5_moda_roughness_file)

    # decode_times=False is robust for native WRF Times character arrays.
    with xr.open_dataset(
        wrf_path,
        decode_times=False,
        mask_and_scale=True,
    ) as ds:
        times = decode_wrf_times(ds)
        time_indices = selected_time_indices(times, rc)
        selected_times = times[time_indices]

        sel = wrf_spatial_selection(ds, rc)
        mask2d = sel["mask2d"]
        spatial_method = rc.atmospheric_spatial_statistic

        forcing_time_s = np.array(
            [
                (timestamp - selected_times[0]).total_seconds()
                for timestamp in selected_times
            ],
            dtype=float,
        )

        duration_s = float(forcing_time_s[-1])
        if duration_s <= 0.0:
            raise ValueError("Real-case simulation duration must be positive.")

        # Surface forcing / near-surface thermodynamics.
        #
        # IMPORTANT: calculate potential temperature on each WRF cell first,
        # then perform the spatial reduction.  In particular, retain T2 as a
        # 2-m anchor because the SBL screening criterion itself used T2-TSK.
        tsk_2d_t = extract_surface_2d(
            ds, "TSK", time_indices, sel
        )
        psfc_2d_t = extract_surface_2d(
            ds, "PSFC", time_indices, sel
        )
        t2_2d_t = extract_surface_2d(
            ds, "T2", time_indices, sel
        )

        theta_surface_2d_t = surface_potential_temperature(
            tsk_2d_t,
            psfc_2d_t,
        )
        theta2_2d_t = surface_potential_temperature(
            t2_2d_t,
            psfc_2d_t,
        )

        tsk = np.asarray(
            _spatial_reduce(
                tsk_2d_t,
                mask2d,
                spatial_method,
            ),
            dtype=float,
        )
        psfc = np.asarray(
            _spatial_reduce(
                psfc_2d_t,
                mask2d,
                spatial_method,
            ),
            dtype=float,
        )
        t2 = np.asarray(
            _spatial_reduce(
                t2_2d_t,
                mask2d,
                spatial_method,
            ),
            dtype=float,
        )
        theta_surface = np.asarray(
            _spatial_reduce(
                theta_surface_2d_t,
                mask2d,
                spatial_method,
            ),
            dtype=float,
        )
        theta2 = np.asarray(
            _spatial_reduce(
                theta2_2d_t,
                mask2d,
                spatial_method,
            ),
            dtype=float,
        )

        hfx = extract_surface_field(
            ds, "HFX", time_indices, sel, spatial_method
        )
        pblh = extract_surface_field(
            ds, "PBLH", time_indices, sel, spatial_method
        )
        u10, v10 = extract_rotated_u10_v10(
            ds, time_indices, sel, spatial_method
        )

        # ERA5 z0 over the exact selected WRF slice extent.
        z0, z0_moda, roughness_metadata = extract_era5_roughness(
            mnth_path,
            moda_path,
            selected_times,
            sel,
            rc,
        )

        # First construct a provisional grid.  z0 at 17 UTC is the fixed
        # geometric surface location; the surface-flux formula itself receives
        # the time-varying ERA5 z0 through a per-time-step config.
        nominal_profile_times = tuple(
            float(value)
            for value in np.unique(
                np.concatenate(
                    [
                        np.arange(
                            0.0,
                            duration_s / 3600.0 + 1.0e-9,
                            1.0,
                        ),
                        np.array([duration_s / 3600.0]),
                    ]
                )
            )
        )

        provisional_config = replace(
            base.CONFIG,
            domain_height_m=rc.domain_height_m,
            dz_m=rc.dz_m,
            dt_s=rc.dt_s,
            total_time_s=duration_s,
            save_interval_s=rc.save_interval_s,
            profile_times_h=nominal_profile_times,
            diagnostic_height_max_m=min(
                rc.diagnostic_height_max_m,
                rc.domain_height_m,
            ),
            z0_m=float(z0[0]),
            output_directory=rc.output_directory,
            show_figures=rc.show_figures,
        )
        grid = base.build_grid(provisional_config)

        # Initial WRF state at 17 UTC.
        state0 = extract_wrf_mass_state(
            ds,
            int(time_indices[0]),
            sel,
        )

        h0 = np.asarray(state0["h_agl"])
        theta0 = np.asarray(state0["theta"])
        u0 = np.asarray(state0["u"])
        v0 = np.asarray(state0["v"])

        # Near-surface anchors at 17 UTC.
        # Wind uses WRF U10/V10.  Temperature uses BOTH skin-temperature
        # potential temperature at z=0 and WRF T2-derived potential
        # temperature at z=2 m, preserving the shallow inversion that was
        # explicitly used to screen this SBL case.
        theta_surface_field = np.asarray(
            theta_surface_2d_t[0],
            dtype=float,
        )
        theta2_field = np.asarray(
            theta2_2d_t[0],
            dtype=float,
        )

        u10_field = np.full(mask2d.shape, float(u10[0]))
        v10_field = np.full(mask2d.shape, float(v10[0]))

        u_init = np.zeros(grid.m)
        v_init = np.zeros(grid.m)
        u_init[1:] = interpolate_spatial_profile(
            h0,
            u0,
            mask2d,
            grid.z_primary[1:],
            spatial_method,
            surface_anchor=u10_field,
            surface_anchor_height_m=10.0,
        )
        v_init[1:] = interpolate_spatial_profile(
            h0,
            v0,
            mask2d,
            grid.z_primary[1:],
            spatial_method,
            surface_anchor=v10_field,
            surface_anchor_height_m=10.0,
        )

        theta_init = interpolate_theta_with_surface_and_2m(
            h0,
            theta0,
            mask2d,
            grid.z_primary,
            spatial_method,
            theta_surface_field,
            theta2_field,
        )
        theta_init[0] = float(theta_surface[0])

        if state0["tke"] is None:
            raise KeyError(
                "TKE_PBL is required for the requested real initial condition. "
                "The user's earlier WRF screening code indicates this variable "
                "is expected in the trimmed file."
            )

        tke0 = np.asarray(state0["tke"])
        k_init = interpolate_spatial_profile(
            h0[: tke0.shape[0]],
            tke0,
            mask2d,
            grid.z_secondary,
            spatial_method,
        )
        k_init = np.maximum(
            k_init,
            provisional_config.k_floor,
        )

        el0 = state0["el"]
        epsilon_initialization_used = rc.epsilon_initialization
        if (
            rc.epsilon_initialization == "wrf_el"
            and el0 is not None
        ):
            el0_arr = np.asarray(el0)
            el_init = interpolate_spatial_profile(
                h0[: el0_arr.shape[0]],
                el0_arr,
                mask2d,
                grid.z_secondary,
                spatial_method,
            )

            # Do NOT turn zero/non-finite EL_PBL into 1e-6 m. That can create
            # an enormous epsilon=k^(3/2)/EL and make the explicit epsilon
            # equation stiff enough to blow up immediately. Fall back to the
            # model's Blackadar length only at invalid EL_PBL levels.
            le_fallback = base.blackadar_length(
                grid.z_secondary,
                provisional_config.initial_epsilon_blackadar_lambda_m,
                provisional_config,
            )
            valid_el = np.isfinite(el_init) & (el_init > 0.0)
            el_effective = np.where(valid_el, el_init, le_fallback)
            epsilon_init = (
                k_init**1.5
                / np.maximum(el_effective, 1.0e-12)
            )
        elif rc.epsilon_initialization in {"wrf_el", "blackadar"}:
            if rc.epsilon_initialization == "wrf_el" and el0 is None:
                warnings.warn(
                    "EL_PBL is absent; falling back to the original Blackadar "
                    "initial-epsilon estimate.",
                    RuntimeWarning,
                )
                epsilon_initialization_used = "blackadar_fallback_no_EL_PBL"
            le = base.blackadar_length(
                grid.z_secondary,
                provisional_config.initial_epsilon_blackadar_lambda_m,
                provisional_config,
            )
            epsilon_init = k_init**1.5 / np.maximum(le, 1.0e-12)
        else:
            raise ValueError(
                "epsilon_initialization must be 'wrf_el' or 'blackadar'."
            )
        epsilon_init = np.maximum(
            epsilon_init,
            provisional_config.epsilon_floor,
        )

        # Derive a real-case theta_ref from the lowest 100 m initial profile.
        low = (
            (grid.z_primary > 0.0)
            & (grid.z_primary <= 100.0)
            & np.isfinite(theta_init)
        )
        theta_ref = (
            float(np.nanmean(theta_init[low]))
            if np.any(low)
            else float(np.nanmean(theta_init))
        )

        # Coriolis parameter at the actual selected latitude.
        omega = 7.2921159e-5
        f_cor = (
            2.0
            * omega
            * math.sin(math.radians(sel["actual_lat_mean_deg"]))
        )

        # Pressure-gradient geostrophic forcing, diagnosed at every WRF time.
        ug_proxy = []
        vg_proxy = []
        geostrophic_records = []

        # Also keep a native profile summary at the initial time.
        h_native_u, u_native = native_spatial_profile(
            h0, u0, mask2d, spatial_method
        )
        _, v_native = native_spatial_profile(
            h0, v0, mask2d, spatial_method
        )
        h_native_theta, theta_native = native_spatial_profile(
            h0, theta0, mask2d, spatial_method
        )
        h_native_tke, tke_native = native_spatial_profile(
            h0[: tke0.shape[0]],
            tke0,
            mask2d,
            spatial_method,
        )

        if el0 is not None:
            h_native_el, el_native = native_spatial_profile(
                h0[: np.asarray(el0).shape[0]],
                np.asarray(el0),
                mask2d,
                spatial_method,
            )
        else:
            h_native_el = h_native_tke.copy()
            el_native = np.full_like(h_native_el, np.nan)

        # Use a single native height coordinate for plotting where possible.
        # U/V/theta all share the WRF mass grid.
        native_h = h_native_theta

        for offset, time_index in enumerate(time_indices):
            forcing = diagnose_geostrophic(
                ds, int(time_index), sel,
                reference_agl_m=rc.large_scale_wind_reference_height_m,
                segment_f=f_cor,
            )
            ug_proxy.append(float(forcing["ug_m_s"]))
            vg_proxy.append(float(forcing["vg_m_s"]))
            geostrophic_records.append({
                "time_utc": selected_times[offset].isoformat(),
                "time_s": float(forcing_time_s[offset]),
                "f_cor_s-1": float(f_cor),
                **forcing,
            })

        ug_proxy = np.asarray(ug_proxy, dtype=float)
        vg_proxy = np.asarray(vg_proxy, dtype=float)

        cooling_rate = (
            float(theta_surface[-1] - theta_surface[0])
            / duration_s
        )

        config = replace(
            provisional_config,
            theta_ref=theta_ref,
            f_cor=f_cor,
            ug=float(ug_proxy[0]),
            vg=float(vg_proxy[0]),
            cooling_rate_k_s=cooling_rate,
        )

        metadata = {
            "wrf_file": str(wrf_path),
            "era5_mnth_file": str(mnth_path),
            "era5_moda_file": str(moda_path),
            "requested_start_utc": str(_utc_timestamp(rc.start_utc)),
            "requested_end_utc": str(_utc_timestamp(rc.end_utc)),
            "actual_start_utc": str(selected_times[0]),
            "actual_end_utc": str(selected_times[-1]),
            "forcing_hours_utc": [
                timestamp.isoformat()
                for timestamp in selected_times
            ],
            "spatial_selection": {
                key: value
                for key, value in sel.items()
                if key not in {"mask2d", "lat_sub", "lon_sub"}
            },
            "theta_ref_k": theta_ref,
            "f_cor_s-1": f_cor,
            "surface_theta_change_k": float(
                theta_surface[-1] - theta_surface[0]
            ),
            "theta2_minus_surface_theta_initial_k": float(
                theta2[0] - theta_surface[0]
            ),
            "surface_theta_linear_equivalent_rate_k_h": float(
                cooling_rate * 3600.0
            ),
            "geostrophic_reference_height_agl_m": (
                rc.large_scale_wind_reference_height_m
            ),
            "large_scale_forcing_source": "pressure_gradient",
            "geostrophic_pressure_gradient_records": geostrophic_records,
            "geostrophic_aggregation": "ug=mean(-dpdy/rho)/f_segment; vg=mean(dpdx/rho)/f_segment",
            "geostrophic_horizontal_derivative": "constant MSL height within each center-cell stencil",
            "geostrophic_vertical_interpolation": "linear log(total pressure) versus mass-level MSL height; no extrapolation",
            "geostrophic_forcing_height_independent": True,
            "epsilon_initialization_requested": rc.epsilon_initialization,
            "epsilon_initialization_used": epsilon_initialization_used,
            **roughness_metadata,
        }

        real_input = RealCaseInput(
            forcing_time_s=forcing_time_s,
            forcing_time_utc=np.asarray(
                selected_times.tz_localize(None).to_numpy(
                    dtype="datetime64[s]"
                )
            ),
            surface_theta_k=np.asarray(theta_surface, dtype=float),
            z0_m=np.asarray(z0, dtype=float),
            z0_moda_reference_m=float(z0_moda),
            ug_proxy_m_s=ug_proxy,
            vg_proxy_m_s=vg_proxy,
            wrf_u10_m_s=np.asarray(u10, dtype=float),
            wrf_v10_m_s=np.asarray(v10, dtype=float),
            wrf_hfx_w_m2=np.asarray(hfx, dtype=float),
            wrf_pblh_m=np.asarray(pblh, dtype=float),
            wrf_tsk_k=np.asarray(tsk, dtype=float),
            wrf_t2_k=np.asarray(t2, dtype=float),
            wrf_theta2_k=np.asarray(theta2, dtype=float),
            initial_u=u_init,
            initial_v=v_init,
            initial_theta=theta_init,
            initial_k=k_init,
            initial_epsilon=epsilon_init,
            initial_theta_surface=float(theta_surface[0]),
            actual_lat_mean_deg=sel["actual_lat_mean_deg"],
            actual_lat_min_deg=sel["actual_lat_min_deg"],
            actual_lat_max_deg=sel["actual_lat_max_deg"],
            actual_lon_min_deg=sel["actual_lon_min_deg"],
            actual_lon_max_deg=sel["actual_lon_max_deg"],
            selected_cell_count=sel["selected_cell_count"],
            initial_native_height_m=native_h,
            initial_native_u_m_s=np.interp(
                native_h, h_native_u, u_native
            ),
            initial_native_v_m_s=np.interp(
                native_h, h_native_u, v_native
            ),
            initial_native_theta_k=theta_native,
            initial_native_tke_m2_s2=np.interp(
                native_h, h_native_tke, tke_native
            ),
            initial_native_el_m=np.interp(
                native_h, h_native_el, el_native
            ),
            metadata=metadata,
        )

    return config, real_input


# =============================================================================
# 8. TIME-DEPENDENT FORCING
# =============================================================================

def _interp_time(
    time_s: float,
    source_time_s: np.ndarray,
    values: np.ndarray,
) -> float:
    return float(
        np.interp(
            time_s,
            source_time_s,
            np.asarray(values, dtype=float),
        )
    )


def config_at_real_time(
    config: base.PhysicalNumericalConfig,
    real_input: RealCaseInput,
    rc: RealCaseConfig,
    time_s: float,
) -> base.PhysicalNumericalConfig:
    z0 = (
        _interp_time(
            time_s,
            real_input.forcing_time_s,
            real_input.z0_m,
        )
        if rc.time_varying_roughness
        else float(real_input.z0_m[0])
    )

    if rc.time_varying_large_scale_wind:
        ug = _interp_time(
            time_s,
            real_input.forcing_time_s,
            real_input.ug_proxy_m_s,
        )
        vg = _interp_time(
            time_s,
            real_input.forcing_time_s,
            real_input.vg_proxy_m_s,
        )
    else:
        ug = float(real_input.ug_proxy_m_s[0])
        vg = float(real_input.vg_proxy_m_s[0])

    return replace(
        config,
        z0_m=z0,
        ug=ug,
        vg=vg,
    )


def apply_real_mean_boundary_conditions(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    real_input: RealCaseInput,
    rc: RealCaseConfig,
    time_s: float,
) -> None:
    u[0] = 0.0
    v[0] = 0.0

    if rc.time_varying_surface_theta:
        theta[0] = _interp_time(
            time_s,
            real_input.forcing_time_s,
            real_input.surface_theta_k,
        )
    else:
        theta[0] = real_input.initial_theta_surface


def real_utc_times(
    real_input: RealCaseInput,
    saved_time_s: np.ndarray,
) -> np.ndarray:
    start = real_input.forcing_time_utc[0]
    delta = saved_time_s.astype("timedelta64[s]")
    return start + delta


# =============================================================================
# 8A. REAL-CASE MOST EXTENSION FOR TRANSITIONAL / UNSTABLE SURFACE STATES
# =============================================================================

_ORIGINAL_BASE_SURFACE_FLUX_LOG = base.surface_flux_logarithmic


def _psi_m_businger_dyer(zeta: float) -> float:
    """Integrated unstable momentum stability function, zeta<0."""
    if zeta >= 0.0:
        return 0.0
    x = (1.0 - 16.0 * zeta) ** 0.25
    return (
        2.0 * np.log((1.0 + x) / 2.0)
        + np.log((1.0 + x * x) / 2.0)
        - 2.0 * np.arctan(x)
        + 0.5 * np.pi
    )


def _psi_h_businger_dyer(zeta: float) -> float:
    """Integrated unstable heat stability function, zeta<0."""
    if zeta >= 0.0:
        return 0.0
    y = np.sqrt(1.0 - 16.0 * zeta)
    return 2.0 * np.log((1.0 + y) / 2.0)


def surface_flux_logarithmic_real_case(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    ustar_prev: float | None,
    theta_star_prev: float | None,
    config: base.PhysicalNumericalConfig,
) -> tuple[float, float, float, float, float, float]:
    """Preserve the calibrated stable MOST formula, extend only L<0.

    For stable/neutral states this is algebraically the same as the original
    code.  If the real WRF transition produces L<0, use the standard
    Businger-Dyer integrated unstable functions instead of extrapolating the
    stable linear beta*z/L formula into negative z/L.
    """
    z_ref = 1.5 * config.dz_m
    speed_ref = float(np.hypot(u[1], v[1]))

    if ustar_prev is None or theta_star_prev is None:
        inv_l_prev = 0.0
    else:
        inv_l_prev = (
            config.kappa
            * config.g
            * theta_star_prev
            / (
                config.theta_ref
                * max(ustar_prev**2, 1.0e-12)
            )
        )

    log_term = np.log(z_ref / config.z0_m)

    if inv_l_prev >= 0.0:
        # EXACT original stable branch.
        denom_m = (
            log_term
            + config.beta_m
            * (z_ref - config.z0_m)
            * inv_l_prev
        )
        denom_h = (
            log_term
            + config.beta_h
            * (z_ref - config.z0_m)
            * inv_l_prev
        )
    else:
        # Unstable transition: integrated Businger-Dyer correction.
        zeta_ref = z_ref * inv_l_prev
        zeta_0 = config.z0_m * inv_l_prev
        denom_m = (
            log_term
            - _psi_m_businger_dyer(zeta_ref)
            + _psi_m_businger_dyer(zeta_0)
        )
        denom_h = (
            log_term
            - _psi_h_businger_dyer(zeta_ref)
            + _psi_h_businger_dyer(zeta_0)
        )

    denom_m = max(float(denom_m), 1.0e-6)
    denom_h = max(float(denom_h), 1.0e-6)

    ustar = config.kappa * speed_ref / denom_m
    theta_star = (
        config.kappa * (theta[1] - theta[0]) / denom_h
    )
    uw, vw = base.split_momentum_flux(
        u[1], v[1], ustar
    )
    wtheta = -ustar * theta_star
    inv_l = (
        config.kappa
        * config.g
        * theta_star
        / (
            config.theta_ref
            * max(ustar**2, 1.0e-12)
        )
    )
    return uw, vw, wtheta, ustar, theta_star, inv_l


def install_real_case_surface_layer() -> None:
    """Patch only the logarithmic surface-flux evaluator used at runtime."""
    base.surface_flux_logarithmic = (
        surface_flux_logarithmic_real_case
    )


# =============================================================================
# 8B. NUMERICAL PREFLIGHT
# =============================================================================

def print_real_case_preflight(
    config: base.PhysicalNumericalConfig,
    real_input: RealCaseInput,
    rc: RealCaseConfig,
) -> None:
    """Diagnose the real-case initial state before the 5-h integration."""
    grid = base.build_grid(config)
    step_config = config_at_real_time(config, real_input, rc, 0.0)

    u0 = real_input.initial_u.copy()
    v0 = real_input.initial_v.copy()
    theta0 = real_input.initial_theta.copy()
    apply_real_mean_boundary_conditions(
        u0, v0, theta0, real_input, rc, 0.0
    )

    print("Numerical / physical preflight at 17:00 UTC:")
    print(
        "  WRF T2-TSK             = "
        f"{real_input.wrf_t2_k[0] - real_input.wrf_tsk_k[0]:.6f} K"
    )
    print(
        "  theta2-theta_surface   = "
        f"{real_input.wrf_theta2_k[0] - real_input.surface_theta_k[0]:.6f} K"
    )
    print(
        "  WRF HFX at 17 UTC      = "
        f"{real_input.wrf_hfx_w_m2[0]:.6f} W m^-2"
    )
    print(f"  first atmospheric level = {grid.z_primary[1]:.3f} m AGL")
    print(
        "  U(first level)          = "
        f"{np.hypot(u0[1], v0[1]):.6f} m s^-1"
    )
    print(
        "  theta(first)-theta_sfc  = "
        f"{theta0[1] - theta0[0]:.6f} K"
    )
    print(
        "  initial k range         = "
        f"{np.nanmin(real_input.initial_k):.6e} -- "
        f"{np.nanmax(real_input.initial_k):.6e} m2 s^-2"
    )
    print(
        "  initial epsilon range   = "
        f"{np.nanmin(real_input.initial_epsilon):.6e} -- "
        f"{np.nanmax(real_input.initial_epsilon):.6e} m2 s^-3"
    )
    print("  WRF hourly near-surface check:")
    for i, timestamp in enumerate(real_input.forcing_time_utc):
        print(
            "    "
            + np.datetime_as_string(timestamp, unit="h").replace("T", " ")
            + " UTC"
            + f": T2-TSK={real_input.wrf_t2_k[i]-real_input.wrf_tsk_k[i]:+.3f} K"
            + f", theta2-theta_s={real_input.wrf_theta2_k[i]-real_input.surface_theta_k[i]:+.3f} K"
            + f", HFX={real_input.wrf_hfx_w_m2[i]:+.2f} W m^-2"
            + f", PBLH={real_input.wrf_pblh_m[i]:.1f} m"
        )

    for label, coefficients in (
        ("k-e", base.ORIGINAL_COEFFICIENTS),
        ("modified", base.COEFFICIENTS),
    ):
        k0 = real_input.initial_k.copy()
        e0 = real_input.initial_epsilon.copy()

        fluxes = base.compute_fluxes(
            u0.copy(), v0.copy(), theta0.copy(),
            k0, e0, None, None,
            step_config, coefficients, grid,
        )
        terms = base.tendency_terms(
            fluxes, k0, e0, step_config, coefficients, grid
        )

        max_kdiff = float(
            np.nanmax(
                np.stack(
                    [
                        np.asarray(fluxes["Km"]),
                        np.asarray(fluxes["Kk"]),
                        np.asarray(fluxes["Kepsilon"]),
                    ],
                    axis=0,
                )
            )
        )
        diffusion_courant = (
            max_kdiff * step_config.dt_s / step_config.dz_m**2
        )

        stiffness = (
            step_config.dt_s
            * coefficients.c4_destruction
            * np.asarray(e0[1:-1])
            / np.maximum(
                np.asarray(k0[1:-1]),
                step_config.k_floor,
            )
        )

        print(f"  [{label}]")
        print(f"    initial u*            = {float(fluxes['ustar']):.6f} m s^-1")
        print(f"    initial theta*        = {float(fluxes['theta_star']):.6e} K")
        print(f"    initial 1/L           = {float(fluxes['inv_L']):.6e} m^-1")
        print(f"    max capped diffusivity= {max_kdiff:.6f} m2 s^-1")
        print(f"    K*dt/dz^2             = {diffusion_courant:.6f}")
        print(f"    max dt*c4*eps/k       = {float(np.nanmax(stiffness)):.6f}")
        print(
            "    max |dk/dt|           = "
            f"{float(np.nanmax(np.abs(terms['dk_dt']))):.6e}"
        )
        print(
            "    max |deps/dt|         = "
            f"{float(np.nanmax(np.abs(terms['depsilon_dt_rhs']))):.6e}"
        )

        if diffusion_courant >= 0.40:
            warnings.warn(
                f"{label}: K*dt/dz^2={diffusion_courant:.3f} is too close "
                "to the explicit diffusion limit 0.5. Reduce dt.",
                RuntimeWarning,
            )
    print()


# =============================================================================
# 9. REAL-CASE QNSE INTEGRATION
# =============================================================================

def run_qnse_real(
    config: base.PhysicalNumericalConfig,
    qnse: base.QNSEParameters,
    real_input: RealCaseInput,
    rc: RealCaseConfig,
) -> dict[str, Any]:
    grid = base.build_grid(config)

    u = real_input.initial_u.copy()
    v = real_input.initial_v.copy()
    theta = real_input.initial_theta.copy()
    k = real_input.initial_k.copy()

    n_steps = int(round(config.total_time_s / config.dt_s))
    save_every = max(
        1,
        int(round(config.save_interval_s / config.dt_s)),
    )

    array_keys = (
        "u", "v", "theta", "k", "epsilon", "Km", "Kh", "Kk",
        "length", "Fm", "Fh", "Ri", "N2", "uw", "vw", "wtheta",
        "wk", "S", "B", "T", "dk_dt",
    )
    store: dict[str, list[np.ndarray]] = {
        key: [] for key in array_keys
    }
    time_store_s: list[float] = []
    ustar_store: list[float] = []
    theta_star_store: list[float] = []
    inv_l_store: list[float] = []

    ustar_prev: float | None = None
    theta_star_prev: float | None = None

    for n in range(n_steps + 1):
        time_s = n * config.dt_s
        step_config = config_at_real_time(
            config, real_input, rc, time_s
        )
        apply_real_mean_boundary_conditions(
            u, v, theta, real_input, rc, time_s
        )

        fluxes = base.compute_fluxes_qnse(
            u,
            v,
            theta,
            k,
            ustar_prev,
            theta_star_prev,
            step_config,
            qnse,
            grid,
        )
        epsilon = np.asarray(fluxes["epsilon"])
        terms = base.qnse_tke_terms(
            fluxes,
            epsilon,
            step_config,
            grid,
        )

        if n % save_every == 0 or n == n_steps:
            time_store_s.append(time_s)
            ustar_store.append(float(fluxes["ustar"]))
            theta_star_store.append(
                float(fluxes["theta_star"])
            )
            inv_l_store.append(float(fluxes["inv_L"]))

            for key, value in (
                ("u", u),
                ("v", v),
                ("theta", theta),
                ("k", k),
                ("epsilon", epsilon),
            ):
                store[key].append(np.asarray(value).copy())

            for key in (
                "Km", "Kh", "Kk", "length", "Fm", "Fh", "Ri", "N2",
                "uw", "vw", "wtheta", "wk",
            ):
                store[key].append(
                    np.asarray(fluxes[key]).copy()
                )
            for key in ("S", "B", "T", "dk_dt"):
                store[key].append(
                    np.asarray(terms[key]).copy()
                )

        if n == n_steps:
            break

        uw = np.asarray(fluxes["uw"])
        vw = np.asarray(fluxes["vw"])
        wtheta = np.asarray(fluxes["wtheta"])

        du_dt = np.zeros(grid.m)
        dv_dt = np.zeros(grid.m)
        dtheta_dt = np.zeros(grid.m)

        du_dt[1:] = (
            step_config.f_cor
            * (v[1:] - step_config.vg)
            - (uw[1:] - uw[:-1]) / step_config.dz_m
        )
        dv_dt[1:] = (
            -step_config.f_cor
            * (u[1:] - step_config.ug)
            - (vw[1:] - vw[:-1]) / step_config.dz_m
        )
        dtheta_dt[1:] = -(
            wtheta[1:] - wtheta[:-1]
        ) / step_config.dz_m

        u[1:] += step_config.dt_s * du_dt[1:]
        v[1:] += step_config.dt_s * dv_dt[1:]
        theta[1:] += step_config.dt_s * dtheta_dt[1:]

        k[1:-1] = np.maximum(
            k[1:-1]
            + step_config.dt_s * terms["dk_dt"][1:-1],
            step_config.k_floor,
        )
        k[-1] = max(k[-2], step_config.k_floor)

        ustar_prev = float(fluxes["ustar"])
        theta_star_prev = float(fluxes["theta_star"])

    time_s_array = np.asarray(time_store_s)
    output: dict[str, Any] = {
        "route": "qnse_target_real_wrf",
        "stability_scheme": qnse.stability_scheme,
        "parameters": asdict(qnse),
        "z_primary": grid.z_primary.copy(),
        "z_secondary": grid.z_secondary.copy(),
        "time_s": time_s_array,
        "time_h": time_s_array / 3600.0,
        "time_utc": real_utc_times(
            real_input, time_s_array
        ),
        "ustar": np.asarray(ustar_store),
        "theta_star": np.asarray(theta_star_store),
        "inv_L": np.asarray(inv_l_store),
    }
    for key in array_keys:
        output[key] = np.stack(store[key], axis=0)

    output["U"] = np.hypot(output["u"], output["v"])
    output["momentum_flux"] = np.hypot(
        output["uw"], output["vw"]
    )
    return output


# =============================================================================
# 10. REAL-CASE k-epsilon INTEGRATION
# =============================================================================

def run_kepsilon_real(
    config: base.PhysicalNumericalConfig,
    coefficients: base.EpsilonCoefficients,
    real_input: RealCaseInput,
    rc: RealCaseConfig,
) -> dict[str, Any]:
    base.validate_configuration(config, coefficients)
    grid = base.build_grid(config)

    u = real_input.initial_u.copy()
    v = real_input.initial_v.copy()
    theta = real_input.initial_theta.copy()
    k = real_input.initial_k.copy()
    epsilon = real_input.initial_epsilon.copy()

    n_steps = int(round(config.total_time_s / config.dt_s))
    save_every = max(
        1,
        int(round(config.save_interval_s / config.dt_s)),
    )

    array_keys = (
        "u", "v", "theta", "k", "epsilon",
        "Km", "Kh", "Kk", "Kepsilon", "Ri", "N2",
        "uw", "vw", "wtheta", "wk", "wepsilon",
        "S", "B", "T", "minus_epsilon", "dk_dt",
        "D_epsilon", "E_S", "E_B", "E_T", "E_D",
        "depsilon_dt_rhs", "epsilon_sum_abs",
        "epsilon_normalized_imbalance", "tke_sum_abs",
        "tke_normalized_imbalance",
    )
    store: dict[str, list[np.ndarray]] = {
        key: [] for key in array_keys
    }

    time_store_s: list[float] = []
    ustar_store: list[float] = []
    theta_star_store: list[float] = []
    inv_l_store: list[float] = []

    epsilon_floor_fraction_store: list[float] = []
    k_floor_fraction_store: list[float] = []
    epsilon_floor_fraction_full_store: list[float] = []
    k_floor_fraction_full_store: list[float] = []
    km_cap_fraction_store: list[float] = []
    kepsilon_cap_fraction_store: list[float] = []
    applied_floor_correction_rms_store: list[float] = []

    ustar_prev: float | None = None
    theta_star_prev: float | None = None
    last_floor_correction_rms = 0.0

    for n in range(n_steps + 1):
        time_s = n * config.dt_s
        step_config = config_at_real_time(
            config, real_input, rc, time_s
        )
        apply_real_mean_boundary_conditions(
            u, v, theta, real_input, rc, time_s
        )

        fluxes = base.compute_fluxes(
            u,
            v,
            theta,
            k,
            epsilon,
            ustar_prev,
            theta_star_prev,
            step_config,
            coefficients,
            grid,
        )
        terms = base.tendency_terms(
            fluxes,
            k,
            epsilon,
            step_config,
            coefficients,
            grid,
        )

        if n % save_every == 0 or n == n_steps:
            time_store_s.append(time_s)
            ustar_store.append(float(fluxes["ustar"]))
            theta_star_store.append(
                float(fluxes["theta_star"])
            )
            inv_l_store.append(float(fluxes["inv_L"]))

            store["u"].append(u.copy())
            store["v"].append(v.copy())
            store["theta"].append(theta.copy())
            store["k"].append(k.copy())
            store["epsilon"].append(epsilon.copy())

            for key in (
                "Km", "Kh", "Kk", "Kepsilon", "Ri", "N2",
                "uw", "vw", "wtheta", "wk", "wepsilon",
            ):
                store[key].append(
                    np.asarray(fluxes[key]).copy()
                )

            for key in (
                "S", "B", "T", "minus_epsilon", "dk_dt",
                "D_epsilon", "E_S", "E_B", "E_T", "E_D",
                "depsilon_dt_rhs", "epsilon_sum_abs",
                "epsilon_normalized_imbalance", "tke_sum_abs",
                "tke_normalized_imbalance",
            ):
                store[key].append(
                    np.asarray(terms[key]).copy()
                )

            interior = slice(1, -1)
            diagnostic_mask = (
                grid.z_secondary
                <= step_config.diagnostic_height_max_m
            )
            diagnostic_mask = diagnostic_mask.copy()
            diagnostic_mask[0] = False
            diagnostic_mask[-1] = False

            epsilon_floor_fraction_store.append(
                float(
                    np.mean(
                        epsilon[diagnostic_mask]
                        <= step_config.epsilon_floor
                        * (1.0 + 1.0e-12)
                    )
                )
            )
            k_floor_fraction_store.append(
                float(
                    np.mean(
                        k[diagnostic_mask]
                        <= step_config.k_floor
                        * (1.0 + 1.0e-12)
                    )
                )
            )
            epsilon_floor_fraction_full_store.append(
                float(
                    np.mean(
                        epsilon[interior]
                        <= step_config.epsilon_floor
                        * (1.0 + 1.0e-12)
                    )
                )
            )
            k_floor_fraction_full_store.append(
                float(
                    np.mean(
                        k[interior]
                        <= step_config.k_floor
                        * (1.0 + 1.0e-12)
                    )
                )
            )
            km_cap_fraction_store.append(
                float(
                    np.mean(
                        np.asarray(
                            fluxes["Km_raw"]
                        )[diagnostic_mask]
                        >= step_config.max_eddy_diffusivity_m2_s
                    )
                )
            )
            kepsilon_cap_fraction_store.append(
                float(
                    np.mean(
                        np.asarray(
                            fluxes["Kepsilon_raw"]
                        )[diagnostic_mask]
                        >= step_config.max_eddy_diffusivity_m2_s
                    )
                )
            )
            applied_floor_correction_rms_store.append(
                last_floor_correction_rms
            )

        if n == n_steps:
            break

        uw = np.asarray(fluxes["uw"])
        vw = np.asarray(fluxes["vw"])
        wtheta = np.asarray(fluxes["wtheta"])

        du_dt = np.zeros(grid.m)
        dv_dt = np.zeros(grid.m)
        dtheta_dt = np.zeros(grid.m)

        du_dt[1:] = (
            step_config.f_cor
            * (v[1:] - step_config.vg)
            - (uw[1:] - uw[:-1]) / step_config.dz_m
        )
        dv_dt[1:] = (
            -step_config.f_cor
            * (u[1:] - step_config.ug)
            - (vw[1:] - vw[:-1]) / step_config.dz_m
        )
        dtheta_dt[1:] = -(
            wtheta[1:] - wtheta[:-1]
        ) / step_config.dz_m

        u[1:] += step_config.dt_s * du_dt[1:]
        v[1:] += step_config.dt_s * dv_dt[1:]
        theta[1:] += step_config.dt_s * dtheta_dt[1:]

        k_raw_next = (
            k[1:-1]
            + step_config.dt_s * terms["dk_dt"][1:-1]
        )
        epsilon_raw_next = (
            epsilon[1:-1]
            + step_config.dt_s
            * terms["depsilon_dt_rhs"][1:-1]
        )

        k[1:-1] = np.maximum(
            k_raw_next,
            step_config.k_floor,
        )
        epsilon[1:-1] = np.maximum(
            epsilon_raw_next,
            step_config.epsilon_floor,
        )

        floor_correction = (
            epsilon[1:-1] - epsilon_raw_next
        )
        last_floor_correction_rms = float(
            np.sqrt(np.mean(floor_correction**2))
        )

        k[-1] = max(k[-2], step_config.k_floor)
        epsilon[-1] = max(
            epsilon[-2], step_config.epsilon_floor
        )

        # Stop at the first runaway step and report its physical time.
        for state_name, state in (
            ("u", u),
            ("v", v),
            ("theta", theta),
            ("k", k),
            ("epsilon", epsilon),
        ):
            if not np.all(np.isfinite(state)):
                raise FloatingPointError(
                    f"{coefficients.case_name}: {state_name} became non-finite "
                    f"at t={time_s/3600.0:.6f} h after 17:00 UTC."
                )

        largest = max(
            float(np.nanmax(np.abs(u))),
            float(np.nanmax(np.abs(v))),
            float(np.nanmax(np.abs(theta))),
            float(np.nanmax(np.abs(k))),
            float(np.nanmax(np.abs(epsilon))),
        )
        if largest > 1.0e8:
            raise FloatingPointError(
                f"{coefficients.case_name}: runaway state at "
                f"t={time_s/3600.0:.6f} h after 17:00 UTC; "
                f"largest absolute state={largest:.6e}."
            )

        ustar_prev = float(fluxes["ustar"])
        theta_star_prev = float(fluxes["theta_star"])

    time_s_array = np.asarray(time_store_s)

    output: dict[str, Any] = {
        "case_name": coefficients.case_name,
        "config": asdict(config),
        "coefficients": asdict(coefficients),
        "z_primary": grid.z_primary.copy(),
        "z_secondary": grid.z_secondary.copy(),
        "time_s": time_s_array,
        "time_h": time_s_array / 3600.0,
        "time_utc": real_utc_times(
            real_input, time_s_array
        ),
        "ustar": np.asarray(ustar_store),
        "theta_star": np.asarray(theta_star_store),
        "inv_L": np.asarray(inv_l_store),
        "epsilon_floor_fraction": np.asarray(
            epsilon_floor_fraction_store
        ),
        "k_floor_fraction": np.asarray(
            k_floor_fraction_store
        ),
        "epsilon_floor_fraction_full": np.asarray(
            epsilon_floor_fraction_full_store
        ),
        "k_floor_fraction_full": np.asarray(
            k_floor_fraction_full_store
        ),
        "Km_cap_fraction": np.asarray(
            km_cap_fraction_store
        ),
        "Kepsilon_cap_fraction": np.asarray(
            kepsilon_cap_fraction_store
        ),
        "epsilon_floor_correction_rms": np.asarray(
            applied_floor_correction_rms_store
        ),
    }

    for key in array_keys:
        output[key] = np.stack(store[key], axis=0)

    output["U"] = np.hypot(
        output["u"], output["v"]
    )
    output["momentum_flux"] = np.hypot(
        output["uw"], output["vw"]
    )
    output["depsilon_dt_fd"] = (
        base.finite_difference_time_derivative(
            output["epsilon"],
            output["time_s"],
        )
    )
    output["epsilon_tendency_residual"] = (
        output["depsilon_dt_fd"]
        - output["depsilon_dt_rhs"]
    )
    return output


# =============================================================================
# 11. EXTRA REAL-CASE / PAIRWISE DIAGNOSTICS
# =============================================================================

def utc_label_from_output(
    out: dict[str, Any],
    index: int,
) -> str:
    if "time_utc" in out:
        text = np.datetime_as_string(
            np.asarray(out["time_utc"])[index],
            unit="m",
        )
        return text.replace("T", " ") + " UTC"
    return f"t={out['time_h'][index]:.2f} h"


def plot_real_input_summary(
    real_input: RealCaseInput,
    config: base.PhysicalNumericalConfig,
    path: Path,
) -> None:
    time = pd.to_datetime(real_input.forcing_time_utc)
    grid = base.build_grid(config)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9),
        squeeze=False,
    )

    ax = axes[0, 0]
    ax.plot(time, real_input.surface_theta_k, marker="o")
    ax.set_ylabel(r"surface $\theta$ (K)")
    ax.set_title("WRF-derived surface potential temperature")

    ax = axes[0, 1]
    ax.plot(time, real_input.z0_m, marker="o", label="ERA5 mnth hourly")
    ax.axhline(
        real_input.z0_moda_reference_m,
        linestyle="--",
        label="ERA5 moda monthly mean",
    )
    ax.set_ylabel(r"$z_0$ (m)")
    ax.set_title("ERA5 aerodynamic roughness")
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    ax.plot(time, real_input.ug_proxy_m_s, marker="o", label=r"$u_g$ (pressure gradient)")
    ax.plot(time, real_input.vg_proxy_m_s, marker="o", label=r"$v_g$ (pressure gradient)")
    ax.plot(
        time,
        np.hypot(
            real_input.ug_proxy_m_s,
            real_input.vg_proxy_m_s,
        ),
        marker="o",
        label="speed",
    )
    ax.set_ylabel(r"m s$^{-1}$")
    ax.set_title(
        "WRF pressure-gradient geostrophic wind "
        f"at {real_input.metadata['geostrophic_reference_height_agl_m']:.0f} m AGL"
    )
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(
        real_input.initial_native_u_m_s,
        real_input.initial_native_height_m,
        label="WRF u",
    )
    ax.plot(
        real_input.initial_native_v_m_s,
        real_input.initial_native_height_m,
        label="WRF v",
    )
    ax.plot(
        np.hypot(
            real_input.initial_native_u_m_s,
            real_input.initial_native_v_m_s,
        ),
        real_input.initial_native_height_m,
        label="WRF speed",
    )
    ax.plot(
        real_input.initial_u,
        grid.z_primary,
        linestyle="--",
        label="SCM u init",
    )
    ax.plot(
        real_input.initial_v,
        grid.z_primary,
        linestyle="--",
        label="SCM v init",
    )
    ax.set_ylim(0.0, config.domain_height_m)
    ax.set_xlabel(r"wind (m s$^{-1}$)")
    ax.set_ylabel("z AGL (m)")
    ax.set_title("17 UTC wind initial condition")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    ax.plot(
        real_input.initial_native_theta_k,
        real_input.initial_native_height_m,
        label="WRF theta",
    )
    ax.plot(
        real_input.initial_theta,
        grid.z_primary,
        linestyle="--",
        label="SCM theta init",
    )
    ax.set_ylim(0.0, config.domain_height_m)
    ax.set_xlabel(r"$\theta$ (K)")
    ax.set_ylabel("z AGL (m)")
    ax.set_title("17 UTC potential-temperature initial condition")
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    ax.plot(
        real_input.initial_native_tke_m2_s2,
        real_input.initial_native_height_m,
        label="WRF TKE_PBL",
    )
    ax.plot(
        real_input.initial_k,
        grid.z_secondary,
        linestyle="--",
        label="SCM k init",
    )
    ax.set_ylim(0.0, config.domain_height_m)
    ax.set_xlabel(r"$k$ (m$^2$ s$^{-2}$)")
    ax.set_ylabel("z AGL (m)")
    ax.set_title("17 UTC TKE initial condition")
    ax.legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Real-case input adapter: ~20 N, 47.2--48.3 E, 17--22 UTC",
        y=1.01,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if config.show_figures:
        plt.show()
    else:
        plt.close(fig)


def _symmetric_l2_time(
    a: np.ndarray,
    b: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    aa = np.asarray(a)[:, mask]
    bb = np.asarray(b)[:, mask]
    numerator = np.sqrt(np.sum((aa - bb) ** 2, axis=1))
    denominator = (
        np.sqrt(np.sum(aa**2, axis=1))
        + np.sqrt(np.sum(bb**2, axis=1))
    )
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1.0e-30,
    )


def pairwise_gap_metrics(
    a: dict[str, Any],
    b: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    qnse: base.QNSEParameters,
) -> dict[str, np.ndarray]:
    if not np.allclose(a["time_s"], b["time_s"]):
        raise ValueError("Pairwise outputs must have identical saved times.")

    primary = np.asarray(a["z_primary"]) <= config.diagnostic_height_max_m
    secondary = base.interior_height_mask(
        np.asarray(a["z_secondary"]),
        config.diagnostic_height_max_m,
    )

    ha = base.turbulent_layer_height(
        a["k"],
        a["z_secondary"],
        config,
        qnse,
    )
    hb = base.turbulent_layer_height(
        b["k"],
        b["z_secondary"],
        config,
        qnse,
    )

    return {
        "ustar": np.abs(a["ustar"] - b["ustar"]),
        "U": base._rmse_time(a["U"], b["U"], primary),
        "theta": base._rmse_time(
            a["theta"], b["theta"], primary
        ),
        "k": _symmetric_l2_time(
            a["k"], b["k"], secondary
        ),
        "epsilon": _symmetric_l2_time(
            a["epsilon"], b["epsilon"], secondary
        ),
        "Km": _symmetric_l2_time(
            a["Km"], b["Km"], secondary
        ),
        "Kh": _symmetric_l2_time(
            a["Kh"], b["Kh"], secondary
        ),
        "momentum_flux": _symmetric_l2_time(
            a["momentum_flux"],
            b["momentum_flux"],
            secondary,
        ),
        "wtheta": _symmetric_l2_time(
            a["wtheta"],
            b["wtheta"],
            secondary,
        ),
        "PBLH": np.abs(ha - hb),
    }


def plot_three_model_pairwise_gap_evolution(
    original_out: dict[str, Any],
    modified_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    qnse: base.QNSEParameters,
    path: Path,
) -> None:
    pairs = {
        "k-e vs modified": pairwise_gap_metrics(
            original_out, modified_out, config, qnse
        ),
        "k-e vs QNSE": pairwise_gap_metrics(
            original_out, qnse_out, config, qnse
        ),
        "modified vs QNSE": pairwise_gap_metrics(
            modified_out, qnse_out, config, qnse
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

    time_h = np.asarray(modified_out["time_h"])
    fig, axes = plt.subplots(
        2, 5, figsize=(22, 8.5), squeeze=False
    )
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        for label, metrics in pairs.items():
            ax.plot(time_h, metrics[key], label=label)
        ax.set_xlabel("Hours since 17:00 UTC")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle(
        "All pairwise model gaps through the 17--22 UTC real-SBL experiment",
        y=1.01,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if config.show_figures:
        plt.show()
    else:
        plt.close(fig)


def plot_three_model_process_pairwise_gap_evolution(
    original_out: dict[str, Any],
    modified_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    path: Path,
) -> None:
    z = np.asarray(modified_out["z_secondary"])
    mask = base.interior_height_mask(
        z,
        config.diagnostic_height_max_m,
    )
    time_h = np.asarray(modified_out["time_h"])

    pairs = (
        ("k-e vs modified", original_out, modified_out),
        ("k-e vs QNSE", original_out, qnse_out),
        ("modified vs QNSE", modified_out, qnse_out),
    )
    terms = (
        ("S", r"$S$"),
        ("B", r"$B$"),
        ("T", r"$T$"),
        ("dk_dt", r"$\partial k/\partial t$"),
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(12.5, 8.5), squeeze=False
    )
    for ax, (key, title) in zip(axes.flat, terms):
        for pair_label, a, b in pairs:
            error = base._symmetric_profile_error(
                a[key], b[key], mask
            )
            ax.plot(time_h, error, label=pair_label)
        ax.set_xlabel("Hours since 17:00 UTC")
        ax.set_ylabel("Symmetric profile error")
        ax.set_ylim(bottom=0.0)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "All pairwise S/B/T/process gaps through the real-SBL experiment"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if config.show_figures:
        plt.show()
    else:
        plt.close(fig)


def plot_three_model_hourly_profiles_real(
    original_out: dict[str, Any],
    modified_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    path: Path,
) -> None:
    indices = base.nearest_time_indices(
        modified_out["time_h"],
        config.profile_times_h,
    )
    z_p = np.asarray(modified_out["z_primary"])
    z_s = np.asarray(modified_out["z_secondary"])
    mask_p = z_p <= config.diagnostic_height_max_m
    mask_s = base.interior_height_mask(
        z_s, config.diagnostic_height_max_m
    )

    variables = (
        ("U", z_p, mask_p, r"$U$ (m s$^{-1}$)", "Wind speed"),
        ("theta", z_p, mask_p, r"$\theta$ (K)", "Potential temperature"),
        ("k", z_s, mask_s, r"$k$ (m$^2$ s$^{-2}$)", "TKE"),
        ("epsilon", z_s, mask_s, r"$\epsilon$ (m$^2$ s$^{-3}$)", "Dissipation"),
        ("Km", z_s, mask_s, r"$K_m$ (m$^2$ s$^{-1}$)", "Momentum diffusivity"),
        ("Kh", z_s, mask_s, r"$K_h$ (m$^2$ s$^{-1}$)", "Heat diffusivity"),
        (
            "momentum_flux",
            z_s,
            mask_s,
            r"Momentum flux (m$^2$ s$^{-2}$)",
            "Momentum flux",
        ),
        (
            "wtheta",
            z_s,
            mask_s,
            r"$w'\theta'$ (K m s$^{-1}$)",
            "Heat flux",
        ),
    )

    fig, axes = plt.subplots(
        len(variables),
        len(indices),
        figsize=(4.2 * len(indices), 3.0 * len(variables)),
        squeeze=False,
    )

    for row, (key, z, mask, xlabel, label) in enumerate(variables):
        for col, index in enumerate(indices):
            ax = axes[row, col]
            ax.plot(
                original_out[key][index, mask],
                z[mask],
                label="k-e",
                linestyle="--",
            )
            ax.plot(
                modified_out[key][index, mask],
                z[mask],
                label="modified",
            )
            ax.plot(
                qnse_out[key][index, mask],
                z[mask],
                label="QNSE",
                linestyle=":",
            )
            ax.set_ylim(
                0.0,
                config.diagnostic_height_max_m,
            )
            ax.grid(True, alpha=0.3)
            ax.set_title(
                f"{label}\n"
                + utc_label_from_output(
                    modified_out, index
                )
            )
            ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel("z AGL (m)")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    fig.suptitle(
        "Three-model real-case profiles at each UTC hour",
        y=1.002,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    if config.show_figures:
        plt.show()
    else:
        plt.close(fig)


def plot_three_model_hourly_process_profiles_real(
    original_out: dict[str, Any],
    modified_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    path: Path,
) -> None:
    indices = base.nearest_time_indices(
        modified_out["time_h"],
        config.profile_times_h,
    )
    z = np.asarray(modified_out["z_secondary"])
    mask = base.interior_height_mask(
        z, config.diagnostic_height_max_m
    )
    variables = (
        ("S", r"$S$"),
        ("B", r"$B$"),
        ("T", r"$T$"),
        ("dk_dt", r"$\partial k/\partial t$"),
    )

    fig, axes = plt.subplots(
        len(variables),
        len(indices),
        figsize=(4.2 * len(indices), 3.1 * len(variables)),
        squeeze=False,
    )

    for row, (key, label) in enumerate(variables):
        for col, index in enumerate(indices):
            ax = axes[row, col]
            ax.plot(
                original_out[key][index, mask],
                z[mask],
                label="k-e",
                linestyle="--",
            )
            ax.plot(
                modified_out[key][index, mask],
                z[mask],
                label="modified",
            )
            ax.plot(
                qnse_out[key][index, mask],
                z[mask],
                label="QNSE",
                linestyle=":",
            )
            ax.axvline(0.0, linewidth=0.8)
            ax.set_ylim(
                0.0,
                config.diagnostic_height_max_m,
            )
            ax.set_title(
                f"{label}\n"
                + utc_label_from_output(
                    modified_out, index
                )
            )
            ax.set_xlabel(r"m$^2$ s$^{-3}$")
            if col == 0:
                ax.set_ylabel("z AGL (m)")
            ax.grid(True, alpha=0.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    fig.suptitle(
        "Three-model TKE-budget profiles at each UTC hour",
        y=1.002,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    if config.show_figures:
        plt.show()
    else:
        plt.close(fig)


# =============================================================================
# 11B. REAL-CASE SAME-FRAME SUMMARY DIAGNOSTICS
# =============================================================================

def _interp_profile_timeseries_to_height(
    values: np.ndarray,
    z: np.ndarray,
    target_height_m: float,
) -> np.ndarray:
    """Interpolate a saved (time, height) profile field to one AGL height."""
    arr = np.asarray(values, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    return np.array(
        [
            np.interp(
                target_height_m,
                z_arr,
                arr[t],
                left=arr[t, 0],
                right=arr[t, -1],
            )
            for t in range(arr.shape[0])
        ],
        dtype=float,
    )


def _model_10m_speed(out: dict[str, Any]) -> np.ndarray:
    u10 = _interp_profile_timeseries_to_height(
        out["u"], out["z_primary"], 10.0
    )
    v10 = _interp_profile_timeseries_to_height(
        out["v"], out["z_primary"], 10.0
    )
    return np.hypot(u10, v10)


def _model_pblh(
    out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
) -> np.ndarray:
    return base.turbulent_layer_height(
        out["k"],
        out["z_secondary"],
        config,
        base.QNSE,
    )


def plot_three_model_surface_timeseries_real(
    original_out: dict[str, Any],
    modified_out: dict[str, Any],
    qnse_out: dict[str, Any],
    real_input: RealCaseInput,
    config: base.PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Same-frame time series for the most useful bulk/surface diagnostics.

    WRF curves are references only; the three turbulence routes remain the
    quantities being compared.  All model lines start from the same WRF-derived
    state and use the same time-varying surface theta, z0 and large-scale wind
    forcing.
    """
    time_h = np.asarray(modified_out["time_h"], dtype=float)
    forcing_h = np.asarray(real_input.forcing_time_s, dtype=float) / 3600.0

    models = (
        ("k-e", original_out, "--"),
        ("modified", modified_out, "-"),
        ("QNSE", qnse_out, ":"),
    )

    fig, axes = plt.subplots(2, 4, figsize=(19, 9), squeeze=False)

    # 10-m wind speed.
    ax = axes[0, 0]
    for label, out, ls in models:
        ax.plot(time_h, _model_10m_speed(out), label=label, linestyle=ls)
    ax.plot(
        forcing_h,
        np.hypot(real_input.wrf_u10_m_s, real_input.wrf_v10_m_s),
        marker="o",
        linewidth=1.0,
        label="WRF reference",
    )
    ax.set_title("10-m wind speed")
    ax.set_ylabel(r"m s$^{-1}$")

    # Friction velocity.
    ax = axes[0, 1]
    for label, out, ls in models:
        ax.plot(time_h, out["ustar"], label=label, linestyle=ls)
    ax.set_title(r"Friction velocity $u_*$")
    ax.set_ylabel(r"m s$^{-1}$")

    # Turbulent-layer height / PBLH-like diagnostic.
    ax = axes[0, 2]
    for label, out, ls in models:
        ax.plot(time_h, _model_pblh(out, config), label=label, linestyle=ls)
    if np.any(np.isfinite(real_input.wrf_pblh_m)):
        ax.plot(
            forcing_h,
            real_input.wrf_pblh_m,
            marker="o",
            linewidth=1.0,
            label="WRF PBLH",
        )
    ax.set_title("Turbulent-layer height / WRF PBLH")
    ax.set_ylabel("m")

    # Surface momentum-stress magnitude = u*^2.
    ax = axes[0, 3]
    for label, out, ls in models:
        ax.plot(time_h, out["ustar"] ** 2, label=label, linestyle=ls)
    ax.set_title(r"Surface momentum-flux magnitude $u_*^2$")
    ax.set_ylabel(r"m$^2$ s$^{-2}$")

    # Surface kinematic heat flux from MOST.
    ax = axes[1, 0]
    for label, out, ls in models:
        ax.plot(
            time_h,
            -np.asarray(out["ustar"]) * np.asarray(out["theta_star"]),
            label=label,
            linestyle=ls,
        )
    ax.axhline(0.0, linewidth=0.8)
    ax.set_title(r"Surface kinematic heat flux $w'\theta'_0$")
    ax.set_ylabel(r"K m s$^{-1}$")

    # theta star.
    ax = axes[1, 1]
    for label, out, ls in models:
        ax.plot(time_h, out["theta_star"], label=label, linestyle=ls)
    ax.axhline(0.0, linewidth=0.8)
    ax.set_title(r"Surface temperature scale $\theta_*$")
    ax.set_ylabel("K")

    # inverse Obukhov length.
    ax = axes[1, 2]
    for label, out, ls in models:
        ax.plot(time_h, out["inv_L"], label=label, linestyle=ls)
    ax.axhline(0.0, linewidth=0.8)
    ax.set_title(r"Inverse Obukhov length $1/L$")
    ax.set_ylabel(r"m$^{-1}$")

    # Common prescribed/diagnosed forcing panel.
    ax = axes[1, 3]
    ax.plot(forcing_h, real_input.surface_theta_k, marker="o", label=r"WRF $\theta_s$")
    ax2 = ax.twinx()
    ax2.plot(forcing_h, real_input.z0_m, marker="s", label=r"ERA5 $z_0$")
    ax.set_title("Common real-case surface forcing")
    ax.set_ylabel(r"$\theta_s$ (K)")
    ax2.set_ylabel(r"$z_0$ (m)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="best")

    for ax in axes.flat:
        ax.set_xlabel("Hours since 17:00 UTC")
        ax.grid(True, alpha=0.3)
    # Put the model legend on one uncluttered panel as well.
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=7)
    axes[0, 2].legend(fontsize=7)
    axes[0, 3].legend(fontsize=7)

    fig.suptitle(
        "Real SBL case: k-e / modified / QNSE same-frame bulk comparison\n"
        "~20 N, 47.2--48.3 E; 2024-01-01 17:00--22:00 UTC",
        y=1.01,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if config.show_figures:
        plt.show()
    else:
        plt.close(fig)


def plot_three_model_all_common_profiles_real(
    original_out: dict[str, Any],
    modified_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    output_dir: Path,
) -> None:
    """Write several readable same-frame profile atlases.

    Splitting into pages avoids one unreadable giant figure while preserving the
    user's key requirement: every panel overlays k-e, modified and QNSE.
    """
    indices = base.nearest_time_indices(
        modified_out["time_h"], config.profile_times_h
    )
    z_p = np.asarray(modified_out["z_primary"])
    z_s = np.asarray(modified_out["z_secondary"])
    mask_p = z_p <= config.diagnostic_height_max_m
    mask_s = base.interior_height_mask(z_s, config.diagnostic_height_max_m)

    groups = {
        "mean_state": (
            ("u", z_p, mask_p, r"$u$ (m s$^{-1}$)", "u wind"),
            ("v", z_p, mask_p, r"$v$ (m s$^{-1}$)", "v wind"),
            ("U", z_p, mask_p, r"$U$ (m s$^{-1}$)", "Wind speed"),
            ("theta", z_p, mask_p, r"$\theta$ (K)", "Potential temperature"),
        ),
        "turbulence_state": (
            ("k", z_s, mask_s, r"$k$ (m$^2$ s$^{-2}$)", "TKE"),
            ("epsilon", z_s, mask_s, r"$\epsilon$ (m$^2$ s$^{-3}$)", "Dissipation"),
            ("Km", z_s, mask_s, r"$K_m$ (m$^2$ s$^{-1}$)", "Momentum diffusivity"),
            ("Kh", z_s, mask_s, r"$K_h$ (m$^2$ s$^{-1}$)", "Heat diffusivity"),
            ("Kk", z_s, mask_s, r"$K_k$ (m$^2$ s$^{-1}$)", "TKE diffusivity"),
            ("Ri", z_s, mask_s, r"$Ri$", "Gradient Richardson number"),
            ("N2", z_s, mask_s, r"$N^2$ (s$^{-2}$)", "Buoyancy frequency squared"),
        ),
        "flux_transport": (
            ("uw", z_s, mask_s, r"$u'w'$ (m$^2$ s$^{-2}$)", "u-momentum flux"),
            ("vw", z_s, mask_s, r"$v'w'$ (m$^2$ s$^{-2}$)", "v-momentum flux"),
            ("momentum_flux", z_s, mask_s, r"$|\tau|$ (m$^2$ s$^{-2}$)", "Momentum-flux magnitude"),
            ("wtheta", z_s, mask_s, r"$w'\theta'$ (K m s$^{-1}$)", "Heat flux"),
            ("wk", z_s, mask_s, r"$w'k$ (m$^3$ s$^{-3}$)", "TKE transport flux"),
            ("S", z_s, mask_s, r"m$^2$ s$^{-3}$", "Shear production S"),
            ("B", z_s, mask_s, r"m$^2$ s$^{-3}$", "Buoyancy B"),
            ("T", z_s, mask_s, r"m$^2$ s$^{-3}$", "Transport T"),
            ("dk_dt", z_s, mask_s, r"m$^2$ s$^{-3}$", r"$\partial k/\partial t$"),
        ),
    }

    models = (
        ("k-e", original_out, "--"),
        ("modified", modified_out, "-"),
        ("QNSE", qnse_out, ":"),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for group_name, variables in groups.items():
        fig, axes = plt.subplots(
            len(variables),
            len(indices),
            figsize=(4.0 * len(indices), 2.8 * len(variables)),
            squeeze=False,
        )
        for row, (key, z, mask, xlabel, title) in enumerate(variables):
            for col, index in enumerate(indices):
                ax = axes[row, col]
                for model_label, out, ls in models:
                    if key not in out:
                        continue
                    ax.plot(
                        np.asarray(out[key])[index, mask],
                        z[mask],
                        label=model_label,
                        linestyle=ls,
                    )
                if key in {"uw", "vw", "wtheta", "wk", "S", "B", "T", "dk_dt"}:
                    ax.axvline(0.0, linewidth=0.7)
                ax.set_ylim(0.0, config.diagnostic_height_max_m)
                ax.grid(True, alpha=0.3)
                ax.set_title(
                    f"{title}\n{utc_label_from_output(modified_out, index)}",
                    fontsize=9,
                )
                ax.set_xlabel(xlabel)
                if col == 0:
                    ax.set_ylabel("z AGL (m)")
                if row == 0 and col == 0:
                    ax.legend(fontsize=7)
        fig.suptitle(
            f"Three-model same-frame profile atlas: {group_name.replace('_', ' ')}",
            y=1.002,
        )
        fig.tight_layout()
        fig.savefig(
            output_dir / f"three_model_all_profiles_{group_name}_UTC.png",
            dpi=180,
            bbox_inches="tight",
        )
        if config.show_figures:
            plt.show()
        else:
            plt.close(fig)


# =============================================================================
# 12. CSV / JSON OUTPUTS
# =============================================================================

def save_real_input_summary_csv(
    real_input: RealCaseInput,
    path: Path,
) -> None:
    frame = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(
                real_input.forcing_time_utc
            ),
            "surface_theta_K": real_input.surface_theta_k,
            "ERA5_z0_mnth_m": real_input.z0_m,
            "ERA5_z0_moda_reference_m": (
                real_input.z0_moda_reference_m
            ),
            "geostrophic_u_pressure_gradient_m_s": (
                real_input.ug_proxy_m_s
            ),
            "geostrophic_v_pressure_gradient_m_s": (
                real_input.vg_proxy_m_s
            ),
            "WRF_U10_m_s": real_input.wrf_u10_m_s,
            "WRF_V10_m_s": real_input.wrf_v10_m_s,
            "WRF_10m_speed_m_s": np.hypot(
                real_input.wrf_u10_m_s,
                real_input.wrf_v10_m_s,
            ),
            "WRF_HFX_W_m2": real_input.wrf_hfx_w_m2,
            "WRF_PBLH_m": real_input.wrf_pblh_m,
            "WRF_TSK_K": real_input.wrf_tsk_k,
            "WRF_T2_K": real_input.wrf_t2_k,
            "WRF_theta2_K": real_input.wrf_theta2_k,
            "WRF_T2_minus_TSK_K": (
                real_input.wrf_t2_k
                - real_input.wrf_tsk_k
            ),
            "WRF_theta2_minus_theta_surface_K": (
                real_input.wrf_theta2_k
                - real_input.surface_theta_k
            ),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def save_pairwise_gap_csv(
    original_out: dict[str, Any],
    modified_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    qnse: base.QNSEParameters,
    path: Path,
) -> None:
    pair_defs = (
        ("ke_modified", original_out, modified_out),
        ("ke_qnse", original_out, qnse_out),
        ("modified_qnse", modified_out, qnse_out),
    )
    data: dict[str, Any] = {
        "time_h_since_17UTC": modified_out["time_h"],
        "time_utc": pd.to_datetime(
            modified_out["time_utc"]
        ),
    }

    for prefix, a, b in pair_defs:
        metrics = pairwise_gap_metrics(
            a, b, config, qnse
        )
        for key, value in metrics.items():
            data[f"{prefix}_{key}"] = value

    pd.DataFrame(data).to_csv(path, index=False)


def save_hourly_three_model_profiles(
    original_out: dict[str, Any],
    modified_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: base.PhysicalNumericalConfig,
    output_dir: Path,
) -> None:
    indices = base.nearest_time_indices(
        modified_out["time_h"],
        config.profile_times_h,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    primary_keys = ("u", "v", "U", "theta")
    secondary_keys = (
        "k", "epsilon", "Km", "Kh",
        "momentum_flux", "wtheta",
        "S", "B", "T", "dk_dt",
    )

    for index in indices:
        timestamp = np.datetime_as_string(
            modified_out["time_utc"][index],
            unit="m",
        )
        tag = (
            timestamp.replace("-", "")
            .replace(":", "")
            .replace("T", "_")
        )

        primary = {
            "z_m": modified_out["z_primary"]
        }
        for model_name, out in (
            ("ke", original_out),
            ("modified", modified_out),
            ("qnse", qnse_out),
        ):
            for key in primary_keys:
                primary[f"{model_name}_{key}"] = out[key][index]

        pd.DataFrame(primary).to_csv(
            output_dir / f"primary_profiles_{tag}UTC.csv",
            index=False,
        )

        secondary = {
            "z_m": modified_out["z_secondary"]
        }
        for model_name, out in (
            ("ke", original_out),
            ("modified", modified_out),
            ("qnse", qnse_out),
        ):
            for key in secondary_keys:
                secondary[f"{model_name}_{key}"] = out[key][index]

        pd.DataFrame(secondary).to_csv(
            output_dir / f"secondary_profiles_{tag}UTC.csv",
            index=False,
        )


# =============================================================================
# 13. MAIN
# =============================================================================

def main() -> None:
    print("=" * 78)
    print("REAL WRF SBL THREE-MODEL COMPARISON")
    print("=" * 78)
    print("Spatial target : ~20 N, 47.2--48.3 E")
    print("Time target    : 2024-01-01 17:00--22:00 UTC (NOT local time)")
    print("Models         : k-e / modified / QNSE")
    print()

    config, real_input = prepare_real_case(REAL_CASE)

    print("Resolved real-case input:")
    print(
        f"  selected cells       = {real_input.selected_cell_count}"
    )
    print(
        "  actual latitude      = "
        f"{real_input.actual_lat_min_deg:.3f}--"
        f"{real_input.actual_lat_max_deg:.3f} N "
        f"(mean {real_input.actual_lat_mean_deg:.3f})"
    )
    print(
        "  actual longitude     = "
        f"{real_input.actual_lon_min_deg:.3f}--"
        f"{real_input.actual_lon_max_deg:.3f} E"
    )
    print(
        f"  Coriolis f           = {config.f_cor:.6e} s^-1"
    )
    print(
        f"  theta_ref            = {config.theta_ref:.3f} K"
    )
    print(
        "  ERA5 z0 (17--22 UTC) = "
        + ", ".join(
            f"{value:.6f}" for value in real_input.z0_m
        )
        + " m"
    )
    print(
        "  ERA5 moda z0 ref     = "
        f"{real_input.z0_moda_reference_m:.6f} m"
    )
    print(
        "  equivalent surface-theta tendency = "
        f"{config.cooling_rate_k_s * 3600.0:.4f} K h^-1"
    )
    print()

    install_real_case_surface_layer()
    print_real_case_preflight(config, real_input, REAL_CASE)

    print("Running original Somrath k-e ...")
    original_out = run_kepsilon_real(
        config,
        base.ORIGINAL_COEFFICIENTS,
        real_input,
        REAL_CASE,
    )

    print("Running modified k-e ...")
    modified_out = run_kepsilon_real(
        config,
        base.COEFFICIENTS,
        real_input,
        REAL_CASE,
    )

    print("Running fixed QNSE ...")
    qnse_out = run_qnse_real(
        config,
        base.QNSE,
        real_input,
        REAL_CASE,
    )

    # Reuse all existing three-model diagnostics from the original code.
    output_dir = base.generate_outputs(
        modified_out,
        original_out,
        qnse_out,
        config,
        base.COEFFICIENTS,
        base.QNSE,
    )

    # Extra real-case and truly pairwise diagnostics.
    plot_real_input_summary(
        real_input,
        config,
        output_dir / "real_case_input_summary.png",
    )
    plot_three_model_surface_timeseries_real(
        original_out,
        modified_out,
        qnse_out,
        real_input,
        config,
        output_dir / "three_model_surface_timeseries_real.png",
    )
    plot_three_model_all_common_profiles_real(
        original_out,
        modified_out,
        qnse_out,
        config,
        output_dir,
    )
    plot_three_model_hourly_profiles_real(
        original_out,
        modified_out,
        qnse_out,
        config,
        output_dir / "three_model_hourly_profiles_UTC.png",
    )
    plot_three_model_hourly_process_profiles_real(
        original_out,
        modified_out,
        qnse_out,
        config,
        output_dir / "three_model_hourly_process_profiles_UTC.png",
    )
    plot_three_model_pairwise_gap_evolution(
        original_out,
        modified_out,
        qnse_out,
        config,
        base.QNSE,
        output_dir / "three_model_pairwise_gap_evolution.png",
    )
    plot_three_model_process_pairwise_gap_evolution(
        original_out,
        modified_out,
        qnse_out,
        config,
        output_dir / "three_model_process_pairwise_gap_evolution.png",
    )

    save_real_input_summary_csv(
        real_input,
        output_dir / "real_case_forcing_summary.csv",
    )
    save_pairwise_gap_csv(
        original_out,
        modified_out,
        qnse_out,
        config,
        base.QNSE,
        output_dir / "three_model_pairwise_gap_timeseries.csv",
    )
    save_hourly_three_model_profiles(
        original_out,
        modified_out,
        qnse_out,
        config,
        output_dir / "hourly_profile_csvs",
    )

    (output_dir / "real_case_metadata.json").write_text(
        json.dumps(
            {
                "real_case_config": asdict(REAL_CASE),
                "derived_input_metadata": real_input.metadata,
                "physical_numerical_config": asdict(config),
                "model_labels": {
                    "k-e": asdict(base.ORIGINAL_COEFFICIENTS),
                    "modified": asdict(base.COEFFICIENTS),
                    "QNSE": asdict(base.QNSE),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 78)
    print(f"Outputs saved in: {output_dir.resolve()}")
    print("=" * 78)
    print(
        "Final u* (k-e)      : "
        f"{original_out['ustar'][-1]:.6f} m s^-1"
    )
    print(
        "Final u* (modified) : "
        f"{modified_out['ustar'][-1]:.6f} m s^-1"
    )
    print(
        "Final u* (QNSE)     : "
        f"{qnse_out['ustar'][-1]:.6f} m s^-1"
    )
    print()
    print("Primary new figures:")
    print("  real_case_input_summary.png")
    print("  three_model_surface_timeseries_real.png")
    print("  three_model_all_profiles_mean_state_UTC.png")
    print("  three_model_all_profiles_turbulence_state_UTC.png")
    print("  three_model_all_profiles_flux_transport_UTC.png")
    print("  three_model_hourly_profiles_UTC.png")
    print("  three_model_hourly_process_profiles_UTC.png")
    print("  three_model_pairwise_gap_evolution.png")
    print("  three_model_process_pairwise_gap_evolution.png")


if __name__ == "__main__":
    main()
