# -*- coding: utf-8 -*-
"""
WRF Arabian Peninsula macro-to-local stable boundary-layer screening v2
======================================================================

Purpose
-------
Integrates two complementary approaches:

A. Supervisor-style regional / cross-section inspection
   - land only
   - broad terrain-flatness screening
   - multiple latitude-oriented macro slices
   - TH2 / wind / heat-flux / PBLH / N2 / TKE diagnostics
   - retains ALL available time steps rather than pre-selecting 17:00-04:00

B. Automated local quantitative screening
   - rolling nocturnal windows
   - SWDOWN
   - surface cooling
   - HFX / ACHFX
   - wind speed and circular wind-direction variability
   - precipitation
   - near-surface stability proxy
   - PBLH maturity / variability as a SOFT criterion
   - spatial homogeneity
   - optional vertical validation using theta, N2, Bulk Ri and TKE

Important interpretation
------------------------
In the supervisor's "Potential Temperature and Wind Cross sections ... with
BL height" figure:
    BLACK LINE = PBLH (diagnosed boundary-layer height)
    BLUE CONTOURS = N^2
It is therefore incorrect to call the black line itself "convection".
Very large early-evening PBLH peaks are treated here as a transition /
deep-boundary-layer flag and are penalised softly rather than deleted.

Expected WRF files
------------------
C:\\Users\\zaish\\Desktop\\dissertation\\WRF\\
    wrfout_d01_2024-01-01_00_00_00_trimmed.nc
    wrfout_d01_2024-01-02_00_00_00_trimmed.nc

Dependencies
------------
pip install xarray netCDF4 numpy pandas scipy matplotlib

Run
---
python wrf_sbl_macro_local_v2.py
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
import xarray as xr
from scipy.constants import g
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    distance_transform_edt,
    gaussian_filter,
    generate_binary_structure,
    label,
    maximum_filter,
    minimum_filter,
)


# =============================================================================
# 1. PATHS
# =============================================================================

WRF_FILES = [
    Path(r"C:\Users\zaish\Desktop\dissertation\WRF\wrfout_d01_2024-01-01_00_00_00_trimmed.nc"),
    Path(r"C:\Users\zaish\Desktop\dissertation\WRF\wrfout_d01_2024-01-02_00_00_00_trimmed.nc"),
]

OUTPUT_DIR = (
    Path(r"C:\Users\zaish\Desktop\dissertation\WRF")
    / "sbl_macro_local_v2_output"
)

DISPLAY_TIMEZONE = "Asia/Riyadh"


# =============================================================================
# 2. DOMAIN / MACRO-SLICE CONFIGURATION
# =============================================================================

# Approximate Arabian Peninsula polygon.
# This is only a geographical crop. LANDMASK remains the actual land-only gate.
# Edit if your exact study-domain definition differs.
PENINSULA_POLYGON_LON_LAT = [
    (34.0, 28.5),
    (36.0, 31.5),
    (42.0, 32.0),
    (47.5, 31.0),
    (51.5, 28.0),
    (56.5, 26.5),
    (60.7, 23.5),
    (60.7, 16.0),
    (57.0, 13.0),
    (50.0, 12.0),
    (43.0, 12.0),
    (39.0, 16.0),
    (36.0, 22.0),
    (34.0, 28.5),
]

USE_PENINSULA_POLYGON = True

# Multiple macro slices over the peninsula.
# At 27-km WRF resolution, a 3-row corridor is ~81 km wide.
SLICE_LATITUDES_DEG = [14, 16, 18, 20, 22, 24, 26, 28, 30]
SLICE_HALF_WIDTH_CELLS = 1

# Minimum zonal length of a flat segment for a macro slice.
MACRO_MIN_CONTIGUOUS_X_CELLS = 5

# Terrain screening, intentionally broad at the macro stage.
TERRAIN_GAUSSIAN_SIGMA_CELLS = 2.0
MAX_SMOOTHED_SLOPE_M_PER_KM = 2.5

RELIEF_RADIUS_CELLS = 2        # 5x5 local window
MAX_LOCAL_RELIEF_M = 250.0

# Optional light morphology to remove one-cell holes/noise in macro flat mask.
APPLY_TERRAIN_MORPHOLOGY = True


# =============================================================================
# 3. ROLLING LOCAL-SBL SCREENING
# =============================================================================

# Keep all time steps in the file, but score each possible rolling window.
WINDOW_HOURS = 6.0
MIN_WINDOW_COVERAGE = 0.85

# Hard physical / validity conditions.
MAX_SWDOWN_WM2 = 10.0
MIN_NIGHT_FRACTION = 0.80

MIN_COOLING_RATE_K_PER_H = 0.05
MIN_NEGATIVE_HFX_FRACTION = 0.70

MIN_WIND_SPEED_MS = 1.5
MAX_WIND_SPEED_MS = 10.0
MIN_VALID_WIND_FRACTION = 0.80

# Extremely rotating winds can still be removed hard.
# Smaller differences are handled continuously in the score.
MAX_HARD_DIRECTION_STD_DEG = 35.0

MAX_WINDOW_PRECIP_MM = 0.10

# T2 warmer than skin surface is a near-surface stable proxy.
REQUIRE_T2_ABOVE_TSK = True
MIN_T2_MINUS_TSK_K = 0.20
MIN_SURFACE_STABLE_FRACTION = 0.60

# A candidate along a macro slice should be at least 3 grid columns long.
# With a 3-row slice corridor this is nominally ~81 x 81 km.
MIN_LOCAL_SEGMENT_X_CELLS = 3

# At each longitude, at least this fraction of rows in the slice corridor
# must satisfy the rolling-window hard conditions.
MIN_COLUMN_PASS_FRACTION = 0.67

# PBLH is NOT made a strict hard condition because it is scheme dependent.
# These values only define a maturity / transition penalty.
PBLH_GOOD_P90_M = 500.0
PBLH_BAD_P90_M = 1400.0
PBLH_GOOD_CV = 0.20
PBLH_BAD_CV = 0.90

# Used only for an interpretable flag in CSV.
DEEP_PBL_FLAG_M = 1200.0

# Local-candidate deduplication.
DEDUP_TIME_OVERLAP_FRACTION = 0.50
DEDUP_SPACE_IOU = 0.50


# =============================================================================
# 4. VERTICAL VALIDATION
# =============================================================================

RUN_VERTICAL_VALIDATION = True
VERTICAL_VALIDATE_TOP_N = 20

# Low atmosphere range used for vertical stability diagnostics.
VERTICAL_DIAGNOSTIC_TOP_M = 1000.0
BULK_RI_TARGET_HEIGHT_M = 500.0

# Broad score preferences, not universal critical values.
RI_GOOD_LOW = 0.05
RI_GOOD_HIGH = 0.50
RI_BAD_HIGH = 1.50


# =============================================================================
# 5. DIAGNOSTIC OUTPUT
# =============================================================================

TOP_N_UNIQUE_CANDIDATES = 30
MAKE_MACRO_SLICE_TIMESERIES = True

# Produce supervisor-style cross-section pages for the best candidates.
MAKE_CANDIDATE_CROSS_SECTIONS = True
CROSS_SECTION_TOP_N = 5

# "all" = retain all 48 available time steps in cross-section pages.
# "context" = candidate window +/- CROSS_SECTION_CONTEXT_HOURS.
CROSS_SECTION_TIME_MODE = "all"
CROSS_SECTION_CONTEXT_HOURS = 8

# 12 panels per page, like the supervisor notebook.
PANELS_PER_PAGE = 12

# Also output supervisor-style surface panels around the top candidates.
MAKE_SURFACE_PANELS = True
SURFACE_PANEL_TOP_N = 5

FIGURE_DPI = 170


# =============================================================================
# 6. DATA STRUCTURES
# =============================================================================

@dataclass
class MacroSlice:
    slice_id: int
    target_lat: float
    actual_lat: float
    center_j: int
    j0: int
    j1: int
    flat_x_mask: np.ndarray
    flat_x_segments: List[Tuple[int, int]]


# =============================================================================
# 7. BASIC FILE / TIME UTILITIES
# =============================================================================

def require_files(paths: Sequence[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing WRF input files:\n" + "\n".join(missing)
        )


def parse_wrf_times(times_array: np.ndarray) -> pd.DatetimeIndex:
    parsed: List[pd.Timestamp] = []

    for row in times_array:
        if isinstance(row, (bytes, np.bytes_)):
            text = row.decode("utf-8")
        else:
            arr = np.asarray(row)
            if arr.dtype.kind == "S":
                text = b"".join(arr.tolist()).decode("utf-8")
            else:
                text = "".join(str(x) for x in arr.tolist())

        text = text.strip().replace("_", " ")
        parsed.append(pd.to_datetime(text, utc=True))

    return pd.DatetimeIndex(parsed)


def get_times(ds: xr.Dataset) -> pd.DatetimeIndex:
    if "Times" in ds.variables:
        return parse_wrf_times(ds["Times"].values)

    raise KeyError("WRF variable 'Times' was not found.")


def open_wrf_files(
    paths: Sequence[Path],
) -> Tuple[xr.Dataset, pd.DatetimeIndex]:
    datasets = [
        xr.open_dataset(
            path,
            decode_times=False,
            mask_and_scale=True,
            cache=False,
        )
        for path in paths
    ]

    ds = xr.concat(
        datasets,
        dim="Time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        combine_attrs="override",
    )

    times = get_times(ds)

    order = np.argsort(times.values)
    ds = ds.isel(Time=order)
    times = times[order]

    keep = ~times.duplicated(keep="first")
    ds = ds.isel(Time=np.where(keep)[0])
    times = times[keep]

    return ds, times


def first_2d(ds: xr.Dataset, var_name: str) -> np.ndarray:
    if var_name not in ds.variables:
        raise KeyError(f"Missing variable: {var_name}")

    da = ds[var_name]
    if "Time" in da.dims:
        da = da.isel(Time=0)

    values = np.asarray(da.squeeze().values, dtype=np.float64)

    if values.ndim != 2:
        raise ValueError(
            f"{var_name} expected 2-D, got shape={values.shape}, dims={da.dims}"
        )

    return values


def load_3d_time_y_x(ds: xr.Dataset, var_name: str) -> np.ndarray:
    if var_name not in ds.variables:
        raise KeyError(var_name)

    values = np.asarray(ds[var_name].values, dtype=np.float64)

    if values.ndim != 3:
        raise ValueError(
            f"{var_name} expected (Time,y,x), got shape={values.shape}"
        )

    return values


def load_optional_3d(
    ds: xr.Dataset,
    var_name: str,
) -> Optional[np.ndarray]:
    if var_name not in ds.variables:
        return None
    return load_3d_time_y_x(ds, var_name)


def infer_grid_spacing_m(
    ds: xr.Dataset,
    lat: np.ndarray,
    lon: np.ndarray,
) -> Tuple[float, float]:
    try:
        dx = float(ds.attrs["DX"])
        dy = float(ds.attrs["DY"])
        if dx > 0 and dy > 0:
            return dx, dy
    except Exception:
        pass

    # Fallback estimate at domain centre.
    j = lat.shape[0] // 2
    i = lon.shape[1] // 2

    def haversine(lat1, lon1, lat2, lon2):
        r = 6_371_000.0
        p1 = math.radians(lat1)
        p2 = math.radians(lat2)
        dp = math.radians(lat2 - lat1)
        dl = math.radians(lon2 - lon1)
        a = (
            math.sin(dp / 2) ** 2
            + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        )
        return 2 * r * math.asin(math.sqrt(a))

    i2 = min(i + 1, lon.shape[1] - 1)
    j2 = min(j + 1, lat.shape[0] - 1)

    dx = haversine(lat[j, i], lon[j, i], lat[j, i2], lon[j, i2])
    dy = haversine(lat[j, i], lon[j, i], lat[j2, i], lon[j2, i])

    return dx, dy


# =============================================================================
# 8. TERRAIN / PENINSULA MACRO MASK
# =============================================================================

def polygon_mask(
    lon: np.ndarray,
    lat: np.ndarray,
    vertices_lon_lat: Sequence[Tuple[float, float]],
) -> np.ndarray:
    points = np.column_stack([lon.ravel(), lat.ravel()])
    path = MplPath(np.asarray(vertices_lon_lat))
    return path.contains_points(points).reshape(lon.shape)


def fill_ocean_with_nearest_land(
    hgt: np.ndarray,
    land: np.ndarray,
) -> np.ndarray:
    """
    Fill ocean cells with nearest-land terrain height before terrain smoothing /
    relief diagnostics. This avoids making every coastal land point appear to
    have an artificial cliff down to sea level.
    """
    if np.all(land):
        return hgt.copy()

    _, nearest_indices = distance_transform_edt(
        ~land,
        return_indices=True,
    )
    filled = hgt.copy()
    ocean = ~land
    filled[ocean] = hgt[
        nearest_indices[0][ocean],
        nearest_indices[1][ocean],
    ]
    return filled


def build_macro_terrain_fields(
    ds: xr.Dataset,
) -> Dict[str, np.ndarray | float]:
    lat_name = "XLAT" if "XLAT" in ds.variables else "XLAT_M"
    lon_name = "XLONG" if "XLONG" in ds.variables else "XLONG_M"

    lat = first_2d(ds, lat_name)
    lon = first_2d(ds, lon_name)
    hgt = first_2d(ds, "HGT")
    land = first_2d(ds, "LANDMASK") >= 0.5

    dx_m, dy_m = infer_grid_spacing_m(ds, lat, lon)

    if USE_PENINSULA_POLYGON:
        peninsula_geo = polygon_mask(
            lon,
            lat,
            PENINSULA_POLYGON_LON_LAT,
        )
    else:
        peninsula_geo = np.ones_like(land, dtype=bool)

    peninsula_land = land & peninsula_geo

    hgt_land_filled = fill_ocean_with_nearest_land(hgt, land)

    dhdy, dhdx = np.gradient(
        hgt_land_filled,
        dy_m,
        dx_m,
    )

    slope_m_per_m = np.sqrt(dhdx**2 + dhdy**2)
    slope_m_per_km = gaussian_filter(
        slope_m_per_m,
        sigma=TERRAIN_GAUSSIAN_SIGMA_CELLS,
    ) * 1000.0

    size = 2 * RELIEF_RADIUS_CELLS + 1
    local_max = maximum_filter(
        hgt_land_filled,
        size=size,
        mode="nearest",
    )
    local_min = minimum_filter(
        hgt_land_filled,
        size=size,
        mode="nearest",
    )
    local_relief = local_max - local_min

    flat_land = (
        peninsula_land
        & (slope_m_per_km <= MAX_SMOOTHED_SLOPE_M_PER_KM)
        & (local_relief <= MAX_LOCAL_RELIEF_M)
    )

    if APPLY_TERRAIN_MORPHOLOGY:
        structure = generate_binary_structure(2, 1)
        flat_land = binary_opening(
            flat_land,
            structure=structure,
            iterations=1,
        )
        flat_land = binary_closing(
            flat_land,
            structure=structure,
            iterations=1,
        )

    # Distance from coast / sea, used as a soft diagnostic only.
    coast_distance_km = (
        distance_transform_edt(land)
        * math.sqrt(dx_m * dy_m)
        / 1000.0
    )

    return {
        "lat": lat,
        "lon": lon,
        "hgt": hgt,
        "land": land,
        "peninsula_land": peninsula_land,
        "flat_land": flat_land,
        "slope_m_per_km": slope_m_per_km,
        "local_relief_m": local_relief,
        "coast_distance_km": coast_distance_km,
        "dx_m": dx_m,
        "dy_m": dy_m,
    }


def contiguous_true_segments(
    one_d_mask: np.ndarray,
    min_length: int,
) -> List[Tuple[int, int]]:
    """Return inclusive [i0, i1] segments."""
    segments: List[Tuple[int, int]] = []

    start: Optional[int] = None

    for i, flag in enumerate(one_d_mask):
        if flag and start is None:
            start = i

        if start is not None and (not flag or i == len(one_d_mask) - 1):
            end = i if (flag and i == len(one_d_mask) - 1) else i - 1

            if end - start + 1 >= min_length:
                segments.append((start, end))

            start = None

    return segments


def build_macro_slices(
    terrain: Dict[str, np.ndarray | float],
) -> List[MacroSlice]:
    lat = np.asarray(terrain["lat"])
    flat_land = np.asarray(terrain["flat_land"], dtype=bool)

    row_mean_lat = np.nanmean(lat, axis=1)
    slices: List[MacroSlice] = []

    for slice_id, target_lat in enumerate(SLICE_LATITUDES_DEG, start=1):
        center_j = int(np.nanargmin(np.abs(row_mean_lat - target_lat)))

        j0 = max(0, center_j - SLICE_HALF_WIDTH_CELLS)
        j1 = min(lat.shape[0], center_j + SLICE_HALF_WIDTH_CELLS + 1)

        corridor = flat_land[j0:j1, :]

        # A longitude column is macro-flat if at least half of the slice corridor
        # contains flat peninsula land.
        flat_x_fraction = np.mean(corridor, axis=0)
        flat_x_mask = flat_x_fraction >= 0.50

        segments = contiguous_true_segments(
            flat_x_mask,
            MACRO_MIN_CONTIGUOUS_X_CELLS,
        )

        actual_lat = float(np.nanmean(lat[center_j, :]))

        slices.append(
            MacroSlice(
                slice_id=slice_id,
                target_lat=float(target_lat),
                actual_lat=actual_lat,
                center_j=center_j,
                j0=j0,
                j1=j1,
                flat_x_mask=flat_x_mask,
                flat_x_segments=segments,
            )
        )

    return slices


# =============================================================================
# 9. SURFACE / 2-D METEOROLOGICAL FIELDS
# =============================================================================

def compute_precip_increments(
    ds: xr.Dataset,
) -> Optional[np.ndarray]:
    names = [
        name
        for name in ("RAINC", "RAINNC", "RAINSH")
        if name in ds.variables
    ]

    if not names:
        return None

    total = None

    for name in names:
        values = load_3d_time_y_x(ds, name)
        total = values if total is None else total + values

    assert total is not None

    increments = np.zeros_like(total)
    increments[1:] = np.diff(total, axis=0)

    # Negative changes are most commonly accumulation resets.
    # Use the new cumulative value after reset.
    reset = increments < 0.0
    increments[reset] = total[reset]

    increments = np.where(
        np.isfinite(increments),
        increments,
        0.0,
    )
    return np.clip(increments, 0.0, None)


def compute_achfx_hourly(
    ds: xr.Dataset,
    times: pd.DatetimeIndex,
) -> Optional[np.ndarray]:
    """
    Supervisor-compatible ACHFX tendency:
        ACHFX(t) - ACHFX(t-1)
    normalised to one hour.

    Units: J m^-2 hour^-1.

    This is diagnostic only; instantaneous HFX is used as the primary hard
    screen because accumulated fields can reset.
    """
    if "ACHFX" not in ds.variables:
        return None

    achfx = load_3d_time_y_x(ds, "ACHFX")
    result = np.full_like(achfx, np.nan)

    for t in range(1, len(times)):
        dt_h = (times[t] - times[t - 1]).total_seconds() / 3600.0
        if dt_h <= 0:
            continue

        result[t] = (achfx[t] - achfx[t - 1]) / dt_h

    return result


def load_surface_fields(
    ds: xr.Dataset,
    times: pd.DatetimeIndex,
) -> Dict[str, Optional[np.ndarray]]:
    required = [
        "SWDOWN",
        "HFX",
        "TSK",
        "T2",
        "U10",
        "V10",
        "PBLH",
    ]

    missing = [name for name in required if name not in ds.variables]
    if missing:
        raise KeyError(
            "Required screening variables missing: "
            + ", ".join(missing)
        )

    fields: Dict[str, Optional[np.ndarray]] = {
        name: load_3d_time_y_x(ds, name)
        for name in required
    }

    fields["TH2"] = load_optional_3d(ds, "TH2")
    fields["PSFC"] = load_optional_3d(ds, "PSFC")
    fields["Q2"] = load_optional_3d(ds, "Q2")
    fields["precip_increment"] = compute_precip_increments(ds)
    fields["ACHFX_hourly"] = compute_achfx_hourly(ds, times)

    return fields


# =============================================================================
# 10. CIRCULAR WIND STATISTICS
# =============================================================================

def circular_std_deg_from_uv(
    u: np.ndarray,
    v: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    axis: int = 0,
) -> np.ndarray:
    speed = np.hypot(u, v)
    valid = np.isfinite(speed) & (speed > 1.0e-8)

    if valid_mask is not None:
        valid &= valid_mask

    cos_a = np.divide(
        u,
        speed,
        out=np.zeros_like(u, dtype=np.float64),
        where=valid,
    )
    sin_a = np.divide(
        v,
        speed,
        out=np.zeros_like(v, dtype=np.float64),
        where=valid,
    )

    count = np.sum(valid, axis=axis)
    sum_cos = np.sum(cos_a, axis=axis)
    sum_sin = np.sum(sin_a, axis=axis)

    mean_cos = np.divide(
        sum_cos,
        count,
        out=np.full_like(sum_cos, np.nan, dtype=np.float64),
        where=count > 0,
    )
    mean_sin = np.divide(
        sum_sin,
        count,
        out=np.full_like(sum_sin, np.nan, dtype=np.float64),
        where=count > 0,
    )

    resultant = np.sqrt(mean_cos**2 + mean_sin**2)
    resultant = np.clip(resultant, 1.0e-12, 1.0)

    return np.degrees(np.sqrt(-2.0 * np.log(resultant)))


def meteorological_direction_deg(
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0


# =============================================================================
# 11. SCORING HELPERS
# =============================================================================

def high_when_low(
    value: np.ndarray | float,
    good: float,
    bad: float,
) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return np.clip((bad - value) / (bad - good), 0.0, 1.0)


def high_when_high(
    value: np.ndarray | float,
    bad: float,
    good: float,
) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return np.clip((value - bad) / (good - bad), 0.0, 1.0)


def gaussian_preference(
    value: np.ndarray | float,
    center: float,
    sigma: float,
) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return np.exp(-0.5 * ((value - center) / sigma) ** 2)


# =============================================================================
# 12. WINDOW METRICS
# =============================================================================

def find_window_end(
    times: pd.DatetimeIndex,
    start_index: int,
    window_hours: float,
) -> Optional[int]:
    target = times[start_index] + pd.Timedelta(hours=window_hours)

    end_exclusive = int(
        np.searchsorted(
            times.values,
            target.to_datetime64(),
            side="right",
        )
    )

    if end_exclusive <= start_index + 1:
        return None

    actual_span_h = (
        times[end_exclusive - 1] - times[start_index]
    ).total_seconds() / 3600.0

    if actual_span_h < window_hours * MIN_WINDOW_COVERAGE:
        return None

    return end_exclusive


def window_precip_total(
    precip_increment: Optional[np.ndarray],
    start: int,
    end: int,
    shape: Tuple[int, int],
) -> np.ndarray:
    if precip_increment is None:
        return np.zeros(shape, dtype=np.float64)

    # The increment at start belongs to the previous interval, so exclude it.
    if end <= start + 1:
        return np.zeros(shape, dtype=np.float64)

    return np.nansum(
        precip_increment[start + 1:end],
        axis=0,
    )


def evaluate_surface_window(
    fields: Dict[str, Optional[np.ndarray]],
    times: pd.DatetimeIndex,
    start: int,
    end: int,
) -> Dict[str, np.ndarray]:
    swdown = np.asarray(fields["SWDOWN"])[start:end]
    hfx = np.asarray(fields["HFX"])[start:end]
    tsk = np.asarray(fields["TSK"])[start:end]
    t2 = np.asarray(fields["T2"])[start:end]
    u10 = np.asarray(fields["U10"])[start:end]
    v10 = np.asarray(fields["V10"])[start:end]
    pblh = np.asarray(fields["PBLH"])[start:end]

    span_h = (
        times[end - 1] - times[start]
    ).total_seconds() / 3600.0

    speed = np.hypot(u10, v10)
    valid_wind = (
        np.isfinite(speed)
        & (speed >= MIN_WIND_SPEED_MS)
        & (speed <= MAX_WIND_SPEED_MS)
    )

    night_fraction = np.mean(
        swdown <= MAX_SWDOWN_WM2,
        axis=0,
    )

    negative_hfx_fraction = np.mean(
        hfx < 0.0,
        axis=0,
    )

    cooling_rate = (
        tsk[-1] - tsk[0]
    ) / max(span_h, 1.0e-6)

    stable_surface_fraction = np.mean(
        (t2 - tsk) >= MIN_T2_MINUS_TSK_K,
        axis=0,
    )

    valid_wind_fraction = np.mean(
        valid_wind,
        axis=0,
    )

    direction_std = circular_std_deg_from_uv(
        u10,
        v10,
        valid_mask=valid_wind,
        axis=0,
    )

    mean_speed = np.nanmean(speed, axis=0)
    mean_hfx = np.nanmean(hfx, axis=0)

    pblh_mean = np.nanmean(pblh, axis=0)
    pblh_std = np.nanstd(pblh, axis=0)
    pblh_p90 = np.nanpercentile(pblh, 90, axis=0)

    pblh_cv = np.divide(
        pblh_std,
        np.maximum(pblh_mean, 50.0),
    )

    precip = window_precip_total(
        fields["precip_increment"],
        start,
        end,
        swdown.shape[1:],
    )

    hard = (
        (night_fraction >= MIN_NIGHT_FRACTION)
        & (negative_hfx_fraction >= MIN_NEGATIVE_HFX_FRACTION)
        & (cooling_rate <= -MIN_COOLING_RATE_K_PER_H)
        & (valid_wind_fraction >= MIN_VALID_WIND_FRACTION)
        & (mean_speed >= MIN_WIND_SPEED_MS)
        & (mean_speed <= MAX_WIND_SPEED_MS)
        & (precip <= MAX_WINDOW_PRECIP_MM)
        & np.isfinite(direction_std)
        & (direction_std <= MAX_HARD_DIRECTION_STD_DEG)
    )

    if REQUIRE_T2_ABOVE_TSK:
        hard &= (
            stable_surface_fraction >= MIN_SURFACE_STABLE_FRACTION
        )

    # Soft scores.
    direction_score = high_when_low(
        direction_std,
        good=8.0,
        bad=30.0,
    )

    # Avoid "stronger cooling is always better".
    cooling_score = gaussian_preference(
        -cooling_rate,
        center=0.40,
        sigma=0.40,
    )

    wind_score = gaussian_preference(
        mean_speed,
        center=5.0,
        sigma=2.5,
    )

    hfx_score = gaussian_preference(
        -mean_hfx,
        center=20.0,
        sigma=25.0,
    )

    pblh_height_score = high_when_low(
        pblh_p90,
        good=PBLH_GOOD_P90_M,
        bad=PBLH_BAD_P90_M,
    )

    pblh_variability_score = high_when_low(
        pblh_cv,
        good=PBLH_GOOD_CV,
        bad=PBLH_BAD_CV,
    )

    pblh_score = (
        0.60 * pblh_height_score
        + 0.40 * pblh_variability_score
    )

    pixel_score = (
        0.25 * direction_score
        + 0.20 * cooling_score
        + 0.15 * wind_score
        + 0.15 * hfx_score
        + 0.25 * pblh_score
    )

    return {
        "hard": hard,
        "night_fraction": night_fraction,
        "negative_hfx_fraction": negative_hfx_fraction,
        "cooling_rate": cooling_rate,
        "stable_surface_fraction": stable_surface_fraction,
        "valid_wind_fraction": valid_wind_fraction,
        "direction_std": direction_std,
        "mean_speed": mean_speed,
        "mean_hfx": mean_hfx,
        "pblh_mean": pblh_mean,
        "pblh_std": pblh_std,
        "pblh_p90": pblh_p90,
        "pblh_cv": pblh_cv,
        "precip": precip,
        "pixel_score": pixel_score,
    }


# =============================================================================
# 13. SLICE-LOCAL CANDIDATE SEARCH
# =============================================================================

def range_mask(
    shape: Tuple[int, int],
    j0: int,
    j1: int,
    i0: int,
    i1_inclusive: int,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[j0:j1, i0:i1_inclusive + 1] = True
    return mask


def spatial_direction_std_from_time_mean(
    u10: np.ndarray,
    v10: np.ndarray,
    start: int,
    end: int,
    mask: np.ndarray,
) -> float:
    mean_u = np.nanmean(u10[start:end], axis=0)[mask]
    mean_v = np.nanmean(v10[start:end], axis=0)[mask]

    speed = np.hypot(mean_u, mean_v)
    valid = np.isfinite(speed) & (speed > 1.0e-6)

    if np.count_nonzero(valid) < 2:
        return float("nan")

    mean_cos = np.mean(mean_u[valid] / speed[valid])
    mean_sin = np.mean(mean_v[valid] / speed[valid])

    resultant = math.sqrt(
        mean_cos**2 + mean_sin**2
    )
    resultant = min(max(resultant, 1.0e-12), 1.0)

    return math.degrees(
        math.sqrt(-2.0 * math.log(resultant))
    )


def search_candidates_in_slices(
    slices: Sequence[MacroSlice],
    terrain: Dict[str, np.ndarray | float],
    fields: Dict[str, Optional[np.ndarray]],
    times: pd.DatetimeIndex,
) -> pd.DataFrame:
    flat_land = np.asarray(
        terrain["flat_land"],
        dtype=bool,
    )
    peninsula_land = np.asarray(
        terrain["peninsula_land"],
        dtype=bool,
    )
    lat = np.asarray(terrain["lat"])
    lon = np.asarray(terrain["lon"])
    slope = np.asarray(terrain["slope_m_per_km"])
    relief = np.asarray(terrain["local_relief_m"])
    coast_dist = np.asarray(terrain["coast_distance_km"])

    dx_m = float(terrain["dx_m"])
    dy_m = float(terrain["dy_m"])
    cell_area_km2 = dx_m * dy_m / 1.0e6

    u10 = np.asarray(fields["U10"])
    v10 = np.asarray(fields["V10"])
    tsk = np.asarray(fields["TSK"])
    th2 = (
        np.asarray(fields["TH2"])
        if fields["TH2"] is not None
        else np.asarray(fields["T2"])
    )

    rows: List[Dict[str, float | int | str | bool]] = []

    window_counter = 0

    for start in range(len(times) - 1):
        end = find_window_end(
            times,
            start,
            WINDOW_HOURS,
        )

        if end is None:
            continue

        window_counter += 1

        metrics = evaluate_surface_window(
            fields,
            times,
            start,
            end,
        )

        print(
            f"Window {window_counter:03d}: "
            f"{times[start]} -> {times[end - 1]}"
        )

        for macro in slices:
            if not macro.flat_x_segments:
                continue

            # Restrict hard mask to flat Arabian-peninsula land.
            hard = (
                metrics["hard"]
                & flat_land
                & peninsula_land
            )

            corridor_hard = hard[macro.j0:macro.j1, :]
            corridor_flat = flat_land[macro.j0:macro.j1, :]

            denominator = np.maximum(
                np.sum(corridor_flat, axis=0),
                1,
            )

            pass_fraction = (
                np.sum(corridor_hard, axis=0)
                / denominator
            )

            x_pass = (
                macro.flat_x_mask
                & (pass_fraction >= MIN_COLUMN_PASS_FRACTION)
            )

            local_segments = contiguous_true_segments(
                x_pass,
                MIN_LOCAL_SEGMENT_X_CELLS,
            )

            for i0, i1 in local_segments:
                candidate_rectangle = range_mask(
                    lat.shape,
                    macro.j0,
                    macro.j1,
                    i0,
                    i1,
                )

                spatial_mask = (
                    candidate_rectangle
                    & flat_land
                    & peninsula_land
                )

                n_cells = int(np.count_nonzero(spatial_mask))
                if n_cells == 0:
                    continue

                # How much of this flat candidate corridor really passed all
                # rolling hard conditions?
                pass_cells = int(
                    np.count_nonzero(
                        spatial_mask & hard
                    )
                )
                hard_pass_fraction = (
                    pass_cells / n_cells
                )

                if hard_pass_fraction < MIN_COLUMN_PASS_FRACTION:
                    continue

                mean_pixel_score = float(
                    np.nanmean(
                        metrics["pixel_score"][spatial_mask]
                    )
                )

                # Spatial homogeneity.
                th2_window_mean = np.nanmean(
                    th2[start:end],
                    axis=0,
                )
                speed_window_mean = np.nanmean(
                    np.hypot(
                        u10[start:end],
                        v10[start:end],
                    ),
                    axis=0,
                )

                th2_std = float(
                    np.nanstd(
                        th2_window_mean[spatial_mask]
                    )
                )
                speed_std = float(
                    np.nanstd(
                        speed_window_mean[spatial_mask]
                    )
                )

                spatial_dir_std = spatial_direction_std_from_time_mean(
                    u10,
                    v10,
                    start,
                    end,
                    spatial_mask,
                )

                homogeneity_score = (
                    0.40 * math.exp(-th2_std / 1.5)
                    + 0.30 * math.exp(-speed_std / 1.5)
                    + 0.30
                    * (
                        math.exp(-spatial_dir_std / 20.0)
                        if np.isfinite(spatial_dir_std)
                        else 0.0
                    )
                )

                overall_2d_score = (
                    0.75 * mean_pixel_score
                    + 0.25 * homogeneity_score
                )

                region_lat = lat[spatial_mask]
                region_lon = lon[spatial_mask]

                pblh_p90_values = metrics["pblh_p90"][spatial_mask]
                pblh_p90_mean = float(
                    np.nanmean(pblh_p90_values)
                )

                rows.append(
                    {
                        "slice_id": macro.slice_id,
                        "slice_target_lat": macro.target_lat,
                        "slice_actual_lat": macro.actual_lat,
                        "slice_center_j": macro.center_j,
                        "slice_j0": macro.j0,
                        "slice_j1_exclusive": macro.j1,
                        "segment_i0": i0,
                        "segment_i1_inclusive": i1,
                        "start_index": start,
                        "end_index_exclusive": end,
                        "start_time_utc": times[start].isoformat(),
                        "end_time_utc": times[end - 1].isoformat(),
                        "start_time_local": times[start]
                        .tz_convert(DISPLAY_TIMEZONE)
                        .isoformat(),
                        "end_time_local": times[end - 1]
                        .tz_convert(DISPLAY_TIMEZONE)
                        .isoformat(),
                        "duration_hours": (
                            times[end - 1] - times[start]
                        ).total_seconds()
                        / 3600.0,
                        "n_cells": n_cells,
                        "hard_pass_fraction": hard_pass_fraction,
                        "nominal_area_km2": n_cells * cell_area_km2,
                        "centroid_lat": float(np.nanmean(region_lat)),
                        "centroid_lon": float(np.nanmean(region_lon)),
                        "lat_min": float(np.nanmin(region_lat)),
                        "lat_max": float(np.nanmax(region_lat)),
                        "lon_min": float(np.nanmin(region_lon)),
                        "lon_max": float(np.nanmax(region_lon)),
                        "overall_2d_score": overall_2d_score,
                        "mean_pixel_score": mean_pixel_score,
                        "homogeneity_score": homogeneity_score,
                        "mean_cooling_rate_K_per_h": float(
                            np.nanmean(
                                metrics["cooling_rate"][spatial_mask]
                            )
                        ),
                        "mean_HFX_Wm2": float(
                            np.nanmean(
                                metrics["mean_hfx"][spatial_mask]
                            )
                        ),
                        "mean_wind_speed_ms": float(
                            np.nanmean(
                                metrics["mean_speed"][spatial_mask]
                            )
                        ),
                        "mean_temporal_direction_std_deg": float(
                            np.nanmean(
                                metrics["direction_std"][spatial_mask]
                            )
                        ),
                        "spatial_direction_std_deg": spatial_dir_std,
                        "TH2_spatial_std_K": th2_std,
                        "wind_speed_spatial_std_ms": speed_std,
                        "mean_PBLH_m": float(
                            np.nanmean(
                                metrics["pblh_mean"][spatial_mask]
                            )
                        ),
                        "mean_PBLH_p90_m": pblh_p90_mean,
                        "mean_PBLH_CV": float(
                            np.nanmean(
                                metrics["pblh_cv"][spatial_mask]
                            )
                        ),
                        "deep_PBL_transition_flag": bool(
                            pblh_p90_mean >= DEEP_PBL_FLAG_M
                        ),
                        "max_precip_mm": float(
                            np.nanmax(
                                metrics["precip"][spatial_mask]
                            )
                        ),
                        "mean_slope_m_per_km": float(
                            np.nanmean(slope[spatial_mask])
                        ),
                        "mean_local_relief_m": float(
                            np.nanmean(relief[spatial_mask])
                        ),
                        "mean_distance_from_coast_km": float(
                            np.nanmean(coast_dist[spatial_mask])
                        ),
                    }
                )

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    result = result.sort_values(
        ["overall_2d_score", "nominal_area_km2"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return result


# =============================================================================
# 14. CANDIDATE DEDUPLICATION
# =============================================================================

def interval_iou(
    a0: int,
    a1: int,
    b0: int,
    b1: int,
) -> float:
    intersection = max(
        0,
        min(a1, b1) - max(a0, b0) + 1,
    )
    union = (
        (a1 - a0 + 1)
        + (b1 - b0 + 1)
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def time_overlap_fraction(
    a_start: int,
    a_end_exclusive: int,
    b_start: int,
    b_end_exclusive: int,
) -> float:
    overlap = max(
        0,
        min(a_end_exclusive, b_end_exclusive)
        - max(a_start, b_start),
    )
    shorter = min(
        a_end_exclusive - a_start,
        b_end_exclusive - b_start,
    )
    return overlap / shorter if shorter > 0 else 0.0


def deduplicate_candidates(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()

    ordered = candidates.sort_values(
        "overall_2d_score",
        ascending=False,
    )

    kept_indices: List[int] = []

    for idx, row in ordered.iterrows():
        duplicate = False

        for kept_idx in kept_indices:
            kept = ordered.loc[kept_idx]

            if int(row["slice_id"]) != int(kept["slice_id"]):
                continue

            space_iou = interval_iou(
                int(row["segment_i0"]),
                int(row["segment_i1_inclusive"]),
                int(kept["segment_i0"]),
                int(kept["segment_i1_inclusive"]),
            )

            time_overlap = time_overlap_fraction(
                int(row["start_index"]),
                int(row["end_index_exclusive"]),
                int(kept["start_index"]),
                int(kept["end_index_exclusive"]),
            )

            if (
                space_iou >= DEDUP_SPACE_IOU
                and time_overlap >= DEDUP_TIME_OVERLAP_FRACTION
            ):
                duplicate = True
                break

        if not duplicate:
            kept_indices.append(idx)

    unique = ordered.loc[kept_indices].copy()
    unique = unique.sort_values(
        "overall_2d_score",
        ascending=False,
    ).reset_index(drop=True)

    unique.insert(
        0,
        "rank_2d",
        np.arange(1, len(unique) + 1),
    )

    return unique


# =============================================================================
# 15. VERTICAL VALIDATION
# =============================================================================

def t00_for_times(ds: xr.Dataset, time_indices: np.ndarray) -> np.ndarray:
    """WRF perturbation potential temperature uses the fixed 300 K reference.

    Kept under its legacy name to preserve downstream screening calculations;
    the dataset T00 base-state parameter is not this reconstruction offset.
    """
    return np.full(len(time_indices), 300.0, dtype=np.float64)


def extract_mass_grid_uv(
    ds: xr.Dataset,
    time_indices: np.ndarray,
    j0: int,
    j1: int,
    i0: int,
    i1_inclusive: int,
    top_layers: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if "U" not in ds.variables or "V" not in ds.variables:
        return None, None

    # U destagger in x.
    u_da = ds["U"].isel(
        Time=time_indices,
        bottom_top=slice(0, top_layers),
        south_north=slice(j0, j1),
        west_east_stag=slice(i0, i1_inclusive + 2),
    )
    u_raw = np.asarray(u_da.values, dtype=np.float64)

    if u_raw.shape[-1] >= 2:
        u_mass = 0.5 * (
            u_raw[..., :-1]
            + u_raw[..., 1:]
        )
    else:
        u_mass = None

    # V destagger in y.
    v_da = ds["V"].isel(
        Time=time_indices,
        bottom_top=slice(0, top_layers),
        south_north_stag=slice(j0, j1 + 1),
        west_east=slice(i0, i1_inclusive + 1),
    )
    v_raw = np.asarray(v_da.values, dtype=np.float64)

    if v_raw.shape[-2] >= 2:
        v_mass = 0.5 * (
            v_raw[..., :-1, :]
            + v_raw[..., 1:, :]
        )
    else:
        v_mass = None

    if u_mass is None or v_mass is None:
        return None, None

    # Trim to common y/x size; trimmed WRF files can have nonstandard
    # staggered dimensions.
    ny = min(u_mass.shape[-2], v_mass.shape[-2])
    nx = min(u_mass.shape[-1], v_mass.shape[-1])

    return (
        u_mass[..., :ny, :nx],
        v_mass[..., :ny, :nx],
    )


def vertical_validate_candidate(
    ds: xr.Dataset,
    row: pd.Series,
) -> Dict[str, float]:
    start = int(row["start_index"])
    end = int(row["end_index_exclusive"])

    j0 = int(row["slice_j0"])
    j1 = int(row["slice_j1_exclusive"])
    i0 = int(row["segment_i0"])
    i1 = int(row["segment_i1_inclusive"])

    time_indices = np.arange(start, end)

    required = ["PH", "PHB", "T", "HGT"]
    if any(name not in ds.variables for name in required):
        return {
            "vertical_valid": 0.0,
            "vertical_score": np.nan,
        }

    top_layers = min(
        15,
        int(ds.sizes.get("bottom_top", 15)),
    )

    ph = np.asarray(
        ds["PH"].isel(
            Time=time_indices,
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=slice(j0, j1),
            west_east=slice(i0, i1 + 1),
        ).values,
        dtype=np.float64,
    )

    phb = np.asarray(
        ds["PHB"].isel(
            Time=time_indices,
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=slice(j0, j1),
            west_east=slice(i0, i1 + 1),
        ).values,
        dtype=np.float64,
    )

    z_w = (ph + phb) / g
    z = 0.5 * (
        z_w[:, :-1, :, :]
        + z_w[:, 1:, :, :]
    )

    t_pert = np.asarray(
        ds["T"].isel(
            Time=time_indices,
            bottom_top=slice(0, top_layers),
            south_north=slice(j0, j1),
            west_east=slice(i0, i1 + 1),
        ).values,
        dtype=np.float64,
    )

    t00 = t00_for_times(
        ds,
        time_indices,
    )[:, None, None, None]

    theta = t_pert + t00

    hgt = np.asarray(
        ds["HGT"].isel(
            Time=time_indices,
            south_north=slice(j0, j1),
            west_east=slice(i0, i1 + 1),
        ).values,
        dtype=np.float64,
    )

    h_agl = z - hgt[:, None, :, :]

    dz = np.gradient(
        z,
        axis=1,
    )
    dtheta = np.gradient(
        theta,
        axis=1,
    )

    n2 = np.divide(
        g * dtheta,
        theta * dz,
        out=np.full_like(theta, np.nan),
        where=np.abs(dz) > 1.0e-6,
    )

    low_mask = (
        (h_agl > 0.0)
        & (h_agl <= VERTICAL_DIAGNOSTIC_TOP_M)
        & np.isfinite(n2)
    )

    if np.count_nonzero(low_mask) == 0:
        positive_n2_fraction = np.nan
        mean_n2 = np.nan
    else:
        positive_n2_fraction = float(
            np.mean(n2[low_mask] > 0.0)
        )
        mean_n2 = float(
            np.nanmean(n2[low_mask])
        )

    u_mass, v_mass = extract_mass_grid_uv(
        ds,
        time_indices,
        j0,
        j1,
        i0,
        i1,
        top_layers,
    )

    ri_values: List[float] = []
    turning_values: List[float] = []

    if u_mass is not None and v_mass is not None:
        ny = min(
            theta.shape[-2],
            u_mass.shape[-2],
            v_mass.shape[-2],
        )
        nx = min(
            theta.shape[-1],
            u_mass.shape[-1],
            v_mass.shape[-1],
        )

        theta_c = theta[..., :ny, :nx]
        h_c = h_agl[..., :ny, :nx]
        u_c = u_mass[..., :ny, :nx]
        v_c = v_mass[..., :ny, :nx]

        nt = theta_c.shape[0]

        for t in range(nt):
            for jj in range(ny):
                for ii in range(nx):
                    heights = h_c[t, :, jj, ii]

                    if not np.all(np.isfinite(heights)):
                        continue

                    k0 = int(np.nanargmin(np.abs(heights)))
                    k1 = int(
                        np.nanargmin(
                            np.abs(
                                heights
                                - BULK_RI_TARGET_HEIGHT_M
                            )
                        )
                    )

                    if k1 == k0:
                        continue

                    dz_loc = (
                        heights[k1] - heights[k0]
                    )
                    if dz_loc <= 1.0:
                        continue

                    theta0 = theta_c[t, k0, jj, ii]
                    theta1 = theta_c[t, k1, jj, ii]

                    du = (
                        u_c[t, k1, jj, ii]
                        - u_c[t, k0, jj, ii]
                    )
                    dv = (
                        v_c[t, k1, jj, ii]
                        - v_c[t, k0, jj, ii]
                    )

                    shear_sq = du**2 + dv**2

                    if shear_sq > 0.04:
                        ri = (
                            g / theta0
                            * (theta1 - theta0)
                            * dz_loc
                            / shear_sq
                        )
                        if np.isfinite(ri):
                            ri_values.append(float(ri))

                    a0 = math.atan2(
                        v_c[t, k0, jj, ii],
                        u_c[t, k0, jj, ii],
                    )
                    a1 = math.atan2(
                        v_c[t, k1, jj, ii],
                        u_c[t, k1, jj, ii],
                    )
                    da = math.atan2(
                        math.sin(a1 - a0),
                        math.cos(a1 - a0),
                    )
                    turning_values.append(
                        abs(math.degrees(da))
                    )

    median_ri = (
        float(np.nanmedian(ri_values))
        if ri_values
        else np.nan
    )

    median_turning = (
        float(np.nanmedian(turning_values))
        if turning_values
        else np.nan
    )

    # Optional low-level TKE diagnostic.
    mean_low_tke = np.nan

    if "TKE_PBL" in ds.variables:
        tke_raw = np.asarray(
            ds["TKE_PBL"].isel(
                Time=time_indices,
                bottom_top_stag=slice(0, top_layers + 1),
                south_north=slice(j0, j1),
                west_east=slice(i0, i1 + 1),
            ).values,
            dtype=np.float64,
        )

        tke = 0.5 * (
            tke_raw[:, :-1, :, :]
            + tke_raw[:, 1:, :, :]
        )

        nz = min(tke.shape[1], h_agl.shape[1])
        ny = min(tke.shape[2], h_agl.shape[2])
        nx = min(tke.shape[3], h_agl.shape[3])

        tke = tke[:, :nz, :ny, :nx]
        h_tke = h_agl[:, :nz, :ny, :nx]

        tke_mask = (
            (h_tke > 0)
            & (h_tke <= VERTICAL_DIAGNOSTIC_TOP_M)
        )

        if np.count_nonzero(tke_mask) > 0:
            mean_low_tke = float(
                np.nanmean(tke[tke_mask])
            )

    # Score vertical structure.
    if np.isfinite(positive_n2_fraction):
        n2_score = float(
            high_when_high(
                positive_n2_fraction,
                bad=0.55,
                good=0.90,
            )
        )
    else:
        n2_score = 0.5

    if np.isfinite(median_ri):
        if median_ri < RI_GOOD_LOW:
            ri_score = float(
                high_when_high(
                    median_ri,
                    bad=0.0,
                    good=RI_GOOD_LOW,
                )
            )
        elif median_ri <= RI_GOOD_HIGH:
            ri_score = 1.0
        else:
            ri_score = float(
                high_when_low(
                    median_ri,
                    good=RI_GOOD_HIGH,
                    bad=RI_BAD_HIGH,
                )
            )
    else:
        ri_score = 0.5

    if np.isfinite(median_turning):
        turning_score = float(
            high_when_low(
                median_turning,
                good=10.0,
                bad=35.0,
            )
        )
    else:
        turning_score = 0.5

    vertical_score = (
        0.45 * n2_score
        + 0.35 * ri_score
        + 0.20 * turning_score
    )

    return {
        "vertical_valid": 1.0,
        "positive_N2_fraction_below_1km": positive_n2_fraction,
        "mean_N2_below_1km_s-2": mean_n2,
        "median_bulk_Ri_to_500m": median_ri,
        "median_wind_turning_to_500m_deg": median_turning,
        "mean_TKE_below_1km_m2s-2": mean_low_tke,
        "vertical_score": vertical_score,
    }


def vertical_validate_top_candidates(
    ds: xr.Dataset,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    if candidates.empty or not RUN_VERTICAL_VALIDATION:
        return candidates.copy()

    result = candidates.copy()

    validation_columns: Dict[str, List[float]] = {}

    n_validate = min(
        VERTICAL_VALIDATE_TOP_N,
        len(result),
    )

    for pos in range(n_validate):
        print(
            f"Vertical validation {pos + 1}/{n_validate}"
        )

        metrics = vertical_validate_candidate(
            ds,
            result.iloc[pos],
        )

        for key, value in metrics.items():
            validation_columns.setdefault(
                key,
                [np.nan] * len(result),
            )
            validation_columns[key][pos] = value

    for key, values in validation_columns.items():
        result[key] = values

    if "vertical_score" not in result.columns:
        result["vertical_score"] = np.nan

    # If vertical validation is unavailable for lower ranks, retain 2-D score.
    vertical_component = result["vertical_score"].fillna(
        result["overall_2d_score"]
    )

    result["final_score"] = (
        0.70 * result["overall_2d_score"]
        + 0.30 * vertical_component
    )

    result = result.sort_values(
        "final_score",
        ascending=False,
    ).reset_index(drop=True)

    result.insert(
        0,
        "final_rank",
        np.arange(1, len(result) + 1),
    )

    return result


# =============================================================================
# 16. MACRO REGION / SLICE CSV OUTPUTS
# =============================================================================

def macro_flat_regions_dataframe(
    terrain: Dict[str, np.ndarray | float],
) -> pd.DataFrame:
    flat = np.asarray(
        terrain["flat_land"],
        dtype=bool,
    )
    lat = np.asarray(terrain["lat"])
    lon = np.asarray(terrain["lon"])
    slope = np.asarray(terrain["slope_m_per_km"])
    relief = np.asarray(terrain["local_relief_m"])

    cell_area_km2 = (
        float(terrain["dx_m"])
        * float(terrain["dy_m"])
        / 1.0e6
    )

    labels, n = label(
        flat,
        structure=generate_binary_structure(2, 2),
    )

    rows = []

    for region_id in range(1, n + 1):
        mask = labels == region_id
        n_cells = int(np.count_nonzero(mask))

        if n_cells < 5:
            continue

        rows.append(
            {
                "macro_region_id": region_id,
                "n_cells": n_cells,
                "nominal_area_km2": n_cells * cell_area_km2,
                "centroid_lat": float(np.nanmean(lat[mask])),
                "centroid_lon": float(np.nanmean(lon[mask])),
                "lat_min": float(np.nanmin(lat[mask])),
                "lat_max": float(np.nanmax(lat[mask])),
                "lon_min": float(np.nanmin(lon[mask])),
                "lon_max": float(np.nanmax(lon[mask])),
                "mean_slope_m_per_km": float(np.nanmean(slope[mask])),
                "mean_local_relief_m": float(np.nanmean(relief[mask])),
            }
        )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(
        "nominal_area_km2",
        ascending=False,
    ).reset_index(drop=True)


def slice_summary_dataframe(
    slices: Sequence[MacroSlice],
    terrain: Dict[str, np.ndarray | float],
) -> pd.DataFrame:
    lat = np.asarray(terrain["lat"])
    lon = np.asarray(terrain["lon"])
    flat = np.asarray(terrain["flat_land"], dtype=bool)

    cell_area_km2 = (
        float(terrain["dx_m"])
        * float(terrain["dy_m"])
        / 1.0e6
    )

    rows = []

    for macro in slices:
        corridor = np.zeros_like(flat)
        corridor[macro.j0:macro.j1, :] = True
        corridor &= flat

        flat_cells = int(np.count_nonzero(corridor))

        rows.append(
            {
                "slice_id": macro.slice_id,
                "target_lat": macro.target_lat,
                "actual_lat": macro.actual_lat,
                "center_j": macro.center_j,
                "j0": macro.j0,
                "j1_exclusive": macro.j1,
                "flat_cells": flat_cells,
                "flat_nominal_area_km2": flat_cells * cell_area_km2,
                "number_of_macro_flat_x_segments": len(
                    macro.flat_x_segments
                ),
                "macro_flat_x_segments": json.dumps(
                    macro.flat_x_segments
                ),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# 17. PLOTS: PENINSULA TERRAIN + SLICES
# =============================================================================

def plot_peninsula_terrain_and_slices(
    terrain: Dict[str, np.ndarray | float],
    slices: Sequence[MacroSlice],
    output_path: Path,
) -> None:
    lat = np.asarray(terrain["lat"])
    lon = np.asarray(terrain["lon"])
    hgt = np.asarray(terrain["hgt"])
    slope = np.asarray(terrain["slope_m_per_km"])
    flat = np.asarray(terrain["flat_land"], dtype=bool)
    peninsula_land = np.asarray(
        terrain["peninsula_land"],
        dtype=bool,
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    masked_slope = np.where(
        peninsula_land,
        slope,
        np.nan,
    )

    pcm = ax.pcolormesh(
        lon,
        lat,
        masked_slope,
        shading="auto",
        vmin=0,
        vmax=5,
    )
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label("Smoothed terrain gradient (m km$^{-1}$)")

    ax.contour(
        lon,
        lat,
        hgt,
        levels=np.arange(200, 2200, 200),
        linewidths=0.7,
    )

    ax.contour(
        lon,
        lat,
        flat.astype(float),
        levels=[0.5],
        linewidths=1.4,
    )

    for macro in slices:
        if not macro.flat_x_segments:
            continue

        for i0, i1 in macro.flat_x_segments:
            ax.plot(
                lon[macro.center_j, i0:i1 + 1],
                lat[macro.center_j, i0:i1 + 1],
                linewidth=2.0,
            )

        ax.text(
            float(
                np.nanmedian(
                    lon[
                        macro.center_j,
                        macro.flat_x_mask,
                    ]
                )
            )
            if np.any(macro.flat_x_mask)
            else float(np.nanmedian(lon[macro.center_j])),
            macro.actual_lat,
            f"S{macro.slice_id}",
            fontsize=9,
        )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(
        "Arabian Peninsula macro terrain screening and latitude slices\n"
        "Contours: terrain height; outlines: broad flat-land mask"
    )
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


# =============================================================================
# 18. PLOTS: MACRO-SLICE ALL-TIME SUMMARY
# =============================================================================

def circular_mean_deg_from_uv(
    u: np.ndarray,
    v: np.ndarray,
    axis: Tuple[int, ...],
) -> np.ndarray:
    mean_u = np.nanmean(u, axis=axis)
    mean_v = np.nanmean(v, axis=axis)
    return meteorological_direction_deg(
        mean_u,
        mean_v,
    )


def plot_macro_slice_timeseries(
    macro: MacroSlice,
    terrain: Dict[str, np.ndarray | float],
    fields: Dict[str, Optional[np.ndarray]],
    times: pd.DatetimeIndex,
    output_path: Path,
) -> None:
    flat = np.asarray(
        terrain["flat_land"],
        dtype=bool,
    )

    corridor = flat[macro.j0:macro.j1, :]
    if np.count_nonzero(corridor) == 0:
        return

    j0, j1 = macro.j0, macro.j1

    # Restrict to x positions belonging to any macro-flat segment.
    xmask = np.zeros(flat.shape[1], dtype=bool)
    for i0, i1 in macro.flat_x_segments:
        xmask[i0:i1 + 1] = True

    if not np.any(xmask):
        return

    mask2d = (
        flat[j0:j1, :]
        & xmask[None, :]
    )

    def spatial_mean_time(
        arr: np.ndarray,
    ) -> np.ndarray:
        sub = arr[:, j0:j1, :]
        return np.array(
            [
                np.nanmean(sub[t][mask2d])
                for t in range(sub.shape[0])
            ]
        )

    th2_source = (
        np.asarray(fields["TH2"])
        if fields["TH2"] is not None
        else np.asarray(fields["T2"])
    )

    th2_mean = spatial_mean_time(th2_source)
    hfx_mean = spatial_mean_time(
        np.asarray(fields["HFX"])
    )
    pblh_mean = spatial_mean_time(
        np.asarray(fields["PBLH"])
    )

    # PBLH p90 across the macro slice at each time.
    pblh_sub = np.asarray(fields["PBLH"])[:, j0:j1, :]
    pblh_p90 = np.array(
        [
            np.nanpercentile(
                pblh_sub[t][mask2d],
                90,
            )
            for t in range(pblh_sub.shape[0])
        ]
    )

    u_sub = np.asarray(fields["U10"])[:, j0:j1, :]
    v_sub = np.asarray(fields["V10"])[:, j0:j1, :]

    mean_u = np.array(
        [
            np.nanmean(u_sub[t][mask2d])
            for t in range(u_sub.shape[0])
        ]
    )
    mean_v = np.array(
        [
            np.nanmean(v_sub[t][mask2d])
            for t in range(v_sub.shape[0])
        ]
    )

    wind_speed = np.hypot(mean_u, mean_v)
    wind_dir = meteorological_direction_deg(
        mean_u,
        mean_v,
    )

    swdown_mean = spatial_mean_time(
        np.asarray(fields["SWDOWN"])
    )

    local_times = times.tz_convert(DISPLAY_TIMEZONE)

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(13, 13),
        sharex=True,
        constrained_layout=True,
    )

    axes[0].plot(local_times, th2_mean, marker="o")
    axes[0].set_ylabel("TH2 / T2 (K)")
    axes[0].set_title(
        f"Macro slice S{macro.slice_id} at ~{macro.actual_lat:.2f}°N "
        "— all available time steps"
    )

    axes[1].plot(local_times, hfx_mean, marker="o")
    axes[1].axhline(0.0, linewidth=1.0)
    axes[1].set_ylabel("HFX (W m$^{-2}$)")

    axes[2].plot(local_times, wind_speed, marker="o")
    axes[2].set_ylabel("10 m wind (m s$^{-1}$)")

    axes[3].plot(local_times, wind_dir, marker="o")
    axes[3].set_ylim(0, 360)
    axes[3].set_yticks([0, 90, 180, 270, 360])
    axes[3].set_ylabel("Wind dir (°)")

    axes[4].plot(local_times, pblh_mean, marker="o", label="PBLH mean")
    axes[4].plot(local_times, pblh_p90, marker="o", label="PBLH p90")
    axes[4].axhline(
        DEEP_PBL_FLAG_M,
        linestyle="--",
        linewidth=1.0,
        label="transition flag level",
    )
    axes[4].set_ylabel("PBLH (m)")
    axes[4].legend()

    # Shade times that are broadly night in this macro slice.
    night = swdown_mean <= MAX_SWDOWN_WM2

    for ax in axes:
        ax.grid(True, alpha=0.25)

        for t in range(len(local_times) - 1):
            if night[t]:
                ax.axvspan(
                    local_times[t],
                    local_times[t + 1],
                    alpha=0.08,
                )

    axes[-1].xaxis.set_major_formatter(
        mdates.DateFormatter("%d %b\n%H:%M", tz=DISPLAY_TIMEZONE)
    )
    axes[-1].set_xlabel(f"Local time ({DISPLAY_TIMEZONE})")

    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


# =============================================================================
# 19. CANDIDATE DETAIL / SUPERVISOR-STYLE PLOTS
# =============================================================================

def candidate_spatial_bounds(
    row: pd.Series,
) -> Tuple[int, int, int, int]:
    return (
        int(row["slice_j0"]),
        int(row["slice_j1_exclusive"]),
        int(row["segment_i0"]),
        int(row["segment_i1_inclusive"]),
    )


def candidate_time_indices_for_plot(
    row: pd.Series,
    times: pd.DatetimeIndex,
) -> np.ndarray:
    if CROSS_SECTION_TIME_MODE.lower() == "all":
        return np.arange(len(times))

    start = int(row["start_index"])
    end = int(row["end_index_exclusive"])

    context_start_time = (
        times[start]
        - pd.Timedelta(hours=CROSS_SECTION_CONTEXT_HOURS)
    )
    context_end_time = (
        times[end - 1]
        + pd.Timedelta(hours=CROSS_SECTION_CONTEXT_HOURS)
    )

    return np.where(
        (times >= context_start_time)
        & (times <= context_end_time)
    )[0]


def plot_candidate_surface_panels(
    ds: xr.Dataset,
    fields: Dict[str, Optional[np.ndarray]],
    terrain: Dict[str, np.ndarray | float],
    times: pd.DatetimeIndex,
    row: pd.Series,
    output_path: Path,
) -> None:
    j0, j1, i0, i1 = candidate_spatial_bounds(row)

    # Add several grid cells around candidate so regional context is visible.
    margin = 4
    jj0 = max(0, j0 - margin)
    jj1 = min(np.asarray(terrain["lat"]).shape[0], j1 + margin)
    ii0 = max(0, i0 - margin)
    ii1 = min(np.asarray(terrain["lat"]).shape[1], i1 + margin + 1)

    lat = np.asarray(terrain["lat"])[jj0:jj1, ii0:ii1]
    lon = np.asarray(terrain["lon"])[jj0:jj1, ii0:ii1]

    plot_indices = candidate_time_indices_for_plot(
        row,
        times,
    )

    # Surface panel output is limited to the candidate window plus context,
    # even when vertical cross sections use all 48 times.
    start = int(row["start_index"])
    end = int(row["end_index_exclusive"])

    context_start = max(0, start - 4)
    context_end = min(len(times), end + 4)
    plot_indices = np.arange(context_start, context_end)

    th2 = (
        np.asarray(fields["TH2"])
        if fields["TH2"] is not None
        else np.asarray(fields["T2"])
    )[:, jj0:jj1, ii0:ii1]

    u10 = np.asarray(fields["U10"])[:, jj0:jj1, ii0:ii1]
    v10 = np.asarray(fields["V10"])[:, jj0:jj1, ii0:ii1]

    achfx_hourly = fields["ACHFX_hourly"]
    hfx = np.asarray(fields["HFX"])[:, jj0:jj1, ii0:ii1]

    if achfx_hourly is not None:
        heat = np.asarray(achfx_hourly)[:, jj0:jj1, ii0:ii1]
        heat_label = "ACHFX tendency (J m$^{-2}$ h$^{-1}$)"
    else:
        heat = hfx
        heat_label = "HFX (W m$^{-2}$)"

    n = len(plot_indices)
    cols = 3
    rows_n = math.ceil(n / cols)

    fig, axes = plt.subplots(
        rows_n,
        cols,
        figsize=(15, 3.3 * rows_n),
        constrained_layout=True,
        squeeze=False,
    )

    finite_heat = heat[plot_indices][np.isfinite(heat[plot_indices])]
    if finite_heat.size:
        heat_lim = np.nanpercentile(
            np.abs(finite_heat),
            95,
        )
        heat_lim = max(float(heat_lim), 1.0)
    else:
        heat_lim = 1.0

    pcm = None

    for panel, t in enumerate(plot_indices):
        ax = axes.flat[panel]

        pcm = ax.pcolormesh(
            lon,
            lat,
            heat[t],
            shading="auto",
            vmin=-heat_lim,
            vmax=heat_lim,
        )

        skip = 2
        ax.quiver(
            lon[::skip, ::skip],
            lat[::skip, ::skip],
            u10[t, ::skip, ::skip],
            v10[t, ::skip, ::skip],
            scale=100,
            width=0.002,
        )

        # Candidate rectangle.
        ax.plot(
            [
                float(np.nanmin(np.asarray(terrain["lon"])[j0:j1, i0:i1 + 1])),
                float(np.nanmax(np.asarray(terrain["lon"])[j0:j1, i0:i1 + 1])),
                float(np.nanmax(np.asarray(terrain["lon"])[j0:j1, i0:i1 + 1])),
                float(np.nanmin(np.asarray(terrain["lon"])[j0:j1, i0:i1 + 1])),
                float(np.nanmin(np.asarray(terrain["lon"])[j0:j1, i0:i1 + 1])),
            ],
            [
                float(np.nanmin(np.asarray(terrain["lat"])[j0:j1, i0:i1 + 1])),
                float(np.nanmin(np.asarray(terrain["lat"])[j0:j1, i0:i1 + 1])),
                float(np.nanmax(np.asarray(terrain["lat"])[j0:j1, i0:i1 + 1])),
                float(np.nanmax(np.asarray(terrain["lat"])[j0:j1, i0:i1 + 1])),
                float(np.nanmin(np.asarray(terrain["lat"])[j0:j1, i0:i1 + 1])),
            ],
            linewidth=1.5,
        )

        local_time = times[t].tz_convert(DISPLAY_TIMEZONE)
        ax.set_title(local_time.strftime("%d %b %H:%M local"))

    for panel in range(n, rows_n * cols):
        axes.flat[panel].axis("off")

    if pcm is not None:
        cbar = fig.colorbar(
            pcm,
            ax=axes.ravel().tolist(),
            orientation="horizontal",
            fraction=0.025,
            pad=0.04,
        )
        cbar.set_label(heat_label)

    fig.suptitle(
        f"Candidate surface heat flux and 10 m wind — rank {int(row.get('final_rank', row.get('rank_2d', 0)))}",
        fontsize=14,
    )

    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_candidate_vertical_cross_section_pages(
    ds: xr.Dataset,
    terrain: Dict[str, np.ndarray | float],
    times: pd.DatetimeIndex,
    row: pd.Series,
    output_dir: Path,
) -> None:
    """
    Supervisor-style theta / wind / N2 / PBLH plots, but:
    - uses height AGL for coupling relevance;
    - retains all requested time steps;
    - PBLH is explicitly labelled as PBLH, not convection.
    """
    required = ["PH", "PHB", "T", "PBLH", "HGT"]
    if any(name not in ds.variables for name in required):
        return

    center_j = int(row["slice_center_j"])
    i0 = int(row["segment_i0"])
    i1 = int(row["segment_i1_inclusive"])

    # Add longitudinal context.
    margin = 5
    i0p = max(0, i0 - margin)
    i1p = min(
        int(ds.sizes["west_east"]) - 1,
        i1 + margin,
    )

    time_indices = candidate_time_indices_for_plot(
        row,
        times,
    )

    top_layers = min(
        12,
        int(ds.sizes.get("bottom_top", 12)),
    )

    ph = np.asarray(
        ds["PH"].isel(
            Time=time_indices,
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    phb = np.asarray(
        ds["PHB"].isel(
            Time=time_indices,
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    z_w = (ph + phb) / g
    z = 0.5 * (
        z_w[:, :-1, :]
        + z_w[:, 1:, :]
    )

    t_pert = np.asarray(
        ds["T"].isel(
            Time=time_indices,
            bottom_top=slice(0, top_layers),
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    t00 = t00_for_times(
        ds,
        time_indices,
    )[:, None, None]

    theta = t_pert + t00

    hgt = np.asarray(
        ds["HGT"].isel(
            Time=time_indices,
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    h_agl = z - hgt[:, None, :]

    dz = np.gradient(z, axis=1)
    dtheta = np.gradient(theta, axis=1)

    n2 = np.divide(
        g * dtheta,
        theta * dz,
        out=np.full_like(theta, np.nan),
        where=np.abs(dz) > 1.0e-6,
    )

    n2 = gaussian_filter(
        n2,
        sigma=(0, 0.7, 0.7),
    )

    pblh = np.asarray(
        ds["PBLH"].isel(
            Time=time_indices,
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    lon = np.asarray(
        ds["XLONG"].isel(
            Time=0,
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    # U and W for the supervisor-style vector field.
    u = None
    w = None

    if "U" in ds.variables:
        u_raw = np.asarray(
            ds["U"].isel(
                Time=time_indices,
                bottom_top=slice(0, top_layers),
                south_north=center_j,
                west_east_stag=slice(i0p, i1p + 2),
            ).values,
            dtype=np.float64,
        )
        if u_raw.shape[-1] >= 2:
            u = 0.5 * (
                u_raw[..., :-1]
                + u_raw[..., 1:]
            )

    if "W" in ds.variables:
        w_raw = np.asarray(
            ds["W"].isel(
                Time=time_indices,
                bottom_top_stag=slice(0, top_layers + 1),
                south_north=center_j,
                west_east=slice(i0p, i1p + 1),
            ).values,
            dtype=np.float64,
        )
        if w_raw.shape[1] >= 2:
            w = 0.5 * (
                w_raw[:, :-1, :]
                + w_raw[:, 1:, :]
            )

    vmin = float(np.nanpercentile(theta, 2))
    vmax = float(np.nanpercentile(theta, 98))

    n_times = len(time_indices)

    for page_start in range(
        0,
        n_times,
        PANELS_PER_PAGE,
    ):
        page_indices = list(
            range(
                page_start,
                min(
                    page_start + PANELS_PER_PAGE,
                    n_times,
                ),
            )
        )

        cols = 3
        rows_n = math.ceil(len(page_indices) / cols)

        fig, axes = plt.subplots(
            rows_n,
            cols,
            figsize=(16, 3.8 * rows_n),
            constrained_layout=True,
            squeeze=False,
        )

        pcm = None

        for panel, local_idx in enumerate(page_indices):
            ax = axes.flat[panel]

            x2d = np.tile(
                lon,
                (top_layers, 1),
            )

            pcm = ax.pcolormesh(
                x2d,
                h_agl[local_idx] / 1000.0,
                theta[local_idx],
                shading="auto",
                vmin=vmin,
                vmax=vmax,
            )

            # Blue contours = N^2, as in the supervisor notebook.
            n2_scaled = n2[local_idx] * 1000.0
            finite_n2 = n2_scaled[np.isfinite(n2_scaled)]

            if finite_n2.size:
                max_n2 = min(
                    10.0,
                    max(
                        0.5,
                        float(np.nanpercentile(finite_n2, 95)),
                    ),
                )

                levels = np.arange(
                    0.5,
                    max_n2 + 0.5,
                    0.5,
                )

                if len(levels):
                    try:
                        cs = ax.contour(
                            x2d,
                            h_agl[local_idx] / 1000.0,
                            n2_scaled,
                            levels=levels,
                            linewidths=0.8,
                        )
                        ax.clabel(
                            cs,
                            fmt="%.1f",
                            fontsize=7,
                        )
                    except Exception:
                        pass

            # BLACK LINE = PBLH.
            ax.plot(
                lon,
                pblh[local_idx] / 1000.0,
                "k-",
                linewidth=1.4,
                label="PBLH",
            )

            # Quiver: W is intentionally amplified x100, matching supervisor
            # visualisation. This is NOT a physical streamline slope.
            if u is not None and w is not None:
                nz = min(
                    u.shape[1],
                    w.shape[1],
                    h_agl.shape[1],
                )
                nx = min(
                    u.shape[2],
                    w.shape[2],
                    h_agl.shape[2],
                    len(lon),
                )

                skip_x = 3
                skip_z = 1

                ax.quiver(
                    x2d[:nz:skip_z, :nx:skip_x],
                    h_agl[
                        local_idx,
                        :nz:skip_z,
                        :nx:skip_x,
                    ]
                    / 1000.0,
                    u[
                        local_idx,
                        :nz:skip_z,
                        :nx:skip_x,
                    ],
                    100.0
                    * w[
                        local_idx,
                        :nz:skip_z,
                        :nx:skip_x,
                    ],
                    scale=220,
                    width=0.002,
                )

            candidate_lon0 = float(
                np.nanmin(
                    np.asarray(terrain["lon"])[
                        int(row["slice_j0"]):int(row["slice_j1_exclusive"]),
                        int(row["segment_i0"]):int(row["segment_i1_inclusive"]) + 1,
                    ]
                )
            )
            candidate_lon1 = float(
                np.nanmax(
                    np.asarray(terrain["lon"])[
                        int(row["slice_j0"]):int(row["slice_j1_exclusive"]),
                        int(row["segment_i0"]):int(row["segment_i1_inclusive"]) + 1,
                    ]
                )
            )

            ax.axvspan(
                candidate_lon0,
                candidate_lon1,
                alpha=0.08,
            )

            ax.set_ylim(
                0,
                VERTICAL_DIAGNOSTIC_TOP_M / 1000.0,
            )

            local_time = times[
                time_indices[local_idx]
            ].tz_convert(DISPLAY_TIMEZONE)

            ax.set_title(
                local_time.strftime("%d %b %H:%M local")
            )

            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.15)

        for panel in range(
            len(page_indices),
            rows_n * cols,
        ):
            axes.flat[panel].axis("off")

        if pcm is not None:
            cbar = fig.colorbar(
                pcm,
                ax=axes.ravel().tolist(),
                orientation="horizontal",
                fraction=0.025,
                pad=0.04,
            )
            cbar.set_label(r"$\theta$ (K)")

        fig.suptitle(
            "Potential temperature / wind / N² / PBLH cross-section "
            f"at ~{float(row['slice_actual_lat']):.2f}°N\n"
            "Black=PBLH; contours=N²×1000; W vectors amplified ×100",
            fontsize=13,
        )

        output_path = (
            output_dir
            / f"theta_N2_PBLH_page_{page_start // PANELS_PER_PAGE + 1:02d}.png"
        )
        fig.savefig(
            output_path,
            dpi=FIGURE_DPI,
        )
        plt.close(fig)


def plot_candidate_tke_pages(
    ds: xr.Dataset,
    times: pd.DatetimeIndex,
    row: pd.Series,
    output_dir: Path,
) -> None:
    if (
        "TKE_PBL" not in ds.variables
        or "EL_PBL" not in ds.variables
    ):
        return

    center_j = int(row["slice_center_j"])
    i0 = int(row["segment_i0"])
    i1 = int(row["segment_i1_inclusive"])

    margin = 5
    i0p = max(0, i0 - margin)
    i1p = min(
        int(ds.sizes["west_east"]) - 1,
        i1 + margin,
    )

    time_indices = candidate_time_indices_for_plot(
        row,
        times,
    )

    top_layers = min(
        12,
        int(ds.sizes.get("bottom_top", 12)),
    )

    # Height AGL.
    ph = np.asarray(
        ds["PH"].isel(
            Time=time_indices,
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    phb = np.asarray(
        ds["PHB"].isel(
            Time=time_indices,
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    z_w = (ph + phb) / g
    z = 0.5 * (
        z_w[:, :-1, :]
        + z_w[:, 1:, :]
    )

    hgt = np.asarray(
        ds["HGT"].isel(
            Time=time_indices,
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    h_agl = z - hgt[:, None, :]

    tke_raw = np.asarray(
        ds["TKE_PBL"].isel(
            Time=time_indices,
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    el_raw = np.asarray(
        ds["EL_PBL"].isel(
            Time=time_indices,
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    tke = 0.5 * (
        tke_raw[:, :-1, :]
        + tke_raw[:, 1:, :]
    )
    el = 0.5 * (
        el_raw[:, :-1, :]
        + el_raw[:, 1:, :]
    )

    pblh = np.asarray(
        ds["PBLH"].isel(
            Time=time_indices,
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    lon = np.asarray(
        ds["XLONG"].isel(
            Time=0,
            south_north=center_j,
            west_east=slice(i0p, i1p + 1),
        ).values,
        dtype=np.float64,
    )

    n_times = len(time_indices)

    vmax_tke = max(
        0.01,
        float(
            np.nanpercentile(
                tke[np.isfinite(tke)],
                95,
            )
        ),
    )

    for page_start in range(
        0,
        n_times,
        PANELS_PER_PAGE,
    ):
        page_indices = list(
            range(
                page_start,
                min(
                    page_start + PANELS_PER_PAGE,
                    n_times,
                ),
            )
        )

        cols = 3
        rows_n = math.ceil(len(page_indices) / cols)

        fig, axes = plt.subplots(
            rows_n,
            cols,
            figsize=(16, 3.8 * rows_n),
            constrained_layout=True,
            squeeze=False,
        )

        pcm = None

        for panel, local_idx in enumerate(page_indices):
            ax = axes.flat[panel]

            x2d = np.tile(
                lon,
                (top_layers, 1),
            )

            pcm = ax.pcolormesh(
                x2d,
                h_agl[local_idx],
                tke[local_idx],
                shading="auto",
                vmin=0.0,
                vmax=vmax_tke,
            )

            try:
                cs = ax.contour(
                    x2d,
                    h_agl[local_idx],
                    el[local_idx],
                    levels=np.arange(2, 52, 4),
                    linewidths=0.8,
                )
                ax.clabel(
                    cs,
                    fmt="%d",
                    fontsize=7,
                )
            except Exception:
                pass

            ax.plot(
                lon,
                pblh[local_idx],
                "k-",
                linewidth=1.4,
                label="PBLH",
            )

            ax.set_ylim(
                0,
                VERTICAL_DIAGNOSTIC_TOP_M,
            )

            local_time = times[
                time_indices[local_idx]
            ].tz_convert(DISPLAY_TIMEZONE)

            ax.set_title(
                local_time.strftime("%d %b %H:%M local")
            )
            ax.legend(fontsize=7)

        for panel in range(
            len(page_indices),
            rows_n * cols,
        ):
            axes.flat[panel].axis("off")

        if pcm is not None:
            cbar = fig.colorbar(
                pcm,
                ax=axes.ravel().tolist(),
                orientation="horizontal",
                fraction=0.025,
                pad=0.04,
            )
            cbar.set_label(r"TKE (m$^2$ s$^{-2}$)")

        fig.suptitle(
            f"TKE / EL_PBL / PBLH cross-section at ~{float(row['slice_actual_lat']):.2f}°N\n"
            "Black=PBLH; contours=EL_PBL",
            fontsize=13,
        )

        output_path = (
            output_dir
            / f"TKE_EL_PBLH_page_{page_start // PANELS_PER_PAGE + 1:02d}.png"
        )

        fig.savefig(
            output_path,
            dpi=FIGURE_DPI,
        )
        plt.close(fig)


# =============================================================================
# 20. CONFIG SAVE
# =============================================================================

def save_config() -> None:
    config = {
        "WRF_FILES": [str(p) for p in WRF_FILES],
        "DISPLAY_TIMEZONE": DISPLAY_TIMEZONE,
        "SLICE_LATITUDES_DEG": SLICE_LATITUDES_DEG,
        "SLICE_HALF_WIDTH_CELLS": SLICE_HALF_WIDTH_CELLS,
        "MAX_SMOOTHED_SLOPE_M_PER_KM": MAX_SMOOTHED_SLOPE_M_PER_KM,
        "MAX_LOCAL_RELIEF_M": MAX_LOCAL_RELIEF_M,
        "WINDOW_HOURS": WINDOW_HOURS,
        "MAX_SWDOWN_WM2": MAX_SWDOWN_WM2,
        "MIN_NIGHT_FRACTION": MIN_NIGHT_FRACTION,
        "MIN_COOLING_RATE_K_PER_H": MIN_COOLING_RATE_K_PER_H,
        "MIN_NEGATIVE_HFX_FRACTION": MIN_NEGATIVE_HFX_FRACTION,
        "MIN_WIND_SPEED_MS": MIN_WIND_SPEED_MS,
        "MAX_WIND_SPEED_MS": MAX_WIND_SPEED_MS,
        "MAX_HARD_DIRECTION_STD_DEG": MAX_HARD_DIRECTION_STD_DEG,
        "MAX_WINDOW_PRECIP_MM": MAX_WINDOW_PRECIP_MM,
        "PBLH_GOOD_P90_M": PBLH_GOOD_P90_M,
        "PBLH_BAD_P90_M": PBLH_BAD_P90_M,
        "DEEP_PBL_FLAG_M": DEEP_PBL_FLAG_M,
        "RUN_VERTICAL_VALIDATION": RUN_VERTICAL_VALIDATION,
        "CROSS_SECTION_TIME_MODE": CROSS_SECTION_TIME_MODE,
    }

    with (
        OUTPUT_DIR / "screening_config.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            config,
            f,
            ensure_ascii=False,
            indent=2,
        )


# =============================================================================
# 21. MAIN
# =============================================================================

def main() -> None:
    require_files(WRF_FILES)
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("WRF macro-to-local stable boundary-layer screening v2")
    print("=" * 78)

    ds, times = open_wrf_files(WRF_FILES)

    print(f"Time steps: {len(times)}")
    print(f"UTC start : {times[0]}")
    print(f"UTC end   : {times[-1]}")
    print(f"Dimensions: {dict(ds.sizes)}")

    save_config()

    # -------------------------------------------------------------------------
    # Stage 1: regional terrain screening
    # -------------------------------------------------------------------------
    print("\n[Stage 1] Peninsula land + terrain screening")

    terrain = build_macro_terrain_fields(ds)

    print(
        f"Nominal DX/DY: "
        f"{float(terrain['dx_m']) / 1000:.2f} / "
        f"{float(terrain['dy_m']) / 1000:.2f} km"
    )

    peninsula_land_fraction = np.mean(
        np.asarray(
            terrain["peninsula_land"],
            dtype=bool,
        )
    )

    flat_fraction = np.mean(
        np.asarray(
            terrain["flat_land"],
            dtype=bool,
        )
    )

    print(
        f"Peninsula-land fraction of WRF domain: "
        f"{100 * peninsula_land_fraction:.2f}%"
    )
    print(
        f"Broad flat-land fraction of WRF domain: "
        f"{100 * flat_fraction:.2f}%"
    )

    macro_regions = macro_flat_regions_dataframe(
        terrain
    )
    macro_regions.to_csv(
        OUTPUT_DIR / "macro_flat_regions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Stage 2: multiple macro slices
    # -------------------------------------------------------------------------
    print("\n[Stage 2] Build multiple macro latitude slices")

    slices = build_macro_slices(
        terrain
    )

    slice_summary = slice_summary_dataframe(
        slices,
        terrain,
    )

    slice_summary.to_csv(
        OUTPUT_DIR / "macro_slice_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for macro in slices:
        print(
            f"S{macro.slice_id}: "
            f"target={macro.target_lat:.1f}N, "
            f"actual={macro.actual_lat:.2f}N, "
            f"macro-flat segments={len(macro.flat_x_segments)}"
        )

    plot_peninsula_terrain_and_slices(
        terrain,
        slices,
        OUTPUT_DIR / "peninsula_terrain_and_macro_slices.png",
    )

    # -------------------------------------------------------------------------
    # Stage 3: load low-cost 2-D fields
    # -------------------------------------------------------------------------
    print("\n[Stage 3] Load 2-D meteorological fields")

    fields = load_surface_fields(
        ds,
        times,
    )

    if MAKE_MACRO_SLICE_TIMESERIES:
        macro_ts_dir = (
            OUTPUT_DIR / "macro_slice_timeseries"
        )
        macro_ts_dir.mkdir(exist_ok=True)

        for macro in slices:
            if not macro.flat_x_segments:
                continue

            print(
                f"Plot all-time macro summary: S{macro.slice_id}"
            )

            plot_macro_slice_timeseries(
                macro,
                terrain,
                fields,
                times,
                macro_ts_dir
                / f"slice_{macro.slice_id:02d}_all_times.png",
            )

    # -------------------------------------------------------------------------
    # Stage 4: rolling window local screening inside macro slices
    # -------------------------------------------------------------------------
    print(
        "\n[Stage 4] Rolling-window stable-BL search inside macro slices"
    )

    candidates = search_candidates_in_slices(
        slices,
        terrain,
        fields,
        times,
    )

    if candidates.empty:
        print("\nNo candidate survived current hard conditions.")
        print(
            "Recommended relaxation order:\n"
            "1) MAX_LOCAL_RELIEF_M -> 350\n"
            "2) MAX_SMOOTHED_SLOPE_M_PER_KM -> 3.5\n"
            "3) MIN_COOLING_RATE_K_PER_H -> 0.02\n"
            "4) MIN_NEGATIVE_HFX_FRACTION -> 0.60\n"
            "5) REQUIRE_T2_ABOVE_TSK = False"
        )
        ds.close()
        return

    candidates.to_csv(
        OUTPUT_DIR / "all_slice_window_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Stage 5: remove overlapping duplicate windows
    # -------------------------------------------------------------------------
    print("\n[Stage 5] De-duplicate overlapping candidate windows")

    unique = deduplicate_candidates(
        candidates
    )

    unique.to_csv(
        OUTPUT_DIR / "unique_candidates_2d.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Raw candidates   : {len(candidates)}\n"
        f"Unique candidates: {len(unique)}"
    )

    # -------------------------------------------------------------------------
    # Stage 6: vertical validation
    # -------------------------------------------------------------------------
    print("\n[Stage 6] Vertical validation of top candidates")

    final = vertical_validate_top_candidates(
        ds,
        unique,
    )

    final.to_csv(
        OUTPUT_DIR / "final_ranked_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    top = final.head(
        TOP_N_UNIQUE_CANDIDATES
    )

    top.to_csv(
        OUTPUT_DIR / "top_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    show_cols = [
        col
        for col in [
            "final_rank",
            "rank_2d",
            "slice_id",
            "slice_actual_lat",
            "start_time_local",
            "end_time_local",
            "centroid_lat",
            "centroid_lon",
            "nominal_area_km2",
            "overall_2d_score",
            "vertical_score",
            "final_score",
            "mean_cooling_rate_K_per_h",
            "mean_wind_speed_ms",
            "mean_temporal_direction_std_deg",
            "mean_PBLH_p90_m",
            "deep_PBL_transition_flag",
            "positive_N2_fraction_below_1km",
            "median_bulk_Ri_to_500m",
        ]
        if col in top.columns
    ]

    print("\nTop candidates:")
    print(
        top[show_cols]
        .head(15)
        .to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # Stage 7: detailed supervisor-style diagnostics
    # -------------------------------------------------------------------------
    detail_dir = OUTPUT_DIR / "candidate_details"
    detail_dir.mkdir(exist_ok=True)

    n_details = min(
        max(
            CROSS_SECTION_TOP_N
            if MAKE_CANDIDATE_CROSS_SECTIONS
            else 0,
            SURFACE_PANEL_TOP_N
            if MAKE_SURFACE_PANELS
            else 0,
        ),
        len(final),
    )

    for pos in range(n_details):
        row = final.iloc[pos]

        rank = int(
            row.get(
                "final_rank",
                pos + 1,
            )
        )

        candidate_dir = (
            detail_dir
            / f"rank_{rank:02d}_slice_{int(row['slice_id']):02d}"
        )
        candidate_dir.mkdir(exist_ok=True)

        pd.DataFrame([row]).to_csv(
            candidate_dir / "candidate_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

        if (
            MAKE_SURFACE_PANELS
            and pos < SURFACE_PANEL_TOP_N
        ):
            print(
                f"Surface diagnostic panels for rank {rank}"
            )
            plot_candidate_surface_panels(
                ds,
                fields,
                terrain,
                times,
                row,
                candidate_dir
                / "surface_heatflux_wind_panels.png",
            )

        if (
            MAKE_CANDIDATE_CROSS_SECTIONS
            and pos < CROSS_SECTION_TOP_N
        ):
            print(
                f"Vertical cross-section pages for rank {rank}"
            )

            plot_candidate_vertical_cross_section_pages(
                ds,
                terrain,
                times,
                row,
                candidate_dir,
            )

            plot_candidate_tke_pages(
                ds,
                times,
                row,
                candidate_dir,
            )

    # -------------------------------------------------------------------------
    # Domain metadata
    # -------------------------------------------------------------------------
    lat = np.asarray(terrain["lat"])
    lon = np.asarray(terrain["lon"])

    domain_info = {
        "lat_min": float(np.nanmin(lat)),
        "lat_max": float(np.nanmax(lat)),
        "lon_min": float(np.nanmin(lon)),
        "lon_max": float(np.nanmax(lon)),
        "time_start_utc": times[0].isoformat(),
        "time_end_utc": times[-1].isoformat(),
        "grid_shape": list(lat.shape),
        "dx_m": float(terrain["dx_m"]),
        "dy_m": float(terrain["dy_m"]),
    }

    with (
        OUTPUT_DIR / "domain_info.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            domain_info,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 78)
    print("Completed")
    print("=" * 78)
    print(f"Output directory: {OUTPUT_DIR}")
    print(
        "\nKey files:\n"
        "  peninsula_terrain_and_macro_slices.png\n"
        "  macro_flat_regions.csv\n"
        "  macro_slice_summary.csv\n"
        "  macro_slice_timeseries/\n"
        "  all_slice_window_candidates.csv\n"
        "  unique_candidates_2d.csv\n"
        "  final_ranked_candidates.csv\n"
        "  top_candidates.csv\n"
        "  candidate_details/"
    )

    ds.close()


if __name__ == "__main__":
    main()
