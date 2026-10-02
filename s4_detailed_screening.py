# -*- coding: utf-8 -*-
"""
S4-focused WRF stable boundary-layer analysis
=============================================

This script is the focused follow-up to wrf_sbl_macro_local_v2.py.

S4 definition
-------------
In the previous macro-to-local code:
    S1 = 14 N
    S2 = 16 N
    S3 = 18 N
    S4 = 20 N

S4 is therefore the broad ~20 N macro corridor.  At the present WRF
resolution (~27 km), the default corridor contains the nearest model row
to 20 N plus one row on each side (~81 km nominal north-south width).

Scientific aim
--------------
1. Reconstruct the complete S4 broad flat-land corridor.
2. Identify each geographically continuous flat segment separately.
3. Retain ALL available WRF times (48 h in the current files).
4. Produce time-longitude (Hovmoller) diagnostics along S4:
       TH2/T2
       HFX
       hourly ACHFX tendency
       10 m wind speed/direction
       PBLH
       lower-atmosphere N2
       bulk Ri
       TKE
       inversion strength
5. Search many possible nocturnal windows (5-10 h), rather than imposing
   one fixed night interval.
6. Within each window, automatically split S4 into longitudinally
   homogeneous sub-segments based on TH2, wind, PBLH and terrain.
7. Rank candidate segments using:
       surface/nocturnal physics
       spatial homogeneity
       mature-SBL PBLH behaviour
       vertical stability
       usable fetch/length
8. For top candidates, export:
       full 48-h regional time series
       time-dependent vertical profiles
       window-mean profile for future OpenFOAM coupling
       supervisor-style theta/N2/PBLH/wind cross-sections
       TKE/EL_PBL cross-sections

Important interpretation
------------------------
The supervisor notebook plots:
    PBLH as the line labelled "BL height"
    N2 as contours
Thus large early-evening PBLH spikes are treated as transition/deep-PBL
behaviour, NOT as "the black line = convection".

The supervisor notebook also plots hourly upward heat flux as:
    ACHFX(t) - ACHFX(t-1)
This script reproduces that diagnostic when ACHFX is available.

Dependencies
------------
pip install xarray netCDF4 numpy pandas scipy matplotlib

Run
---
python wrf_s4_detailed_screening.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
import xarray as xr
from scipy.constants import g
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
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
    / "S4_detailed_screening"
)

DISPLAY_TIMEZONE = "Asia/Riyadh"


# =============================================================================
# 2. S4 / TERRAIN DEFINITION
# =============================================================================

S4_TARGET_LAT_DEG = 20.0

# centre row +/- 1 WRF row -> nominal width ~ 3*27 = 81 km
S4_HALF_WIDTH_CELLS = 1

# Same broad terrain philosophy as macro_local_v2
TERRAIN_GAUSSIAN_SIGMA_CELLS = 2.0
MAX_SMOOTHED_SLOPE_M_PER_KM = 2.5

RELIEF_RADIUS_CELLS = 2
MAX_LOCAL_RELIEF_M = 250.0

# At least this fraction of S4 rows in a longitude column must be
# flat Arabian land for the column to belong to S4.
MIN_FLAT_ROW_FRACTION = 0.50

# Macro S4 segment must be at least 5 columns (~135 km) long.
MIN_MACRO_SEGMENT_X_CELLS = 5

# Approximate Arabian Peninsula geographical crop.
# LANDMASK is still the actual land-only requirement.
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


# =============================================================================
# 3. NIGHT-WINDOW SEARCH
# =============================================================================

# Search a range of durations so that the mature SBL does not have to match
# one arbitrary fixed interval.
WINDOW_HOURS_OPTIONS = [5, 6, 7, 8, 9, 10]
MIN_WINDOW_COVERAGE = 0.85

# Hard/near-hard surface conditions
MAX_SWDOWN_WM2 = 10.0
MIN_NIGHT_FRACTION = 0.80

MIN_COOLING_RATE_K_PER_H = 0.03
MIN_NEGATIVE_HFX_FRACTION = 0.70

MIN_WIND_SPEED_MS = 1.5
MAX_WIND_SPEED_MS = 10.0
MIN_VALID_WIND_FRACTION = 0.80

MAX_HARD_TEMPORAL_DIRECTION_STD_DEG = 35.0

MAX_WINDOW_PRECIP_MM = 0.10

REQUIRE_T2_ABOVE_TSK = True
MIN_T2_MINUS_TSK_K = 0.20
MIN_SURFACE_STABLE_FRACTION = 0.60

# A longitude column passes if this fraction of the available flat rows
# in the S4 corridor satisfies the rolling hard conditions.
MIN_COLUMN_PASS_FRACTION = 0.67

# After meteorological splitting, a local sub-segment should be at least
# 4 columns (~108 km) long.
MIN_LOCAL_SEGMENT_X_CELLS = 4


# =============================================================================
# 4. HOMOGENEITY SPLITTING
# =============================================================================

# Adjacent S4 columns are joined only if their smoothed window-mean
# conditions are sufficiently similar. These are screening tolerances,
# not universal physical critical values.
MAX_ADJACENT_TH2_DIFF_K = 1.5
MAX_ADJACENT_WIND_SPEED_DIFF_MS = 1.5
MAX_ADJACENT_WIND_DIR_DIFF_DEG = 18.0
MAX_ADJACENT_PBLH_DIFF_M = 300.0
MAX_ADJACENT_HGT_DIFF_M = 150.0

# Smooth longitudinal features slightly before checking adjacent jumps.
LONGITUDINAL_FEATURE_SMOOTH_SIGMA = 1.0


# =============================================================================
# 5. MATURE-SBL / VERTICAL DIAGNOSTICS
# =============================================================================

# PBLH is scheme-dependent: use as a soft maturity diagnostic.
PBLH_GOOD_P90_M = 500.0
PBLH_BAD_P90_M = 1400.0
PBLH_TRANSITION_FLAG_M = 1200.0

PBLH_GOOD_CV = 0.20
PBLH_BAD_CV = 0.90

# Vertical diagnostics
VERTICAL_TOP_LAYERS = 15
LOW_LEVEL_TOP_M = 1000.0
INVERSION_TARGET_M = 500.0
BULK_RI_TARGET_M = 500.0

# Preferred rather than universal Ri range.
RI_GOOD_LOW = 0.05
RI_GOOD_HIGH = 0.50
RI_BAD_HIGH = 1.50

# Preferred vertical stability classification.
MIN_PREFERRED_POSITIVE_N2_FRACTION = 0.65
MIN_PREFERRED_INVERSION_K = 0.2


# =============================================================================
# 6. CANDIDATE DEDUPLICATION / OUTPUT
# =============================================================================

DEDUP_SPACE_IOU = 0.50
DEDUP_TIME_OVERLAP_FRACTION = 0.50

TOP_N_CANDIDATES = 20
DETAIL_TOP_N = 5
CROSS_SECTION_TOP_N = 3

# Keep all 48 h in top-candidate cross-section output.
CROSS_SECTION_ALL_TIMES = True
PANELS_PER_PAGE = 12

FIGURE_DPI = 170


# =============================================================================
# 7. BASIC HELPERS
# =============================================================================

def require_files(paths: Sequence[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing input files:\n" + "\n".join(missing)
        )


def parse_wrf_times(times_array: np.ndarray) -> pd.DatetimeIndex:
    parsed = []

    for row in times_array:
        if isinstance(row, (bytes, np.bytes_)):
            text = row.decode("utf-8")
        else:
            arr = np.asarray(row)
            if arr.dtype.kind == "S":
                text = b"".join(arr.tolist()).decode("utf-8")
            else:
                text = "".join(str(v) for v in arr.tolist())

        text = text.strip().replace("_", " ")
        parsed.append(pd.to_datetime(text, utc=True))

    return pd.DatetimeIndex(parsed)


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

    if "Times" not in ds.variables:
        raise KeyError("WRF variable 'Times' not found.")

    times = parse_wrf_times(ds["Times"].values)

    order = np.argsort(times.values)
    ds = ds.isel(Time=order)
    times = times[order]

    keep = ~times.duplicated(keep="first")
    ds = ds.isel(Time=np.where(keep)[0])
    times = times[keep]

    return ds, times


def first_2d(ds: xr.Dataset, name: str) -> np.ndarray:
    if name not in ds.variables:
        raise KeyError(name)

    da = ds[name]

    if "Time" in da.dims:
        da = da.isel(Time=0)

    arr = np.asarray(da.squeeze().values, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(
            f"{name}: expected 2-D, got shape={arr.shape}, dims={da.dims}"
        )

    return arr


def time_y_x(ds: xr.Dataset, name: str) -> np.ndarray:
    if name not in ds.variables:
        raise KeyError(name)

    arr = np.asarray(ds[name].values, dtype=np.float64)

    if arr.ndim != 3:
        raise ValueError(
            f"{name}: expected (Time,y,x), got shape={arr.shape}"
        )

    return arr


def optional_time_y_x(
    ds: xr.Dataset,
    name: str,
) -> Optional[np.ndarray]:
    if name not in ds.variables:
        return None
    return time_y_x(ds, name)


def infer_grid_spacing(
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

    # Fallback Haversine estimate
    j = lat.shape[0] // 2
    i = lat.shape[1] // 2

    def haversine(lat1, lon1, lat2, lon2):
        radius = 6_371_000.0
        p1 = math.radians(lat1)
        p2 = math.radians(lat2)
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (
            math.sin(dlat / 2.0) ** 2
            + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2.0) ** 2
        )
        return 2.0 * radius * math.asin(math.sqrt(a))

    dx = haversine(
        lat[j, i],
        lon[j, i],
        lat[j, i + 1],
        lon[j, i + 1],
    )
    dy = haversine(
        lat[j, i],
        lon[j, i],
        lat[j + 1, i],
        lon[j + 1, i],
    )

    return dx, dy


def polygon_mask(
    lon: np.ndarray,
    lat: np.ndarray,
    vertices: Sequence[Tuple[float, float]],
) -> np.ndarray:
    points = np.column_stack([lon.ravel(), lat.ravel()])
    path = MplPath(np.asarray(vertices))
    return path.contains_points(points).reshape(lon.shape)


def fill_ocean_with_nearest_land(
    hgt: np.ndarray,
    land: np.ndarray,
) -> np.ndarray:
    if np.all(land):
        return hgt.copy()

    _, indices = distance_transform_edt(
        ~land,
        return_indices=True,
    )

    out = hgt.copy()
    ocean = ~land
    out[ocean] = hgt[
        indices[0][ocean],
        indices[1][ocean],
    ]

    return out


def contiguous_segments(
    mask_1d: np.ndarray,
    min_length: int,
) -> List[Tuple[int, int]]:
    """Return inclusive [i0, i1] segments."""
    segments = []
    start = None

    for i, flag in enumerate(mask_1d):
        if flag and start is None:
            start = i

        if start is not None and (
            (not flag)
            or i == len(mask_1d) - 1
        ):
            end = (
                i
                if flag and i == len(mask_1d) - 1
                else i - 1
            )

            if end - start + 1 >= min_length:
                segments.append((start, end))

            start = None

    return segments


def meteorological_direction_deg(
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    return (
        270.0
        - np.degrees(np.arctan2(v, u))
    ) % 360.0


def angle_difference_deg(
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    return np.abs(
        np.degrees(
            np.arctan2(
                np.sin(np.radians(a - b)),
                np.cos(np.radians(a - b)),
            )
        )
    )


def circular_std_deg_from_uv(
    u: np.ndarray,
    v: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    axis: int = 0,
) -> np.ndarray:
    speed = np.hypot(u, v)

    valid = (
        np.isfinite(speed)
        & (speed > 1.0e-8)
    )

    if valid_mask is not None:
        valid &= valid_mask

    cos_a = np.divide(
        u,
        speed,
        out=np.zeros_like(u),
        where=valid,
    )
    sin_a = np.divide(
        v,
        speed,
        out=np.zeros_like(v),
        where=valid,
    )

    count = np.sum(valid, axis=axis)

    sum_cos = np.sum(cos_a, axis=axis)
    sum_sin = np.sum(sin_a, axis=axis)

    mean_cos = np.divide(
        sum_cos,
        count,
        out=np.full_like(sum_cos, np.nan),
        where=count > 0,
    )
    mean_sin = np.divide(
        sum_sin,
        count,
        out=np.full_like(sum_sin, np.nan),
        where=count > 0,
    )

    resultant = np.sqrt(mean_cos**2 + mean_sin**2)
    resultant = np.clip(resultant, 1.0e-12, 1.0)

    return np.degrees(
        np.sqrt(-2.0 * np.log(resultant))
    )


def high_when_low(value, good, bad):
    arr = np.asarray(value, dtype=float)
    return np.clip(
        (bad - arr) / (bad - good),
        0.0,
        1.0,
    )


def high_when_high(value, bad, good):
    arr = np.asarray(value, dtype=float)
    return np.clip(
        (arr - bad) / (good - bad),
        0.0,
        1.0,
    )


def gaussian_preference(value, center, sigma):
    arr = np.asarray(value, dtype=float)
    return np.exp(
        -0.5 * ((arr - center) / sigma) ** 2
    )


# =============================================================================
# 8. S4 TERRAIN RECONSTRUCTION
# =============================================================================

def build_s4_geometry(
    ds: xr.Dataset,
) -> Dict[str, object]:
    lat_name = "XLAT" if "XLAT" in ds.variables else "XLAT_M"
    lon_name = "XLONG" if "XLONG" in ds.variables else "XLONG_M"

    lat = first_2d(ds, lat_name)
    lon = first_2d(ds, lon_name)
    hgt = first_2d(ds, "HGT")
    land = first_2d(ds, "LANDMASK") >= 0.5

    dx_m, dy_m = infer_grid_spacing(
        ds,
        lat,
        lon,
    )

    peninsula = polygon_mask(
        lon,
        lat,
        PENINSULA_POLYGON_LON_LAT,
    )

    peninsula_land = land & peninsula

    hgt_filled = fill_ocean_with_nearest_land(
        hgt,
        land,
    )

    dhdy, dhdx = np.gradient(
        hgt_filled,
        dy_m,
        dx_m,
    )

    slope_m_per_km = (
        gaussian_filter(
            np.sqrt(dhdx**2 + dhdy**2),
            sigma=TERRAIN_GAUSSIAN_SIGMA_CELLS,
        )
        * 1000.0
    )

    window_size = 2 * RELIEF_RADIUS_CELLS + 1

    local_max = maximum_filter(
        hgt_filled,
        size=window_size,
        mode="nearest",
    )
    local_min = minimum_filter(
        hgt_filled,
        size=window_size,
        mode="nearest",
    )
    relief = local_max - local_min

    flat = (
        peninsula_land
        & (slope_m_per_km <= MAX_SMOOTHED_SLOPE_M_PER_KM)
        & (relief <= MAX_LOCAL_RELIEF_M)
    )

    row_mean_lat = np.nanmean(lat, axis=1)

    center_j = int(
        np.nanargmin(
            np.abs(row_mean_lat - S4_TARGET_LAT_DEG)
        )
    )

    j0 = max(
        0,
        center_j - S4_HALF_WIDTH_CELLS,
    )
    j1 = min(
        lat.shape[0],
        center_j + S4_HALF_WIDTH_CELLS + 1,
    )

    corridor_flat = flat[j0:j1, :]

    flat_row_fraction = np.mean(
        corridor_flat,
        axis=0,
    )

    s4_x_mask = (
        flat_row_fraction >= MIN_FLAT_ROW_FRACTION
    )

    macro_segments = contiguous_segments(
        s4_x_mask,
        MIN_MACRO_SEGMENT_X_CELLS,
    )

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
        "peninsula": peninsula,
        "peninsula_land": peninsula_land,
        "slope_m_per_km": slope_m_per_km,
        "relief_m": relief,
        "flat": flat,
        "coast_distance_km": coast_distance_km,
        "center_j": center_j,
        "j0": j0,
        "j1": j1,
        "actual_center_lat": float(
            np.nanmean(lat[center_j, :])
        ),
        "s4_x_mask": s4_x_mask,
        "macro_segments": macro_segments,
        "dx_m": dx_m,
        "dy_m": dy_m,
    }


def s4_macro_segment_table(
    geom: Dict[str, object],
) -> pd.DataFrame:
    lat = np.asarray(geom["lat"])
    lon = np.asarray(geom["lon"])
    hgt = np.asarray(geom["hgt"])
    slope = np.asarray(geom["slope_m_per_km"])
    relief = np.asarray(geom["relief_m"])
    coast = np.asarray(geom["coast_distance_km"])
    flat = np.asarray(geom["flat"], dtype=bool)

    j0 = int(geom["j0"])
    j1 = int(geom["j1"])
    dx_km = float(geom["dx_m"]) / 1000.0
    dy_km = float(geom["dy_m"]) / 1000.0

    rows = []

    for segment_id, (i0, i1) in enumerate(
        geom["macro_segments"],
        start=1,
    ):
        rect = np.zeros_like(flat, dtype=bool)
        rect[j0:j1, i0:i1 + 1] = True

        mask = rect & flat

        n_cells = int(np.count_nonzero(mask))

        if n_cells == 0:
            continue

        segment_lons = lon[j0:j1, i0:i1 + 1]
        segment_lats = lat[j0:j1, i0:i1 + 1]

        rows.append(
            {
                "macro_segment_id": segment_id,
                "i0": i0,
                "i1_inclusive": i1,
                "n_x_columns": i1 - i0 + 1,
                "nominal_length_km": (
                    i1 - i0 + 1
                ) * dx_km,
                "nominal_corridor_width_km": (
                    j1 - j0
                ) * dy_km,
                "flat_cells": n_cells,
                "lon_min": float(np.nanmin(segment_lons)),
                "lon_max": float(np.nanmax(segment_lons)),
                "lat_min": float(np.nanmin(segment_lats)),
                "lat_max": float(np.nanmax(segment_lats)),
                "mean_hgt_m": float(np.nanmean(hgt[mask])),
                "hgt_range_m": float(
                    np.nanmax(hgt[mask])
                    - np.nanmin(hgt[mask])
                ),
                "mean_slope_m_per_km": float(
                    np.nanmean(slope[mask])
                ),
                "mean_local_relief_m": float(
                    np.nanmean(relief[mask])
                ),
                "mean_coast_distance_km": float(
                    np.nanmean(coast[mask])
                ),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# 9. WIND ROTATION
# =============================================================================

def rotation_fields(
    ds: xr.Dataset,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if (
        "COSALPHA" not in ds.variables
        or "SINALPHA" not in ds.variables
    ):
        return None, None

    cos_a = first_2d(ds, "COSALPHA")
    sin_a = first_2d(ds, "SINALPHA")

    return cos_a, sin_a


def rotate_uv_to_earth(
    u: np.ndarray,
    v: np.ndarray,
    cos_a: Optional[np.ndarray],
    sin_a: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rotate map-grid u/v to approximate east/north components when
    COSALPHA/SINALPHA are available.

    u/v may have leading dimensions; cos_a/sin_a should match the final y/x.
    """
    if cos_a is None or sin_a is None:
        return u, v

    ue = u * cos_a - v * sin_a
    vn = v * cos_a + u * sin_a

    return ue, vn


# =============================================================================
# 10. LOAD S4 SURFACE FIELDS
# =============================================================================

def precipitation_increment(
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
        arr = time_y_x(ds, name)
        total = arr if total is None else total + arr

    increment = np.zeros_like(total)
    increment[1:] = np.diff(total, axis=0)

    # accumulation reset
    reset = increment < 0.0
    increment[reset] = total[reset]

    return np.clip(
        np.where(
            np.isfinite(increment),
            increment,
            0.0,
        ),
        0.0,
        None,
    )


def achfx_hourly_tendency(
    ds: xr.Dataset,
    times: pd.DatetimeIndex,
) -> Optional[np.ndarray]:
    if "ACHFX" not in ds.variables:
        return None

    achfx = time_y_x(ds, "ACHFX")
    out = np.full_like(achfx, np.nan)

    for t in range(1, len(times)):
        dt_h = (
            times[t] - times[t - 1]
        ).total_seconds() / 3600.0

        if dt_h > 0:
            out[t] = (
                achfx[t] - achfx[t - 1]
            ) / dt_h

    return out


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

    missing = [
        name
        for name in required
        if name not in ds.variables
    ]

    if missing:
        raise KeyError(
            "Missing required fields: "
            + ", ".join(missing)
        )

    fields = {
        name: time_y_x(ds, name)
        for name in required
    }

    fields["TH2"] = optional_time_y_x(
        ds,
        "TH2",
    )

    fields["Q2"] = optional_time_y_x(
        ds,
        "Q2",
    )

    fields["PSFC"] = optional_time_y_x(
        ds,
        "PSFC",
    )

    fields["precip_increment"] = (
        precipitation_increment(ds)
    )

    fields["ACHFX_hourly"] = (
        achfx_hourly_tendency(
            ds,
            times,
        )
    )

    # Rotate 10-m winds when rotation fields exist.
    cos_a, sin_a = rotation_fields(ds)

    if cos_a is not None:
        ue, vn = rotate_uv_to_earth(
            np.asarray(fields["U10"]),
            np.asarray(fields["V10"]),
            cos_a[None, :, :],
            sin_a[None, :, :],
        )
        fields["U10_EARTH"] = ue
        fields["V10_EARTH"] = vn
        fields["wind_reference"] = "earth-relative using COSALPHA/SINALPHA"
    else:
        fields["U10_EARTH"] = np.asarray(fields["U10"])
        fields["V10_EARTH"] = np.asarray(fields["V10"])
        fields["wind_reference"] = "native U10/V10 (rotation fields absent)"

    return fields


# =============================================================================
# 11. LOAD S4 VERTICAL FIELDS
# =============================================================================

def t00_values(ds: xr.Dataset, nt: int) -> np.ndarray:
    """Fixed WRF perturbation-theta reference; dataset T00 is not used."""
    return np.full(nt, 300.0, dtype=np.float64)


def destagger_u_for_s4(
    ds: xr.Dataset,
    j0: int,
    j1: int,
    top_layers: int,
) -> Optional[np.ndarray]:
    if "U" not in ds.variables:
        return None

    da = ds["U"].isel(
        bottom_top=slice(0, top_layers),
        south_north=slice(j0, j1),
    )

    raw = np.asarray(
        da.values,
        dtype=np.float64,
    )

    # raw expected: Time,z,y,x_stag
    if raw.shape[-1] < 2:
        return None

    return 0.5 * (
        raw[..., :-1]
        + raw[..., 1:]
    )


def destagger_v_for_s4(
    ds: xr.Dataset,
    j0: int,
    j1: int,
    top_layers: int,
) -> Optional[np.ndarray]:
    if "V" not in ds.variables:
        return None

    # Need one extra staggered y row when available.
    ny_stag = int(
        ds.sizes.get(
            "south_north_stag",
            ds.sizes["south_north"],
        )
    )

    vj1 = min(j1 + 1, ny_stag)

    da = ds["V"].isel(
        bottom_top=slice(0, top_layers),
        south_north_stag=slice(j0, vj1),
    )

    raw = np.asarray(
        da.values,
        dtype=np.float64,
    )

    if raw.shape[-2] < 2:
        return None

    return 0.5 * (
        raw[..., :-1, :]
        + raw[..., 1:, :]
    )


def load_s4_vertical(
    ds: xr.Dataset,
    geom: Dict[str, object],
) -> Dict[str, Optional[np.ndarray]]:
    required = ["PH", "PHB", "T"]

    if any(name not in ds.variables for name in required):
        raise KeyError(
            "PH/PHB/T are required for S4 vertical diagnostics."
        )

    j0 = int(geom["j0"])
    j1 = int(geom["j1"])

    nz_mass = int(ds.sizes["bottom_top"])
    top_layers = min(
        VERTICAL_TOP_LAYERS,
        nz_mass,
    )

    ph = np.asarray(
        ds["PH"].isel(
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=slice(j0, j1),
        ).values,
        dtype=np.float64,
    )

    phb = np.asarray(
        ds["PHB"].isel(
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=slice(j0, j1),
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
            bottom_top=slice(0, top_layers),
            south_north=slice(j0, j1),
        ).values,
        dtype=np.float64,
    )

    nt = t_pert.shape[0]

    theta = (
        t_pert
        + t00_values(ds, nt)[:, None, None, None]
    )

    hgt = first_2d(ds, "HGT")[j0:j1, :]

    h_agl = (
        z
        - hgt[None, None, :, :]
    )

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

    # Only light vertical/x smoothing; never smooth across time.
    n2 = gaussian_filter(
        n2,
        sigma=(0.0, 0.5, 0.0, 0.5),
    )

    u_grid = destagger_u_for_s4(
        ds,
        j0,
        j1,
        top_layers,
    )

    v_grid = destagger_v_for_s4(
        ds,
        j0,
        j1,
        top_layers,
    )

    u_earth = None
    v_earth = None

    if u_grid is not None and v_grid is not None:
        common_ny = min(
            u_grid.shape[-2],
            v_grid.shape[-2],
            h_agl.shape[-2],
        )
        common_nx = min(
            u_grid.shape[-1],
            v_grid.shape[-1],
            h_agl.shape[-1],
        )

        u_grid = u_grid[
            ...,
            :common_ny,
            :common_nx,
        ]
        v_grid = v_grid[
            ...,
            :common_ny,
            :common_nx,
        ]

        cos_a, sin_a = rotation_fields(ds)

        if cos_a is not None:
            cos_sub = cos_a[
                j0:j0 + common_ny,
                :common_nx,
            ]
            sin_sub = sin_a[
                j0:j0 + common_ny,
                :common_nx,
            ]

            u_earth, v_earth = rotate_uv_to_earth(
                u_grid,
                v_grid,
                cos_sub[None, None, :, :],
                sin_sub[None, None, :, :],
            )
        else:
            u_earth = u_grid
            v_earth = v_grid

    tke = None
    el = None

    if "TKE_PBL" in ds.variables:
        raw = np.asarray(
            ds["TKE_PBL"].isel(
                bottom_top_stag=slice(0, top_layers + 1),
                south_north=slice(j0, j1),
            ).values,
            dtype=np.float64,
        )

        if raw.shape[1] >= 2:
            tke = 0.5 * (
                raw[:, :-1, :, :]
                + raw[:, 1:, :, :]
            )

    if "EL_PBL" in ds.variables:
        raw = np.asarray(
            ds["EL_PBL"].isel(
                bottom_top_stag=slice(0, top_layers + 1),
                south_north=slice(j0, j1),
            ).values,
            dtype=np.float64,
        )

        if raw.shape[1] >= 2:
            el = 0.5 * (
                raw[:, :-1, :, :]
                + raw[:, 1:, :, :]
            )

    return {
        "top_layers": top_layers,
        "z_msl": z,
        "h_agl": h_agl,
        "theta": theta,
        "N2": n2,
        "u_earth": u_earth,
        "v_earth": v_earth,
        "TKE": tke,
        "EL": el,
    }


# =============================================================================
# 12. TIME-LONGITUDE VERTICAL METRICS
# =============================================================================

def nearest_level_index(
    heights: np.ndarray,
    target_m: float,
) -> Optional[int]:
    valid = np.isfinite(heights)

    if not np.any(valid):
        return None

    valid_indices = np.where(valid)[0]

    return int(
        valid_indices[
            np.argmin(
                np.abs(
                    heights[valid_indices]
                    - target_m
                )
            )
        ]
    )


def compute_vertical_time_lon_metrics(
    vertical: Dict[str, Optional[np.ndarray]],
    geom: Dict[str, object],
) -> Dict[str, np.ndarray]:
    h = np.asarray(vertical["h_agl"])
    theta = np.asarray(vertical["theta"])
    n2 = np.asarray(vertical["N2"])

    nt, nz, ny, nx = theta.shape

    pos_n2_fraction = np.full(
        (nt, nx),
        np.nan,
    )
    mean_n2 = np.full(
        (nt, nx),
        np.nan,
    )
    inversion_500m = np.full(
        (nt, nx),
        np.nan,
    )
    bulk_ri_500m = np.full(
        (nt, nx),
        np.nan,
    )
    wind_turning_500m = np.full(
        (nt, nx),
        np.nan,
    )
    mean_tke_low = np.full(
        (nt, nx),
        np.nan,
    )

    u = vertical["u_earth"]
    v = vertical["v_earth"]

    tke = vertical["TKE"]

    common_ny_uv = (
        min(
            ny,
            np.asarray(u).shape[-2],
            np.asarray(v).shape[-2],
        )
        if u is not None and v is not None
        else 0
    )

    common_nx_uv = (
        min(
            nx,
            np.asarray(u).shape[-1],
            np.asarray(v).shape[-1],
        )
        if u is not None and v is not None
        else 0
    )

    for t in range(nt):
        for i in range(nx):
            n2_values = []
            inv_values = []
            ri_values = []
            turn_values = []
            tke_values = []

            for j in range(ny):
                heights = h[t, :, j, i]

                low = (
                    np.isfinite(heights)
                    & (heights > 0.0)
                    & (heights <= LOW_LEVEL_TOP_M)
                    & np.isfinite(n2[t, :, j, i])
                )

                if np.any(low):
                    n2_values.extend(
                        n2[t, low, j, i].tolist()
                    )

                k0 = nearest_level_index(
                    heights,
                    0.0,
                )
                k1 = nearest_level_index(
                    heights,
                    INVERSION_TARGET_M,
                )

                if (
                    k0 is not None
                    and k1 is not None
                    and k1 != k0
                ):
                    inv = (
                        theta[t, k1, j, i]
                        - theta[t, k0, j, i]
                    )
                    if np.isfinite(inv):
                        inv_values.append(float(inv))

                if (
                    u is not None
                    and v is not None
                    and j < common_ny_uv
                    and i < common_nx_uv
                    and k0 is not None
                    and k1 is not None
                ):
                    u_arr = np.asarray(u)
                    v_arr = np.asarray(v)

                    if (
                        k0 < u_arr.shape[1]
                        and k1 < u_arr.shape[1]
                    ):
                        dz_loc = (
                            heights[k1]
                            - heights[k0]
                        )

                        du = (
                            u_arr[t, k1, j, i]
                            - u_arr[t, k0, j, i]
                        )
                        dv = (
                            v_arr[t, k1, j, i]
                            - v_arr[t, k0, j, i]
                        )

                        shear_sq = du**2 + dv**2

                        if (
                            dz_loc > 1.0
                            and shear_sq > 0.04
                        ):
                            theta0 = theta[
                                t,
                                k0,
                                j,
                                i,
                            ]
                            theta1 = theta[
                                t,
                                k1,
                                j,
                                i,
                            ]

                            ri = (
                                g / theta0
                                * (theta1 - theta0)
                                * dz_loc
                                / shear_sq
                            )

                            if np.isfinite(ri):
                                ri_values.append(
                                    float(ri)
                                )

                        a0 = math.atan2(
                            v_arr[t, k0, j, i],
                            u_arr[t, k0, j, i],
                        )
                        a1 = math.atan2(
                            v_arr[t, k1, j, i],
                            u_arr[t, k1, j, i],
                        )

                        da = math.atan2(
                            math.sin(a1 - a0),
                            math.cos(a1 - a0),
                        )

                        turn_values.append(
                            abs(math.degrees(da))
                        )

                if tke is not None:
                    tke_arr = np.asarray(tke)

                    if (
                        j < tke_arr.shape[-2]
                        and i < tke_arr.shape[-1]
                    ):
                        nz_tke = min(
                            tke_arr.shape[1],
                            len(heights),
                        )

                        low_tke = (
                            np.isfinite(
                                heights[:nz_tke]
                            )
                            & (
                                heights[:nz_tke]
                                > 0.0
                            )
                            & (
                                heights[:nz_tke]
                                <= LOW_LEVEL_TOP_M
                            )
                        )

                        if np.any(low_tke):
                            tke_values.extend(
                                tke_arr[
                                    t,
                                    :nz_tke,
                                    j,
                                    i,
                                ][low_tke].tolist()
                            )

            if n2_values:
                n2_values_arr = np.asarray(n2_values)

                pos_n2_fraction[t, i] = np.mean(
                    n2_values_arr > 0.0
                )
                mean_n2[t, i] = np.nanmean(
                    n2_values_arr
                )

            if inv_values:
                inversion_500m[t, i] = np.nanmean(
                    inv_values
                )

            if ri_values:
                bulk_ri_500m[t, i] = np.nanmedian(
                    ri_values
                )

            if turn_values:
                wind_turning_500m[t, i] = np.nanmedian(
                    turn_values
                )

            if tke_values:
                mean_tke_low[t, i] = np.nanmean(
                    tke_values
                )

    return {
        "positive_N2_fraction": pos_n2_fraction,
        "mean_N2": mean_n2,
        "inversion_500m_K": inversion_500m,
        "bulk_Ri_500m": bulk_ri_500m,
        "wind_turning_500m_deg": wind_turning_500m,
        "mean_TKE_below_1km": mean_tke_low,
    }


# =============================================================================
# 13. COLLAPSE S4 CORRIDOR TO TIME x LONGITUDE
# =============================================================================

def masked_corridor_mean(
    field: np.ndarray,
    geom: Dict[str, object],
) -> np.ndarray:
    """
    field shape = (Time, y, x)
    Returns (Time, x), averaging only over flat Arabian-land rows in S4.
    """
    j0 = int(geom["j0"])
    j1 = int(geom["j1"])

    flat = np.asarray(
        geom["flat"],
        dtype=bool,
    )[j0:j1, :]

    sub = field[:, j0:j1, :]

    out = np.full(
        (field.shape[0], field.shape[2]),
        np.nan,
    )

    for i in range(field.shape[2]):
        row_mask = flat[:, i]

        if np.any(row_mask):
            out[:, i] = np.nanmean(
                sub[:, row_mask, i],
                axis=1,
            )

    return out


def masked_corridor_vector_mean(
    u: np.ndarray,
    v: np.ndarray,
    geom: Dict[str, object],
) -> Tuple[np.ndarray, np.ndarray]:
    return (
        masked_corridor_mean(u, geom),
        masked_corridor_mean(v, geom),
    )


def build_time_lon_diagnostics(
    fields: Dict[str, Optional[np.ndarray]],
    vertical_metrics: Dict[str, np.ndarray],
    geom: Dict[str, object],
) -> Dict[str, np.ndarray]:
    th2_source = (
        np.asarray(fields["TH2"])
        if fields["TH2"] is not None
        else np.asarray(fields["T2"])
    )

    th2 = masked_corridor_mean(
        th2_source,
        geom,
    )

    tsk = masked_corridor_mean(
        np.asarray(fields["TSK"]),
        geom,
    )

    hfx = masked_corridor_mean(
        np.asarray(fields["HFX"]),
        geom,
    )

    swdown = masked_corridor_mean(
        np.asarray(fields["SWDOWN"]),
        geom,
    )

    pblh = masked_corridor_mean(
        np.asarray(fields["PBLH"]),
        geom,
    )

    u_col, v_col = masked_corridor_vector_mean(
        np.asarray(fields["U10_EARTH"]),
        np.asarray(fields["V10_EARTH"]),
        geom,
    )

    wind_speed = np.hypot(
        u_col,
        v_col,
    )

    wind_dir = meteorological_direction_deg(
        u_col,
        v_col,
    )

    achfx = (
        masked_corridor_mean(
            np.asarray(fields["ACHFX_hourly"]),
            geom,
        )
        if fields["ACHFX_hourly"] is not None
        else np.full_like(hfx, np.nan)
    )

    return {
        "TH2_or_T2_K": th2,
        "TSK_K": tsk,
        "T2_minus_TSK_K": (
            masked_corridor_mean(
                np.asarray(fields["T2"]),
                geom,
            )
            - tsk
        ),
        "HFX_Wm2": hfx,
        "ACHFX_tendency_Jm2h": achfx,
        "SWDOWN_Wm2": swdown,
        "U10_mean_ms": u_col,
        "V10_mean_ms": v_col,
        "wind_speed_10m_ms": wind_speed,
        "wind_direction_10m_deg": wind_dir,
        "PBLH_m": pblh,
        "positive_N2_fraction": vertical_metrics[
            "positive_N2_fraction"
        ],
        "mean_N2_s-2": vertical_metrics[
            "mean_N2"
        ],
        "inversion_500m_K": vertical_metrics[
            "inversion_500m_K"
        ],
        "bulk_Ri_500m": vertical_metrics[
            "bulk_Ri_500m"
        ],
        "wind_turning_500m_deg": vertical_metrics[
            "wind_turning_500m_deg"
        ],
        "mean_TKE_below_1km_m2s-2": vertical_metrics[
            "mean_TKE_below_1km"
        ],
    }


# =============================================================================
# 14. EXPORT TIME-LONGITUDE DATA
# =============================================================================

def export_time_lon_long_table(
    diag: Dict[str, np.ndarray],
    geom: Dict[str, object],
    times: pd.DatetimeIndex,
    output_path: Path,
) -> None:
    lon = np.asarray(geom["lon"])
    lat = np.asarray(geom["lat"])

    center_j = int(geom["center_j"])
    s4_x_mask = np.asarray(
        geom["s4_x_mask"],
        dtype=bool,
    )

    rows = []

    for t in range(len(times)):
        for i in np.where(s4_x_mask)[0]:
            row = {
                "time_utc": times[t].isoformat(),
                "time_local": (
                    times[t]
                    .tz_convert(DISPLAY_TIMEZONE)
                    .isoformat()
                ),
                "i": int(i),
                "center_lat": float(
                    lat[center_j, i]
                ),
                "center_lon": float(
                    lon[center_j, i]
                ),
            }

            for name, arr in diag.items():
                row[name] = float(arr[t, i])

            rows.append(row)

    pd.DataFrame(rows).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )


# =============================================================================
# 15. HOVMOLLER PLOTS
# =============================================================================

def plot_hovmoller(
    lon_1d: np.ndarray,
    local_times: pd.DatetimeIndex,
    values: np.ndarray,
    xmask: np.ndarray,
    title: str,
    label: str,
    output_path: Path,
) -> None:
    masked = values.copy()
    masked[:, ~xmask] = np.nan

    # Matplotlib date numbers on y axis
    time_num = mdates.date2num(
        local_times.to_pydatetime()
    )

    fig, ax = plt.subplots(figsize=(13, 7))

    pcm = ax.pcolormesh(
        lon_1d,
        time_num,
        masked,
        shading="auto",
    )

    cbar = fig.colorbar(
        pcm,
        ax=ax,
    )
    cbar.set_label(label)

    ax.yaxis_date()
    ax.yaxis.set_major_formatter(
        mdates.DateFormatter("%d %b %H:%M", tz=DISPLAY_TIMEZONE)
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel(
        f"Local time ({DISPLAY_TIMEZONE})"
    )
    ax.set_title(title)
    ax.grid(False)

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )
    plt.close(fig)


def generate_all_hovmollers(
    diag: Dict[str, np.ndarray],
    geom: Dict[str, object],
    times: pd.DatetimeIndex,
    output_dir: Path,
) -> None:
    output_dir.mkdir(exist_ok=True)

    center_j = int(geom["center_j"])

    lon_1d = np.asarray(
        geom["lon"]
    )[center_j, :]

    xmask = np.asarray(
        geom["s4_x_mask"],
        dtype=bool,
    )

    local_times = times.tz_convert(
        DISPLAY_TIMEZONE
    )

    plot_specs = [
        (
            "TH2_or_T2_K",
            "S4 near-surface potential temperature / temperature",
            "K",
            "01_TH2_or_T2.png",
        ),
        (
            "HFX_Wm2",
            "S4 instantaneous sensible heat flux",
            "W m$^{-2}$",
            "02_HFX.png",
        ),
        (
            "ACHFX_tendency_Jm2h",
            "S4 hourly upward heat-flux tendency from ACHFX",
            "J m$^{-2}$ h$^{-1}$",
            "03_ACHFX_hourly.png",
        ),
        (
            "wind_speed_10m_ms",
            "S4 10 m wind speed",
            "m s$^{-1}$",
            "04_wind_speed.png",
        ),
        (
            "wind_direction_10m_deg",
            "S4 10 m meteorological wind direction",
            "degree",
            "05_wind_direction.png",
        ),
        (
            "PBLH_m",
            "S4 diagnosed PBL height",
            "m",
            "06_PBLH.png",
        ),
        (
            "positive_N2_fraction",
            "S4 fraction of low-level points with N² > 0",
            "fraction",
            "07_positive_N2_fraction.png",
        ),
        (
            "mean_N2_s-2",
            "S4 mean N² below 1 km",
            "s$^{-2}$",
            "08_mean_N2.png",
        ),
        (
            "inversion_500m_K",
            "S4 potential-temperature increase to ~500 m AGL",
            "K",
            "09_inversion_500m.png",
        ),
        (
            "bulk_Ri_500m",
            "S4 bulk Richardson number to ~500 m AGL",
            "Ri",
            "10_bulk_Ri.png",
        ),
        (
            "mean_TKE_below_1km_m2s-2",
            "S4 mean TKE below 1 km",
            "m$^2$ s$^{-2}$",
            "11_TKE.png",
        ),
    ]

    for key, title, label, filename in plot_specs:
        values = diag[key]

        if not np.any(np.isfinite(values)):
            continue

        plot_hovmoller(
            lon_1d,
            local_times,
            values,
            xmask,
            title,
            label,
            output_dir / filename,
        )


# =============================================================================
# 16. S4 MAP / TERRAIN PLOTS
# =============================================================================

def plot_s4_map(
    geom: Dict[str, object],
    segments: pd.DataFrame,
    output_path: Path,
) -> None:
    lat = np.asarray(geom["lat"])
    lon = np.asarray(geom["lon"])
    slope = np.asarray(geom["slope_m_per_km"])
    peninsula_land = np.asarray(
        geom["peninsula_land"],
        dtype=bool,
    )

    j0 = int(geom["j0"])
    j1 = int(geom["j1"])
    center_j = int(geom["center_j"])

    fig, ax = plt.subplots(figsize=(12, 9))

    pcm = ax.pcolormesh(
        lon,
        lat,
        np.where(
            peninsula_land,
            slope,
            np.nan,
        ),
        shading="auto",
    )

    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label(
        "Smoothed terrain gradient (m km$^{-1}$)"
    )

    # S4 corridor boundaries
    ax.plot(
        lon[j0, :],
        lat[j0, :],
        linewidth=1.0,
        label="S4 corridor boundary",
    )
    ax.plot(
        lon[j1 - 1, :],
        lat[j1 - 1, :],
        linewidth=1.0,
    )

    for _, row in segments.iterrows():
        i0 = int(row["i0"])
        i1 = int(row["i1_inclusive"])

        ax.plot(
            lon[center_j, i0:i1 + 1],
            lat[center_j, i0:i1 + 1],
            linewidth=3.0,
            label=(
                f"S4 macro segment {int(row['macro_segment_id'])}: "
                f"{row['lon_min']:.1f}-{row['lon_max']:.1f}E"
            ),
        )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(
        f"S4 location: target 20°N, actual centre ~{float(geom['actual_center_lat']):.2f}°N"
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_s4_terrain_profile(
    geom: Dict[str, object],
    output_path: Path,
) -> None:
    center_j = int(geom["center_j"])
    j0 = int(geom["j0"])
    j1 = int(geom["j1"])

    lon = np.asarray(geom["lon"])
    hgt = np.asarray(geom["hgt"])
    slope = np.asarray(geom["slope_m_per_km"])

    s4_mask = np.asarray(
        geom["s4_x_mask"],
        dtype=bool,
    )

    lon_1d = lon[center_j, :]

    hgt_mean = np.nanmean(
        hgt[j0:j1, :],
        axis=0,
    )

    slope_mean = np.nanmean(
        slope[j0:j1, :],
        axis=0,
    )

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        lon_1d,
        hgt_mean,
        label="Mean terrain height across S4 corridor",
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Terrain height (m)")
    ax.set_title("S4 longitudinal terrain profile")

    for i in range(len(lon_1d) - 1):
        if s4_mask[i]:
            ax.axvspan(
                lon_1d[i],
                lon_1d[i + 1],
                alpha=0.08,
            )

    ax2 = ax.twinx()
    ax2.plot(
        lon_1d,
        slope_mean,
        label="Smoothed terrain gradient",
    )
    ax2.set_ylabel("Gradient (m km$^{-1}$)")

    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


# =============================================================================
# 17. ROLLING WINDOW SURFACE METRICS
# =============================================================================

def find_window_end(
    times: pd.DatetimeIndex,
    start: int,
    duration_h: float,
) -> Optional[int]:
    target = (
        times[start]
        + pd.Timedelta(hours=duration_h)
    )

    end = int(
        np.searchsorted(
            times.values,
            target.to_datetime64(),
            side="right",
        )
    )

    if end <= start + 1:
        return None

    actual_h = (
        times[end - 1] - times[start]
    ).total_seconds() / 3600.0

    if (
        actual_h
        < duration_h * MIN_WINDOW_COVERAGE
    ):
        return None

    return end


def window_precip_total(
    precip_increment: Optional[np.ndarray],
    start: int,
    end: int,
    shape: Tuple[int, int],
) -> np.ndarray:
    if precip_increment is None:
        return np.zeros(shape)

    if end <= start + 1:
        return np.zeros(shape)

    return np.nansum(
        precip_increment[start + 1:end],
        axis=0,
    )


def window_surface_metrics(
    fields: Dict[str, Optional[np.ndarray]],
    times: pd.DatetimeIndex,
    start: int,
    end: int,
) -> Dict[str, np.ndarray]:
    sw = np.asarray(fields["SWDOWN"])[start:end]
    hfx = np.asarray(fields["HFX"])[start:end]
    tsk = np.asarray(fields["TSK"])[start:end]
    t2 = np.asarray(fields["T2"])[start:end]
    pblh = np.asarray(fields["PBLH"])[start:end]

    u = np.asarray(
        fields["U10_EARTH"]
    )[start:end]
    v = np.asarray(
        fields["V10_EARTH"]
    )[start:end]

    speed = np.hypot(u, v)

    valid_wind = (
        np.isfinite(speed)
        & (speed >= MIN_WIND_SPEED_MS)
        & (speed <= MAX_WIND_SPEED_MS)
    )

    span_h = (
        times[end - 1] - times[start]
    ).total_seconds() / 3600.0

    night_fraction = np.mean(
        sw <= MAX_SWDOWN_WM2,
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
        u,
        v,
        valid_mask=valid_wind,
        axis=0,
    )

    mean_speed = np.nanmean(
        speed,
        axis=0,
    )

    mean_hfx = np.nanmean(
        hfx,
        axis=0,
    )

    pblh_mean = np.nanmean(
        pblh,
        axis=0,
    )
    pblh_p90 = np.nanpercentile(
        pblh,
        90,
        axis=0,
    )
    pblh_std = np.nanstd(
        pblh,
        axis=0,
    )
    pblh_cv = np.divide(
        pblh_std,
        np.maximum(pblh_mean, 50.0),
    )

    precip = window_precip_total(
        fields["precip_increment"],
        start,
        end,
        sw.shape[1:],
    )

    hard = (
        (night_fraction >= MIN_NIGHT_FRACTION)
        & (
            negative_hfx_fraction
            >= MIN_NEGATIVE_HFX_FRACTION
        )
        & (
            cooling_rate
            <= -MIN_COOLING_RATE_K_PER_H
        )
        & (
            valid_wind_fraction
            >= MIN_VALID_WIND_FRACTION
        )
        & (
            mean_speed
            >= MIN_WIND_SPEED_MS
        )
        & (
            mean_speed
            <= MAX_WIND_SPEED_MS
        )
        & (
            direction_std
            <= MAX_HARD_TEMPORAL_DIRECTION_STD_DEG
        )
        & (
            precip
            <= MAX_WINDOW_PRECIP_MM
        )
    )

    if REQUIRE_T2_ABOVE_TSK:
        hard &= (
            stable_surface_fraction
            >= MIN_SURFACE_STABLE_FRACTION
        )

    # Scores
    direction_score = high_when_low(
        direction_std,
        good=8.0,
        bad=30.0,
    )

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

    pblh_cv_score = high_when_low(
        pblh_cv,
        good=PBLH_GOOD_CV,
        bad=PBLH_BAD_CV,
    )

    pblh_score = (
        0.60 * pblh_height_score
        + 0.40 * pblh_cv_score
    )

    pixel_score = (
        0.22 * direction_score
        + 0.18 * cooling_score
        + 0.13 * wind_score
        + 0.15 * hfx_score
        + 0.32 * pblh_score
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
        "pblh_p90": pblh_p90,
        "pblh_cv": pblh_cv,
        "precip": precip,
        "pixel_score": pixel_score,
    }


# =============================================================================
# 18. LONGITUDINAL HOMOGENEITY SPLITTING
# =============================================================================

def corridor_window_column_features(
    fields: Dict[str, Optional[np.ndarray]],
    geom: Dict[str, object],
    start: int,
    end: int,
) -> Dict[str, np.ndarray]:
    j0 = int(geom["j0"])
    j1 = int(geom["j1"])

    flat = np.asarray(
        geom["flat"],
        dtype=bool,
    )[j0:j1, :]

    th2_source = (
        np.asarray(fields["TH2"])
        if fields["TH2"] is not None
        else np.asarray(fields["T2"])
    )

    th2_sub = th2_source[
        start:end,
        j0:j1,
        :,
    ]

    u_sub = np.asarray(
        fields["U10_EARTH"]
    )[start:end, j0:j1, :]
    v_sub = np.asarray(
        fields["V10_EARTH"]
    )[start:end, j0:j1, :]

    pblh_sub = np.asarray(
        fields["PBLH"]
    )[start:end, j0:j1, :]

    hgt = np.asarray(
        geom["hgt"]
    )[j0:j1, :]

    nx = th2_sub.shape[-1]

    th2 = np.full(nx, np.nan)
    speed = np.full(nx, np.nan)
    direction = np.full(nx, np.nan)
    pblh = np.full(nx, np.nan)
    terrain = np.full(nx, np.nan)

    for i in range(nx):
        row_mask = flat[:, i]

        if not np.any(row_mask):
            continue

        th2[:,] if False else None

        th2[i] = np.nanmean(
            th2_sub[:, row_mask, i]
        )

        mean_u = np.nanmean(
            u_sub[:, row_mask, i]
        )
        mean_v = np.nanmean(
            v_sub[:, row_mask, i]
        )

        speed[i] = math.hypot(
            mean_u,
            mean_v,
        )

        direction[i] = float(
            meteorological_direction_deg(
                np.asarray(mean_u),
                np.asarray(mean_v),
            )
        )

        pblh[i] = np.nanmean(
            pblh_sub[:, row_mask, i]
        )

        terrain[i] = np.nanmean(
            hgt[row_mask, i]
        )

    # Fill gaps only for smoothing, preserving original NaNs afterwards.
    valid = np.isfinite(th2)

    def smooth_valid(arr):
        out = arr.copy()

        if np.count_nonzero(np.isfinite(out)) >= 2:
            x = np.arange(len(out))
            good = np.isfinite(out)

            filled = np.interp(
                x,
                x[good],
                out[good],
            )

            smoothed = gaussian_filter(
                filled,
                sigma=LONGITUDINAL_FEATURE_SMOOTH_SIGMA,
            )

            out[good] = smoothed[good]

        return out

    # Direction must be smoothed using vector components.
    direction_rad = np.radians(direction)
    cos_dir = np.cos(direction_rad)
    sin_dir = np.sin(direction_rad)

    cos_sm = smooth_valid(
        np.where(
            np.isfinite(direction),
            cos_dir,
            np.nan,
        )
    )
    sin_sm = smooth_valid(
        np.where(
            np.isfinite(direction),
            sin_dir,
            np.nan,
        )
    )

    direction_sm = (
        np.degrees(
            np.arctan2(
                sin_sm,
                cos_sm,
            )
        )
        % 360.0
    )

    return {
        "TH2": smooth_valid(th2),
        "speed": smooth_valid(speed),
        "direction": direction_sm,
        "PBLH": smooth_valid(pblh),
        "HGT": smooth_valid(terrain),
        "valid": valid,
    }


def split_by_homogeneity(
    initial_mask: np.ndarray,
    features: Dict[str, np.ndarray],
    min_length: int,
) -> List[Tuple[int, int]]:
    """
    Split each contiguous pass-region whenever an adjacent-column jump exceeds
    one of the homogeneity tolerances.
    """
    initial_segments = contiguous_segments(
        initial_mask,
        min_length=1,
    )

    final_segments = []

    for i0, i1 in initial_segments:
        current_start = i0

        for i in range(i0, i1):
            if not (
                features["valid"][i]
                and features["valid"][i + 1]
            ):
                split_here = True
            else:
                th_diff = abs(
                    features["TH2"][i + 1]
                    - features["TH2"][i]
                )
                speed_diff = abs(
                    features["speed"][i + 1]
                    - features["speed"][i]
                )
                dir_diff = float(
                    angle_difference_deg(
                        np.asarray(
                            features["direction"][i + 1]
                        ),
                        np.asarray(
                            features["direction"][i]
                        ),
                    )
                )
                pblh_diff = abs(
                    features["PBLH"][i + 1]
                    - features["PBLH"][i]
                )
                hgt_diff = abs(
                    features["HGT"][i + 1]
                    - features["HGT"][i]
                )

                split_here = (
                    th_diff > MAX_ADJACENT_TH2_DIFF_K
                    or speed_diff
                    > MAX_ADJACENT_WIND_SPEED_DIFF_MS
                    or dir_diff
                    > MAX_ADJACENT_WIND_DIR_DIFF_DEG
                    or pblh_diff
                    > MAX_ADJACENT_PBLH_DIFF_M
                    or hgt_diff
                    > MAX_ADJACENT_HGT_DIFF_M
                )

            if split_here:
                if (
                    i - current_start + 1
                    >= min_length
                ):
                    final_segments.append(
                        (current_start, i)
                    )
                current_start = i + 1

        if (
            i1 - current_start + 1
            >= min_length
        ):
            final_segments.append(
                (current_start, i1)
            )

    return final_segments


# =============================================================================
# 19. VERTICAL SCORE FOR A TIME-LONGITUDE SEGMENT
# =============================================================================

def ri_preference_score(ri: float) -> float:
    if not np.isfinite(ri):
        return 0.5

    if ri < RI_GOOD_LOW:
        return float(
            high_when_high(
                ri,
                bad=0.0,
                good=RI_GOOD_LOW,
            )
        )

    if ri <= RI_GOOD_HIGH:
        return 1.0

    return float(
        high_when_low(
            ri,
            good=RI_GOOD_HIGH,
            bad=RI_BAD_HIGH,
        )
    )


def vertical_segment_metrics(
    vertical_time_lon: Dict[str, np.ndarray],
    start: int,
    end: int,
    i0: int,
    i1: int,
) -> Dict[str, float]:
    sl = np.s_[
        start:end,
        i0:i1 + 1,
    ]

    pos_n2 = float(
        np.nanmean(
            vertical_time_lon[
                "positive_N2_fraction"
            ][sl]
        )
    )

    mean_n2 = float(
        np.nanmean(
            vertical_time_lon[
                "mean_N2"
            ][sl]
        )
    )

    inversion = float(
        np.nanmean(
            vertical_time_lon[
                "inversion_500m_K"
            ][sl]
        )
    )

    ri = float(
        np.nanmedian(
            vertical_time_lon[
                "bulk_Ri_500m"
            ][sl]
        )
    )

    turning = float(
        np.nanmedian(
            vertical_time_lon[
                "wind_turning_500m_deg"
            ][sl]
        )
    )

    tke = float(
        np.nanmean(
            vertical_time_lon[
                "mean_TKE_below_1km"
            ][sl]
        )
    )

    n2_score = float(
        high_when_high(
            pos_n2,
            bad=0.50,
            good=0.90,
        )
    )

    inversion_score = float(
        high_when_high(
            inversion,
            bad=0.0,
            good=1.5,
        )
    )

    ri_score = ri_preference_score(ri)

    turning_score = float(
        high_when_low(
            turning,
            good=10.0,
            bad=35.0,
        )
    ) if np.isfinite(turning) else 0.5

    vertical_score = (
        0.35 * n2_score
        + 0.25 * inversion_score
        + 0.25 * ri_score
        + 0.15 * turning_score
    )

    preferred_vertical = bool(
        np.isfinite(pos_n2)
        and pos_n2
        >= MIN_PREFERRED_POSITIVE_N2_FRACTION
        and np.isfinite(inversion)
        and inversion
        >= MIN_PREFERRED_INVERSION_K
    )

    return {
        "positive_N2_fraction": pos_n2,
        "mean_N2_s-2": mean_n2,
        "inversion_500m_K": inversion,
        "median_bulk_Ri_500m": ri,
        "median_wind_turning_500m_deg": turning,
        "mean_TKE_below_1km_m2s-2": tke,
        "vertical_score": vertical_score,
        "preferred_vertical_stability": preferred_vertical,
    }


# =============================================================================
# 20. S4 CANDIDATE SEARCH
# =============================================================================

def candidate_mask_2d(
    geom: Dict[str, object],
    i0: int,
    i1: int,
) -> np.ndarray:
    flat = np.asarray(
        geom["flat"],
        dtype=bool,
    )

    mask = np.zeros_like(
        flat,
        dtype=bool,
    )

    j0 = int(geom["j0"])
    j1 = int(geom["j1"])

    mask[
        j0:j1,
        i0:i1 + 1,
    ] = True

    return mask & flat


def spatial_direction_std(
    fields: Dict[str, Optional[np.ndarray]],
    start: int,
    end: int,
    mask: np.ndarray,
) -> float:
    u_mean = np.nanmean(
        np.asarray(
            fields["U10_EARTH"]
        )[start:end],
        axis=0,
    )[mask]

    v_mean = np.nanmean(
        np.asarray(
            fields["V10_EARTH"]
        )[start:end],
        axis=0,
    )[mask]

    speed = np.hypot(
        u_mean,
        v_mean,
    )

    valid = (
        np.isfinite(speed)
        & (speed > 1.0e-6)
    )

    if np.count_nonzero(valid) < 2:
        return np.nan

    mean_cos = np.mean(
        u_mean[valid]
        / speed[valid]
    )
    mean_sin = np.mean(
        v_mean[valid]
        / speed[valid]
    )

    r = math.sqrt(
        mean_cos**2 + mean_sin**2
    )
    r = min(
        max(r, 1.0e-12),
        1.0,
    )

    return math.degrees(
        math.sqrt(
            -2.0 * math.log(r)
        )
    )


def search_s4_candidates(
    fields: Dict[str, Optional[np.ndarray]],
    vertical_time_lon: Dict[str, np.ndarray],
    geom: Dict[str, object],
    times: pd.DatetimeIndex,
) -> pd.DataFrame:
    flat = np.asarray(
        geom["flat"],
        dtype=bool,
    )

    s4_x_mask = np.asarray(
        geom["s4_x_mask"],
        dtype=bool,
    )

    lat = np.asarray(geom["lat"])
    lon = np.asarray(geom["lon"])
    hgt = np.asarray(geom["hgt"])
    slope = np.asarray(geom["slope_m_per_km"])
    relief = np.asarray(geom["relief_m"])
    coast = np.asarray(geom["coast_distance_km"])

    dx_km = float(geom["dx_m"]) / 1000.0
    dy_km = float(geom["dy_m"]) / 1000.0

    j0 = int(geom["j0"])
    j1 = int(geom["j1"])

    th2_source = (
        np.asarray(fields["TH2"])
        if fields["TH2"] is not None
        else np.asarray(fields["T2"])
    )

    rows = []

    counter = 0

    for duration_h in WINDOW_HOURS_OPTIONS:
        for start in range(len(times) - 1):
            end = find_window_end(
                times,
                start,
                duration_h,
            )

            if end is None:
                continue

            counter += 1

            surface = window_surface_metrics(
                fields,
                times,
                start,
                end,
            )

            corridor_hard = surface[
                "hard"
            ][j0:j1, :]

            corridor_flat = flat[
                j0:j1,
                :,
            ]

            flat_count = np.sum(
                corridor_flat,
                axis=0,
            )

            pass_count = np.sum(
                corridor_hard
                & corridor_flat,
                axis=0,
            )

            pass_fraction = np.divide(
                pass_count,
                flat_count,
                out=np.zeros_like(
                    pass_count,
                    dtype=float,
                ),
                where=flat_count > 0,
            )

            initial_x_pass = (
                s4_x_mask
                & (
                    pass_fraction
                    >= MIN_COLUMN_PASS_FRACTION
                )
            )

            if not np.any(initial_x_pass):
                continue

            features = corridor_window_column_features(
                fields,
                geom,
                start,
                end,
            )

            segments = split_by_homogeneity(
                initial_x_pass,
                features,
                MIN_LOCAL_SEGMENT_X_CELLS,
            )

            for i0, i1 in segments:
                mask = candidate_mask_2d(
                    geom,
                    i0,
                    i1,
                )

                n_cells = int(
                    np.count_nonzero(mask)
                )

                if n_cells == 0:
                    continue

                hard_pass_fraction = float(
                    np.count_nonzero(
                        surface["hard"]
                        & mask
                    )
                    / n_cells
                )

                if (
                    hard_pass_fraction
                    < MIN_COLUMN_PASS_FRACTION
                ):
                    continue

                mean_pixel_score = float(
                    np.nanmean(
                        surface[
                            "pixel_score"
                        ][mask]
                    )
                )

                # Spatial homogeneity
                th2_window_mean = np.nanmean(
                    th2_source[start:end],
                    axis=0,
                )

                wind_speed_window_mean = np.nanmean(
                    np.hypot(
                        np.asarray(
                            fields["U10_EARTH"]
                        )[start:end],
                        np.asarray(
                            fields["V10_EARTH"]
                        )[start:end],
                    ),
                    axis=0,
                )

                pblh_window_mean = np.nanmean(
                    np.asarray(
                        fields["PBLH"]
                    )[start:end],
                    axis=0,
                )

                th2_std = float(
                    np.nanstd(
                        th2_window_mean[mask]
                    )
                )
                wind_std = float(
                    np.nanstd(
                        wind_speed_window_mean[
                            mask
                        ]
                    )
                )
                pblh_spatial_std = float(
                    np.nanstd(
                        pblh_window_mean[mask]
                    )
                )
                dir_spatial_std = float(
                    spatial_direction_std(
                        fields,
                        start,
                        end,
                        mask,
                    )
                )

                homogeneity_score = (
                    0.30
                    * math.exp(
                        -th2_std / 1.5
                    )
                    + 0.25
                    * math.exp(
                        -wind_std / 1.5
                    )
                    + 0.25
                    * (
                        math.exp(
                            -dir_spatial_std
                            / 20.0
                        )
                        if np.isfinite(
                            dir_spatial_std
                        )
                        else 0.0
                    )
                    + 0.20
                    * math.exp(
                        -pblh_spatial_std
                        / 300.0
                    )
                )

                vertical_metrics = (
                    vertical_segment_metrics(
                        vertical_time_lon,
                        start,
                        end,
                        i0,
                        i1,
                    )
                )

                length_km = (
                    i1 - i0 + 1
                ) * dx_km

                length_score = min(
                    length_km / 300.0,
                    1.0,
                )

                # PBLH maturity at candidate
                mean_pblh_p90 = float(
                    np.nanmean(
                        surface[
                            "pblh_p90"
                        ][mask]
                    )
                )
                mean_pblh_cv = float(
                    np.nanmean(
                        surface[
                            "pblh_cv"
                        ][mask]
                    )
                )

                mature_pbl_score = (
                    0.60
                    * float(
                        high_when_low(
                            mean_pblh_p90,
                            PBLH_GOOD_P90_M,
                            PBLH_BAD_P90_M,
                        )
                    )
                    + 0.40
                    * float(
                        high_when_low(
                            mean_pblh_cv,
                            PBLH_GOOD_CV,
                            PBLH_BAD_CV,
                        )
                    )
                )

                final_score = (
                    0.35 * mean_pixel_score
                    + 0.22 * homogeneity_score
                    + 0.25
                    * vertical_metrics[
                        "vertical_score"
                    ]
                    + 0.10 * mature_pbl_score
                    + 0.08 * length_score
                )

                candidate_lons = lon[mask]
                candidate_lats = lat[mask]

                preferred = bool(
                    vertical_metrics[
                        "preferred_vertical_stability"
                    ]
                    and mean_pblh_p90
                    < PBLH_TRANSITION_FLAG_M
                    and dir_spatial_std < 25.0
                )

                rows.append(
                    {
                        "window_duration_requested_h": duration_h,
                        "start_index": start,
                        "end_index_exclusive": end,
                        "start_time_utc": times[start].isoformat(),
                        "end_time_utc": times[end - 1].isoformat(),
                        "start_time_local": (
                            times[start]
                            .tz_convert(
                                DISPLAY_TIMEZONE
                            )
                            .isoformat()
                        ),
                        "end_time_local": (
                            times[end - 1]
                            .tz_convert(
                                DISPLAY_TIMEZONE
                            )
                            .isoformat()
                        ),
                        "actual_duration_h": (
                            times[end - 1]
                            - times[start]
                        ).total_seconds()
                        / 3600.0,
                        "i0": i0,
                        "i1_inclusive": i1,
                        "n_x_columns": (
                            i1 - i0 + 1
                        ),
                        "nominal_length_km": length_km,
                        "nominal_width_km": (
                            j1 - j0
                        ) * dy_km,
                        "n_flat_cells": n_cells,
                        "nominal_area_km2": (
                            n_cells
                            * dx_km
                            * dy_km
                        ),
                        "lon_min": float(
                            np.nanmin(
                                candidate_lons
                            )
                        ),
                        "lon_max": float(
                            np.nanmax(
                                candidate_lons
                            )
                        ),
                        "lat_min": float(
                            np.nanmin(
                                candidate_lats
                            )
                        ),
                        "lat_max": float(
                            np.nanmax(
                                candidate_lats
                            )
                        ),
                        "centroid_lat": float(
                            np.nanmean(
                                candidate_lats
                            )
                        ),
                        "centroid_lon": float(
                            np.nanmean(
                                candidate_lons
                            )
                        ),
                        "hard_pass_fraction": (
                            hard_pass_fraction
                        ),
                        "mean_surface_pixel_score": (
                            mean_pixel_score
                        ),
                        "homogeneity_score": (
                            homogeneity_score
                        ),
                        "mature_PBL_score": (
                            mature_pbl_score
                        ),
                        "length_score": (
                            length_score
                        ),
                        "final_score": (
                            final_score
                        ),
                        "preferred_candidate": (
                            preferred
                        ),
                        "mean_cooling_rate_K_per_h": float(
                            np.nanmean(
                                surface[
                                    "cooling_rate"
                                ][mask]
                            )
                        ),
                        "mean_HFX_Wm2": float(
                            np.nanmean(
                                surface[
                                    "mean_hfx"
                                ][mask]
                            )
                        ),
                        "mean_wind_speed_ms": float(
                            np.nanmean(
                                surface[
                                    "mean_speed"
                                ][mask]
                            )
                        ),
                        "mean_temporal_wind_direction_std_deg": float(
                            np.nanmean(
                                surface[
                                    "direction_std"
                                ][mask]
                            )
                        ),
                        "spatial_wind_direction_std_deg": (
                            dir_spatial_std
                        ),
                        "TH2_spatial_std_K": (
                            th2_std
                        ),
                        "wind_speed_spatial_std_ms": (
                            wind_std
                        ),
                        "PBLH_spatial_std_m": (
                            pblh_spatial_std
                        ),
                        "mean_PBLH_p90_m": (
                            mean_pblh_p90
                        ),
                        "mean_PBLH_CV": (
                            mean_pblh_cv
                        ),
                        "deep_PBL_transition_flag": bool(
                            mean_pblh_p90
                            >= PBLH_TRANSITION_FLAG_M
                        ),
                        "mean_slope_m_per_km": float(
                            np.nanmean(
                                slope[mask]
                            )
                        ),
                        "mean_local_relief_m": float(
                            np.nanmean(
                                relief[mask]
                            )
                        ),
                        "terrain_range_m": float(
                            np.nanmax(
                                hgt[mask]
                            )
                            - np.nanmin(
                                hgt[mask]
                            )
                        ),
                        "mean_distance_from_coast_km": float(
                            np.nanmean(
                                coast[mask]
                            )
                        ),
                        **vertical_metrics,
                    }
                )

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .sort_values(
            "final_score",
            ascending=False,
        )
        .reset_index(drop=True)
    )


# =============================================================================
# 21. DEDUPLICATION
# =============================================================================

def interval_iou(
    a0: int,
    a1: int,
    b0: int,
    b1: int,
) -> float:
    intersection = max(
        0,
        min(a1, b1)
        - max(a0, b0)
        + 1,
    )

    union = (
        a1 - a0 + 1
        + b1 - b0 + 1
        - intersection
    )

    return (
        intersection / union
        if union > 0
        else 0.0
    )


def time_overlap_fraction(
    a0: int,
    a1: int,
    b0: int,
    b1: int,
) -> float:
    intersection = max(
        0,
        min(a1, b1)
        - max(a0, b0),
    )

    shorter = min(
        a1 - a0,
        b1 - b0,
    )

    return (
        intersection / shorter
        if shorter > 0
        else 0.0
    )


def deduplicate_candidates(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    if candidates.empty:
        return candidates.copy()

    ordered = candidates.sort_values(
        "final_score",
        ascending=False,
    )

    keep = []

    for idx, row in ordered.iterrows():
        duplicate = False

        for kept_idx in keep:
            other = ordered.loc[kept_idx]

            space_iou = interval_iou(
                int(row["i0"]),
                int(row["i1_inclusive"]),
                int(other["i0"]),
                int(other["i1_inclusive"]),
            )

            time_overlap = (
                time_overlap_fraction(
                    int(row["start_index"]),
                    int(
                        row[
                            "end_index_exclusive"
                        ]
                    ),
                    int(
                        other[
                            "start_index"
                        ]
                    ),
                    int(
                        other[
                            "end_index_exclusive"
                        ]
                    ),
                )
            )

            if (
                space_iou
                >= DEDUP_SPACE_IOU
                and time_overlap
                >= DEDUP_TIME_OVERLAP_FRACTION
            ):
                duplicate = True
                break

        if not duplicate:
            keep.append(idx)

    unique = (
        ordered.loc[keep]
        .sort_values(
            [
                "preferred_candidate",
                "final_score",
            ],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )

    unique.insert(
        0,
        "rank",
        np.arange(1, len(unique) + 1),
    )

    return unique


# =============================================================================
# 22. SEGMENT-AVERAGED 48-H TIME SERIES
# =============================================================================

def regional_time_series_for_mask(
    fields: Dict[str, Optional[np.ndarray]],
    mask: np.ndarray,
    times: pd.DatetimeIndex,
) -> pd.DataFrame:
    rows = []

    u = np.asarray(fields["U10_EARTH"])
    v = np.asarray(fields["V10_EARTH"])

    for t in range(len(times)):
        mean_u = float(
            np.nanmean(
                u[t][mask]
            )
        )
        mean_v = float(
            np.nanmean(
                v[t][mask]
            )
        )

        row = {
            "time_utc": times[t].isoformat(),
            "time_local": (
                times[t]
                .tz_convert(
                    DISPLAY_TIMEZONE
                )
                .isoformat()
            ),
            "SWDOWN_Wm2": float(
                np.nanmean(
                    np.asarray(
                        fields["SWDOWN"]
                    )[t][mask]
                )
            ),
            "TSK_K": float(
                np.nanmean(
                    np.asarray(
                        fields["TSK"]
                    )[t][mask]
                )
            ),
            "T2_K": float(
                np.nanmean(
                    np.asarray(
                        fields["T2"]
                    )[t][mask]
                )
            ),
            "HFX_Wm2": float(
                np.nanmean(
                    np.asarray(
                        fields["HFX"]
                    )[t][mask]
                )
            ),
            "U10_mean_ms": mean_u,
            "V10_mean_ms": mean_v,
            "wind_speed_10m_ms": math.hypot(
                mean_u,
                mean_v,
            ),
            "wind_direction_10m_deg": float(
                meteorological_direction_deg(
                    np.asarray(mean_u),
                    np.asarray(mean_v),
                )
            ),
            "PBLH_mean_m": float(
                np.nanmean(
                    np.asarray(
                        fields["PBLH"]
                    )[t][mask]
                )
            ),
            "PBLH_std_m": float(
                np.nanstd(
                    np.asarray(
                        fields["PBLH"]
                    )[t][mask]
                )
            ),
        }

        if fields["TH2"] is not None:
            row["TH2_K"] = float(
                np.nanmean(
                    np.asarray(
                        fields["TH2"]
                    )[t][mask]
                )
            )

        if (
            fields["ACHFX_hourly"]
            is not None
        ):
            row[
                "ACHFX_tendency_Jm2h"
            ] = float(
                np.nanmean(
                    np.asarray(
                        fields[
                            "ACHFX_hourly"
                        ]
                    )[t][mask]
                )
            )

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# 23. CANDIDATE VERTICAL PROFILE EXPORT
# =============================================================================

def export_candidate_profiles(
    candidate: pd.Series,
    vertical: Dict[str, Optional[np.ndarray]],
    geom: Dict[str, object],
    times: pd.DatetimeIndex,
    output_dir: Path,
) -> None:
    start = int(candidate["start_index"])
    end = int(
        candidate["end_index_exclusive"]
    )

    i0 = int(candidate["i0"])
    i1 = int(candidate["i1_inclusive"])

    j0_global = int(geom["j0"])

    # vertical arrays already contain only S4 rows.
    theta = np.asarray(vertical["theta"])
    h = np.asarray(vertical["h_agl"])
    n2 = np.asarray(vertical["N2"])

    u = vertical["u_earth"]
    v = vertical["v_earth"]
    tke = vertical["TKE"]

    nx_common = theta.shape[-1]
    i1_theta = min(i1, nx_common - 1)

    rows = []

    for t in range(start, end):
        for k in range(theta.shape[1]):
            h_vals = h[
                t,
                k,
                :,
                i0:i1_theta + 1,
            ]
            theta_vals = theta[
                t,
                k,
                :,
                i0:i1_theta + 1,
            ]
            n2_vals = n2[
                t,
                k,
                :,
                i0:i1_theta + 1,
            ]

            row = {
                "time_utc": times[t].isoformat(),
                "time_local": (
                    times[t]
                    .tz_convert(
                        DISPLAY_TIMEZONE
                    )
                    .isoformat()
                ),
                "model_level": k,
                "z_agl_mean_m": float(
                    np.nanmean(h_vals)
                ),
                "z_agl_std_m": float(
                    np.nanstd(h_vals)
                ),
                "theta_mean_K": float(
                    np.nanmean(theta_vals)
                ),
                "theta_std_K": float(
                    np.nanstd(theta_vals)
                ),
                "N2_mean_s-2": float(
                    np.nanmean(n2_vals)
                ),
            }

            if u is not None and v is not None:
                u_arr = np.asarray(u)
                v_arr = np.asarray(v)

                ny = min(
                    theta.shape[-2],
                    u_arr.shape[-2],
                    v_arr.shape[-2],
                )
                nx = min(
                    theta.shape[-1],
                    u_arr.shape[-1],
                    v_arr.shape[-1],
                )

                if (
                    i0 < nx
                    and k < u_arr.shape[1]
                ):
                    i1_uv = min(
                        i1,
                        nx - 1,
                    )

                    ue = float(
                        np.nanmean(
                            u_arr[
                                t,
                                k,
                                :ny,
                                i0:i1_uv + 1,
                            ]
                        )
                    )
                    vn = float(
                        np.nanmean(
                            v_arr[
                                t,
                                k,
                                :ny,
                                i0:i1_uv + 1,
                            ]
                        )
                    )

                    row["U_east_mean_ms"] = ue
                    row["V_north_mean_ms"] = vn
                    row["wind_speed_mean_ms"] = (
                        math.hypot(ue, vn)
                    )
                    row[
                        "wind_direction_deg"
                    ] = float(
                        meteorological_direction_deg(
                            np.asarray(ue),
                            np.asarray(vn),
                        )
                    )

            if tke is not None:
                tke_arr = np.asarray(tke)

                if (
                    k < tke_arr.shape[1]
                    and i0
                    < tke_arr.shape[-1]
                ):
                    i1_tke = min(
                        i1,
                        tke_arr.shape[-1] - 1,
                    )
                    row[
                        "TKE_mean_m2s-2"
                    ] = float(
                        np.nanmean(
                            tke_arr[
                                t,
                                k,
                                :,
                                i0:i1_tke + 1,
                            ]
                        )
                    )

            rows.append(row)

    profile_by_time = pd.DataFrame(rows)

    profile_by_time.to_csv(
        output_dir
        / "vertical_profiles_by_time.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Window mean by model level
    numeric_cols = [
        col
        for col in profile_by_time.columns
        if col not in (
            "time_utc",
            "time_local",
        )
    ]

    window_mean = (
        profile_by_time[
            numeric_cols
        ]
        .groupby("model_level")
        .mean(numeric_only=True)
        .reset_index()
    )

    window_mean.to_csv(
        output_dir
        / "window_mean_vertical_profile.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Separate simple profile plots.
    def simple_profile(
        x_col: str,
        x_label: str,
        filename: str,
    ):
        if x_col not in window_mean.columns:
            return

        fig, ax = plt.subplots(
            figsize=(5.5, 7)
        )

        ax.plot(
            window_mean[x_col],
            window_mean["z_agl_mean_m"],
            marker="o",
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel("Height AGL (m)")
        ax.set_title(
            f"S4 candidate rank {int(candidate['rank'])}: window-mean profile"
        )
        ax.grid(True, alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            output_dir / filename,
            dpi=FIGURE_DPI,
        )
        plt.close(fig)

    simple_profile(
        "theta_mean_K",
        "Potential temperature (K)",
        "profile_theta.png",
    )
    simple_profile(
        "wind_speed_mean_ms",
        "Wind speed (m s$^{-1}$)",
        "profile_wind_speed.png",
    )
    simple_profile(
        "wind_direction_deg",
        "Meteorological wind direction (degree)",
        "profile_wind_direction.png",
    )
    simple_profile(
        "TKE_mean_m2s-2",
        "TKE (m$^2$ s$^{-2}$)",
        "profile_TKE.png",
    )


# =============================================================================
# 24. SUPERVISOR-STYLE CROSS-SECTIONS FOR TOP S4 CANDIDATES
# =============================================================================

def load_center_row_w(
    ds: xr.Dataset,
    center_j: int,
    top_layers: int,
) -> Optional[np.ndarray]:
    if "W" not in ds.variables:
        return None

    raw = np.asarray(
        ds["W"].isel(
            bottom_top_stag=slice(0, top_layers + 1),
            south_north=center_j,
        ).values,
        dtype=np.float64,
    )

    if raw.shape[1] < 2:
        return None

    return 0.5 * (
        raw[:, :-1, :]
        + raw[:, 1:, :]
    )


def plot_candidate_cross_sections(
    ds: xr.Dataset,
    candidate: pd.Series,
    vertical: Dict[str, Optional[np.ndarray]],
    geom: Dict[str, object],
    fields: Dict[str, Optional[np.ndarray]],
    times: pd.DatetimeIndex,
    output_dir: Path,
) -> None:
    center_j = int(geom["center_j"])
    center_rel_j = (
        center_j - int(geom["j0"])
    )

    i0 = int(candidate["i0"])
    i1 = int(candidate["i1_inclusive"])

    margin = 5
    x0 = max(0, i0 - margin)
    x1 = min(
        np.asarray(geom["lon"]).shape[1] - 1,
        i1 + margin,
    )

    theta = np.asarray(vertical["theta"])
    h = np.asarray(vertical["h_agl"])
    n2 = np.asarray(vertical["N2"])

    top_layers = int(
        vertical["top_layers"]
    )

    pblh = np.asarray(
        fields["PBLH"]
    )[
        :,
        center_j,
        x0:x1 + 1,
    ]

    lon = np.asarray(
        geom["lon"]
    )[
        center_j,
        x0:x1 + 1,
    ]

    w = load_center_row_w(
        ds,
        center_j,
        top_layers,
    )

    # Grid-relative U is useful for a longitude cross-section and matches
    # the supervisor-style visualization logic.
    u_grid = None

    if "U" in ds.variables:
        raw = np.asarray(
            ds["U"].isel(
                bottom_top=slice(0, top_layers),
                south_north=center_j,
            ).values,
            dtype=np.float64,
        )

        if raw.shape[-1] >= 2:
            u_grid = 0.5 * (
                raw[..., :-1]
                + raw[..., 1:]
            )

    time_indices = (
        np.arange(len(times))
        if CROSS_SECTION_ALL_TIMES
        else np.arange(
            int(candidate["start_index"]),
            int(candidate["end_index_exclusive"]),
        )
    )

    all_theta = theta[
        time_indices,
        :,
        center_rel_j,
        x0:min(
            x1 + 1,
            theta.shape[-1],
        ),
    ]

    vmin = float(
        np.nanpercentile(
            all_theta,
            2,
        )
    )
    vmax = float(
        np.nanpercentile(
            all_theta,
            98,
        )
    )

    for page_start in range(
        0,
        len(time_indices),
        PANELS_PER_PAGE,
    ):
        page_times = time_indices[
            page_start:
            page_start + PANELS_PER_PAGE
        ]

        n = len(page_times)
        cols = 3
        rows_n = math.ceil(n / cols)

        fig, axes = plt.subplots(
            rows_n,
            cols,
            figsize=(16, 3.8 * rows_n),
            constrained_layout=True,
            squeeze=False,
        )

        pcm = None

        for panel, t in enumerate(page_times):
            ax = axes.flat[panel]

            nx = min(
                x1 - x0 + 1,
                theta.shape[-1] - x0,
            )

            xlon = lon[:nx]
            x2d = np.tile(
                xlon,
                (top_layers, 1),
            )

            h_panel = h[
                t,
                :,
                center_rel_j,
                x0:x0 + nx,
            ]

            theta_panel = theta[
                t,
                :,
                center_rel_j,
                x0:x0 + nx,
            ]

            n2_panel = n2[
                t,
                :,
                center_rel_j,
                x0:x0 + nx,
            ]

            pcm = ax.pcolormesh(
                x2d,
                h_panel / 1000.0,
                theta_panel,
                shading="auto",
                vmin=vmin,
                vmax=vmax,
            )

            # N2 contours
            scaled_n2 = (
                n2_panel * 1000.0
            )

            finite_n2 = scaled_n2[
                np.isfinite(scaled_n2)
            ]

            if finite_n2.size:
                upper = min(
                    10.0,
                    max(
                        0.5,
                        float(
                            np.nanpercentile(
                                finite_n2,
                                95,
                            )
                        ),
                    ),
                )

                levels = np.arange(
                    0.5,
                    upper + 0.5,
                    0.5,
                )

                if len(levels):
                    try:
                        cs = ax.contour(
                            x2d,
                            h_panel / 1000.0,
                            scaled_n2,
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

            # PBLH line
            ax.plot(
                xlon,
                pblh[t, :nx] / 1000.0,
                linewidth=1.4,
                label="PBLH",
            )

            # Supervisor-style U + amplified W visualization.
            if (
                u_grid is not None
                and w is not None
            ):
                nx_vec = min(
                    nx,
                    u_grid.shape[-1] - x0,
                    w.shape[-1] - x0,
                )
                nz_vec = min(
                    top_layers,
                    u_grid.shape[1],
                    w.shape[1],
                    h_panel.shape[0],
                )

                if (
                    nx_vec > 0
                    and nz_vec > 0
                ):
                    skip_x = 3

                    ax.quiver(
                        x2d[
                            :nz_vec,
                            :nx_vec:skip_x,
                        ],
                        h_panel[
                            :nz_vec,
                            :nx_vec:skip_x,
                        ]
                        / 1000.0,
                        u_grid[
                            t,
                            :nz_vec,
                            x0:x0 + nx_vec:skip_x,
                        ],
                        100.0
                        * w[
                            t,
                            :nz_vec,
                            x0:x0 + nx_vec:skip_x,
                        ],
                        scale=220,
                        width=0.002,
                    )

            candidate_lon0 = float(
                candidate["lon_min"]
            )
            candidate_lon1 = float(
                candidate["lon_max"]
            )

            ax.axvspan(
                candidate_lon0,
                candidate_lon1,
                alpha=0.08,
            )

            ax.set_ylim(
                0.0,
                LOW_LEVEL_TOP_M / 1000.0,
            )

            local_time = times[t].tz_convert(
                DISPLAY_TIMEZONE
            )

            ax.set_title(
                local_time.strftime(
                    "%d %b %H:%M local"
                )
            )
            ax.legend(fontsize=7)

        for panel in range(
            n,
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
            cbar.set_label(
                r"$\theta$ (K)"
            )

        fig.suptitle(
            "S4 theta / N² / PBLH / U-W cross-section\n"
            "PBLH=line; contours=N²×1000; W vectors amplified ×100; height=AGL",
            fontsize=13,
        )

        fig.savefig(
            output_dir
            / (
                "cross_section_"
                f"page_{page_start // PANELS_PER_PAGE + 1:02d}.png"
            ),
            dpi=FIGURE_DPI,
        )

        plt.close(fig)


# =============================================================================
# 25. TOP-CANDIDATE 48-H TIME SERIES + PLOTS
# =============================================================================

def candidate_region_mask(
    candidate: pd.Series,
    geom: Dict[str, object],
) -> np.ndarray:
    return candidate_mask_2d(
        geom,
        int(candidate["i0"]),
        int(candidate["i1_inclusive"]),
    )


def plot_candidate_timeseries(
    timeseries: pd.DataFrame,
    candidate: pd.Series,
    output_dir: Path,
) -> None:
    local_time = pd.to_datetime(
        timeseries["time_local"]
    )

    start = pd.to_datetime(
        candidate["start_time_local"]
    )
    end = pd.to_datetime(
        candidate["end_time_local"]
    )

    specs = [
        (
            "PBLH_mean_m",
            "PBLH (m)",
            "01_PBLH_timeseries.png",
        ),
        (
            "HFX_Wm2",
            "HFX (W m$^{-2}$)",
            "02_HFX_timeseries.png",
        ),
        (
            "wind_speed_10m_ms",
            "10 m wind speed (m s$^{-1}$)",
            "03_wind_speed_timeseries.png",
        ),
        (
            "wind_direction_10m_deg",
            "10 m wind direction (degree)",
            "04_wind_direction_timeseries.png",
        ),
        (
            "TSK_K",
            "Skin temperature (K)",
            "05_TSK_timeseries.png",
        ),
    ]

    if (
        "ACHFX_tendency_Jm2h"
        in timeseries.columns
    ):
        specs.append(
            (
                "ACHFX_tendency_Jm2h",
                "ACHFX tendency (J m$^{-2}$ h$^{-1}$)",
                "06_ACHFX_timeseries.png",
            )
        )

    for col, ylabel, filename in specs:
        fig, ax = plt.subplots(
            figsize=(11, 4.5)
        )

        ax.plot(
            local_time,
            timeseries[col],
            marker="o",
        )

        ax.axvspan(
            start,
            end,
            alpha=0.15,
        )

        ax.set_xlabel("Local time")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"S4 candidate rank {int(candidate['rank'])}"
        )
        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%d %b\n%H:%M", tz=DISPLAY_TIMEZONE)
        )
        ax.grid(True, alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            output_dir / filename,
            dpi=FIGURE_DPI,
        )
        plt.close(fig)


# =============================================================================
# 26. MAIN
# =============================================================================

def main() -> None:
    require_files(WRF_FILES)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("S4 focused WRF stable boundary-layer screening")
    print("=" * 78)

    ds, times = open_wrf_files(
        WRF_FILES
    )

    print(f"Time steps: {len(times)}")
    print(f"UTC range : {times[0]} -> {times[-1]}")
    print(f"Dimensions: {dict(ds.sizes)}")

    # -------------------------------------------------------------------------
    # Stage 1: Reconstruct S4
    # -------------------------------------------------------------------------
    print("\n[1] Reconstruct S4 terrain corridor")

    geom = build_s4_geometry(ds)

    print(
        f"S4 target latitude: {S4_TARGET_LAT_DEG:.2f} N"
    )
    print(
        f"S4 actual centre latitude: "
        f"{float(geom['actual_center_lat']):.4f} N"
    )
    print(
        f"Grid spacing: "
        f"{float(geom['dx_m']) / 1000.0:.2f} x "
        f"{float(geom['dy_m']) / 1000.0:.2f} km"
    )
    print(
        f"S4 corridor rows: "
        f"{int(geom['j0'])}:{int(geom['j1'])}"
    )

    macro_segments = (
        s4_macro_segment_table(
            geom
        )
    )

    macro_segments.to_csv(
        OUTPUT_DIR / "S4_macro_segments.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nS4 macro flat segments:")
    if macro_segments.empty:
        print("None found with current terrain thresholds.")
        ds.close()
        return

    print(
        macro_segments[
            [
                "macro_segment_id",
                "lon_min",
                "lon_max",
                "nominal_length_km",
                "mean_hgt_m",
                "hgt_range_m",
                "mean_slope_m_per_km",
            ]
        ].to_string(index=False)
    )

    plot_s4_map(
        geom,
        macro_segments,
        OUTPUT_DIR / "S4_location_map.png",
    )

    plot_s4_terrain_profile(
        geom,
        OUTPUT_DIR / "S4_terrain_profile.png",
    )

    # -------------------------------------------------------------------------
    # Stage 2: Surface fields
    # -------------------------------------------------------------------------
    print("\n[2] Load all 48-h surface fields")

    fields = load_surface_fields(
        ds,
        times,
    )

    print(
        "10-m wind reference: "
        + str(fields["wind_reference"])
    )

    # -------------------------------------------------------------------------
    # Stage 3: Vertical S4 fields
    # -------------------------------------------------------------------------
    print("\n[3] Load S4 vertical fields and compute N2/Ri/TKE diagnostics")

    vertical = load_s4_vertical(
        ds,
        geom,
    )

    vertical_time_lon = (
        compute_vertical_time_lon_metrics(
            vertical,
            geom,
        )
    )

    # -------------------------------------------------------------------------
    # Stage 4: 48-h time-longitude diagnostics
    # -------------------------------------------------------------------------
    print("\n[4] Build S4 time-longitude diagnostics")

    time_lon_diag = build_time_lon_diagnostics(
        fields,
        vertical_time_lon,
        geom,
    )

    export_time_lon_long_table(
        time_lon_diag,
        geom,
        times,
        OUTPUT_DIR
        / "S4_time_longitude_diagnostics.csv",
    )

    hov_dir = OUTPUT_DIR / "hovmoller"
    generate_all_hovmollers(
        time_lon_diag,
        geom,
        times,
        hov_dir,
    )

    # -------------------------------------------------------------------------
    # Stage 5: Export each macro S4 segment as a 48-h region
    # -------------------------------------------------------------------------
    print("\n[5] Export 48-h time series for each macro S4 segment")

    macro_detail_dir = (
        OUTPUT_DIR
        / "macro_segment_timeseries"
    )
    macro_detail_dir.mkdir(
        exist_ok=True
    )

    for _, seg in macro_segments.iterrows():
        i0 = int(seg["i0"])
        i1 = int(seg["i1_inclusive"])

        mask = candidate_mask_2d(
            geom,
            i0,
            i1,
        )

        ts = regional_time_series_for_mask(
            fields,
            mask,
            times,
        )

        ts.to_csv(
            macro_detail_dir
            / (
                f"S4_macro_segment_"
                f"{int(seg['macro_segment_id']):02d}_"
                f"{seg['lon_min']:.1f}E_"
                f"{seg['lon_max']:.1f}E.csv"
            ),
            index=False,
            encoding="utf-8-sig",
        )

    # -------------------------------------------------------------------------
    # Stage 6: rolling multi-duration candidate search
    # -------------------------------------------------------------------------
    print("\n[6] Search 5-10 h nocturnal windows and homogeneous S4 sub-segments")

    all_candidates = search_s4_candidates(
        fields,
        vertical_time_lon,
        geom,
        times,
    )

    if all_candidates.empty:
        print(
            "No S4 candidate survived current criteria.\n"
            "Suggested first changes:\n"
            "  MAX_ADJACENT_TH2_DIFF_K -> 2.0\n"
            "  MAX_ADJACENT_PBLH_DIFF_M -> 450\n"
            "  MIN_LOCAL_SEGMENT_X_CELLS -> 3\n"
            "  MIN_COOLING_RATE_K_PER_H -> 0.02"
        )
        ds.close()
        return

    all_candidates.to_csv(
        OUTPUT_DIR
        / "S4_all_window_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Stage 7: deduplicate overlapping windows
    # -------------------------------------------------------------------------
    print("\n[7] Deduplicate overlapping space-time candidates")

    unique = deduplicate_candidates(
        all_candidates
    )

    unique.to_csv(
        OUTPUT_DIR
        / "S4_unique_ranked_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    top = unique.head(
        TOP_N_CANDIDATES
    )

    top.to_csv(
        OUTPUT_DIR
        / "S4_top_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    display_columns = [
        "rank",
        "preferred_candidate",
        "start_time_local",
        "end_time_local",
        "lon_min",
        "lon_max",
        "nominal_length_km",
        "final_score",
        "mean_cooling_rate_K_per_h",
        "mean_wind_speed_ms",
        "mean_temporal_wind_direction_std_deg",
        "mean_PBLH_p90_m",
        "positive_N2_fraction",
        "inversion_500m_K",
        "median_bulk_Ri_500m",
        "mean_TKE_below_1km_m2s-2",
    ]

    print("\nTop S4 candidates:")
    print(
        top[
            display_columns
        ]
        .head(15)
        .to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # Stage 8: top-candidate detailed export
    # -------------------------------------------------------------------------
    print("\n[8] Export detailed top-candidate products")

    detail_root = (
        OUTPUT_DIR
        / "candidate_details"
    )
    detail_root.mkdir(exist_ok=True)

    n_detail = min(
        DETAIL_TOP_N,
        len(unique),
    )

    for pos in range(n_detail):
        candidate = unique.iloc[pos]

        rank = int(candidate["rank"])

        candidate_dir = (
            detail_root
            / (
                f"rank_{rank:02d}_"
                f"{candidate['lon_min']:.1f}E_"
                f"{candidate['lon_max']:.1f}E"
            )
        )
        candidate_dir.mkdir(
            exist_ok=True
        )

        pd.DataFrame(
            [candidate]
        ).to_csv(
            candidate_dir
            / "candidate_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

        mask = candidate_region_mask(
            candidate,
            geom,
        )

        ts = regional_time_series_for_mask(
            fields,
            mask,
            times,
        )

        ts.to_csv(
            candidate_dir
            / "full_48h_region_timeseries.csv",
            index=False,
            encoding="utf-8-sig",
        )

        plot_candidate_timeseries(
            ts,
            candidate,
            candidate_dir,
        )

        export_candidate_profiles(
            candidate,
            vertical,
            geom,
            times,
            candidate_dir,
        )

        if pos < CROSS_SECTION_TOP_N:
            print(
                f"  cross-sections for rank {rank}"
            )

            plot_candidate_cross_sections(
                ds,
                candidate,
                vertical,
                geom,
                fields,
                times,
                candidate_dir,
            )

    # -------------------------------------------------------------------------
    # Stage 9: metadata
    # -------------------------------------------------------------------------
    config = {
        "S4_TARGET_LAT_DEG": S4_TARGET_LAT_DEG,
        "actual_center_lat": float(
            geom["actual_center_lat"]
        ),
        "S4_HALF_WIDTH_CELLS": S4_HALF_WIDTH_CELLS,
        "grid_dx_km": float(
            geom["dx_m"]
        )
        / 1000.0,
        "grid_dy_km": float(
            geom["dy_m"]
        )
        / 1000.0,
        "WINDOW_HOURS_OPTIONS": (
            WINDOW_HOURS_OPTIONS
        ),
        "MAX_SMOOTHED_SLOPE_M_PER_KM": (
            MAX_SMOOTHED_SLOPE_M_PER_KM
        ),
        "MAX_LOCAL_RELIEF_M": (
            MAX_LOCAL_RELIEF_M
        ),
        "wind_reference": str(
            fields["wind_reference"]
        ),
    }

    with (
        OUTPUT_DIR / "S4_config.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            config,
            f,
            ensure_ascii=False,
            indent=2,
        )

    ds.close()

    print("\n" + "=" * 78)
    print("S4 analysis completed")
    print("=" * 78)
    print(f"Output directory:\n{OUTPUT_DIR}")

    print(
        "\nStart by checking:\n"
        "  S4_location_map.png\n"
        "  S4_macro_segments.csv\n"
        "  S4_terrain_profile.png\n"
        "  hovmoller/06_PBLH.png\n"
        "  hovmoller/07_positive_N2_fraction.png\n"
        "  hovmoller/09_inversion_500m.png\n"
        "  S4_unique_ranked_candidates.csv\n"
        "  candidate_details/"
    )


if __name__ == "__main__":
    main()
