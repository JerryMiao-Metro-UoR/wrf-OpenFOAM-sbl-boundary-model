"""Diagnose a height-independent geostrophic forcing from WRF pressure.

Each selected centre defines its own horizontal reference plane at
``HGT(centre) + reference_agl_m``.  Pressure in the four neighbouring columns
is interpolated to that *same MSL height* before horizontal differentiation.
Differencing pressure at a common model level or a common AGL height would
include a spurious contribution from the hydrostatic vertical gradient.

This is an offline pressure-gradient diagnosis, not an exact reconstruction
of the terrain-coordinate discrete pressure-gradient operator inside WRF.
The reference-height result is subsequently applied at every model height.

WRF field definitions:
https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/output.html
https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/output_variables.html
"""

from __future__ import annotations

from typing import Any
import warnings

import numpy as np


EARTH_RADIUS_M = 6_370_000.0
EARTH_ROTATION_S_1 = 7.2921e-5
GRAVITY_M_S2 = 9.81
RD_J_KG_K = 287.0
RV_J_KG_K = 461.6
CP_J_KG_K = 1004.0
P0_PA = 100_000.0


def _read_field(ds: Any, name: str, time_index: int,
                dims: tuple[str, ...], js: slice, is_: slice) -> np.ndarray:
    if name not in ds.variables:
        raise ValueError(f"Pressure-gradient forcing requires WRF variable {name}.")
    field = ds[name]
    if "Time" in field.dims:
        field = field.isel(Time=time_index)
    if set(field.dims) != set(dims):
        raise ValueError(
            f"WRF {name} dimensions {field.dims} do not match required {dims}."
        )
    field = field.isel(south_north=js, west_east=is_).transpose(*dims)
    return np.asarray(field.values, dtype=np.float64)


def _interp(z: np.ndarray, values: np.ndarray, target: float,
            context: str, *, logarithmic: bool = False) -> float:
    if (z.ndim != 1 or values.shape != z.shape or z.size < 2
            or not np.all(np.isfinite(z)) or not np.all(np.isfinite(values))):
        raise ValueError(f"Invalid or non-finite vertical column: {context}.")
    if np.any(np.diff(z) <= 0.0):
        raise ValueError(f"Mass-level heights must strictly increase: {context}.")
    if target < z[0] or target > z[-1]:
        raise ValueError(
            f"Reference height {target:.3f} m MSL is outside mass-level range "
            f"[{z[0]:.3f}, {z[-1]:.3f}] m for {context}; extrapolation is disabled."
        )
    if logarithmic:
        if np.any(values <= 0.0):
            raise ValueError(f"Pressure must be positive: {context}.")
        # Log(p) is exactly linear in z for an isothermal hydrostatic column.
        # This avoids the large terrain-dependent interpolation error of p(z).
        return float(np.exp(np.interp(target, z, np.log(values))))
    return float(np.interp(target, z, values))


def _wrapped_radians(delta_degrees: float) -> float:
    return float(np.deg2rad((delta_degrees + 180.0) % 360.0 - 180.0))


def diagnose_geostrophic(ds: Any, time_index: int, sel: dict[str, Any],
                         reference_agl_m: float = 400.0,
                         segment_f: float | None = None) -> dict[str, Any]:
    """Return segment geostrophic winds and their per-cell provenance.

    ``sel`` is the dictionary returned by ``wrf_spatial_selection``.  Its land
    mask selects *centres*; pressure-gradient neighbours may be land or sea.
    All selected centres must have a one-cell halo in the supplied WRF domain.
    Missing, non-finite or vertically unbracketed data raise an error.  There
    is no fallback to an observed wind, no extrapolation and no wind clipping.

    Pressure accelerations are averaged before division by the single f used
    by the column: ax = mean(-dpdx/rho), ay = mean(-dpdy/rho), ug = ay/f,
    vg = -ax/f.  Consequently f*(v-vg) = f*v+ax and -f*(u-ug) = -f*u+ay.
    Moist density includes dry air and water vapour, but not condensate mass.
    If QVAPOR is absent, dry density is used with an explicit warning.
    """
    reference_agl_m = float(reference_agl_m)
    if not np.isfinite(reference_agl_m) or reference_agl_m <= 0.0:
        raise ValueError("reference_agl_m must be finite and positive.")

    j0, j1, i0, i1 = (int(sel[k]) for k in ("j0", "j1", "i0", "i1"))
    mask = np.asarray(sel["mask2d"])
    ny, nx = int(ds.sizes["south_north"]), int(ds.sizes["west_east"])
    if (not (0 <= j0 < j1 <= ny and 0 <= i0 < i1 <= nx)
            or mask.shape != (j1-j0, i1-i0) or mask.dtype.kind != "b"):
        raise ValueError("Invalid selection bounds or mask2d; a boolean mask is required.")
    centres = np.argwhere(mask) + np.array([j0, i0])
    if centres.size == 0:
        raise ValueError("Pressure-gradient forcing requires selected centre cells.")
    for j, i in centres:
        if j == 0 or j == ny-1 or i == 0 or i == nx-1:
            raise ValueError(
                f"Selected centre (j={j}, i={i}) lies on the WRF domain boundary; "
                "pressure-gradient forcing requires one neighbouring cell on each "
                "side. Supply WRF data with a one-cell halo."
            )

    # Read only the selected region and its required halo, at this timestamp.
    hj, hi = int(centres[:, 0].min()-1), int(centres[:, 1].min()-1)
    js = slice(hj, int(centres[:, 0].max()+2))
    is_ = slice(hi, int(centres[:, 1].max()+2))
    d2 = ("south_north", "west_east")
    dm = ("bottom_top",) + d2
    dw = ("bottom_top_stag",) + d2
    read = lambda name, dims: _read_field(ds, name, time_index, dims, js, is_)
    lat, lon, terrain = (read(name, d2) for name in ("XLAT", "XLONG", "HGT"))
    pressure = read("P", dm) + read("PB", dm)
    z_w = (read("PH", dw) + read("PHB", dw)) / GRAVITY_M_S2
    if z_w.shape[0] != pressure.shape[0] + 1:
        raise ValueError("WRF interface heights must bracket the pressure mass levels.")
    z_mass = 0.5 * (z_w[:-1] + z_w[1:])
    theta = read("T", dm) + 300.0
    if "QVAPOR" in ds.variables:
        qv = read("QVAPOR", dm)
        density_method = "moist_air_exact_virtual_temperature_no_condensate"
    else:
        qv = np.zeros_like(pressure)
        density_method = "dry_air_QVAPOR_missing"
        warnings.warn(
            "WRF QVAPOR is absent: pressure-gradient forcing uses dry-air density.",
            RuntimeWarning,
        )

    centre_lats = lat[centres[:, 0]-hj, centres[:, 1]-hi]
    if (not np.all(np.isfinite(centre_lats))
            or np.any(np.abs(centre_lats) > 90.0)):
        raise ValueError("Selected centre latitude is non-finite or out of range.")
    mean_lat = float(np.mean(centre_lats))
    f = (2.0 * EARTH_ROTATION_S_1 * np.sin(np.deg2rad(mean_lat))
         if segment_f is None else float(segment_f))
    if not np.isfinite(f) or abs(f) < 1.0e-6:
        raise ValueError("Geostrophic forcing requires finite |segment_f| >= 1e-6 s^-1.")

    cells = []
    for j_global, i_global in centres:
        j, i = int(j_global-hj), int(i_global-hi)
        context = f"centre (j={j_global}, i={i_global}), time_index={time_index}"
        target = float(terrain[j, i]) + reference_agl_m
        if not np.isfinite(target):
            raise ValueError(f"Non-finite terrain/reference height for {context}.")

        nodes = {"centre": (j, i), "east": (j, i+1), "west": (j, i-1),
                 "north": (j+1, i), "south": (j-1, i)}
        p_at = {}
        for side, (jj, ii) in nodes.items():
            if (not np.isfinite(lat[jj, ii]) or abs(lat[jj, ii]) > 90.0
                    or not np.isfinite(lon[jj, ii])):
                raise ValueError(f"Invalid coordinates at {side} node of {context}.")
            if (not np.all(np.isfinite(z_w[:, jj, ii]))
                    or np.any(np.diff(z_w[:, jj, ii]) <= 0.0)):
                raise ValueError(f"Invalid interface heights at {side} node of {context}.")
            p_at[side] = _interp(
                z_mass[:, jj, ii], pressure[:, jj, ii], target,
                f"{side} node of {context}", logarithmic=True,
            )

        # The index directions need not align with geographical east/north.
        # Two independent physical displacement vectors account for grid
        # rotation and actual map spacing without separately applying map factors.
        cos_lat = np.cos(np.deg2rad(lat[j, i]))
        jacobian = np.array([
            [EARTH_RADIUS_M * cos_lat * _wrapped_radians(lon[j, i+1]-lon[j, i-1]),
             EARTH_RADIUS_M * np.deg2rad(lat[j, i+1]-lat[j, i-1])],
            [EARTH_RADIUS_M * cos_lat * _wrapped_radians(lon[j+1, i]-lon[j-1, i]),
             EARTH_RADIUS_M * np.deg2rad(lat[j+1, i]-lat[j-1, i])],
        ])
        condition = float(np.linalg.cond(jacobian))
        if not np.isfinite(condition) or condition > 1.0e8:
            raise ValueError(f"Degenerate horizontal coordinate stencil for {context}.")
        dpdx, dpdy = np.linalg.solve(
            jacobian,
            np.array([p_at["east"]-p_at["west"],
                      p_at["north"]-p_at["south"]]),
        )
        theta_here = _interp(z_mass[:, j, i], theta[:, j, i], target,
                             f"potential temperature at {context}")
        if np.any(qv[:, j, i] < 0.0):
            raise ValueError(f"Negative water-vapour mixing ratio at {context}.")
        q_here = _interp(z_mass[:, j, i], qv[:, j, i], target,
                         f"water-vapour mixing ratio at {context}")
        temperature = theta_here * (p_at["centre"]/P0_PA)**(RD_J_KG_K/CP_J_KG_K)
        virtual_temperature = temperature * (1.0+q_here*RV_J_KG_K/RD_J_KG_K)/(1.0+q_here)
        if not np.isfinite(virtual_temperature) or virtual_temperature <= 0.0:
            raise ValueError(f"Non-positive/non-finite virtual temperature at {context}.")
        rho = p_at["centre"] / (RD_J_KG_K * virtual_temperature)
        if not np.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"Non-positive/non-finite air density at {context}.")
        ax, ay = -float(dpdx)/rho, -float(dpdy)/rho
        if not np.isfinite(ax) or not np.isfinite(ay):
            raise ValueError(f"Non-finite pressure-gradient acceleration at {context}.")
        cells.append({
            "j": int(j_global), "i": int(i_global),
            "latitude_deg": float(lat[j, i]), "longitude_deg": float(lon[j, i]),
            "reference_msl_m": target, "pressure_pa": p_at["centre"],
            "theta_k": theta_here, "temperature_k": float(temperature),
            "qvapor_kg_kg": q_here, "virtual_temperature_k": float(virtual_temperature),
            "density_kg_m3": float(rho),
            "dpdx_pa_m": float(dpdx), "dpdy_pa_m": float(dpdy),
            "pressure_acceleration_east_m_s2": ax,
            "pressure_acceleration_north_m_s2": ay,
            "ug_m_s": ay/f, "vg_m_s": -ax/f,
            "coordinate_condition_number": condition,
        })

    ax_mean = float(np.mean([c["pressure_acceleration_east_m_s2"] for c in cells]))
    ay_mean = float(np.mean([c["pressure_acceleration_north_m_s2"] for c in cells]))
    reference_heights = [c["reference_msl_m"] for c in cells]
    return {
        "ug_m_s": ay_mean/f, "vg_m_s": -ax_mean/f,
        "mean_pressure_acceleration_east_m_s2": ax_mean,
        "mean_pressure_acceleration_north_m_s2": ay_mean,
        "reference_agl_m": reference_agl_m,
        "reference_msl_min_m": float(min(reference_heights)),
        "reference_msl_max_m": float(max(reference_heights)),
        "density_method": density_method, "cell_count": len(cells),
        "segment_f_s_1": float(f), "mean_latitude_deg": mean_lat,
        "pressure_interpolation": "linear_log_pressure_in_msl_height_no_extrapolation",
        "horizontal_derivative": "centred_pairs_local_geographical_displacement_jacobian",
        "cells": cells,
    }
