"""Native WRF overlays retained from the original HX implementation.

Only the shared extraction dataclass/functions are retained. Calibration and
plotting entry points belong to the new pipeline; no legacy coefficient fallback.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import warnings
import numpy as np
import WRF_case_trimodel_v4 as real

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
        try:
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
        except Exception as exc:
            warnings.warn(f"Optional WRF diagnostic {name} unavailable: {exc}")
            continue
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

