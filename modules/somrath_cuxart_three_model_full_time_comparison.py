"""Somrath/Cuxart stable-boundary-layer k-epsilon budget diagnostics.

Purpose
-------
This is a deliberately reduced version of the earlier calibration script.
It removes interior Richardson-number stability functions and focuses on the
terms that directly control the prognostic epsilon equation:

    dk/dt = S + B + T - epsilon

    depsilon/dt = D_epsilon
                  + (epsilon/k) * (c1*S + c2*B + c3*T - c4*epsilon)

The Somrath/Cuxart GABLS1 initial conditions, grid, forcing, surface boundary
conditions and explicit-Euler timestep are kept unchanged. Only the epsilon
source coefficients are intended to be tuned.

Main outputs
------------
1. z - depsilon/dt profiles at selected times, showing both the instantaneous
   equation RHS and a finite-difference tendency from saved epsilon fields.
2. z - S/B/T/-epsilon TKE-budget profiles.
3. z - epsilon-equation contribution profiles (D_epsilon, E_S, E_B, E_T, E_D).
4. Time-height plots of depsilon/dt and the normalized imbalance.
5. Misdiagnosis checks: tendency residual, cancellation strength, numerical
   floors, and eddy-diffusivity clipping.
6. Standard Somrath/Cuxart reference outputs (u*, U, theta, fluxes, k, epsilon)
   so a better epsilon budget cannot hide damage to the full SBL solution.
7. A fixed QNSE target route (prognostic k, diagnosed epsilon, qnse_full)
   using the same initial conditions, forcing, grid and surface layer.
8. Direct k-epsilon/QNSE overlays, time-dependent error metrics and turbulent-
   layer-height comparisons for coefficient calibration.
9. A three-line comparison of QNSE, original Somrath k-epsilon and the modified
   k-epsilon solution, plus signed epsilon-difference profiles relative to QNSE.

Edit only CONFIG, COEFFICIENTS and QNSE for normal experiments.
"""
# THREE-MODEL COMPARISON EXTENSION
#   k-e      = Somrath Table 3.1 original coefficients
#   modified = calibrated coefficients in COEFFICIENTS
#   QNSE     = fixed qnse_full target
#
# Added diagnostics:
#   three_model_selected_profiles_main.png
#   three_model_selected_profiles_process.png
#   three_model_error_evolution.png
#   three_model_process_error_evolution.png
#
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import json

import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# 1. PAPER-BASED CONFIGURATION
# =============================================================================
@dataclass(frozen=True)
class PhysicalNumericalConfig:
    # GABLS1 / Cuxart et al. test case as reproduced by Somrath.
    g: float = 9.81
    theta_ref: float = 263.5
    f_cor: float = 1.39e-4
    kappa: float = 0.4

    ug: float = 8.0
    vg: float = 0.0

    domain_height_m: float = 400.0
    dz_m: float = 6.25
    dt_s: float = 0.8
    total_time_s: float = 9.0 * 3600.0
    cooling_rate_k_s: float = -0.25 / 3600.0

    z0_m: float = 0.1
    beta_m: float = 4.8
    beta_h: float = 7.8
    surface_method: str = "logarithmic"  # Somrath's common comparison choice.

    # Somrath/Cuxart initial conditions.
    initial_theta_k: float = 265.0
    inversion_base_m: float = 100.0
    inversion_gradient_k_m: float = 0.01
    initial_k_amplitude: float = 0.4
    initial_k_top_scale_m: float = 250.0
    initial_k_min: float = 1.0e-5
    initial_epsilon_blackadar_lambda_m: float = 250.0

    # Surface turbulence boundary conditions used by Somrath.
    surface_k_coefficient: float = 5.5

    # Numerical safety only; these do not replace the physical terms.
    k_floor: float = 1.0e-8
    epsilon_floor: float = 1.0e-10
    max_eddy_diffusivity_m2_s: float = 24.0

    # Diagnostic storage and plotting.
    save_interval_s: float = 60.0
    profile_times_h: tuple[float, ...] = (1.0, 3.0, 6.0, 9.0)
    diagnostic_height_max_m: float = 250.0
    output_directory: str = "somrath_cuxart_epsilon_qnse_comparison"
    show_figures: bool = False


@dataclass(frozen=True)
class EpsilonCoefficients:
    """Coefficients in the signed linear S/B/T epsilon equation.

    Defaults are the central values in Somrath Table 3.1:
        c1=1.4, c2=0.2, c3=1.3, c4=1.8,
        ck=1.0, c_epsilon=0.5, cm=ch=(5.5)^-2.

    For direct tuning, change c1/c2/c3/c4 one at a time first. Keeping B and T
    signed is important: no max(B,0) or max(T,0) is applied in this experiment.
    """

    case_name: str = "somrath_table31"
    cm: float = 5.5 ** -2
    ch: float = 5.5 ** -2
    ck: float = 1.0
    c_epsilon_transport: float = 0.5
    c1_shear: float = 1.4
    c2_buoyancy: float = 0.2
    c3_tke_transport: float = 1.3
    c4_destruction: float = 1.8


@dataclass(frozen=True)
class QNSEParameters:
    """Fixed WRF-QNSE target used in the original calibration script."""

    c0: float = 0.55
    cn: float = 0.75
    blckdr: float = 0.0063
    kk_over_km: float = 1.0
    surface_k_coefficient: float = 5.5

    # WRF-QNSE rational-fit stability-function coefficients.
    am1: float = 8.0
    am2: float = 2.3
    am3: float = 35.0
    ah1: float = 1.4
    ah2: float = -0.01
    ah3: float = 1.29
    ah4: float = 2.44
    ah5: float = 19.8

    stability_scheme: str = "qnse_full"
    comparison_k_fraction: float = 0.01


CONFIG = PhysicalNumericalConfig()

# Original Somrath Table 3.1 k-epsilon coefficients.
# This case is kept fixed and is used only as an untuned reference.
ORIGINAL_COEFFICIENTS = EpsilonCoefficients(
    case_name="original_somrath_table31",
    c1_shear=1.40,
    c2_buoyancy=0.20,
    c3_tke_transport=1.30,
    c4_destruction=1.80,
    c_epsilon_transport=0.50,
)

# Modified/calibrated k-epsilon coefficients.  The existing variable name
# COEFFICIENTS is retained so the rest of the code continues to treat `out`
# as the modified k-epsilon solution.
COEFFICIENTS = EpsilonCoefficients(
    case_name="best_compromise_c1_1p61_c2_0p40_c3_0p90_c4_1p80_ceps_0p90",
    c1_shear=1.61,
    c2_buoyancy=0.40,
    c3_tke_transport=0.90,
    c4_destruction=1.80,
    c_epsilon_transport=0.90,
)
QNSE = QNSEParameters()


# =============================================================================
# 2. GRID, INITIAL CONDITIONS AND SURFACE LAYER
# =============================================================================
@dataclass(frozen=True)
class Grid:
    m: int
    z_primary: np.ndarray
    z_secondary: np.ndarray


def build_grid(config: PhysicalNumericalConfig) -> Grid:
    m_float = config.domain_height_m / config.dz_m
    m = int(round(m_float))
    if not np.isclose(m_float, m, rtol=0.0, atol=1.0e-12):
        raise ValueError("domain_height_m must be an integer multiple of dz_m.")

    z_primary = np.empty(m)
    z_primary[0] = config.z0_m
    z_primary[1:] = (np.arange(1, m) + 0.5) * config.dz_m
    z_secondary = np.arange(1, m + 1) * config.dz_m
    return Grid(m=m, z_primary=z_primary, z_secondary=z_secondary)


def blackadar_length(
    z: np.ndarray,
    lambda_m: float,
    config: PhysicalNumericalConfig,
) -> np.ndarray:
    return 1.0 / (1.0 / (config.kappa * z) + 1.0 / lambda_m)


def initial_conditions(
    config: PhysicalNumericalConfig,
    grid: Grid,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Paper-prescribed u, v, theta, k and Somrath-estimated epsilon."""
    u = np.zeros(grid.m)
    v = np.zeros(grid.m)
    theta = np.full(grid.m, config.initial_theta_k)

    u[0] = 0.0
    u[1:] = config.ug
    v[:] = 0.0

    upper = grid.z_primary >= config.inversion_base_m
    theta[upper] = (
        config.initial_theta_k
        + config.inversion_gradient_k_m
        * (grid.z_primary[upper] - config.inversion_base_m)
    )
    theta_surface_initial = float(theta[0])

    k = np.maximum(
        config.initial_k_amplitude
        * (1.0 - grid.z_secondary / config.initial_k_top_scale_m) ** 3,
        config.initial_k_min,
    )
    l_epsilon = blackadar_length(
        grid.z_secondary,
        config.initial_epsilon_blackadar_lambda_m,
        config,
    )
    epsilon = np.maximum(
        k**1.5 / np.maximum(l_epsilon, 1.0e-12),
        config.epsilon_floor,
    )
    return u, v, theta, k, epsilon, theta_surface_initial


def apply_mean_boundary_conditions(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    theta_surface_initial: float,
    time_s: float,
    config: PhysicalNumericalConfig,
) -> None:
    u[0] = 0.0
    v[0] = 0.0
    theta[0] = theta_surface_initial + config.cooling_rate_k_s * time_s


def split_momentum_flux(
    u_ref: float,
    v_ref: float,
    ustar: float,
) -> tuple[float, float]:
    speed = float(np.hypot(u_ref, v_ref))
    if speed < 1.0e-12:
        return 0.0, 0.0
    tau = ustar**2
    return -tau * u_ref / speed, -tau * v_ref / speed


def surface_flux_logarithmic(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    ustar_prev: float | None,
    theta_star_prev: float | None,
    config: PhysicalNumericalConfig,
) -> tuple[float, float, float, float, float, float]:
    z_ref = 1.5 * config.dz_m
    speed_ref = float(np.hypot(u[1], v[1]))

    if ustar_prev is None or theta_star_prev is None:
        inv_l_prev = 0.0
    else:
        inv_l_prev = (
            config.kappa
            * config.g
            * theta_star_prev
            / (config.theta_ref * max(ustar_prev**2, 1.0e-12))
        )

    denom_m = (
        np.log(z_ref / config.z0_m)
        + config.beta_m * (z_ref - config.z0_m) * inv_l_prev
    )
    denom_h = (
        np.log(z_ref / config.z0_m)
        + config.beta_h * (z_ref - config.z0_m) * inv_l_prev
    )
    denom_m = max(float(denom_m), 1.0e-12)
    denom_h = max(float(denom_h), 1.0e-12)

    ustar = config.kappa * speed_ref / denom_m
    theta_star = config.kappa * (theta[1] - theta[0]) / denom_h
    uw, vw = split_momentum_flux(u[1], v[1], ustar)
    wtheta = -ustar * theta_star
    inv_l = (
        config.kappa
        * config.g
        * theta_star
        / (config.theta_ref * max(ustar**2, 1.0e-12))
    )
    return uw, vw, wtheta, ustar, theta_star, inv_l


def surface_flux_differential(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    config: PhysicalNumericalConfig,
) -> tuple[float, float, float, float, float, float]:
    z_ref = 1.5 * config.dz_m
    z_mid = 0.5 * (z_ref + config.z0_m)
    dz_surface = z_ref - config.z0_m

    speed_ref = float(np.hypot(u[1], v[1]))
    du_dz = speed_ref / dz_surface
    dtheta_dz = (theta[1] - theta[0]) / dz_surface

    a_coeff = (
        (config.beta_h - config.beta_m) * config.g / config.theta_ref
    )
    discriminant = du_dz**2 + 4.0 * a_coeff * dtheta_dz
    r_value = (
        -du_dz + np.sqrt(max(discriminant, 0.0))
    ) / (2.0 * a_coeff)

    ustar = max(
        float(
            config.kappa
            * z_mid
            * (
                du_dz
                - config.beta_m
                * (config.g / config.theta_ref)
                * r_value
            )
        ),
        0.0,
    )
    theta_star = float(r_value * ustar)
    uw, vw = split_momentum_flux(u[1], v[1], ustar)
    wtheta = -ustar * theta_star
    inv_l = (
        config.kappa
        * config.g
        * theta_star
        / (config.theta_ref * max(ustar**2, 1.0e-12))
    )
    return uw, vw, wtheta, ustar, theta_star, inv_l


def surface_flux(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    ustar_prev: float | None,
    theta_star_prev: float | None,
    config: PhysicalNumericalConfig,
) -> tuple[float, float, float, float, float, float]:
    if config.surface_method == "logarithmic":
        return surface_flux_logarithmic(
            u, v, theta, ustar_prev, theta_star_prev, config
        )
    if config.surface_method == "differential":
        return surface_flux_differential(u, v, theta, config)
    raise ValueError("surface_method must be 'logarithmic' or 'differential'.")


# =============================================================================
# 3. k-epsilon CLOSURE AND BUDGET TERMS
# =============================================================================
def apply_turbulence_boundary_conditions(
    k: np.ndarray,
    epsilon: np.ndarray,
    ustar: float,
    inv_l: float,
    config: PhysicalNumericalConfig,
    grid: Grid,
) -> None:
    # Somrath Eq. 4.42.
    k[0] = max(config.surface_k_coefficient * ustar**2, config.k_floor)

    # Somrath Eq. 4.43 at z=dz.
    z_surface_layer = grid.z_secondary[0]
    stable_inv_l = max(inv_l, 0.0)
    phi_m = 1.0 + config.beta_m * z_surface_layer * stable_inv_l
    epsilon_surface = ustar**3 * (
        phi_m / (config.kappa * z_surface_layer)
        - stable_inv_l / config.kappa
    )
    epsilon[0] = max(float(epsilon_surface), config.epsilon_floor)

    # State zero-gradient at the top; turbulent transport itself is set to zero.
    k[-1] = max(k[-2], config.k_floor)
    epsilon[-1] = max(epsilon[-2], config.epsilon_floor)


def mean_gradients(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    config: PhysicalNumericalConfig,
    grid: Grid,
) -> dict[str, np.ndarray]:
    du_dz = np.zeros(grid.m)
    dv_dz = np.zeros(grid.m)
    dtheta_dz = np.zeros(grid.m)
    shear2 = np.zeros(grid.m)
    n2 = np.zeros(grid.m)
    ri = np.zeros(grid.m)

    du = (u[2:] - u[1:-1]) / config.dz_m
    dv = (v[2:] - v[1:-1]) / config.dz_m
    dtheta = (theta[2:] - theta[1:-1]) / config.dz_m
    shear2_i = du**2 + dv**2
    n2_i = (config.g / config.theta_ref) * dtheta

    du_dz[1:-1] = du
    dv_dz[1:-1] = dv
    dtheta_dz[1:-1] = dtheta
    shear2[1:-1] = shear2_i
    n2[1:-1] = np.maximum(n2_i, 0.0)
    ri[1:-1] = n2_i / np.maximum(shear2_i, 1.0e-12)
    return {
        "du_dz": du_dz,
        "dv_dz": dv_dz,
        "dtheta_dz": dtheta_dz,
        "shear2": shear2,
        "N2": n2,
        "Ri": ri,
    }


def diffusivities(
    k: np.ndarray,
    epsilon: np.ndarray,
    config: PhysicalNumericalConfig,
    coefficients: EpsilonCoefficients,
) -> dict[str, np.ndarray]:
    """No interior Ri stability function: Km and Kh are pure k^2/epsilon."""
    k_safe = np.maximum(k, config.k_floor)
    epsilon_safe = np.maximum(epsilon, config.epsilon_floor)
    base = k_safe**2 / epsilon_safe
    cap = config.max_eddy_diffusivity_m2_s

    km_raw = coefficients.cm * base
    kh_raw = coefficients.ch * base
    kk_raw = coefficients.ck * km_raw
    kepsilon_raw = coefficients.c_epsilon_transport * km_raw

    return {
        "Km_raw": km_raw,
        "Kh_raw": kh_raw,
        "Kk_raw": kk_raw,
        "Kepsilon_raw": kepsilon_raw,
        "Km": np.clip(km_raw, 0.0, cap),
        "Kh": np.clip(kh_raw, 0.0, cap),
        "Kk": np.clip(kk_raw, 0.0, cap),
        "Kepsilon": np.clip(kepsilon_raw, 0.0, cap),
    }


def compute_fluxes(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    k: np.ndarray,
    epsilon: np.ndarray,
    ustar_prev: float | None,
    theta_star_prev: float | None,
    config: PhysicalNumericalConfig,
    coefficients: EpsilonCoefficients,
    grid: Grid,
) -> dict[str, Any]:
    uw0, vw0, wtheta0, ustar, theta_star, inv_l = surface_flux(
        u, v, theta, ustar_prev, theta_star_prev, config
    )
    apply_turbulence_boundary_conditions(
        k, epsilon, ustar, inv_l, config, grid
    )

    grad = mean_gradients(u, v, theta, config, grid)
    diff = diffusivities(k, epsilon, config, coefficients)

    uw = np.zeros(grid.m)
    vw = np.zeros(grid.m)
    wtheta = np.zeros(grid.m)
    uw[1:-1] = -diff["Km"][1:-1] * grad["du_dz"][1:-1]
    vw[1:-1] = -diff["Km"][1:-1] * grad["dv_dz"][1:-1]
    wtheta[1:-1] = -diff["Kh"][1:-1] * grad["dtheta_dz"][1:-1]
    uw[0], vw[0], wtheta[0] = uw0, vw0, wtheta0
    uw[-1] = vw[-1] = wtheta[-1] = 0.0

    # k and epsilon fluxes on primary-grid interfaces.
    wk = np.zeros(grid.m)
    wepsilon = np.zeros(grid.m)
    kk_interface = 0.5 * (diff["Kk"][:-1] + diff["Kk"][1:])
    kepsilon_interface = 0.5 * (
        diff["Kepsilon"][:-1] + diff["Kepsilon"][1:]
    )
    wk[1:] = -kk_interface * (k[1:] - k[:-1]) / config.dz_m
    wepsilon[1:] = (
        -kepsilon_interface
        * (epsilon[1:] - epsilon[:-1])
        / config.dz_m
    )
    wk[-1] = 0.0
    wepsilon[-1] = 0.0

    return {
        **grad,
        **diff,
        "uw": uw,
        "vw": vw,
        "wtheta": wtheta,
        "wk": wk,
        "wepsilon": wepsilon,
        "ustar": ustar,
        "theta_star": theta_star,
        "inv_L": inv_l,
    }


def tendency_terms(
    fluxes: dict[str, Any],
    k: np.ndarray,
    epsilon: np.ndarray,
    config: PhysicalNumericalConfig,
    coefficients: EpsilonCoefficients,
    grid: Grid,
) -> dict[str, np.ndarray]:
    """Return all TKE- and epsilon-equation terms on the secondary grid."""
    s = np.zeros(grid.m)
    b = np.zeros(grid.m)
    t = np.zeros(grid.m)
    d_epsilon = np.zeros(grid.m)

    uw = np.asarray(fluxes["uw"])
    vw = np.asarray(fluxes["vw"])
    wtheta = np.asarray(fluxes["wtheta"])
    wk = np.asarray(fluxes["wk"])
    wepsilon = np.asarray(fluxes["wepsilon"])
    du_dz = np.asarray(fluxes["du_dz"])
    dv_dz = np.asarray(fluxes["dv_dz"])

    s[1:-1] = (
        -uw[1:-1] * du_dz[1:-1]
        - vw[1:-1] * dv_dz[1:-1]
    )
    b[1:-1] = (config.g / config.theta_ref) * wtheta[1:-1]
    t[1:-1] = -(wk[2:] - wk[1:-1]) / config.dz_m
    d_epsilon[1:-1] = -(
        wepsilon[2:] - wepsilon[1:-1]
    ) / config.dz_m

    k_safe = np.maximum(k, config.k_floor)
    epsilon_safe = np.maximum(epsilon, config.epsilon_floor)
    eps_over_k = epsilon_safe / k_safe

    epsilon_shear = eps_over_k * coefficients.c1_shear * s
    epsilon_buoyancy = eps_over_k * coefficients.c2_buoyancy * b
    epsilon_tke_transport = (
        eps_over_k * coefficients.c3_tke_transport * t
    )
    epsilon_destruction = (
        -eps_over_k * coefficients.c4_destruction * epsilon_safe
    )
    depsilon_dt = (
        d_epsilon
        + epsilon_shear
        + epsilon_buoyancy
        + epsilon_tke_transport
        + epsilon_destruction
    )
    dk_dt = s + b + t - epsilon

    epsilon_sum_abs = (
        np.abs(d_epsilon)
        + np.abs(epsilon_shear)
        + np.abs(epsilon_buoyancy)
        + np.abs(epsilon_tke_transport)
        + np.abs(epsilon_destruction)
    )
    epsilon_normalized_imbalance = np.divide(
        np.abs(depsilon_dt),
        epsilon_sum_abs,
        out=np.zeros_like(depsilon_dt),
        where=epsilon_sum_abs > 1.0e-30,
    )

    tke_sum_abs = np.abs(s) + np.abs(b) + np.abs(t) + np.abs(epsilon)
    tke_normalized_imbalance = np.divide(
        np.abs(dk_dt),
        tke_sum_abs,
        out=np.zeros_like(dk_dt),
        where=tke_sum_abs > 1.0e-30,
    )

    return {
        "S": s,
        "B": b,
        "T": t,
        "minus_epsilon": -epsilon.copy(),
        "dk_dt": dk_dt,
        "D_epsilon": d_epsilon,
        "E_S": epsilon_shear,
        "E_B": epsilon_buoyancy,
        "E_T": epsilon_tke_transport,
        "E_D": epsilon_destruction,
        "depsilon_dt_rhs": depsilon_dt,
        "epsilon_sum_abs": epsilon_sum_abs,
        "epsilon_normalized_imbalance": epsilon_normalized_imbalance,
        "tke_sum_abs": tke_sum_abs,
        "tke_normalized_imbalance": tke_normalized_imbalance,
    }



# =============================================================================
# 4. FIXED QNSE TARGET: PROGNOSTIC k, DIAGNOSED epsilon
# =============================================================================
def qnse_raw_stability_functions(
    ri: np.ndarray,
    qnse: QNSEParameters,
) -> tuple[np.ndarray, np.ndarray]:
    r = np.maximum(np.asarray(ri, dtype=float), 0.0)
    r2 = r * r
    fm = (1.0 + qnse.am1 * r2) / (
        1.0 + qnse.am2 * r + qnse.am3 * r2
    )
    fh = (
        qnse.ah1 + qnse.ah2 * r + qnse.ah3 * r2
    ) / (
        1.0 + qnse.ah4 * r + qnse.ah5 * r2
    )
    return fm, fh


def qnse_stability_functions(
    ri: np.ndarray,
    qnse: QNSEParameters,
) -> tuple[np.ndarray, np.ndarray]:
    fm, fh = qnse_raw_stability_functions(ri, qnse)
    if qnse.stability_scheme == "qnse_full":
        return fm, fh
    if qnse.stability_scheme == "qnse_normalized":
        return fm, fh / qnse.ah1
    raise ValueError(
        "QNSE stability_scheme must be 'qnse_full' or 'qnse_normalized'."
    )


def apply_qnse_boundary_conditions(
    k: np.ndarray,
    ustar: float,
    config: PhysicalNumericalConfig,
    qnse: QNSEParameters,
) -> None:
    k[0] = max(qnse.surface_k_coefficient * ustar**2, config.k_floor)
    k[-1] = max(k[-2], config.k_floor)


def qnse_mixing_length(
    k: np.ndarray,
    n2: np.ndarray,
    ustar: float,
    config: PhysicalNumericalConfig,
    qnse: QNSEParameters,
    grid: Grid,
) -> np.ndarray:
    k_safe = np.maximum(k, config.k_floor)
    buoyancy_frequency = np.sqrt(np.maximum(n2, 0.0))
    lambda_qnse = (
        qnse.blckdr
        * max(ustar, 1.0e-6)
        / max(abs(config.f_cor), 1.0e-12)
    )
    inverse_length = (
        1.0 / (config.kappa * grid.z_secondary)
        + 1.0 / max(lambda_qnse, 1.0e-6)
        + buoyancy_frequency / (qnse.cn * np.sqrt(k_safe))
    )
    return np.maximum(1.0 / inverse_length, 1.0e-6)


def qnse_diffusivities(
    k: np.ndarray,
    ri: np.ndarray,
    n2: np.ndarray,
    ustar: float,
    config: PhysicalNumericalConfig,
    qnse: QNSEParameters,
    grid: Grid,
) -> dict[str, np.ndarray]:
    k_safe = np.maximum(k, config.k_floor)
    length = qnse_mixing_length(k_safe, n2, ustar, config, qnse, grid)
    fm, fh = qnse_stability_functions(ri, qnse)
    neutral_scale = qnse.c0 * length * np.sqrt(k_safe)
    cap = config.max_eddy_diffusivity_m2_s

    km_raw = neutral_scale * fm
    kh_raw = neutral_scale * fh
    kk_raw = qnse.kk_over_km * km_raw
    epsilon = np.maximum(
        qnse.c0**3 * k_safe**1.5 / length,
        config.epsilon_floor,
    )
    return {
        "length": length,
        "Fm": fm,
        "Fh": fh,
        "Km_raw": km_raw,
        "Kh_raw": kh_raw,
        "Kk_raw": kk_raw,
        "Km": np.clip(km_raw, 0.0, cap),
        "Kh": np.clip(kh_raw, 0.0, cap),
        "Kk": np.clip(kk_raw, 0.0, cap),
        "epsilon": epsilon,
    }


def compute_fluxes_qnse(
    u: np.ndarray,
    v: np.ndarray,
    theta: np.ndarray,
    k: np.ndarray,
    ustar_prev: float | None,
    theta_star_prev: float | None,
    config: PhysicalNumericalConfig,
    qnse: QNSEParameters,
    grid: Grid,
) -> dict[str, Any]:
    uw0, vw0, wtheta0, ustar, theta_star, inv_l = surface_flux(
        u, v, theta, ustar_prev, theta_star_prev, config
    )
    apply_qnse_boundary_conditions(k, ustar, config, qnse)
    grad = mean_gradients(u, v, theta, config, grid)
    diff = qnse_diffusivities(
        k, grad["Ri"], grad["N2"], ustar, config, qnse, grid
    )

    uw = np.zeros(grid.m)
    vw = np.zeros(grid.m)
    wtheta = np.zeros(grid.m)
    uw[1:-1] = -diff["Km"][1:-1] * grad["du_dz"][1:-1]
    vw[1:-1] = -diff["Km"][1:-1] * grad["dv_dz"][1:-1]
    wtheta[1:-1] = -diff["Kh"][1:-1] * grad["dtheta_dz"][1:-1]
    uw[0], vw[0], wtheta[0] = uw0, vw0, wtheta0
    uw[-1] = vw[-1] = wtheta[-1] = 0.0

    wk = np.zeros(grid.m)
    kk_interface = 0.5 * (diff["Kk"][:-1] + diff["Kk"][1:])
    wk[1:] = -kk_interface * (k[1:] - k[:-1]) / config.dz_m
    wk[-1] = 0.0

    return {
        **grad,
        **diff,
        "uw": uw,
        "vw": vw,
        "wtheta": wtheta,
        "wk": wk,
        "ustar": ustar,
        "theta_star": theta_star,
        "inv_L": inv_l,
    }


def qnse_tke_terms(
    fluxes: dict[str, Any],
    epsilon: np.ndarray,
    config: PhysicalNumericalConfig,
    grid: Grid,
) -> dict[str, np.ndarray]:
    s = np.zeros(grid.m)
    b = np.zeros(grid.m)
    t = np.zeros(grid.m)
    uw = np.asarray(fluxes["uw"])
    vw = np.asarray(fluxes["vw"])
    wtheta = np.asarray(fluxes["wtheta"])
    wk = np.asarray(fluxes["wk"])
    du_dz = np.asarray(fluxes["du_dz"])
    dv_dz = np.asarray(fluxes["dv_dz"])

    s[1:-1] = -uw[1:-1] * du_dz[1:-1] - vw[1:-1] * dv_dz[1:-1]
    b[1:-1] = (config.g / config.theta_ref) * wtheta[1:-1]
    t[1:-1] = -(wk[2:] - wk[1:-1]) / config.dz_m
    return {"S": s, "B": b, "T": t, "dk_dt": s + b + t - epsilon}


def run_qnse_target(
    config: PhysicalNumericalConfig,
    qnse: QNSEParameters,
) -> dict[str, Any]:
    """Run the fixed QNSE target on exactly the same grid and forcing."""
    grid = build_grid(config)
    u, v, theta, k, _epsilon_initial, theta_surface_initial = initial_conditions(
        config, grid
    )
    n_steps = int(round(config.total_time_s / config.dt_s))
    save_every = max(1, int(round(config.save_interval_s / config.dt_s)))

    array_keys = (
        "u", "v", "theta", "k", "epsilon", "Km", "Kh", "Kk",
        "length", "Fm", "Fh", "Ri", "N2", "uw", "vw", "wtheta",
        "wk", "S", "B", "T", "dk_dt",
    )
    store: dict[str, list[np.ndarray]] = {key: [] for key in array_keys}
    time_store_s: list[float] = []
    ustar_store: list[float] = []
    theta_star_store: list[float] = []
    inv_l_store: list[float] = []

    ustar_prev: float | None = None
    theta_star_prev: float | None = None

    for n in range(n_steps + 1):
        time_s = n * config.dt_s
        apply_mean_boundary_conditions(
            u, v, theta, theta_surface_initial, time_s, config
        )
        fluxes = compute_fluxes_qnse(
            u, v, theta, k, ustar_prev, theta_star_prev, config, qnse, grid
        )
        epsilon = np.asarray(fluxes["epsilon"])
        terms = qnse_tke_terms(fluxes, epsilon, config, grid)

        if n % save_every == 0 or n == n_steps:
            time_store_s.append(time_s)
            ustar_store.append(float(fluxes["ustar"]))
            theta_star_store.append(float(fluxes["theta_star"]))
            inv_l_store.append(float(fluxes["inv_L"]))
            for key, value in (
                ("u", u), ("v", v), ("theta", theta), ("k", k),
                ("epsilon", epsilon),
            ):
                store[key].append(np.asarray(value).copy())
            for key in (
                "Km", "Kh", "Kk", "length", "Fm", "Fh", "Ri", "N2",
                "uw", "vw", "wtheta", "wk",
            ):
                store[key].append(np.asarray(fluxes[key]).copy())
            for key in ("S", "B", "T", "dk_dt"):
                store[key].append(np.asarray(terms[key]).copy())

        if n == n_steps:
            break

        uw = np.asarray(fluxes["uw"])
        vw = np.asarray(fluxes["vw"])
        wtheta = np.asarray(fluxes["wtheta"])
        du_dt = np.zeros(grid.m)
        dv_dt = np.zeros(grid.m)
        dtheta_dt = np.zeros(grid.m)
        du_dt[1:] = (
            config.f_cor * (v[1:] - config.vg)
            - (uw[1:] - uw[:-1]) / config.dz_m
        )
        dv_dt[1:] = (
            -config.f_cor * (u[1:] - config.ug)
            - (vw[1:] - vw[:-1]) / config.dz_m
        )
        dtheta_dt[1:] = -(wtheta[1:] - wtheta[:-1]) / config.dz_m

        u[1:] += config.dt_s * du_dt[1:]
        v[1:] += config.dt_s * dv_dt[1:]
        theta[1:] += config.dt_s * dtheta_dt[1:]
        k[1:-1] = np.maximum(
            k[1:-1] + config.dt_s * terms["dk_dt"][1:-1],
            config.k_floor,
        )
        k[-1] = max(k[-2], config.k_floor)
        ustar_prev = float(fluxes["ustar"])
        theta_star_prev = float(fluxes["theta_star"])

    time_s_array = np.asarray(time_store_s)
    output: dict[str, Any] = {
        "route": "qnse_target",
        "stability_scheme": qnse.stability_scheme,
        "parameters": asdict(qnse),
        "z_primary": grid.z_primary.copy(),
        "z_secondary": grid.z_secondary.copy(),
        "time_s": time_s_array,
        "time_h": time_s_array / 3600.0,
        "ustar": np.asarray(ustar_store),
        "theta_star": np.asarray(theta_star_store),
        "inv_L": np.asarray(inv_l_store),
    }
    for key in array_keys:
        output[key] = np.stack(store[key], axis=0)
    output["U"] = np.hypot(output["u"], output["v"])
    output["momentum_flux"] = np.hypot(output["uw"], output["vw"])
    return output


# =============================================================================
# 5. TIME INTEGRATION AND DIAGNOSTIC STORAGE
# =============================================================================
def validate_configuration(
    config: PhysicalNumericalConfig,
    coefficients: EpsilonCoefficients,
) -> None:
    if config.dt_s <= 0.0 or config.dz_m <= 0.0:
        raise ValueError("dt_s and dz_m must be positive.")
    if config.save_interval_s < config.dt_s:
        raise ValueError("save_interval_s must be at least one timestep.")
    if coefficients.cm <= 0.0 or coefficients.ch <= 0.0:
        raise ValueError("cm and ch must be positive.")
    if coefficients.ck < 0.0 or coefficients.c_epsilon_transport < 0.0:
        raise ValueError("Transport coefficients cannot be negative.")

    diffusion_number = (
        config.max_eddy_diffusivity_m2_s
        * config.dt_s
        / config.dz_m**2
    )
    if diffusion_number > 0.5 + 1.0e-12:
        recommended_dt = (
            0.5 * config.dz_m**2 / config.max_eddy_diffusivity_m2_s
        )
        raise ValueError(
            "Explicit diffusion stability limit exceeded: "
            f"Kmax*dt/dz^2={diffusion_number:.4f} > 0.5. "
            f"Use dt_s <= {recommended_dt:.6f} s."
        )


def finite_difference_time_derivative(
    values: np.ndarray,
    time_s: np.ndarray,
) -> np.ndarray:
    """Second-order central differences internally, one-sided at endpoints."""
    if values.ndim != 2:
        raise ValueError("values must have shape (time, height).")
    if time_s.ndim != 1 or time_s.size != values.shape[0]:
        raise ValueError("time_s must match the first dimension of values.")
    if time_s.size < 2:
        raise ValueError("At least two saved times are required.")
    return np.gradient(values, time_s, axis=0, edge_order=2)


def _stack(store: dict[str, list[np.ndarray]], key: str) -> np.ndarray:
    return np.stack(store[key], axis=0)


def run_simulation(
    config: PhysicalNumericalConfig,
    coefficients: EpsilonCoefficients,
) -> dict[str, Any]:
    validate_configuration(config, coefficients)
    grid = build_grid(config)
    u, v, theta, k, epsilon, theta_surface_initial = initial_conditions(
        config, grid
    )

    n_steps = int(round(config.total_time_s / config.dt_s))
    save_every = max(1, int(round(config.save_interval_s / config.dt_s)))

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
    store: dict[str, list[np.ndarray]] = {key: [] for key in array_keys}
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
        apply_mean_boundary_conditions(
            u, v, theta, theta_surface_initial, time_s, config
        )
        fluxes = compute_fluxes(
            u,
            v,
            theta,
            k,
            epsilon,
            ustar_prev,
            theta_star_prev,
            config,
            coefficients,
            grid,
        )
        terms = tendency_terms(
            fluxes, k, epsilon, config, coefficients, grid
        )

        if n % save_every == 0 or n == n_steps:
            time_store_s.append(time_s)
            ustar_store.append(float(fluxes["ustar"]))
            theta_star_store.append(float(fluxes["theta_star"]))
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
                store[key].append(np.asarray(fluxes[key]).copy())
            for key in (
                "S", "B", "T", "minus_epsilon", "dk_dt",
                "D_epsilon", "E_S", "E_B", "E_T", "E_D",
                "depsilon_dt_rhs", "epsilon_sum_abs",
                "epsilon_normalized_imbalance", "tke_sum_abs",
                "tke_normalized_imbalance",
            ):
                store[key].append(np.asarray(terms[key]).copy())

            interior = slice(1, -1)
            diagnostic_mask = grid.z_secondary <= config.diagnostic_height_max_m
            diagnostic_mask = diagnostic_mask.copy()
            diagnostic_mask[0] = False
            diagnostic_mask[-1] = False
            epsilon_floor_fraction_store.append(
                float(np.mean(epsilon[diagnostic_mask] <= config.epsilon_floor * (1.0 + 1e-12)))
            )
            k_floor_fraction_store.append(
                float(np.mean(k[diagnostic_mask] <= config.k_floor * (1.0 + 1e-12)))
            )
            epsilon_floor_fraction_full_store.append(
                float(np.mean(epsilon[interior] <= config.epsilon_floor * (1.0 + 1e-12)))
            )
            k_floor_fraction_full_store.append(
                float(np.mean(k[interior] <= config.k_floor * (1.0 + 1e-12)))
            )
            km_cap_fraction_store.append(
                float(
                    np.mean(
                        np.asarray(fluxes["Km_raw"])[diagnostic_mask]
                        >= config.max_eddy_diffusivity_m2_s
                    )
                )
            )
            kepsilon_cap_fraction_store.append(
                float(
                    np.mean(
                        np.asarray(fluxes["Kepsilon_raw"])[diagnostic_mask]
                        >= config.max_eddy_diffusivity_m2_s
                    )
                )
            )
            applied_floor_correction_rms_store.append(last_floor_correction_rms)

        if n == n_steps:
            break

        uw = np.asarray(fluxes["uw"])
        vw = np.asarray(fluxes["vw"])
        wtheta = np.asarray(fluxes["wtheta"])

        du_dt = np.zeros(grid.m)
        dv_dt = np.zeros(grid.m)
        dtheta_dt = np.zeros(grid.m)
        du_dt[1:] = (
            config.f_cor * (v[1:] - config.vg)
            - (uw[1:] - uw[:-1]) / config.dz_m
        )
        dv_dt[1:] = (
            -config.f_cor * (u[1:] - config.ug)
            - (vw[1:] - vw[:-1]) / config.dz_m
        )
        dtheta_dt[1:] = -(
            wtheta[1:] - wtheta[:-1]
        ) / config.dz_m

        u[1:] += config.dt_s * du_dt[1:]
        v[1:] += config.dt_s * dv_dt[1:]
        theta[1:] += config.dt_s * dtheta_dt[1:]

        k_raw_next = k[1:-1] + config.dt_s * terms["dk_dt"][1:-1]
        epsilon_raw_next = (
            epsilon[1:-1]
            + config.dt_s * terms["depsilon_dt_rhs"][1:-1]
        )
        k[1:-1] = np.maximum(k_raw_next, config.k_floor)
        epsilon[1:-1] = np.maximum(
            epsilon_raw_next, config.epsilon_floor
        )
        floor_correction = epsilon[1:-1] - epsilon_raw_next
        last_floor_correction_rms = float(
            np.sqrt(np.mean(floor_correction**2))
        )

        k[-1] = max(k[-2], config.k_floor)
        epsilon[-1] = max(epsilon[-2], config.epsilon_floor)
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
        "ustar": np.asarray(ustar_store),
        "theta_star": np.asarray(theta_star_store),
        "inv_L": np.asarray(inv_l_store),
        "epsilon_floor_fraction": np.asarray(epsilon_floor_fraction_store),
        "k_floor_fraction": np.asarray(k_floor_fraction_store),
        "epsilon_floor_fraction_full": np.asarray(epsilon_floor_fraction_full_store),
        "k_floor_fraction_full": np.asarray(k_floor_fraction_full_store),
        "Km_cap_fraction": np.asarray(km_cap_fraction_store),
        "Kepsilon_cap_fraction": np.asarray(kepsilon_cap_fraction_store),
        "epsilon_floor_correction_rms": np.asarray(
            applied_floor_correction_rms_store
        ),
    }
    for key in array_keys:
        output[key] = _stack(store, key)

    output["U"] = np.hypot(output["u"], output["v"])
    output["momentum_flux"] = np.hypot(output["uw"], output["vw"])
    output["depsilon_dt_fd"] = finite_difference_time_derivative(
        output["epsilon"], output["time_s"]
    )
    output["epsilon_tendency_residual"] = (
        output["depsilon_dt_fd"] - output["depsilon_dt_rhs"]
    )
    return output


# =============================================================================
# 6. PLOTTING AND FILE OUTPUT
# =============================================================================
def nearest_time_indices(
    time_h: np.ndarray,
    requested_times_h: tuple[float, ...],
) -> list[int]:
    return [int(np.argmin(np.abs(time_h - time))) for time in requested_times_h]


def interior_height_mask(
    z: np.ndarray,
    z_max: float,
) -> np.ndarray:
    mask = z <= z_max
    mask = mask.copy()
    if mask.size:
        mask[0] = False
        mask[-1] = False
    return mask


def _finish_figure(
    fig: plt.Figure,
    path: Path,
    show: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_epsilon_tendency_profiles(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    indices = nearest_time_indices(out["time_h"], config.profile_times_h)
    z = out["z_secondary"]
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    n = len(indices)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.0, 4.5 * nrows), squeeze=False)

    for ax, index in zip(axes.flat, indices):
        ax.plot(out["depsilon_dt_rhs"][index, mask], z[mask], label="Equation RHS")
        ax.plot(out["depsilon_dt_fd"][index, mask], z[mask], label="Saved-field finite difference")
        ax.plot(out["epsilon_tendency_residual"][index, mask], z[mask], label="FD - RHS")
        ax.axvline(0.0, linewidth=0.8)
        ax.set_title(f"t = {out['time_h'][index]:.2f} h")
        ax.set_xlabel(r"$\partial\epsilon/\partial t$ (m$^2$ s$^{-4}$)")
        ax.set_ylabel("z (m)")
        ax.set_ylim(0.0, config.diagnostic_height_max_m)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Dissipation tendency: instantaneous equation vs saved-field change")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_tke_budget_profiles(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    indices = nearest_time_indices(out["time_h"], config.profile_times_h)
    z = out["z_secondary"]
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    n = len(indices)
    fig, axes = plt.subplots(int(np.ceil(n / 2)), 2, figsize=(11.0, 4.5 * int(np.ceil(n / 2))), squeeze=False)
    for ax, index in zip(axes.flat, indices):
        for key, label in (
            ("S", "S"),
            ("B", "B"),
            ("T", "T"),
            ("minus_epsilon", r"$-\epsilon$"),
            ("dk_dt", r"$\partial k/\partial t$"),
        ):
            ax.plot(out[key][index, mask], z[mask], label=label)
        ax.axvline(0.0, linewidth=0.8)
        ax.set_title(f"t = {out['time_h'][index]:.2f} h")
        ax.set_xlabel(r"TKE budget (m$^2$ s$^{-3}$)")
        ax.set_ylabel("z (m)")
        ax.set_ylim(0.0, config.diagnostic_height_max_m)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("TKE budget: S + B + T - epsilon")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_epsilon_budget_profiles(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    indices = nearest_time_indices(out["time_h"], config.profile_times_h)
    z = out["z_secondary"]
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    n = len(indices)
    fig, axes = plt.subplots(int(np.ceil(n / 2)), 2, figsize=(11.0, 4.5 * int(np.ceil(n / 2))), squeeze=False)
    for ax, index in zip(axes.flat, indices):
        for key, label in (
            ("D_epsilon", r"$D_\epsilon$"),
            ("E_S", r"$(\epsilon/k)c_1S$"),
            ("E_B", r"$(\epsilon/k)c_2B$"),
            ("E_T", r"$(\epsilon/k)c_3T$"),
            ("E_D", r"$-(\epsilon/k)c_4\epsilon$"),
            ("depsilon_dt_rhs", r"total $\partial\epsilon/\partial t$"),
        ):
            ax.plot(out[key][index, mask], z[mask], label=label)
        ax.axvline(0.0, linewidth=0.8)
        ax.set_title(f"t = {out['time_h'][index]:.2f} h")
        ax.set_xlabel(r"epsilon budget (m$^2$ s$^{-4}$)")
        ax.set_ylabel("z (m)")
        ax.set_ylim(0.0, config.diagnostic_height_max_m)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Dissipation-equation contributions after coefficient weighting")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_time_height_diagnostics(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
    output_dir: Path,
) -> None:
    time_h = out["time_h"]
    z = out["z_secondary"]
    mask = interior_height_mask(z, config.diagnostic_height_max_m)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    field = out["depsilon_dt_rhs"][:, mask].T
    scale = float(np.nanpercentile(np.abs(field), 98.0))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    mesh = ax.pcolormesh(
        time_h,
        z[mask],
        field,
        shading="auto",
        cmap="coolwarm",
        vmin=-scale,
        vmax=scale,
    )
    fig.colorbar(mesh, ax=ax, label=r"$\partial\epsilon/\partial t$ (m$^2$ s$^{-4}$)")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("z (m)")
    ax.set_title("Time-height evolution of the epsilon-equation tendency")
    fig.tight_layout()
    _finish_figure(
        fig,
        output_dir / "epsilon_tendency_time_height.png",
        config.show_figures,
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    imbalance = out["epsilon_normalized_imbalance"][:, mask].T
    mesh = ax.pcolormesh(
        time_h,
        z[mask],
        imbalance,
        shading="auto",
        vmin=0.0,
        vmax=1.0,
    )
    fig.colorbar(
        mesh,
        ax=ax,
        label=r"$|\Sigma E_i|/\Sigma|E_i|$ (0 = cancellation or inactivity)",
    )
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("z (m)")
    ax.set_title("Normalized epsilon-budget imbalance")
    fig.tight_layout()
    _finish_figure(
        fig,
        output_dir / "epsilon_normalized_imbalance_time_height.png",
        config.show_figures,
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    activity = np.log10(np.maximum(out["epsilon_sum_abs"][:, mask].T, 1.0e-30))
    mesh = ax.pcolormesh(
        time_h,
        z[mask],
        activity,
        shading="auto",
    )
    fig.colorbar(
        mesh,
        ax=ax,
        label=r"$\log_{10}(\Sigma|E_i|)$",
    )
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("z (m)")
    ax.set_title("Epsilon-budget activity magnitude")
    fig.tight_layout()
    _finish_figure(
        fig,
        output_dir / "epsilon_budget_activity_time_height.png",
        config.show_figures,
    )


def diagnostic_mask_from_output(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
) -> np.ndarray:
    return interior_height_mask(out["z_secondary"], config.diagnostic_height_max_m)


def rms_over_mask(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(field[:, mask] ** 2, axis=1))


def mean_over_mask(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.mean(field[:, mask], axis=1)


def plot_misdiagnosis_checks(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    time_h = out["time_h"]
    mask = diagnostic_mask_from_output(out, config)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))

    ax = axes[0, 0]
    ax.plot(time_h, rms_over_mask(out["depsilon_dt_rhs"], mask), label="RMS equation RHS")
    ax.plot(time_h, rms_over_mask(out["depsilon_dt_fd"], mask), label="RMS saved-field FD")
    ax.set_yscale("log")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(r"RMS tendency (m$^2$ s$^{-4}$)")
    ax.set_title("A small final tendency is not assumed a priori")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(time_h, rms_over_mask(out["epsilon_tendency_residual"], mask))
    ax.set_yscale("log")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(r"RMS(FD - RHS) (m$^2$ s$^{-4}$)")
    ax.set_title("Saved-field tendency consistency")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    mean_imbalance = mean_over_mask(out["epsilon_normalized_imbalance"], mask)
    activity_rms = rms_over_mask(out["epsilon_sum_abs"], mask)
    normalized_activity = activity_rms / max(float(np.max(activity_rms)), 1.0e-30)
    ax.plot(
        time_h,
        mean_imbalance,
        label="Mean normalized imbalance",
    )
    ax.plot(
        time_h,
        normalized_activity,
        label="Normalized budget activity",
    )
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Dimensionless")
    ax.set_title("Low imbalance + high activity indicates cancellation")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(time_h, out["epsilon_floor_fraction"], label="epsilon floor fraction")
    ax.plot(time_h, out["k_floor_fraction"], label="k floor fraction")
    ax.plot(time_h, out["Km_cap_fraction"], label="Km cap fraction")
    ax.plot(time_h, out["Kepsilon_cap_fraction"], label="Kepsilon cap fraction")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Fraction of interior levels")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Numerical clipping/floor activity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Checks against false equilibrium and numerical masking")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_reference_outputs(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    z_p = out["z_primary"]
    z_s = out["z_secondary"]
    final = -1
    fig, axes = plt.subplots(2, 4, figsize=(18.0, 9.0))

    ax = axes[0, 0]
    ax.plot(out["time_h"], out["ustar"])
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(r"$u_*$ (m s$^{-1}$)")
    ax.set_title("Friction velocity")

    ax = axes[0, 1]
    ax.plot(out["U"][final], z_p)
    ax.set_xlabel(r"$U$ (m s$^{-1}$)")
    ax.set_ylabel("z (m)")
    ax.set_title("Final wind speed")

    ax = axes[0, 2]
    ax.plot(out["theta"][final], z_p)
    ax.set_xlabel(r"$\theta$ (K)")
    ax.set_ylabel("z (m)")
    ax.set_title("Final potential temperature")

    ax = axes[0, 3]
    ax.plot(out["wtheta"][final], z_s)
    ax.set_xlabel(r"$w'\theta'$ (K m s$^{-1}$)")
    ax.set_ylabel("z (m)")
    ax.set_title("Final heat flux")

    ax = axes[1, 0]
    ax.plot(out["momentum_flux"][final], z_s)
    ax.set_xlabel(r"Momentum flux (m$^2$ s$^{-2}$)")
    ax.set_ylabel("z (m)")
    ax.set_title("Final momentum-flux magnitude")

    ax = axes[1, 1]
    ax.plot(out["k"][final], z_s)
    ax.set_xlabel(r"$k$ (m$^2$ s$^{-2}$)")
    ax.set_ylabel("z (m)")
    ax.set_title("Final TKE")

    ax = axes[1, 2]
    ax.plot(out["epsilon"][final], z_s)
    ax.set_xlabel(r"$\epsilon$ (m$^2$ s$^{-3}$)")
    ax.set_ylabel("z (m)")
    ax.set_title("Final dissipation")

    ax = axes[1, 3]
    ax.plot(out["Km"][final], z_s, label=r"$K_m$")
    ax.plot(out["Kh"][final], z_s, label=r"$K_h$")
    ax.set_xlabel(r"Diffusivity (m$^2$ s$^{-1}$)")
    ax.set_ylabel("z (m)")
    ax.set_title("Final eddy diffusivities")
    ax.legend(fontsize=8)

    for ax in axes.flat[1:]:
        ax.set_ylim(0.0, config.domain_height_m)
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle("Somrath/Cuxart reference outputs retained during coefficient tuning")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)



def _comparison_masks(
    ke_out: dict[str, Any],
    config: PhysicalNumericalConfig,
) -> tuple[np.ndarray, np.ndarray]:
    primary = ke_out["z_primary"] <= config.diagnostic_height_max_m
    secondary = interior_height_mask(
        ke_out["z_secondary"], config.diagnostic_height_max_m
    )
    return primary, secondary


def _relative_l2_time(
    experiment: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    difference = experiment[:, mask] - target[:, mask]
    numerator = np.sqrt(np.sum(difference**2, axis=1))
    denominator = np.sqrt(np.sum(target[:, mask] ** 2, axis=1))
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 1.0e-30,
    )


def _rmse_time(
    experiment: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    return np.sqrt(np.mean((experiment[:, mask] - target[:, mask]) ** 2, axis=1))


def turbulent_layer_height(
    k: np.ndarray,
    z: np.ndarray,
    config: PhysicalNumericalConfig,
    qnse: QNSEParameters,
) -> np.ndarray:
    heights = np.zeros(k.shape[0])
    interior = np.ones(z.size, dtype=bool)
    interior[0] = False
    interior[-1] = False
    for index, profile in enumerate(k):
        column_max = float(np.max(profile[interior]))
        threshold = max(
            10.0 * config.k_floor,
            qnse.comparison_k_fraction * column_max,
        )
        active = interior & (profile >= threshold)
        heights[index] = float(np.max(z[active])) if np.any(active) else 0.0
    return heights


def compute_qnse_comparison_metrics(
    ke_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    qnse: QNSEParameters,
) -> dict[str, np.ndarray]:
    if not np.allclose(ke_out["time_s"], qnse_out["time_s"]):
        raise ValueError("k-epsilon and QNSE saved times do not match.")
    primary, secondary = _comparison_masks(ke_out, config)
    metrics = {
        "time_h": ke_out["time_h"].copy(),
        "ustar_ke": ke_out["ustar"].copy(),
        "ustar_qnse": qnse_out["ustar"].copy(),
        "ustar_abs_error": np.abs(ke_out["ustar"] - qnse_out["ustar"]),
        "U_rmse": _rmse_time(ke_out["U"], qnse_out["U"], primary),
        "theta_rmse": _rmse_time(ke_out["theta"], qnse_out["theta"], primary),
        "k_nl2": _relative_l2_time(ke_out["k"], qnse_out["k"], secondary),
        "epsilon_nl2": _relative_l2_time(
            ke_out["epsilon"], qnse_out["epsilon"], secondary
        ),
        "Km_nl2": _relative_l2_time(ke_out["Km"], qnse_out["Km"], secondary),
        "Kh_nl2": _relative_l2_time(ke_out["Kh"], qnse_out["Kh"], secondary),
        "momentum_flux_nl2": _relative_l2_time(
            ke_out["momentum_flux"], qnse_out["momentum_flux"], secondary
        ),
        "wtheta_nl2": _relative_l2_time(
            ke_out["wtheta"], qnse_out["wtheta"], secondary
        ),
        "h_k_ke": turbulent_layer_height(
            ke_out["k"], ke_out["z_secondary"], config, qnse
        ),
        "h_k_qnse": turbulent_layer_height(
            qnse_out["k"], qnse_out["z_secondary"], config, qnse
        ),
    }
    return metrics


def plot_qnse_reference_comparison(
    ke_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    z_p = ke_out["z_primary"]
    z_s = ke_out["z_secondary"]
    final = -1
    fig, axes = plt.subplots(2, 4, figsize=(18.0, 9.0))

    panels = (
        ("ustar", None, r"$u_*$ (m s$^{-1}$)", "Friction velocity"),
        ("U", z_p, r"$U$ (m s$^{-1}$)", "Final wind speed"),
        ("theta", z_p, r"$\theta$ (K)", "Final potential temperature"),
        ("wtheta", z_s, r"$w'\theta'$ (K m s$^{-1}$)", "Final heat flux"),
        ("momentum_flux", z_s, r"Momentum flux (m$^2$ s$^{-2}$)", "Final momentum flux"),
        ("k", z_s, r"$k$ (m$^2$ s$^{-2}$)", "Final TKE"),
        ("epsilon", z_s, r"$\epsilon$ (m$^2$ s$^{-3}$)", "Final dissipation"),
        ("Km", z_s, r"$K_m$ (m$^2$ s$^{-1}$)", "Final momentum diffusivity"),
    )
    for ax, (key, z, xlabel, title) in zip(axes.flat, panels):
        if key == "ustar":
            ax.plot(ke_out["time_h"], ke_out[key], label="k-epsilon")
            ax.plot(qnse_out["time_h"], qnse_out[key], label="QNSE target")
            ax.set_xlabel("Time (h)")
        else:
            ax.plot(ke_out[key][final], z, label="k-epsilon")
            ax.plot(qnse_out[key][final], z, label="QNSE target")
            ax.set_ylabel("z (m)")
            ax.set_ylim(0.0, config.domain_height_m)
            ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Direct k-epsilon comparison with the fixed QNSE target")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_qnse_selected_profiles(
    ke_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    indices = nearest_time_indices(ke_out["time_h"], config.profile_times_h)
    z = ke_out["z_secondary"]
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    variables = (
        ("k", r"$k$"),
        ("epsilon", r"$\epsilon$"),
        ("Km", r"$K_m$"),
        ("momentum_flux", "Momentum flux"),
        ("Kh", r"$K_h$"),
        ("wtheta", r"$w'\theta'$"),
    )
    fig, axes = plt.subplots(
        len(indices), len(variables),
        figsize=(20.0, 3.6 * len(indices)),
        squeeze=False,
    )
    for row, index in enumerate(indices):
        for col, (key, label) in enumerate(variables):
            ax = axes[row, col]
            ax.plot(ke_out[key][index, mask], z[mask], label="k-epsilon")
            ax.plot(qnse_out[key][index, mask], z[mask], label="QNSE")
            ax.axvline(0.0, linewidth=0.6)
            ax.set_ylim(0.0, config.diagnostic_height_max_m)
            ax.set_xlabel(label)
            if col == 0:
                ax.set_ylabel(f"z (m)\nt={ke_out['time_h'][index]:.1f} h")
            ax.grid(True, alpha=0.3)
            if row == 0:
                ax.set_title(label)
            if row == 0 and col == len(variables) - 1:
                ax.legend(fontsize=8)
    fig.suptitle("Selected-time turbulence profiles: k-epsilon versus QNSE")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_qnse_mean_profiles(
    ke_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    indices = nearest_time_indices(ke_out["time_h"], config.profile_times_h)
    z = ke_out["z_primary"]
    mask = z <= config.diagnostic_height_max_m
    fig, axes = plt.subplots(len(indices), 2, figsize=(9.5, 3.6 * len(indices)), squeeze=False)
    for row, index in enumerate(indices):
        for col, (key, label) in enumerate((("U", r"$U$ (m s$^{-1}$)"), ("theta", r"$\theta$ (K)"))):
            ax = axes[row, col]
            ax.plot(ke_out[key][index, mask], z[mask], label="k-epsilon")
            ax.plot(qnse_out[key][index, mask], z[mask], label="QNSE")
            ax.set_ylim(0.0, config.diagnostic_height_max_m)
            ax.set_xlabel(label)
            ax.set_ylabel(f"z (m)\nt={ke_out['time_h'][index]:.1f} h")
            ax.grid(True, alpha=0.3)
            if row == 0:
                ax.set_title(label)
            if row == 0 and col == 1:
                ax.legend(fontsize=8)
    fig.suptitle("Selected-time mean profiles: k-epsilon versus QNSE")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_qnse_error_summary(
    metrics: dict[str, np.ndarray],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    time_h = metrics["time_h"]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))

    ax = axes[0, 0]
    ax.plot(time_h, metrics["ustar_ke"], label="k-epsilon")
    ax.plot(time_h, metrics["ustar_qnse"], label="QNSE")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(r"$u_*$ (m s$^{-1}$)")
    ax.set_title("Friction velocity")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(time_h, metrics["h_k_ke"], label="k-epsilon")
    ax.plot(time_h, metrics["h_k_qnse"], label="QNSE")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Turbulent-layer height (m)")
    ax.set_title("Height from the common relative-k threshold")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for key, label in (
        ("k_nl2", "k"), ("Km_nl2", "Km"),
        ("momentum_flux_nl2", "momentum flux"),
        ("wtheta_nl2", "heat flux"),
    ):
        ax.plot(time_h, metrics[key], label=label)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Normalized L2 difference")
    ax.set_title("Turbulence and flux mismatch")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(time_h, metrics["U_rmse"], label="U RMSE (m/s)")
    ax.plot(time_h, metrics["theta_rmse"], label="theta RMSE (K)")
    ax.plot(time_h, metrics["Kh_nl2"], label="Kh normalized L2")
    ax.plot(time_h, metrics["epsilon_nl2"], label="epsilon normalized L2")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Error metric")
    ax.set_title("Mean-state, heat-mixing and epsilon mismatch")
    ax.legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle("k-epsilon calibration diagnostics against the fixed QNSE target")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)



def plot_three_model_reference_comparison(
    out: dict[str, Any],
    original_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Compare QNSE, original k-epsilon and modified k-epsilon together.

    `out` remains the modified k-epsilon solution used by the existing code.
    `original_out` is the untuned Somrath Table 3.1 solution.
    """
    z_p = out["z_primary"]
    z_s = out["z_secondary"]
    final = -1
    fig, axes = plt.subplots(2, 4, figsize=(18.0, 9.0))

    panels = (
        ("ustar", None, r"$u_*$ (m s$^{-1}$)", "Friction velocity"),
        ("U", z_p, r"$U$ (m s$^{-1}$)", "Final wind speed"),
        ("theta", z_p, r"$\theta$ (K)", "Final potential temperature"),
        ("wtheta", z_s, r"$w'\theta'$ (K m s$^{-1}$)", "Final heat flux"),
        ("momentum_flux", z_s, r"Momentum flux (m$^2$ s$^{-2}$)", "Final momentum flux"),
        ("k", z_s, r"$k$ (m$^2$ s$^{-2}$)", "Final TKE"),
        ("epsilon", z_s, r"$\epsilon$ (m$^2$ s$^{-3}$)", "Final dissipation"),
        ("Km", z_s, r"$K_m$ (m$^2$ s$^{-1}$)", "Final momentum diffusivity"),
    )

    for ax, (key, z, xlabel, title) in zip(axes.flat, panels):
        if key == "ustar":
            ax.plot(
                original_out["time_h"], original_out[key],
                label="k-e", linestyle="--",
            )
            ax.plot(
                out["time_h"], out[key],
                label="modified",
            )
            ax.plot(
                qnse_out["time_h"], qnse_out[key],
                label="QNSE", linestyle=":",
            )
            ax.set_xlabel("Time (h)")
        else:
            ax.plot(
                original_out[key][final], z,
                label="k-e", linestyle="--",
            )
            ax.plot(
                out[key][final], z,
                label="modified",
            )
            ax.plot(
                qnse_out[key][final], z,
                label="QNSE", linestyle=":",
            )
            ax.set_ylabel("z (m)")
            ax.set_ylim(0.0, config.domain_height_m)
            ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "QNSE target versus original and modified k-epsilon models"
    )
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)



def plot_three_model_selected_profile_overview(
    out: dict[str, Any],
    original_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Compare k-e, modified and QNSE profiles at 1/3/6/9 h.

    Rows are variables and columns are selected times.  Every panel contains
    the same three models, so both the temporal evolution and the separation
    between the closures can be read directly from one figure.
    """
    if not np.allclose(out["time_s"], qnse_out["time_s"]):
        raise ValueError("Modified k-epsilon and QNSE saved times do not match.")
    if not np.allclose(original_out["time_s"], qnse_out["time_s"]):
        raise ValueError("Original k-epsilon and QNSE saved times do not match.")

    indices = nearest_time_indices(out["time_h"], config.profile_times_h)
    z_p = np.asarray(out["z_primary"])
    z_s = np.asarray(out["z_secondary"])
    mask_p = z_p <= config.diagnostic_height_max_m
    mask_s = interior_height_mask(z_s, config.diagnostic_height_max_m)

    variables = (
        ("U", z_p, mask_p, r"$U$ (m s$^{-1}$)", "Wind speed"),
        ("theta", z_p, mask_p, r"$\theta$ (K)", "Potential temperature"),
        ("k", z_s, mask_s, r"$k$ (m$^2$ s$^{-2}$)", "TKE"),
        ("epsilon", z_s, mask_s, r"$\epsilon$ (m$^2$ s$^{-3}$)", "Dissipation"),
        ("Km", z_s, mask_s, r"$K_m$ (m$^2$ s$^{-1}$)", "Momentum diffusivity"),
        ("Kh", z_s, mask_s, r"$K_h$ (m$^2$ s$^{-1}$)", "Heat diffusivity"),
        ("momentum_flux", z_s, mask_s, r"Momentum flux (m$^2$ s$^{-2}$)", "Momentum flux"),
        ("wtheta", z_s, mask_s, r"$w'\theta'$ (K m s$^{-1}$)", "Heat flux"),
    )

    nrows = len(variables)
    ncols = len(indices)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.5 * ncols, 3.2 * nrows),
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
                out[key][index, mask],
                z[mask],
                label="modified",
            )
            ax.plot(
                qnse_out[key][index, mask],
                z[mask],
                label="QNSE",
                linestyle=":",
            )
            ax.set_ylim(0.0, config.diagnostic_height_max_m)
            ax.grid(True, alpha=0.3)
            ax.set_title(f"{label}, t={out['time_h'][index]:.2f} h")
            ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel("z (m)")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    fig.suptitle(
        "Three-model evolution at selected times: k-e, modified and QNSE",
        y=1.002,
    )
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_three_model_process_profile_overview(
    out: dict[str, Any],
    original_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Compare the TKE-budget process profiles S/B/T/dkdt at selected times."""
    if not np.allclose(out["time_s"], qnse_out["time_s"]):
        raise ValueError("Modified k-epsilon and QNSE saved times do not match.")
    if not np.allclose(original_out["time_s"], qnse_out["time_s"]):
        raise ValueError("Original k-epsilon and QNSE saved times do not match.")

    indices = nearest_time_indices(out["time_h"], config.profile_times_h)
    z = np.asarray(out["z_secondary"])
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    variables = (
        ("S", r"$S$", r"m$^2$ s$^{-3}$"),
        ("B", r"$B$", r"m$^2$ s$^{-3}$"),
        ("T", r"$T$", r"m$^2$ s$^{-3}$"),
        ("dk_dt", r"$\partial k/\partial t$", r"m$^2$ s$^{-3}$"),
    )

    fig, axes = plt.subplots(
        len(variables),
        len(indices),
        figsize=(4.5 * len(indices), 3.3 * len(variables)),
        squeeze=False,
    )

    for row, (key, label, xlabel) in enumerate(variables):
        for col, index in enumerate(indices):
            ax = axes[row, col]
            ax.plot(
                original_out[key][index, mask],
                z[mask],
                label="k-e",
                linestyle="--",
            )
            ax.plot(
                out[key][index, mask],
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
            ax.set_ylim(0.0, config.diagnostic_height_max_m)
            ax.set_title(f"{label}, t={out['time_h'][index]:.2f} h")
            ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel("z (m)")
            ax.grid(True, alpha=0.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    fig.suptitle(
        "Three-model TKE-budget evolution at selected times",
        y=1.002,
    )
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_three_model_error_evolution(
    out: dict[str, Any],
    original_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    qnse: QNSEParameters,
    path: Path,
) -> None:
    """Plot how the k-e/QNSE and modified/QNSE gaps evolve through time.

    QNSE compared with itself is identically zero and is drawn as the zero
    reference in every panel.  The metric used in each panel is the same one
    already used by compute_qnse_comparison_metrics().
    """
    original_metrics = compute_qnse_comparison_metrics(
        original_out, qnse_out, config, qnse
    )
    modified_metrics = compute_qnse_comparison_metrics(
        out, qnse_out, config, qnse
    )
    time_h = np.asarray(out["time_h"])
    zero = np.zeros_like(time_h)

    h_original = np.abs(
        original_metrics["h_k_ke"] - original_metrics["h_k_qnse"]
    )
    h_modified = np.abs(
        modified_metrics["h_k_ke"] - modified_metrics["h_k_qnse"]
    )

    panels = (
        ("ustar_abs_error", r"$|\Delta u_*|$ (m s$^{-1}$)", "Friction velocity gap"),
        ("U_rmse", r"RMSE $U$ (m s$^{-1}$)", "Wind-speed gap"),
        ("theta_rmse", r"RMSE $\theta$ (K)", "Potential-temperature gap"),
        ("k_nl2", "Normalized L2", "TKE gap"),
        ("epsilon_nl2", "Normalized L2", r"$\epsilon$ gap"),
        ("Km_nl2", "Normalized L2", r"$K_m$ gap"),
        ("Kh_nl2", "Normalized L2", r"$K_h$ gap"),
        ("momentum_flux_nl2", "Normalized L2", "Momentum-flux gap"),
        ("wtheta_nl2", "Normalized L2", "Heat-flux gap"),
        ("layer_height", "Absolute difference (m)", "Turbulent-layer-height gap"),
    )

    fig, axes = plt.subplots(2, 5, figsize=(22.0, 8.3), squeeze=False)
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        if key == "layer_height":
            original_series = h_original
            modified_series = h_modified
        else:
            original_series = original_metrics[key]
            modified_series = modified_metrics[key]

        ax.plot(time_h, original_series, label="k-e minus QNSE", linestyle="--")
        ax.plot(time_h, modified_series, label="modified minus QNSE")
        ax.plot(time_h, zero, label="QNSE self-reference", linestyle=":")
        ax.set_xlabel("Time (h)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle(
        "Evolution of model differences relative to QNSE",
        y=1.01,
    )
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_three_model_process_error_evolution(
    out: dict[str, Any],
    original_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Track S/B/T/dkdt profile mismatch against QNSE through time."""
    time_h = np.asarray(out["time_h"])
    z = np.asarray(out["z_secondary"])
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    zero = np.zeros_like(time_h)
    terms = (
        ("S", r"$S$"),
        ("B", r"$B$"),
        ("T", r"$T$"),
        ("dk_dt", r"$\partial k/\partial t$"),
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), squeeze=False)
    for ax, (key, label) in zip(axes.flat, terms):
        original_error = _symmetric_profile_error(
            original_out[key], qnse_out[key], mask
        )
        modified_error = _symmetric_profile_error(
            out[key], qnse_out[key], mask
        )
        ax.plot(
            time_h,
            original_error,
            label="k-e minus QNSE",
            linestyle="--",
        )
        ax.plot(
            time_h,
            modified_error,
            label="modified minus QNSE",
        )
        ax.plot(time_h, zero, label="QNSE self-reference", linestyle=":")
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Symmetric profile error")
        ax.set_ylim(bottom=0.0)
        ax.set_title(f"{label} gap relative to QNSE")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Evolution of TKE-budget process differences relative to QNSE")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_epsilon_difference_profiles(
    out: dict[str, Any],
    original_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Plot signed epsilon differences relative to QNSE at selected times.

    Positive values mean that the k-epsilon model diagnoses/predicts a larger
    epsilon than QNSE at the same height and saved time.
    """
    if not np.allclose(out["time_s"], qnse_out["time_s"]):
        raise ValueError("Modified k-epsilon and QNSE saved times do not match.")
    if not np.allclose(original_out["time_s"], qnse_out["time_s"]):
        raise ValueError("Original k-epsilon and QNSE saved times do not match.")

    indices = nearest_time_indices(out["time_h"], config.profile_times_h)
    z = out["z_secondary"]
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    n = len(indices)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(11.5, 4.6 * nrows), squeeze=False
    )

    for ax, index in zip(axes.flat, indices):
        delta_epsilon_original = (
            original_out["epsilon"][index, mask]
            - qnse_out["epsilon"][index, mask]
        )
        delta_epsilon_modified = (
            out["epsilon"][index, mask]
            - qnse_out["epsilon"][index, mask]
        )

        ax.plot(
            delta_epsilon_original,
            z[mask],
            label=r"original $k$-$\epsilon$ minus QNSE",
            linestyle="--",
        )
        ax.plot(
            delta_epsilon_modified,
            z[mask],
            label=r"modified $k$-$\epsilon$ minus QNSE",
        )
        ax.axvline(0.0, linewidth=0.8)
        ax.set_title(f"t = {out['time_h'][index]:.2f} h")
        ax.set_xlabel(
            r"$\Delta\epsilon=\epsilon_{k-\epsilon}-\epsilon_{QNSE}$ "
            r"(m$^2$ s$^{-3}$)"
        )
        ax.set_ylabel("z (m)")
        ax.set_ylim(0.0, config.diagnostic_height_max_m)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes.flat[n:]:
        ax.axis("off")

    fig.suptitle(
        "Signed epsilon difference relative to the fixed QNSE target"
    )
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def save_qnse_metrics_csv(metrics: dict[str, np.ndarray], path: Path) -> None:
    keys = list(metrics)
    columns = np.column_stack([metrics[key] for key in keys])
    np.savetxt(path, columns, delimiter=",", header=",".join(keys), comments="")


def save_npz(out: dict[str, Any], path: Path) -> None:
    arrays = {
        key: value
        for key, value in out.items()
        if isinstance(value, np.ndarray)
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def save_profile_csvs(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
    output_dir: Path,
) -> None:
    indices = nearest_time_indices(out["time_h"], config.profile_times_h)
    z = out["z_secondary"]
    for index in indices:
        columns = np.column_stack(
            [
                z,
                out["S"][index],
                out["B"][index],
                out["T"][index],
                out["minus_epsilon"][index],
                out["dk_dt"][index],
                out["D_epsilon"][index],
                out["E_S"][index],
                out["E_B"][index],
                out["E_T"][index],
                out["E_D"][index],
                out["depsilon_dt_rhs"][index],
                out["depsilon_dt_fd"][index],
                out["epsilon_tendency_residual"][index],
                out["epsilon_sum_abs"][index],
                out["epsilon_normalized_imbalance"][index],
                out["k"][index],
                out["epsilon"][index],
                out["Km"][index],
                out["Kh"][index],
                out["Ri"][index],
            ]
        )
        header = ",".join(
            [
                "z_m", "S", "B", "T", "minus_epsilon", "dk_dt",
                "D_epsilon", "E_S", "E_B", "E_T", "E_D",
                "depsilon_dt_rhs", "depsilon_dt_fd",
                "epsilon_tendency_residual", "epsilon_sum_abs",
                "epsilon_normalized_imbalance", "k", "epsilon",
                "Km", "Kh", "Ri",
            ]
        )
        time_tag = f"{out['time_h'][index]:.2f}h".replace(".", "p")
        np.savetxt(
            output_dir / f"budget_profile_{time_tag}.csv",
            columns,
            delimiter=",",
            header=header,
            comments="",
        )


def save_time_summary_csv(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    mask = diagnostic_mask_from_output(out, config)
    columns = np.column_stack(
        [
            out["time_h"],
            out["ustar"],
            rms_over_mask(out["depsilon_dt_rhs"], mask),
            rms_over_mask(out["depsilon_dt_fd"], mask),
            rms_over_mask(out["epsilon_tendency_residual"], mask),
            mean_over_mask(out["epsilon_normalized_imbalance"], mask),
            out["epsilon_floor_fraction"],
            out["k_floor_fraction"],
            out["Km_cap_fraction"],
            out["Kepsilon_cap_fraction"],
            out["epsilon_floor_correction_rms"],
        ]
    )
    header = ",".join(
        [
            "time_h", "ustar_m_s", "rhs_rms", "fd_rms", "residual_rms",
            "mean_normalized_imbalance", "epsilon_floor_fraction",
            "k_floor_fraction", "Km_cap_fraction", "Kepsilon_cap_fraction",
            "epsilon_floor_correction_rms",
        ]
    )
    np.savetxt(path, columns, delimiter=",", header=header, comments="")


def write_run_summary(
    out: dict[str, Any],
    config: PhysicalNumericalConfig,
    coefficients: EpsilonCoefficients,
    path: Path,
) -> None:
    final_index = -1
    mask = diagnostic_mask_from_output(out, config)
    summary = {
        "case_name": coefficients.case_name,
        "configuration": asdict(config),
        "coefficients": asdict(coefficients),
        "final": {
            "time_h": float(out["time_h"][final_index]),
            "ustar_m_s": float(out["ustar"][final_index]),
            "epsilon_rhs_rms": float(
                rms_over_mask(out["depsilon_dt_rhs"], mask)[final_index]
            ),
            "epsilon_fd_rms": float(
                rms_over_mask(out["depsilon_dt_fd"], mask)[final_index]
            ),
            "epsilon_residual_rms": float(
                rms_over_mask(out["epsilon_tendency_residual"], mask)[final_index]
            ),
            "mean_normalized_imbalance": float(
                mean_over_mask(out["epsilon_normalized_imbalance"], mask)[final_index]
            ),
            "epsilon_floor_fraction": float(out["epsilon_floor_fraction"][final_index]),
            "k_floor_fraction": float(out["k_floor_fraction"][final_index]),
            "epsilon_floor_fraction_full_domain": float(out["epsilon_floor_fraction_full"][final_index]),
            "k_floor_fraction_full_domain": float(out["k_floor_fraction_full"][final_index]),
            "Km_cap_fraction": float(out["Km_cap_fraction"][final_index]),
            "Kepsilon_cap_fraction": float(out["Kepsilon_cap_fraction"][final_index]),
        },
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")



def _robust_symmetric_limit(
    *arrays: np.ndarray,
    percentile: float = 99.5,
) -> float:
    """Return a robust positive limit for symmetric signed colour scales."""
    finite_parts: list[np.ndarray] = []
    for array in arrays:
        values = np.asarray(array, dtype=float)
        finite = np.abs(values[np.isfinite(values)])
        if finite.size:
            finite_parts.append(finite)
    if not finite_parts:
        return 1.0
    combined = np.concatenate(finite_parts)
    limit = float(np.percentile(combined, percentile))
    if not np.isfinite(limit) or limit <= 0.0:
        limit = float(np.max(combined)) if combined.size else 1.0
    return max(limit, np.finfo(float).tiny)


def plot_sbt_time_height_comparison(
    ke_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Track raw TKE-budget S, B and T for both models through time."""
    time_h = np.asarray(ke_out["time_h"])
    z = np.asarray(ke_out["z_secondary"])
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    terms = (("S", "Shear production S"), ("B", "Buoyancy B"), ("T", "Transport T"))

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.5), sharex=True, sharey=True)
    model_rows = ((ke_out, "k-epsilon"), (qnse_out, "QNSE"))

    for column, (key, title) in enumerate(terms):
        limit = _robust_symmetric_limit(
            ke_out[key][:, mask], qnse_out[key][:, mask]
        )
        mappable = None
        for row, (model_out, model_name) in enumerate(model_rows):
            ax = axes[row, column]
            mappable = ax.pcolormesh(
                time_h,
                z[mask],
                np.asarray(model_out[key])[:, mask].T,
                shading="auto",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            ax.set_title(f"{model_name}: {title}")
            ax.set_xlabel("Time (h)")
            if column == 0:
                ax.set_ylabel("z (m)")
            ax.set_ylim(0.0, config.diagnostic_height_max_m)
        if mappable is not None:
            colorbar = fig.colorbar(mappable, ax=axes[:, column], shrink=0.88, pad=0.02)
            colorbar.set_label(r"m$^2$ s$^{-3}$")

    fig.suptitle("Time-height evolution of raw TKE-budget terms in both models")
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.08, top=0.90, wspace=0.20, hspace=0.25)
    _finish_figure(fig, path, config.show_figures)


def plot_sbt_difference_time_height(
    ke_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Plot k-epsilon minus QNSE differences in S, B and T."""
    time_h = np.asarray(ke_out["time_h"])
    z = np.asarray(ke_out["z_secondary"])
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    terms = (("S", r"$\Delta S$"), ("B", r"$\Delta B$"), ("T", r"$\Delta T$"))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), sharex=True, sharey=True)
    for ax, (key, label) in zip(axes, terms):
        difference = np.asarray(ke_out[key])[:, mask] - np.asarray(qnse_out[key])[:, mask]
        limit = _robust_symmetric_limit(difference)
        mappable = ax.pcolormesh(
            time_h,
            z[mask],
            difference.T,
            shading="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )
        ax.set_title(f"{label} = k-epsilon - QNSE")
        ax.set_xlabel("Time (h)")
        ax.set_ylim(0.0, config.diagnostic_height_max_m)
        ax.grid(False)
        colorbar = fig.colorbar(mappable, ax=ax, shrink=0.90, pad=0.02)
        colorbar.set_label(r"m$^2$ s$^{-3}$")
    axes[0].set_ylabel("z (m)")
    fig.suptitle("Where the two models generate different TKE-budget terms")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def plot_sbt_selected_profile_comparison(
    ke_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Compare S/B/T vertical profiles at the configured diagnostic times."""
    indices = nearest_time_indices(ke_out["time_h"], config.profile_times_h)
    z = np.asarray(ke_out["z_secondary"])
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    terms = (("S", "S"), ("B", "B"), ("T", "T"))

    fig, axes = plt.subplots(
        len(indices), 3,
        figsize=(14.0, 3.6 * len(indices)),
        sharey=True,
        squeeze=False,
    )
    for row, index in enumerate(indices):
        for column, (key, label) in enumerate(terms):
            ax = axes[row, column]
            ax.plot(ke_out[key][index, mask], z[mask], label="k-epsilon")
            ax.plot(qnse_out[key][index, mask], z[mask], label="QNSE", linestyle="--")
            ax.axvline(0.0, linewidth=0.8)
            ax.set_title(f"{label}, t={ke_out['time_h'][index]:.2f} h")
            ax.set_xlabel(r"m$^2$ s$^{-3}$")
            if column == 0:
                ax.set_ylabel("z (m)")
            ax.set_ylim(0.0, config.diagnostic_height_max_m)
            ax.grid(True, alpha=0.3)
            if row == 0:
                ax.legend(fontsize=8)
    fig.suptitle("S/B/T profile comparison at selected times")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)


def _symmetric_profile_error(
    model: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Bounded profile error: ||a-b|| / (||a||+||b||), robust near zero."""
    model_m = np.asarray(model)[:, mask]
    target_m = np.asarray(target)[:, mask]
    numerator = np.sqrt(np.mean((model_m - target_m) ** 2, axis=1))
    scale_model = np.sqrt(np.mean(model_m**2, axis=1))
    scale_target = np.sqrt(np.mean(target_m**2, axis=1))
    floor = max(
        float(np.nanmax(np.concatenate((np.abs(model_m).ravel(), np.abs(target_m).ravel())))) * 1.0e-12,
        np.finfo(float).tiny,
    )
    return numerator / np.maximum(scale_model + scale_target, floor)


def plot_sbt_tracking_summary(
    ke_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    path: Path,
) -> None:
    """Summarize term magnitude and profile mismatch through time."""
    time_h = np.asarray(ke_out["time_h"])
    z = np.asarray(ke_out["z_secondary"])
    mask = interior_height_mask(z, config.diagnostic_height_max_m)
    terms = (("S", "S"), ("B", "B"), ("T", "T"), ("dk_dt", r"$\partial k/\partial t$"))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), squeeze=False)
    for ax, (key, label) in zip(axes.flat, terms):
        ke_rms = np.sqrt(np.mean(np.asarray(ke_out[key])[:, mask] ** 2, axis=1))
        qnse_rms = np.sqrt(np.mean(np.asarray(qnse_out[key])[:, mask] ** 2, axis=1))
        error = _symmetric_profile_error(ke_out[key], qnse_out[key], mask)

        ax.plot(time_h, ke_rms, label="k-epsilon RMS")
        ax.plot(time_h, qnse_rms, label="QNSE RMS", linestyle="--")
        ax.set_yscale("log")
        ax.set_xlabel("Time (h)")
        ax.set_ylabel(r"RMS magnitude (m$^2$ s$^{-3}$)")
        ax.set_title(f"{label}: activity and profile mismatch")
        ax.grid(True, alpha=0.3)

        error_ax = ax.twinx()
        error_ax.plot(time_h, error, label="symmetric profile error", linestyle=":")
        error_ax.set_ylabel("Profile error (0 identical, 1 large)")
        error_ax.set_ylim(bottom=0.0)

        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = error_ax.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2, fontsize=7, loc="best")

    fig.suptitle("Process tracking: S/B/T magnitude and k-epsilon–QNSE mismatch")
    fig.tight_layout()
    _finish_figure(fig, path, config.show_figures)

def generate_outputs(
    out: dict[str, Any],
    original_out: dict[str, Any],
    qnse_out: dict[str, Any],
    config: PhysicalNumericalConfig,
    coefficients: EpsilonCoefficients,
    qnse: QNSEParameters,
) -> Path:
    output_dir = Path(config.output_directory) / coefficients.case_name
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_epsilon_tendency_profiles(
        out, config, output_dir / "epsilon_tendency_profiles.png"
    )
    plot_tke_budget_profiles(
        out, config, output_dir / "tke_SBT_budget_profiles.png"
    )
    plot_epsilon_budget_profiles(
        out, config, output_dir / "epsilon_weighted_budget_profiles.png"
    )
    plot_time_height_diagnostics(out, config, output_dir)
    plot_misdiagnosis_checks(
        out, config, output_dir / "misdiagnosis_checks.png"
    )
    plot_reference_outputs(
        out, config, output_dir / "reference_outputs_ke_only.png"
    )

    metrics = compute_qnse_comparison_metrics(out, qnse_out, config, qnse)
    original_metrics = compute_qnse_comparison_metrics(
        original_out, qnse_out, config, qnse
    )
    plot_qnse_reference_comparison(
        out, qnse_out, config, output_dir / "qnse_reference_comparison.png"
    )
    plot_three_model_reference_comparison(
        out,
        original_out,
        qnse_out,
        config,
        output_dir / "three_model_reference_comparison.png",
    )
    plot_three_model_selected_profile_overview(
        out,
        original_out,
        qnse_out,
        config,
        output_dir / "three_model_selected_profiles_main.png",
    )
    plot_three_model_process_profile_overview(
        out,
        original_out,
        qnse_out,
        config,
        output_dir / "three_model_selected_profiles_process.png",
    )
    plot_three_model_error_evolution(
        out,
        original_out,
        qnse_out,
        config,
        qnse,
        output_dir / "three_model_error_evolution.png",
    )
    plot_three_model_process_error_evolution(
        out,
        original_out,
        qnse_out,
        config,
        output_dir / "three_model_process_error_evolution.png",
    )
    plot_epsilon_difference_profiles(
        out,
        original_out,
        qnse_out,
        config,
        output_dir / "epsilon_difference_profiles.png",
    )
    plot_qnse_selected_profiles(
        out, qnse_out, config, output_dir / "qnse_selected_turbulence_profiles.png"
    )
    plot_qnse_mean_profiles(
        out, qnse_out, config, output_dir / "qnse_selected_mean_profiles.png"
    )
    plot_qnse_error_summary(
        metrics, config, output_dir / "qnse_error_summary.png"
    )
    plot_sbt_time_height_comparison(
        out, qnse_out, config, output_dir / "sbt_time_height_both_models.png"
    )
    plot_sbt_difference_time_height(
        out, qnse_out, config, output_dir / "sbt_difference_time_height.png"
    )
    plot_sbt_selected_profile_comparison(
        out, qnse_out, config, output_dir / "sbt_selected_profile_comparison.png"
    )
    plot_sbt_tracking_summary(
        out, qnse_out, config, output_dir / "sbt_tracking_summary.png"
    )

    save_npz(out, output_dir / "ke_all_saved_fields.npz")
    save_npz(
        original_out, output_dir / "original_ke_all_saved_fields.npz"
    )
    save_npz(qnse_out, output_dir / "qnse_target_all_saved_fields.npz")
    save_profile_csvs(out, config, output_dir)
    save_time_summary_csv(out, config, output_dir / "time_summary.csv")
    save_qnse_metrics_csv(metrics, output_dir / "qnse_comparison_metrics.csv")
    save_qnse_metrics_csv(
        original_metrics, output_dir / "original_ke_qnse_comparison_metrics.csv"
    )
    write_run_summary(
        out, config, coefficients, output_dir / "run_summary.json"
    )
    return output_dir


def main() -> None:
    print("Running Somrath/Cuxart k-epsilon budget experiment")
    print(f"  k-epsilon case: {COEFFICIENTS.case_name}")
    print(
        "  epsilon coefficients: "
        f"c1={COEFFICIENTS.c1_shear}, "
        f"c2={COEFFICIENTS.c2_buoyancy}, "
        f"c3={COEFFICIENTS.c3_tke_transport}, "
        f"c4={COEFFICIENTS.c4_destruction}"
    )
    print(
        "  original epsilon coefficients: "
        f"c1={ORIGINAL_COEFFICIENTS.c1_shear}, "
        f"c2={ORIGINAL_COEFFICIENTS.c2_buoyancy}, "
        f"c3={ORIGINAL_COEFFICIENTS.c3_tke_transport}, "
        f"c4={ORIGINAL_COEFFICIENTS.c4_destruction}, "
        f"c_epsilon={ORIGINAL_COEFFICIENTS.c_epsilon_transport}"
    )
    print(f"  fixed QNSE target: {QNSE.stability_scheme}")

    original_out = run_simulation(CONFIG, ORIGINAL_COEFFICIENTS)
    out = run_simulation(CONFIG, COEFFICIENTS)
    qnse_out = run_qnse_target(CONFIG, QNSE)
    output_dir = generate_outputs(
        out, original_out, qnse_out, CONFIG, COEFFICIENTS, QNSE
    )
    metrics = compute_qnse_comparison_metrics(out, qnse_out, CONFIG, QNSE)

    print(f"Outputs saved in: {output_dir.resolve()}")
    print(
        f"Final original k-epsilon u*: "
        f"{original_out['ustar'][-1]:.6f} m s^-1"
    )
    print(f"Final modified k-epsilon u*: {out['ustar'][-1]:.6f} m s^-1")
    print(f"Final QNSE u*:              {qnse_out['ustar'][-1]:.6f} m s^-1")
    print(f"Final |u* error|:  {metrics['ustar_abs_error'][-1]:.6e} m s^-1")
    print(f"Final k normalized L2:  {metrics['k_nl2'][-1]:.6e}")
    print(f"Final Km normalized L2: {metrics['Km_nl2'][-1]:.6e}")
    mask = diagnostic_mask_from_output(out, CONFIG)
    print(
        "Final mean normalized epsilon-budget imbalance: "
        f"{mean_over_mask(out['epsilon_normalized_imbalance'], mask)[-1]:.6e}"
    )
    print(
        "Final epsilon-tendency residual RMS: "
        f"{rms_over_mask(out['epsilon_tendency_residual'], mask)[-1]:.6e}"
    )


if __name__ == "__main__":
    main()
