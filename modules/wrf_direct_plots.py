"""Five-route, WRF-referenced replay plots for the direct-WRF experiments.

The plotting functions never choose coefficients and never screen on QNSE.
The caller supplies already accepted WRF-target cases and a frozen coefficient
vector. Each case is replayed independently with 60-second saved output.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
import csv
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import somrath_cuxart_three_model_full_time_comparison as base
import WRF_case_trimodel_v4 as real
import wrf_four_model_hx_comparison as hx

STYLES = {
    "original": ("Somrath original", "#1f77b4", "--"),
    "ideal_fit": ("Modified (ideal-case fit)", "#d62728", "-."),
    "qnse_fit": ("QNSE-fit mean (new PG calibration)", "#d89000", (0, (5, 2, 1, 2))),
    "direct_wrf": ("Direct WRF fit", "#2ca02c", "-"),
    "qnse": ("QNSE (comparison only)", "#9467bd", ":"),
}
PROFILE_KEYS = ("U", "theta", "wtheta", "momentum_flux", "k", "epsilon", "Km")


def _mean_exact(arrays: list[np.ndarray]) -> np.ndarray:
    """Equal segment mean, preserving NaNs and refusing unequal array shapes."""
    return np.mean(np.stack([np.asarray(a, dtype=float) for a in arrays]), axis=0)


def _mean_optional(arrays: list[Any]) -> np.ndarray | None:
    # Never silently turn a missing diagnostic into a smaller spatial sample.
    if any(a is None for a in arrays):
        return None
    return _mean_exact(arrays)


def _same_arrays(arrays: list[Any], name: str) -> np.ndarray:
    first = np.asarray(arrays[0], dtype=float)
    if any(np.asarray(a).shape != first.shape or
           not np.allclose(a, first, equal_nan=True) for a in arrays[1:]):
        raise ValueError(f"Cannot spatially average unlike {name} grids")
    return first.copy()


def _wrf_mean(refs: list[hx.WRFFinalReference]) -> hx.WRFFinalReference:
    time_h = _same_arrays([r.time_h for r in refs], "WRF time")
    # Like-index native levels retain native sampling; no synthetic 2-m anchor.
    n_native = min(len(r.theta) for r in refs)
    return hx.WRFFinalReference(
        time_h=time_h,
        ustar=_mean_optional([r.ustar for r in refs]),
        U=_mean_exact([r.U for r in refs]),
        theta_z_native=_mean_exact([r.theta_z_native[:n_native] for r in refs]),
        theta=_mean_exact([r.theta[:n_native] for r in refs]),
        theta_surface=float(np.mean([r.theta_surface for r in refs])),
        theta_2m=float(np.mean([r.theta_2m for r in refs])),
        theta_2m_source="; ".join(sorted(set(r.theta_2m_source for r in refs))),
        k=_mean_exact([r.k for r in refs]),
        epsilon=_mean_optional([r.epsilon for r in refs]),
        Km=_mean_optional([r.Km for r in refs]),
        surface_wtheta=_mean_optional([r.surface_wtheta for r in refs]),
        surface_momentum_flux=_mean_optional([r.surface_momentum_flux for r in refs]),
        hfx_w_m2=_mean_exact([r.hfx_w_m2 for r in refs]),
        epsilon_source="; ".join(sorted(set(r.epsilon_source for r in refs))),
        km_source="; ".join(sorted(set(r.km_source for r in refs))),
        end_time_utc=refs[0].end_time_utc,
    )


def _primary_reference_fallback(case: Any, zp: np.ndarray, zs: np.ndarray) -> hx.WRFFinalReference:
    """Retain primary WRF overlays if an optional HX diagnostic cannot be read."""
    target = getattr(case, "wrf_direct_target", None)
    if target is None:
        from wrf_direct_targets import extract_target
        target = extract_target(case)
    return hx.WRFFinalReference(
        time_h=np.asarray(target.time_s, dtype=float) / 3600.0,
        ustar=np.asarray(target.surface_ustar, dtype=float),
        U=np.interp(zp, target.native_z, target.native_U, left=np.nan, right=np.nan),
        theta_z_native=np.asarray(target.native_z, dtype=float),
        theta=np.asarray(target.native_theta, dtype=float),
        theta_surface=float("nan"), theta_2m=float("nan"),
        theta_2m_source="unavailable in primary-target fallback",
        k=np.full_like(zs, np.nan), epsilon=None, Km=None,
        surface_wtheta=np.asarray(target.surface_wtheta, dtype=float),
        surface_momentum_flux=np.asarray(target.surface_momentum_flux, dtype=float),
        hfx_w_m2=np.full_like(target.time_s, np.nan, dtype=float),
        epsilon_source="unavailable (primary-target fallback)",
        km_source="unavailable (primary-target fallback)",
        end_time_utc=target.end_time_utc,
    )


def _reduce_outputs(outputs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    reduced = {}
    for name, out in outputs.items():
        reduced[name] = {
            "time_h": np.asarray(out["time_h"], dtype=float),
            "ustar": np.asarray(out["ustar"], dtype=float),
            "surface_wtheta": np.asarray(out["wtheta"], dtype=float)[:, 0],
            "surface_momentum_flux": np.asarray(out["momentum_flux"], dtype=float)[:, 0],
            **{key: np.asarray(out[key], dtype=float)[-1] for key in (*PROFILE_KEYS, "u", "v")},
        }
    return reduced


def _write_csv(path: Path, segment: str, outputs: dict, wrf: Any,
               z_primary: np.ndarray, z_secondary: np.ndarray,
               label: str, aggregation: str) -> None:
    rows = []
    def add(model, variable, sample_kind, value, time_h="", z_m="", source=""):
        rows.append(dict(segment=segment, model=model, variable=variable,
                         sample_kind=sample_kind, time_h=time_h, z_m=z_m,
                         value=float(value), source=source,
                         spatial_aggregation=aggregation))
    for model, out in outputs.items():
        name = label if model == "direct_wrf" else STYLES[model][0]
        for variable in ("ustar", "surface_wtheta", "surface_momentum_flux"):
            for t, value in zip(out["time_h"], out[variable]):
                add(name, variable, "time_series", value, t,
                    source="column MOST surface closure")
        for key in (*PROFILE_KEYS, "u", "v"):
            z = z_primary if key in ("U", "u", "v", "theta") else z_secondary
            for height, value in zip(z, out[key]):
                source = "column ending field"
                if key in ("wtheta", "momentum_flux") and height == z[0]:
                    source = "model MOST boundary flux stored at first secondary level"
                add(name, key, "ending_profile", value, out["time_h"][-1], height, source)
    if wrf is not None:
        series = [("ustar", wrf.ustar, "WRF UST or USTM"),
                  ("surface_wtheta", wrf.surface_wtheta, "WRF HFX/(rho*cp*Exner)"),
                  ("surface_momentum_flux", wrf.surface_momentum_flux, "spatial reduction of WRF UST^2"),
                  ("HFX", wrf.hfx_w_m2, "WRF HFX")]
        for key, values, source in series:
            if values is not None:
                for t, value in zip(wrf.time_h, values):
                    add("WRF", key, "time_series", value, t, 0.0, source)
        fields = [("U", z_primary, wrf.U, "WRF ending wind interpolated to model grid"),
                  ("theta", wrf.theta_z_native, wrf.theta, "WRF native mass-level T + 300 K"),
                  ("k", z_secondary, wrf.k, "WRF TKE interpolated to secondary grid"),
                  ("epsilon", z_secondary, wrf.epsilon, wrf.epsilon_source),
                  ("Km", z_secondary, wrf.Km, wrf.km_source)]
        for key, heights, values, source in fields:
            if values is not None:
                for height, value in zip(heights, values):
                    add("WRF", key, "ending_profile", value, wrf.time_h[-1], height, source)
        for key, height, value, source in [
            ("theta_surface", 0.0, wrf.theta_surface, "WRF TSK converted with PSFC"),
            ("theta_2m", 2.0, wrf.theta_2m, wrf.theta_2m_source),
        ]:
            add("WRF", key, "surface_diagnostic", value, wrf.time_h[-1], height, source)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "segment", "model", "variable", "sample_kind", "time_h", "z_m", "value",
            "source", "spatial_aggregation"])
        writer.writeheader()
        writer.writerows(rows)


def _plot(path: Path, title: str, outputs: dict, wrf: Any,
          z_primary: np.ndarray, z_secondary: np.ndarray, label: str,
          missing: list[str]) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(20, 9.5))
    handles = []
    for key, (default, color, style) in STYLES.items():
        if key not in outputs:
            continue
        name = label if key == "direct_wrf" else default
        out = outputs[key]
        axes[0, 0].plot(out["time_h"], out["ustar"], color=color,
                        linestyle=style, linewidth=2, zorder=4 if key == "direct_wrf" else 3)
        handles.append(Line2D([], [], color=color, linestyle=style, linewidth=2, label=name))
    axes[0, 0].set(title="Friction velocity", xlabel="Time since hour start (h)",
                   ylabel=r"$u_*$ (m s$^{-1}$)")
    panels = [
        (axes[0, 1], "U", z_primary, "Final wind speed", r"$U$ (m s$^{-1}$)"),
        (axes[0, 2], "theta", z_primary, "Final potential temperature", r"$\theta$ (K)"),
        (axes[0, 3], "wtheta", z_secondary, "Final heat flux", r"$w'\theta'$ (K m s$^{-1}$)"),
        (axes[1, 0], "momentum_flux", z_secondary, "Final momentum flux", r"$|\tau|$ (m$^2$ s$^{-2}$)"),
        (axes[1, 1], "k", z_secondary, "Final TKE", r"$k$ (m$^2$ s$^{-2}$)"),
        (axes[1, 2], "epsilon", z_secondary, "Final dissipation", r"$\varepsilon$ (m$^2$ s$^{-3}$)"),
        (axes[1, 3], "Km", z_secondary, "Final momentum diffusivity", r"$K_m$ (m$^2$ s$^{-1}$)"),
    ]
    for ax, variable, heights, panel_title, xlabel in panels:
        for key, out in outputs.items():
            _, color, style = STYLES[key]
            ax.plot(out[variable], heights, color=color, linestyle=style, linewidth=2,
                    zorder=4 if key == "direct_wrf" else 3)
        ax.set(title=panel_title, xlabel=xlabel, ylabel="Height (m AGL)", ylim=(0, 400))
        if variable in ("wtheta", "momentum_flux", "k", "epsilon", "Km"):
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3), useOffset=False)
    if wrf is not None:
        if wrf.ustar is not None:
            axes[0, 0].plot(wrf.time_h, wrf.ustar, "o-", color="#171717", ms=4, lw=2)
        for ax, values, heights in [(axes[0, 1], wrf.U, z_primary),
                                    (axes[1, 1], wrf.k, z_secondary),
                                    (axes[1, 2], wrf.epsilon, z_secondary),
                                    (axes[1, 3], wrf.Km, z_secondary)]:
            if values is not None and np.any(np.isfinite(values)):
                ax.plot(values, heights, "o-", color="#171717", ms=3, lw=2,
                        markevery=max(1, len(heights)//12))
            else:
                ax.text(0.03, 0.04, "WRF diagnostic unavailable", transform=ax.transAxes, fontsize=9)
        axes[0, 2].plot(wrf.theta, wrf.theta_z_native, "o", color="#171717", ms=5)
        for ax, series in [(axes[0, 3], wrf.surface_wtheta),
                            (axes[1, 0], wrf.surface_momentum_flux)]:
            if series is not None and np.isfinite(series[-1]):
                ax.plot([series[-1]], [0], "X", color="#171717", ms=10, clip_on=False)
            else:
                ax.text(0.03, 0.04, "WRF surface diagnostic unavailable", transform=ax.transAxes, fontsize=9)
        axes[1, 2].text(0.03, 0.94, "WRF source: " + wrf.epsilon_source,
                        va="top", transform=axes[1, 2].transAxes, fontsize=8)
        handles.extend([
            Line2D([], [], color="#171717", marker="o", label="WRF surface series / ending field"),
            Line2D([], [], color="#171717", marker="o", linestyle="None", label=r"WRF native $\theta$"),
            Line2D([], [], color="#171717", marker="X", linestyle="None", label="WRF surface field"),
        ])
    else:
        for ax in axes.flat:
            ax.text(0.03, 0.04, "WRF plot extraction unavailable; see hx metadata", transform=ax.transAxes, fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=4, frameon=False, fontsize=10)
    fig.suptitle(title, y=0.916, fontsize=13)
    footer = ("WRF surface X markers are independent diagnostics; the model flux bottom is its own MOST boundary value, stored at the first secondary level.\n"
              "All models use common WRF-derived inputs. QNSE is a comparison only; no QNSE quality gate is applied.")
    if missing:
        footer += "\nUnavailable model curves: " + "; ".join(missing) + " (see the HX metadata JSON)."
    fig.text(0.5, 0.01, footer, ha="center", va="bottom", fontsize=8.5)
    fig.subplots_adjust(top=0.79, bottom=0.12 if missing else 0.10, left=0.045,
                        right=0.99, hspace=0.31, wspace=0.20)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _native_wind(case: Any) -> dict[str, np.ndarray]:
    """Native endpoint geographic components; no surface anchors or extrapolation."""
    rc = case.rc
    end = real._utc_timestamp(rc.end_utc)
    with real.xr.open_dataset(real.resolve_input_path(rc.wrf_file)) as ds:
        times = real.decode_wrf_times(ds)
        exact = np.flatnonzero(times == end)
        if exact.size != 1:
            raise ValueError(f"Need exactly one WRF record at {end}")
        sel = real.wrf_spatial_selection(ds, rc)
        state = real.extract_wrf_mass_state(ds, int(exact[0]), sel)
        mask = np.asarray(sel["mask2d"], dtype=bool)
        fields = [np.asarray(state[name], dtype=float) for name in ("h_agl", "u", "v")]
        complete = np.all(np.stack([np.all(np.isfinite(field[:, mask]), axis=1)
                                    for field in fields]), axis=0)
        if not np.any(complete):
            raise ValueError("No native wind level has complete selected-cell coverage")
        height, u = real.native_spatial_profile(fields[0][complete], fields[1][complete],
                                               mask, rc.atmospheric_spatial_statistic)
        height_v, v = real.native_spatial_profile(fields[0][complete], fields[2][complete],
                                                 mask, rc.atmospheric_spatial_statistic)
        if not np.array_equal(height, height_v):
            raise ValueError("WRF native vector heights differ")
        keep = (height > 0.0) & (height <= case.config.diagnostic_height_max_m)
        if not np.any(keep):
            raise ValueError("No WRF native wind level lies within the displayed height range")
        return {"z": height[keep], "u": u[keep], "v": v[keep],
                "U": np.hypot(u[keep], v[keep])}


def _plot_vector_composite(path: Path, records: list, native: dict,
                           date: str, hour: int, end: int,
                           scored_segment_ids: set[int]) -> None:
    fig, axes = plt.subplots(len(records), 3, figsize=(12.5, 3.0 * len(records) + 1.8),
                             sharex="col", sharey=True, squeeze=False)
    present_models = set().union(*(set(row[1]) for row in records))
    for row, (segment, outputs, _, z_primary, _) in enumerate(records):
        accepted = int(segment[1:]) in scored_segment_ids
        for col, variable in enumerate(("u", "v", "U")):
            ax = axes[row, col]
            for model, out in outputs.items():
                _, color, style = STYLES[model]
                ax.plot(out[variable], z_primary, color=color, linestyle=style, lw=1.8)
            if segment in native:
                wrf = native[segment]
                ax.plot(wrf[variable], wrf["z"], "o-", color="#171717", lw=1.8, ms=3.5)
            else:
                ax.text(.03, .04, "WRF native wind unavailable", transform=ax.transAxes,
                        fontsize=8, color="#555555")
            ax.set(ylim=(0, 400))
            ax.grid(alpha=.25)
            if row == 0:
                ax.set_title({"u": "Eastward wind", "v": "Northward wind", "U": "Wind speed"}[variable])
            if col == 0:
                ax.set_ylabel(f"{segment}\nHeight (m AGL)")
                ax.text(.03, .95, "scored" if accepted else "diagnostic only; excluded from score",
                        transform=ax.transAxes, va="top", fontsize=8.5)
            if row == len(records) - 1:
                ax.set_xlabel(f"{variable} (m s$^{{-1}}$)")
    handles = [Line2D([], [], color=color, linestyle=style, lw=1.8, label=label)
               for model, (label, color, style) in STYLES.items() if model in present_models]
    handles.append(Line2D([], [], color="#171717", marker="o", lw=1.8,
                          label="WRF native mass levels"))
    fig.suptitle(f"Endpoint wind components and speed | {date} {end:02d}:00 UTC\n"
                 f"Independent {hour:02d}:00-{end:02d}:00 replays; pressure-gradient forcing", y=.992)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .955), ncol=3,
               frameon=False, fontsize=9)
    fig.text(.5, .015, "WRF profiles connect native mass-level samples only; no below-level extrapolation or 10 m anchor.\n"
             "All five coefficient / closure routes share each slice's input. QNSE is a comparison only.",
             ha="center", fontsize=8.5)
    fig.subplots_adjust(top=.90, bottom=.07, left=.08, right=.99, hspace=.16, wspace=.10)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _dimensional_surface_row(segment: str, outputs: dict, wrf: Any, *,
                             date: str, hour: int, end: int,
                             aggregation: str, included_in_score: bool) -> dict:
    """Table 5.12 definition: absolute difference after any spatial averaging."""
    row = dict(date=date, hour_start=hour, hour_end=end, segment=segment,
               spatial_aggregation=aggregation, included_in_score=included_in_score,
               comparison="Q: new QNSE-fit mean; W: new direct-WRF-fit mean")
    variables = (("ustar", "ustar", "m_s"),
                 ("surface_wtheta", "surface_wtheta", "K_m_s"),
                 ("surface_momentum_flux", "surface_momentum_flux", "m2_s2"))
    def endpoint(series):
        if series is None or not np.isfinite(np.asarray(series, dtype=float)[-1]):
            return None
        return float(np.asarray(series, dtype=float)[-1])
    for variable, reference_attr, units in variables:
        ref = endpoint(getattr(wrf, reference_attr, None)) if wrf is not None else None
        row[f"WRF_{variable}_{units}"] = ref
        for letter, model in (("Q", "qnse_fit"), ("W", "direct_wrf")):
            value = endpoint(outputs.get(model, {}).get(variable))
            row[f"{letter}_{variable}_{units}"] = value
            row[f"D_{letter}_{variable}_{units}"] = None if value is None or ref is None else abs(value - ref)
    row["complete"] = all(row[f"D_{letter}_{variable}_{units}"] is not None
                          for variable, _, units in variables for letter in ("Q", "W"))
    return row


def make_hx_for_hour(cases: list, coefficients: base.EpsilonCoefficients,
                     output_dir: Path, label: str = "Direct WRF fit",
                     include_qnse: bool = True, *,
                     qnse_coefficients: base.EpsilonCoefficients,
                     scored_segment_ids: set[int] | None = None) -> dict[str, Any]:
    """Replay four coefficient vectors, optionally QNSE, and overlay WRF.

    ``cases`` contains all prepared slices from exactly one hour, including
    diagnostic-only slices excluded by the unchanged meteorology/target gate.
    No QNSE output or QNSE-based weight is read. A comparison model failure is
    reported in metadata and never invalidates the direct-WRF coefficient set.
    The mean retains the same segments for every displayed curve: if a model
    failed on any segment its mean curve is omitted, never averaged over fewer.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not cases:
        return {"files": [], "errors": ["No WRF-valid cases supplied"], "segment_count": 0}
    windows = {(c.rc.start_utc, c.rc.end_utc) for c in cases}
    if len(windows) != 1:
        raise ValueError("make_hx_for_hour requires cases from exactly one UTC hour")
    real.install_real_case_surface_layer()
    date = str(cases[0].rc.start_utc)[:10]
    hour = int(cases[0].hour_start)
    end = int(cases[0].hour_end)
    stem = f"hx_{date}_{hour:02d}_{end:02d}"
    coefficient_sets = {
        "original": base.ORIGINAL_COEFFICIENTS,
        "ideal_fit": base.COEFFICIENTS,
        "qnse_fit": qnse_coefficients,
        "direct_wrf": coefficients,
    }
    supplied_ids = {int(case.segment_id) for case in cases}
    if scored_segment_ids is None:
        scored_segment_ids = supplied_ids
    else:
        scored_segment_ids = set(scored_segment_ids)
    if not scored_segment_ids <= supplied_ids:
        raise ValueError("Scored segment IDs must belong to the supplied HX cases.")
    metadata: dict[str, Any] = {
        "date": date, "hour_start": hour, "hour_end": end,
        "segment_count": len(cases), "segments": [int(c.segment_id) for c in cases],
        "label": label, "include_qnse": include_qnse, "save_interval_s": 60.0,
        "coefficients": {key: asdict(value) for key, value in coefficient_sets.items()},
        "files": [], "errors": [], "dimensional_surface_comparison": [],
        "native_wind_profiles": {},
        "selection": "All prepared S1-S5 slices; score exclusions remain diagnostic-only, no QNSE gate",
        "scored_segments": sorted(scored_segment_ids),
        "diagnostic_only_segments": sorted(supplied_ids - scored_segment_ids),
        "meteorological_gate": {str(c.segment_id): {"accepted": bool(c.stable_gate),
                               "reason": c.stable_gate_reason} for c in cases},
        "mean_rule": "Equal segment mean on the identical full segment set; omit any model missing on any segment",
        "flux_note": "WRF surface markers are diagnostics, not prescribed model flux boundary conditions",
    }
    records, native_wind = [], {}
    for case in sorted(cases, key=lambda c: c.segment_id):
        segment = f"S{case.segment_id}"
        outputs = {}
        config = replace(case.config, save_interval_s=60.0, show_figures=False)
        rc = replace(case.rc, save_interval_s=60.0)
        for key, vector in coefficient_sets.items():
            try:
                outputs[key] = real.run_kepsilon_real(config, vector, case.real_input, rc)
            except Exception as exc:
                metadata["errors"].append(f"{segment} {key}: {type(exc).__name__}: {exc}")
                warnings.warn(metadata["errors"][-1])
        if include_qnse:
            try:
                outputs["qnse"] = real.run_qnse_real(config, base.QNSE, case.real_input, rc)
            except Exception as exc:
                metadata["errors"].append(f"{segment} qnse: {type(exc).__name__}: {exc}")
                warnings.warn(metadata["errors"][-1])
        if outputs:
            first = next(iter(outputs.values()))
            zp = np.asarray(first["z_primary"], dtype=float)
            zs = np.asarray(first["z_secondary"], dtype=float)
        else:
            metadata["errors"].append(f"{segment}: all replay models failed; WRF reference only")
            grid = base.build_grid(config)
            zp = np.asarray(grid.z_primary, dtype=float)
            zs = np.asarray(grid.z_secondary, dtype=float)
        try:
            wrf = hx.extract_wrf_final_reference(rc, zp, zs)
        except Exception as exc:
            metadata["errors"].append(f"{segment} full WRF plot extraction: {type(exc).__name__}: {exc}; using primary-target fallback")
            warnings.warn(metadata["errors"][-1])
            try:
                wrf = _primary_reference_fallback(case, zp, zs)
            except Exception as fallback_exc:
                wrf = None
                metadata["errors"].append(f"{segment} WRF primary fallback: {type(fallback_exc).__name__}: {fallback_exc}")
                warnings.warn(metadata["errors"][-1])
        reduced = _reduce_outputs(outputs)
        expected = list(coefficient_sets) + (["qnse"] if include_qnse else [])
        missing = [STYLES[key][0] for key in expected if key not in outputs]
        status = "included in score" if case.segment_id in scored_segment_ids else "diagnostic only; excluded from score"
        title = (f"Direct-WRF frozen replay | {date} {hour:02d}-{end:02d} UTC\n"
                 f"{segment}: {case.lon_min:.3f}-{case.lon_max:.3f} E | {status}")
        png = output_dir / f"{stem}_{segment}.png"
        csv_path = output_dir / f"{stem}_{segment}.csv"
        _plot(png, title, reduced, wrf, zp, zs, label, missing)
        _write_csv(csv_path, segment, reduced, wrf, zp, zs, label, "single segment")
        metadata["files"].extend([str(png), str(csv_path)])
        records.append((segment, reduced, wrf, zp, zs))
        metadata["dimensional_surface_comparison"].append(_dimensional_surface_row(
            segment, reduced, wrf, date=date, hour=hour, end=end, aggregation="single segment",
            included_in_score=case.segment_id in scored_segment_ids))
        try:
            native_wind[segment] = _native_wind(case)
            metadata["native_wind_profiles"][segment] = {
                key: value.tolist() for key, value in native_wind[segment].items()}
        except Exception as exc:
            metadata["errors"].append(f"{segment} native wind: {type(exc).__name__}: {exc}")
            warnings.warn(metadata["errors"][-1])
    vector_png = output_dir / f"wind_vectors_{date}_{hour:02d}_{end:02d}.png"
    _plot_vector_composite(vector_png, records, native_wind, date, hour, end, scored_segment_ids)
    metadata["files"].extend([str(vector_png), str(vector_png.with_suffix(".pdf"))])
    # Keep the paper's spatial_mean on the scoring population. If a slice was
    # excluded by the unchanged gate, also provide the complete diagnostic mean.
    mean_groups = [("spatial_mean", [r for r in records if int(r[0][1:]) in scored_segment_ids],
                    "WRF target / meteorology accepted segments")]
    if supplied_ids != scored_segment_ids:
        mean_groups.append(("spatial_mean_all_slices", records, "all prepared slices; diagnostic only"))
    for suffix, selected_records, sample_label in mean_groups:
        if not selected_records:
            metadata["errors"].append(f"{suffix}: no segments in this population")
            continue
        zp = _same_arrays([r[3] for r in selected_records], "primary-height")
        zs = _same_arrays([r[4] for r in selected_records], "secondary-height")
        common_models = set.intersection(*(set(r[1]) for r in selected_records))
        mean_outputs = {}
        for model in STYLES:
            if model not in common_models:
                continue
            model_records = [r[1][model] for r in selected_records]
            time_h = _same_arrays([r["time_h"] for r in model_records], "model time")
            mean_outputs[model] = {key: _mean_exact([r[key] for r in model_records])
                                   for key in model_records[0] if key != "time_h"}
            mean_outputs[model]["time_h"] = time_h
        refs = [r[2] for r in selected_records]
        try:
            mean_wrf = _wrf_mean(refs) if all(r is not None for r in refs) else None
        except Exception as exc:
            mean_wrf = None
            metadata["errors"].append(f"{suffix} WRF mean: {type(exc).__name__}: {exc}")
        expected = list(coefficient_sets) + (["qnse"] if include_qnse else [])
        missing = [STYLES[key][0] for key in expected if key not in mean_outputs]
        segments_text = ", ".join(r[0] for r in selected_records)
        title = (f"Direct-WRF frozen replay | {date} {hour:02d}-{end:02d} UTC\n"
                 f"Equal-segment mean: {segments_text} | {sample_label}")
        png = output_dir / f"{stem}_{suffix}.png"
        csv_path = output_dir / f"{stem}_{suffix}.csv"
        _plot(png, title, mean_outputs, mean_wrf, zp, zs, label, missing)
        _write_csv(csv_path, suffix, mean_outputs, mean_wrf, zp, zs, label,
                   f"equal segment mean: {segments_text}; {sample_label}")
        metadata["files"].extend([str(png), str(csv_path)])
        metadata["dimensional_surface_comparison"].append(_dimensional_surface_row(
            suffix, mean_outputs, mean_wrf, date=date, hour=hour, end=end,
            aggregation=f"equal-segment means: {segments_text}",
            included_in_score=suffix == "spatial_mean"))
    meta_path = output_dir / f"{stem}_metadata.json"
    metadata["files"].append(str(meta_path))
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata
