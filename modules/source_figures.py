"""Recreate WRF source diagnostics and screening without running the column.

The downstream experiment corridor is fixed by the experiment configuration.
The reproduced Chapter 4 rankings are diagnostic outputs and never replace it.
All prescribed geostrophic curves are read from the shared pressure-gradient
adapter, exactly as in calibration and frozen evaluation.
"""
from __future__ import annotations

import contextlib
import importlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


def _save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _native(settings, output, segments):
    native = importlib.import_module("wrf_native_inputs")
    native.START_HOUR_UTC = int(settings.get("first_hour", 17))
    native.END_HOUR_UTC = int(settings.get("last_hour", 22))
    native.TARGET_LATITUDE = float(settings["corridor"]["target_lat"])
    native.LAT_HALF_WIDTH_CELLS = int(settings["corridor"]["latitude_band_half_width_cells"])
    native.SEGMENTS = segments
    native.PLOT_INDIVIDUAL_VARIABLES = bool(settings.get("individual_variable_figures", False))
    records, reference_frames = [], []
    for day, case in enumerate(settings["cases"], 1):
        day_dir = output / f"day{day}"
        native.WRF_CASES = [(str(case["wrf"]), case["date"])]
        native.OUTPUT_DIR = day_dir / "native"
        native.extract()
        mass, diagnostics, surface = native.load_extracted_csv(native.OUTPUT_DIR)
        reference_frames.append((native.build_common_profiles(mass, diagnostics), mass, diagnostics, surface))
    joint_reference = tuple(pd.concat([frames[index] for frames in reference_frames], ignore_index=True)
                            for index in range(4))
    for day, case in enumerate(settings["cases"], 1):
        day_dir = output / f"day{day}"
        _, intervals, _ = native.analyse_and_plot(day_dir / "native", day_dir / "analysis",
                                                 limits_reference=joint_reference)
        hour21 = intervals.time_start_utc.str.contains("T21:00:00")
        hour22 = intervals.time_end_utc.str.contains("T22:00:00")
        records.append(intervals.loc[hour21 & hour22])
        stamp = pd.Timestamp(case["date"]) + pd.Timedelta(hours=22)
        label = stamp.strftime("%Y%m%d_%H%M%S_UTC")
        for suffix in ("png", "pdf"):
            figure = day_dir / "analysis" / "figures" / label / f"wrf_hx_{label}.{suffix}"
            if figure.is_file():
                shutil.copy2(figure, output / "figures" / figure.name)
    combined = pd.concat(records, ignore_index=True)
    combined.to_csv(output / "wrf_21_22_changes.csv", index=False, encoding="utf-8-sig")
    return combined


def _prepare_forcing(settings, output, segments):
    real = importlib.import_module("WRF_case_trimodel_v4")
    base = importlib.import_module("somrath_cuxart_three_model_full_time_comparison")
    import xarray as xr
    rows, cell_rows, initial_cases = [], [], []
    for day, case in enumerate(settings["cases"], 1):
        t00 = None
        with xr.open_dataset(case["wrf"], decode_times=False, mask_and_scale=True) as ds:
            if "T00" in ds:
                da = ds["T00"]
                if "Time" in da.dims:
                    times = real.decode_wrf_times(ds)
                    target = pd.Timestamp(case["date"], tz="UTC") + pd.Timedelta(hours=settings.get("first_hour", 17))
                    indices = np.flatnonzero(times == target)
                    if len(indices) != 1:
                        raise ValueError(f"Cannot match T00 audit time {target}")
                    da = da.isel(Time=int(indices[0]))
                values = np.asarray(da.values, dtype=float)
                if values.size == 1 and np.isfinite(values).all():
                    t00 = float(values.reshape(-1)[0])
        for sid, (west, east) in segments.items():
            # Matches the non-overlapping boundary convention in walkforward.
            lower = west if sid == "S1" else west + 1.0e-7
            rc = real.RealCaseConfig(
                wrf_file=str(case["wrf"]),
                era5_mnth_roughness_file=str(settings["era5_mnth"]),
                era5_moda_roughness_file=str(settings["era5_moda"]),
                start_utc=f"{case['date']} {int(settings.get('first_hour', 17)):02d}:00:00",
                end_utc=f"{case['date']} {int(settings.get('last_hour', 22)):02d}:00:00",
                target_lat_deg=float(settings["corridor"]["target_lat"]),
                lon_min_deg=lower, lon_max_deg=east,
                lat_half_width_cells=int(settings["corridor"]["latitude_band_half_width_cells"]),
                large_scale_wind_reference_height_m=float(settings.get("reference_height_m", 400.0)),
            )
            cfg, inputs = real.prepare_real_case(rc)
            initial_cases.append((case["date"], sid, cfg, inputs, t00))
            for index, timestamp in enumerate(inputs.forcing_time_utc):
                identity = dict(date=case["date"], segment=sid,
                                time_utc=pd.Timestamp(timestamp).strftime("%Y-%m-%dT%H:%M:%S"))
                row = dict(**identity, theta_surface_K=float(inputs.surface_theta_k[index]),
                           ug_m_s=float(inputs.ug_proxy_m_s[index]),
                           vg_m_s=float(inputs.vg_proxy_m_s[index]),
                           z0_era5_m=float(inputs.z0_m[index]), f_cor_s_1=float(cfg.f_cor),
                           reference_height_agl_m=rc.large_scale_wind_reference_height_m)
                rows.append(row)
                details = inputs.metadata["geostrophic_pressure_gradient_records"][index]
                # Keep every pressure-stencil quantity, without duplicating
                # nested arrays in the compact forcing timeline CSV.
                cell_rows.append(dict(**identity, pressure_gradient=details))
        pd.DataFrame([row for row in rows if row["date"] == case["date"]]).to_csv(
            output / f"day{day}" / "prescribed_forcing.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(output / "prescribed_forcing.csv", index=False, encoding="utf-8-sig")
    _write_json(output / "pressure_gradient_stencils.json", cell_rows)
    _theta_audit(initial_cases, base, output / "figures" / "wrf_theta_reference_qc")
    return rows


def _visible_profile_x_values(x, z, lower, upper):
    """Return x values of a polyline clipped to the displayed height interval.

    Axis limits must ignore off-screen native levels, but include the exact
    linear intersections with the lower/upper plot boundaries.  Finite runs
    remain separate: missing values must not create a new line segment.
    The original arrays are neither truncated nor changed.
    """
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    if x.ndim != 1 or z.ndim != 1 or x.shape != z.shape:
        raise ValueError("A profile requires matching one-dimensional x and z arrays.")
    if not np.isfinite([lower, upper]).all() or lower > upper:
        raise ValueError("The visible height interval must be finite and ordered.")
    finite = np.isfinite(x) & np.isfinite(z)
    values = x[finite & (z >= lower) & (z <= upper)].tolist()
    for index in np.flatnonzero(finite[:-1] & finite[1:]):
        z0, z1 = z[index:index + 2]
        if z0 == z1:
            continue
        for boundary in (lower, upper):
            if min(z0, z1) <= boundary <= max(z0, z1):
                weight = (boundary - z0) / (z1 - z0)
                values.append(float(x[index] + weight * (x[index + 1] - x[index])))
    return np.asarray(values, dtype=float)


def _theta_audit(cases, base, stem):
    dates = list(dict.fromkeys(item[0] for item in cases))
    segments = list(dict.fromkeys(item[1] for item in cases))
    fig, axes = plt.subplots(len(dates), len(segments), figsize=(3.2*len(segments), 4.1*len(dates)),
                             sharey=True, squeeze=False)
    handles, visible_values, payload_arrays, payload_cases = {}, [], {}, []
    for case_index, (date, segment, cfg, inputs, t00) in enumerate(cases):
        ax = axes[dates.index(date), segments.index(segment)]
        z = base.build_grid(cfg).z_primary
        handles["Native WRF: T + 300 K"] = ax.plot(inputs.initial_native_theta_k,
                inputs.initial_native_height_m, color="#0072B2", marker="o", ms=3,
                label="Native WRF: T + 300 K")[0]
        handles["Column initial profile"] = ax.plot(inputs.initial_theta, z,
                color="#009E73", ls="--", label="Column initial profile")[0]
        profiles = [(inputs.initial_native_theta_k, inputs.initial_native_height_m),
                    (inputs.initial_theta, z)]
        if t00 is not None and abs(t00-300.0) > 1.0e-8:
            handles["T + T00: audit only"] = ax.plot(inputs.initial_native_theta_k + t00 - 300.0,
                    inputs.initial_native_height_m, color="#D55E00", ls=":", label="T + T00: audit only")[0]
            profiles.append((inputs.initial_native_theta_k + t00 - 300.0,
                             inputs.initial_native_height_m))
        ax.scatter([inputs.surface_theta_k[0]], [0], marker="D", color="#333333", s=22, clip_on=False)
        ax.scatter([inputs.wrf_theta2_k[0]], [2], marker="v", color="#333333", s=22, clip_on=False)
        ax.set(title=f"{date} | {segment}", xlabel=r"$\theta$ (K)", ylim=(0, cfg.domain_height_m))
        ax.grid(alpha=.2)
        if segments.index(segment) == 0:
            ax.set_ylabel("Height (m AGL)")
        for theta, height in profiles:
            visible_values.extend(_visible_profile_x_values(theta, height, 0.0, cfg.domain_height_m))
        for theta, height in ((inputs.surface_theta_k[0], 0.0), (inputs.wrf_theta2_k[0], 2.0)):
            if np.isfinite(theta) and 0.0 <= height <= cfg.domain_height_m:
                visible_values.append(float(theta))

        # Preserve exact plotting inputs, including off-screen native levels,
        # so future figure-only changes do not require another WRF extraction.
        prefix = f"case_{case_index:02d}"
        arrays = dict(native_height_m=inputs.initial_native_height_m,
                      native_theta_K=inputs.initial_native_theta_k,
                      column_height_m=z, column_theta_K=inputs.initial_theta,
                      surface_theta_K=[inputs.surface_theta_k[0]],
                      theta_2m_K=[inputs.wrf_theta2_k[0]])
        for name, values in arrays.items():
            payload_arrays[f"{prefix}_{name}"] = np.array(values, copy=True)
        payload_cases.append(dict(array_prefix=prefix, date=str(date), segment=str(segment),
                                  domain_height_m=float(cfg.domain_height_m),
                                  t00_K=None if t00 is None else float(t00)))

    if not visible_values:
        raise ValueError("The theta audit contains no finite values in its displayed height range.")
    visible_min, visible_max = float(np.min(visible_values)), float(np.max(visible_values))
    padding = max(0.5, 0.05 * (visible_max - visible_min))
    limits = (float(np.floor(visible_min - padding)), float(np.ceil(visible_max + padding)))
    for ax in axes.flat:
        ax.set_xlim(*limits)
        ax.xaxis.set_major_locator(MultipleLocator(5.0))
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stem.with_suffix(".npz"), **payload_arrays)
    _write_json(stem.with_suffix(".json"), dict(
        schema_version=1, figure="WRF potential-temperature reconstruction audit",
        cases=payload_cases, shared_theta_limits_K=list(limits), major_tick_interval_K=5.0,
        limits_method="Finite visible polyline values, including height-boundary intersections "
                      "and surface/2m anchors; T+T00 audit curve retained; shared across all panels.",
        array_note="Exact plotting inputs, including all native levels; no digitisation or resampling."))
    fig.legend(handles=list(handles.values()), labels=list(handles), ncol=3, loc="upper center",
               bbox_to_anchor=(.5, .99), frameon=False)
    fig.text(.5, .02, "Initial stored UTC record; diamonds: surface; downward triangles: 2 m air. "
             "The T00 curve is an audit counterfactual and is never a model input.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .94))
    _save(fig, stem)


def _combined_inputs(settings, output, segments, forcing):
    plots = importlib.import_module("plot_wrf_ch5_inputs")
    dates = tuple(case["date"] for case in settings["cases"])
    plots.DATES = dates
    plots.SEGMENTS = tuple(segments)
    plots.PROFILE_SEGMENTS = tuple(segments)
    plots.HOURS = tuple(range(int(settings.get("first_hour", 17)), int(settings.get("last_hour", 22)) + 1))
    plots.LATITUDE = float(settings["corridor"]["target_lat"])
    plots.LAT_HALF_WIDTH_CELLS = int(settings["corridor"]["latitude_band_half_width_cells"])
    plots.LON_EDGES = [bounds[0] for bounds in segments.values()] + [list(segments.values())[-1][1]]
    plots.DATE_COLORS = dict(zip(dates, ("#0072B2", "#D55E00")))
    label = "_".join(date.replace("-", "") for date in dates)
    plots.BASENAMES = (f"wrf_external_conditions_{label}", f"wrf_surface_state_exchange_{label}",
                       f"wrf_native_profiles_21_22_{label}")
    manifest = dict(warnings=[], figures=[], notes=[
        "Prescribed geostrophic wind is diagnosed by the shared pressure-gradient adapter.",
        "Native 400 m actual wind remains a source diagnostic, never the prescribed geostrophic wind.",
        "All S1-S5 appear regardless of later calibration/reference QC gates.",
        "All hourly native HX sheets use the previous available hour as dashed comparison.",
    ])
    surfaces, profiles = plots.load_raw([case["wrf"] for case in settings["cases"]], manifest)
    lookup = plots.validate(surfaces, profiles, manifest)
    prescribed = {(row["time_utc"], row["segment"]): row for row in forcing}
    for row in surfaces:
        item = prescribed[(row["time_utc"], row["segment"])]
        # The actual prescribed surface theta must match the independently
        # extracted diagnostic to roundoff on the same selected cell mask.
        if not np.isclose(row["theta_surface_K"], item["theta_surface_K"], atol=1e-9, rtol=1e-11):
            raise ValueError(f"Surface input mismatch between extractor and adapter: {row['time_utc']} {row['segment']}")
        row.update({key: item[key] for key in ("ug_m_s", "vg_m_s", "z0_era5_m")})
    pd.DataFrame(surfaces).to_csv(output / "surface_and_forcing_records.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(profiles).to_csv(output / "native_mean_profiles.csv", index=False, encoding="utf-8-sig")
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":10, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False}):
        plots.plot_timelines(surfaces, ("theta_surface_K", "ug_m_s", "vg_m_s"),
                             (r"Surface $\theta_s$ (K)", r"Pressure-gradient $u_g$ (m s$^{-1}$)",
                              r"Pressure-gradient $v_g$ (m s$^{-1}$)"),
                             plots.BASENAMES[0], output / "figures", manifest, plt, Line2D)
        plots.plot_timelines(surfaces, plots.OPTIONAL[:-1],
                             (r"$\theta_{2m}-\theta_s$ (K)", r"10 m wind (m s$^{-1}$)",
                              r"WRF $u_*$ (m s$^{-1}$)", r"WRF HFX (W m$^{-2}$)"),
                             plots.BASENAMES[1], output / "figures", manifest, plt, Line2D)
        plots.plot_profiles(lookup, output / "figures", manifest, plt, Line2D)
    _write_json(output / "input_figure_manifest.json", plots.json_safe(manifest))


def _screening(settings, output):
    """Same source criteria and ranking; only paper-relevant figures emitted."""
    macro = importlib.import_module("wrf_sbl_macro_local_v2")
    focused = importlib.import_module("s4_detailed_screening")
    screen = output / "screening"
    screen.mkdir(exist_ok=True)
    paths = [Path(case["wrf"]) for case in settings["cases"]]
    macro.WRF_FILES = paths
    macro.OUTPUT_DIR = screen
    focused.WRF_FILES = paths
    focused.OUTPUT_DIR = screen
    focused.S4_TARGET_LAT_DEG = float(settings["corridor"]["target_lat"])
    focused.S4_HALF_WIDTH_CELLS = int(settings["corridor"]["latitude_band_half_width_cells"])
    ds, times = macro.open_wrf_files(paths)
    try:
        terrain = macro.build_macro_terrain_fields(ds)
        slices = macro.build_macro_slices(terrain)
        macro.slice_summary_dataframe(slices, terrain).to_csv(screen / "macro_slice_summary.csv", index=False)
        macro.plot_peninsula_terrain_and_slices(terrain, slices,
                         output / "figures" / "wrf_macro_latitude_slice_screening.png")
        chosen = min(slices, key=lambda item: abs(item.target_lat-focused.S4_TARGET_LAT_DEG))
        fields = macro.load_surface_fields(ds, times)
        macro.plot_macro_slice_timeseries(chosen, terrain, fields, times,
                         output / "figures" / "wrf_macro_slice_s4_time_screening.png")
        # The focused S4 source uses the actual thesis 0.03 K h-1 gate and
        # multi-duration 5--10 h search; macro v2's preliminary 0.05 gate
        # is not substituted into this ranking.
        geom = focused.build_s4_geometry(ds)
        segments = focused.s4_macro_segment_table(geom)
        segments.to_csv(screen / "S4_macro_segments.csv", index=False)
        if segments.empty:
            raise ValueError("The original focused terrain criteria produce no S4 macro segment.")
        focused.plot_s4_map(geom, segments, output / "figures" / "wrf_macro_slice_s4_location.png")
        fields = focused.load_surface_fields(ds, times)
        vertical = focused.load_s4_vertical(ds, geom)
        vertical_metrics = focused.compute_vertical_time_lon_metrics(vertical, geom)
        diagnostic = focused.build_time_lon_diagnostics(fields, vertical_metrics, geom)
        focused.export_time_lon_long_table(diagnostic, geom, times, screen / "S4_time_longitude_diagnostics.csv")
        focused.generate_all_hovmollers(diagnostic, geom, times, screen / "hovmoller")
        candidates = focused.search_s4_candidates(fields, vertical_metrics, geom, times)
        candidates.to_csv(screen / "S4_all_window_candidates.csv", index=False)
        ranked = focused.deduplicate_candidates(candidates) if not candidates.empty else candidates
        ranked.to_csv(screen / "S4_unique_ranked_candidates.csv", index=False)
        ranked.head(focused.TOP_N_CANDIDATES).to_csv(screen / "S4_top_candidates.csv", index=False)
        for _, segment in segments.iterrows():
            mask = focused.candidate_mask_2d(geom, int(segment["i0"]), int(segment["i1_inclusive"]))
            ts = focused.regional_time_series_for_mask(fields, mask, times)
            ts.to_csv(screen / f"macro_segment_{int(segment['macro_segment_id']):02d}_timeseries.csv", index=False)
        parameters = {key: value for key, value in vars(focused).items()
                      if key.isupper() and isinstance(value, (str, bool, float, int, list, tuple))}
        _write_json(screen / "screening_parameters.json", dict(parameters=parameters,
            theta_reconstruction="T + 300 K, never dataset T00",
            downstream_corridor="Fixed by experiment configuration; rankings do not change calibration cells.",
            candidate_count=len(candidates), distinct_candidate_count=len(ranked),
            plotting_time_zone="Asia/Riyadh (UTC+3); formatter timezone explicit"))
        return {"candidate_count":len(candidates), "distinct_candidate_count":len(ranked)}
    finally:
        ds.close()


def run(settings, package_root):
    """Run with resolved paths supplied by the top-level experiment driver."""
    package_root = Path(package_root)
    modules = str(package_root / "modules")
    if modules not in sys.path:
        sys.path.insert(0, modules)
    output = Path(settings["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)
    if len(settings["cases"]) != 2 or int(settings["corridor"]["n_segments"]) != 5:
        raise ValueError("The paper source-figure layout requires two dates and S1--S5.")
    edges = np.linspace(float(settings["corridor"]["lon_min"]), float(settings["corridor"]["lon_max"]), 6)
    segments = {f"S{index+1}": (float(edges[index]), float(edges[index+1])) for index in range(5)}
    print("Source diagnostics: both dates, S1--S5; details in source_figures.log", flush=True)
    with (output / "source_figures.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        intervals = _native(settings, output, segments)
        forcing = _prepare_forcing(settings, output, segments)
        _combined_inputs(settings, output, segments, forcing)
        screening = _screening(settings, output) if settings.get("run_screening", True) else {"status":"disabled by configuration"}
    figures = sorted(str(path.relative_to(output)) for path in output.rglob("*.png"))
    manifest = dict(stage="source_figures", status="complete", dates=[case["date"] for case in settings["cases"]],
                    segments=list(segments), hours=list(range(settings.get("first_hour",17), settings.get("last_hour",22)+1)),
                    forcing_source="WRF horizontal pressure gradient at constant MSL within each stencil",
                    all_hx_segments="S1,S2,S3,S4,S5", profile_comparison="previous available hour of the same UTC day",
                    screening=screening, figures=figures, quantitative_21_22_rows=len(intervals))
    _write_json(output / "source_figures_manifest.json", manifest)
    print(f"Source diagnostics complete: {len(figures)} PNG figures; {output}", flush=True)
    return manifest
