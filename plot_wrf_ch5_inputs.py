"""Generate three Chapter 5 figures from WRF files or extractor CSV tables.

Spyder: edit WRF_FILES / CSV_DIR / OUTPUT_DIR below, then run this file.
CLI examples:
  python plot_wrf_ch5_inputs.py --csv-dir wrf_inputs_all_times_2024-01-01_2024-01-02
  python plot_wrf_ch5_inputs.py --wrf day1.nc day2.nc --output-dir generated_wrf_figures

CSV mode requires only numpy and matplotlib. Raw NetCDF mode also requires
xarray and a NetCDF backend (netCDF4 or h5netcdf). All relative paths resolve
against this script's directory. No model integrations or budgets are computed.
"""
from pathlib import Path
import argparse
import csv
import json
import sys
import warnings

import numpy as np

# ==================== EDIT HERE FOR SPYDER ====================
WRF_FILES = [
    r"wrfout_d01_2024-01-01_00_00_00_trimmed.nc",
    r"wrfout_d01_2024-01-02_00_00_00_trimmed.nc",
]
CSV_DIR = None  # e.g. r"D:\WRF\wrf_inputs_all_times_2024-01-01_2024-01-02"
OUTPUT_DIR = "generated_wrf_figures"  # must not be figures or inside figures
DATES = ("2024-01-01", "2024-01-02")
SEGMENTS = ("S1", "S2", "S3", "S4", "S5")
PROFILE_SEGMENTS = SEGMENTS
HOURS = (17, 18, 19, 20, 21, 22)
LATITUDE = 20.0
LAT_HALF_WIDTH_CELLS = 1
LON_EDGES = [47.2, 48.1, 49.0, 49.9, 50.8, 51.7]
DPI = 300
# =============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
BASENAMES = (
    "wrf_external_conditions_20240101_20240102",
    "wrf_surface_state_exchange_20240101_20240102",
    "wrf_native_profiles_21_22_20240101_20240102",
)
COLORS = {"S1": "#0072B2", "S2": "#D55E00", "S3": "#009E73",
          "S4": "#CC79A7", "S5": "#6D5900"}
DATE_COLORS = {"2024-01-01": "#0072B2", "2024-01-02": "#D55E00"}
OPTIONAL = ("theta2_minus_surface_K", "U10_m_s", "UST", "HFX", "k_m2_s2")
CRITICAL = ("theta_surface_K", "u400_m_s", "v400_m_s")
NOTES = [
    "Dates are decoded from WRF Times or CSV time_utc, never inferred from filenames.",
    "Profiles are equal-cell means by native mass-level index; not 6.25 m solver initial profiles.",
    "Wind speed is the magnitude of mean u/v, not the mean of individual cell wind speeds.",
    "400 m u/v: interpolate inside each column first, then average, without extrapolation.",
    "theta=T+300 K; surface theta uses TSK*(100000/PSFC)**(287/1004) per cell before averaging.",
    "UST and HFX are WRF diagnostics, not prescribed column flux boundary conditions.",
    "WRF ZNT is not ERA5 roughness. ERA5 z0 must be supplied and documented separately.",
    "Figures describe source conditions; they do not identify the cause of model turbulence collapse.",
    "Native-layer heights vary with time; no fixed-height tendency or physical budget is inferred.",
    "Markers denote stored records; lines join records only and do not imply sub-hourly WRF output.",
    "AST is UTC+3: 17-22 UTC spans 20-01 AST and crosses local midnight.",
]


# Extraction definitions retained from extract_wrf_inputs_data_only.py.
# xarray is imported only when raw NetCDF input is requested.
def wrf_times(ds):
    if "Times" in ds:
        raw = np.asarray(ds["Times"].values)
        def text(row):
            return "".join(x.decode() if isinstance(x, bytes) else str(x)
                           for x in np.asarray(row).reshape(-1)).strip("\x00 ").replace("_", "T")
        return np.array([text(row) for row in raw], dtype="datetime64[s]")
    decoded = xr.decode_cf(ds)
    for key in ("Time", "XTIME", "time"):
        if key in decoded and np.issubdtype(decoded[key].dtype, np.datetime64):
            return np.asarray(decoded[key].values, dtype="datetime64[s]")
    start = ds.attrs.get("SIMULATION_START_DATE", ds.attrs.get("START_DATE"))
    if "XTIME" in ds and start:
        # Native WRF XTIME is minutes since simulation start.
        return (np.datetime64(str(start).replace("_", "T"), "s")
                + np.rint(np.asarray(ds.XTIME.values) * 60).astype("timedelta64[s]"))
    raise ValueError("无法解码WRF时间；需要Times，或可解码的Time/XTIME。")


def field(ds, name, ti, js=None, ins=None):
    a = ds[name]
    selection = {"Time": ti} if "Time" in a.dims else {}
    for dim in a.dims:
        if js is not None and dim in ("south_north", "south_north_stag"):
            selection[dim] = slice(js.start, js.stop + (dim.endswith("_stag")))
        if ins is not None and dim in ("west_east", "west_east_stag"):
            selection[dim] = slice(ins.start, ins.stop + (dim.endswith("_stag")))
    return np.asarray(a.isel(selection).values, dtype=float)


def select_cells(ds, sid, ti):
    lat, lon = field(ds, "XLAT", ti), field(ds, "XLONG", ti)
    lon = (lon + 180) % 360 - 180
    center = int(np.nanargmin(abs(np.nanmedian(lat, axis=1) - LATITUDE)))
    js = slice(max(0, center - LAT_HALF_WIDTH_CELLS),
               min(lat.shape[0], center + LAT_HALF_WIDTH_CELLS + 1))
    lo, hi = LON_EDGES[sid - 1:sid + 1]
    lower = lo + (1e-7 if sid > 1 else 0)  # same shared-edge convention as earlier selection
    columns = np.where(np.any((lon[js] >= lower) & (lon[js] <= hi), axis=0))[0]
    if not columns.size:
        raise ValueError(f"S{sid}范围内没有WRF格点。")
    ins = slice(int(columns.min()), int(columns.max()) + 1)
    lat, lon = lat[js, ins], lon[js, ins]
    mask = (lon >= lower) & (lon <= hi)
    if "LANDMASK" in ds:
        mask &= field(ds, "LANDMASK", ti, js, ins) >= .5
    if not mask.any():
        raise ValueError(f"S{sid}没有符合条件的陆地格点。")
    info = dict(segment=f"S{sid}", requested_lon=[lo, hi], cell_count=int(mask.sum()),
                actual_lon=[float(lon[mask].min()), float(lon[mask].max())],
                actual_lat=[float(lat[mask].min()), float(lat[mask].max())],
                land_only="LANDMASK" in ds)
    cells = [dict(segment=f"S{sid}", j=int(j+js.start), i=int(i+ins.start),
                  latitude=float(lat[j, i]), longitude=float(lon[j, i])) for j, i in zip(*np.where(mask))]
    return js, ins, mask, info, cells


def mean(a, mask):
    values = np.asarray(a)[..., mask]
    finite = np.isfinite(values)
    return np.divide(np.where(finite, values, 0).sum(axis=-1), finite.sum(axis=-1),
                     out=np.full(values.shape[:-1], np.nan), where=finite.sum(axis=-1) > 0)


def extract(ds, ti, selection):
    js, ins, mask = selection[:3]
    read = lambda key: field(ds, key, ti, js, ins)
    zw = (read("PH") + read("PHB")) / 9.81 - read("HGT")[None, :, :]
    z = .5 * (zw[:-1] + zw[1:])
    theta = read("T") + 300.0  # fixed WRF perturbation reference; do not use T00
    u, v = read("U"), read("V")
    u, v = .5*(u[..., :-1]+u[..., 1:]), .5*(v[..., :-1, :]+v[..., 1:, :])
    rotated = "COSALPHA" in ds and "SINALPHA" in ds
    if rotated:
        c, s = read("COSALPHA"), read("SINALPHA")
        u, v = u*c-v*s, v*c+u*s
    if u.shape != z.shape or v.shape != z.shape or theta.shape != z.shape:
        raise ValueError("去交错后的风温与高度维度不一致。")
    k = np.full_like(z, np.nan)
    if "TKE_PBL" in ds:
        k = read("TKE_PBL")
        if "bottom_top_stag" in ds["TKE_PBL"].dims:
            k = .5*(k[:-1]+k[1:])
        if k.shape != z.shape:
            raise ValueError("TKE_PBL层数与WRF质量层不匹配。")
    up, vp = mean(u, mask), mean(v, mask)
    profile = dict(z_m=mean(z, mask), u_m_s=up, v_m_s=vp, U_m_s=np.hypot(up, vp),
                   theta_K=mean(theta, mask), k_m2_s2=mean(k, mask),
                   n_valid_k=np.isfinite(k[..., mask]).sum(axis=-1))
    surface = {}
    for key in ("TSK", "T2", "PSFC", "UST", "HFX", "PBLH", "ZNT"):
        surface[key] = float(mean(read(key), mask)) if key in ds else np.nan
    for raw, output in (("TSK", "theta_surface_K"), ("T2", "theta2_K")):
        if raw in ds and "PSFC" in ds:
            pressure = read("PSFC")
            factor = np.full_like(pressure, np.nan)
            valid = np.isfinite(pressure) & (pressure > 0)
            factor[valid] = (1e5 / pressure[valid]) ** (287.0/1004.0)
            surface[output] = float(mean(read(raw) * factor, mask))
        else:
            surface[output] = np.nan
    surface["theta2_minus_surface_K"] = surface["theta2_K"] - surface["theta_surface_K"]
    if "U10" in ds and "V10" in ds:
        u10, v10 = read("U10"), read("V10")
        if rotated:
            u10, v10 = u10*c-v10*s, v10*c+u10*s
        surface["u10_m_s"], surface["v10_m_s"] = float(mean(u10, mask)), float(mean(v10, mask))
        surface["U10_m_s"] = float(np.hypot(surface["u10_m_s"], surface["v10_m_s"]))
    # Interpolate within each selected column first, then take the spatial mean.
    values = []
    for j, i in zip(*np.where(mask)):
        zz, uu, vv = z[:, j, i], u[:, j, i], v[:, j, i]
        ok = np.isfinite(zz) & np.isfinite(uu) & np.isfinite(vv)
        zz, uu, vv = zz[ok], uu[ok], vv[ok]
        if len(zz) >= 2 and np.all(np.diff(zz) > 0) and zz[0] <= 400 <= zz[-1]:
            values.append([np.interp(400, zz, uu), np.interp(400, zz, vv)])
    surface["n_valid_400m"] = len(values)
    surface["u400_m_s"], surface["v400_m_s"] = np.mean(values, axis=0) if values else (np.nan, np.nan)
    surface["U400_m_s"] = float(np.hypot(surface["u400_m_s"], surface["v400_m_s"]))
    return profile, surface


def resolve_path(name):
    path = Path(name).expanduser()
    return (path if path.is_absolute() else SCRIPT_DIR / path).resolve()


def note(manifest, message):
    manifest["warnings"].append(message)
    warnings.warn(message, stacklevel=2)


def selected_time(value):
    try:
        stamp = np.datetime64(str(value).strip().replace("_", "T"), "s")
    except ValueError as exc:
        raise ValueError(f"无法识别 time_utc: {value!r}") from exc
    if np.isnat(stamp):
        raise ValueError("time_utc 含有 NaT，不能确定数据日期。")
    date = str(stamp.astype("datetime64[D]"))
    hour = float((stamp - np.datetime64(date)) / np.timedelta64(1, "h"))
    return stamp, date in DATES and min(HOURS) <= hour <= max(HOURS)


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"找不到CSV文件：{path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        needed = {"source_file", "time_utc", "segment"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}缺少身份字段：{sorted(needed)}")
        rows = []
        for row in reader:
            stamp, keep = selected_time(row["time_utc"])
            if keep and row["segment"] in SEGMENTS:
                if not row["source_file"].strip():
                    raise ValueError(f"{path.name}存在空 source_file，无法核对数据来源。")
                row["time_utc"] = str(stamp)
                for key, value in list(row.items()):
                    if key not in needed:
                        try:
                            row[key] = float(value) if value and value.strip() else np.nan
                        except (TypeError, ValueError):
                            raise ValueError(f"{path.name}: {key}应为数值，实际为{value!r}")
                rows.append(row)
    return rows


def load_csv(directory, manifest):
    surfaces = read_csv(directory / "wrf_surface_records.csv")
    profiles = read_csv(directory / "wrf_native_profiles.csv")
    manifest["input_mode"] = "csv"
    manifest["csv_directory"] = str(directory)
    for filename in ("extraction_metadata.json", "selected_wrf_cells.csv"):
        path = directory / filename
        if path.exists():
            manifest[filename] = str(path)
    metadata = directory / "extraction_metadata.json"
    if metadata.is_file():
        try:
            manifest["extraction_metadata"] = json.loads(metadata.read_text(encoding="utf-8-sig"))
        except (ValueError, OSError) as exc:
            note(manifest, f"提取元数据读取失败；仍使用CSV中的数据：{exc}")
    else:
        note(manifest, "未找到extraction_metadata.json；CSV坐标旋转及选格定义需核对原提取设置。")
    return surfaces, profiles


def load_raw(names, manifest):
    global xr
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("直接读取NC需安装xarray及netCDF4；已有CSV时请使用--csv-dir。") from exc
    paths = [resolve_path(name) for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("找不到WRF文件：\n" + "\n".join(missing)
                                + "\n请修改脚本顶部WRF_FILES，或使用--wrf/--csv-dir。")
    if len(set(paths)) != len(paths):
        raise ValueError("WRF文件重复列出；请每个文件只提供一次。")
    surfaces, profiles = [], []
    manifest["input_mode"] = "raw_netcdf"
    manifest["extraction_sources"] = []
    for path in paths:
        with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as ds:
            times = wrf_times(ds)
            if times.ndim != 1 or np.isnat(times).any() or len(np.unique(times)) != len(times):
                raise ValueError(f"{path.name}中的时刻无效或重复。")
            indices = [int(i) for i in np.argsort(times) if selected_time(times[i])[1]]
            info = {"source_file": str(path), "available_times_utc": [str(t) for t in times],
                    "selected_times_utc": [str(times[i]) for i in indices], "selections": []}
            manifest["extraction_sources"].append(info)
            if not indices:
                note(manifest, f"{path.name}没有两天17–22 UTC范围内的记录。")
                continue
            required = ("XLAT", "XLONG", "HGT", "PH", "PHB", "T", "U", "V", "TSK", "PSFC")
            absent = [key for key in required if key not in ds]
            if absent:
                raise ValueError(f"{path.name}缺少关键变量：{', '.join(absent)}")
            rotated = "COSALPHA" in ds and "SINALPHA" in ds
            info["wind_components"] = "earth-relative" if rotated else "grid-relative"
            if not rotated:
                note(manifest, f"{path.name}缺少旋转系数；风分量保留网格方向，不能直接称为地理东西/南北风。")
            info["missing_optional"] = [key for key in ("TKE_PBL", "T2", "U10", "V10", "UST", "HFX")
                                         if key not in ds]
            # Select at the earliest available record, matching the original all-times extractor.
            selection_time = int(np.argmin(times))
            info["selection_time_utc"] = str(times[selection_time])
            for sid in range(1, len(SEGMENTS) + 1):
                selection = select_cells(ds, sid, selection_time)
                info["selections"].append(dict(selection[3], cells=selection[4]))
                for ti in indices:
                    print(f"Reading {path.name} {times[ti]} S{sid}", flush=True)
                    prof, surface = extract(ds, ti, selection)
                    identity = dict(source_file=str(path), time_utc=str(times[ti]), segment=f"S{sid}")
                    surfaces.append(dict(**identity, **surface))
                    profiles.extend(dict(**identity, native_level_index=level,
                                         **{key: float(value[level]) for key, value in prof.items()})
                                    for level in range(len(prof["z_m"])))
    return surfaces, profiles


def source_filter(surfaces, profiles, requested):
    if not requested:
        return surfaces, profiles
    available = sorted({row["source_file"] for row in surfaces + profiles})
    retained = set()
    for wanted in requested:
        matches = [source for source in available if source == wanted]
        if not matches:
            matches = [source for source in available if source.replace("\\", "/").split("/")[-1] == wanted]
        if len(matches) != 1:
            raise ValueError(f"--source-file {wanted!r}未唯一匹配来源：{matches}; 可用来源：{available}")
        retained.add(matches[0])
    return ([row for row in surfaces if row["source_file"] in retained],
            [row for row in profiles if row["source_file"] in retained])


def value(row, key):
    return float(row.get(key, np.nan))


def validate(surfaces, profiles, manifest):
    if not surfaces or not profiles:
        raise ValueError("没有符合日期和来源筛选条件的surface/profile数据；需要2024-01-01及02两天。")
    # Reject ambiguity across files as well as duplicate rows in the same file.
    seen, sources_at_time = set(), {}
    for row in surfaces:
        key = row["time_utc"], row["segment"]
        if key in seen:
            raise ValueError(f"surface存在重复或跨文件重叠记录：{key}；用--source-file指定来源，不能静默平均。")
        seen.add(key)
        sources_at_time.setdefault(row["time_utc"], set()).add(row["source_file"])
    if any(len(sources) > 1 for sources in sources_at_time.values()):
        raise ValueError("同一时刻不同区域来自多个source_file，无法确定统一来源。")
    surface_lookup = {(row["time_utc"], row["segment"]): row for row in surfaces}
    for date in DATES:
        for segment in SEGMENTS:
            for hour in HOURS:
                stamp = f"{date}T{hour:02d}:00:00"
                if (stamp, segment) not in surface_lookup:
                    raise ValueError(f"缺少{date} {hour:02d}:00 UTC {segment}的记录；三图要求两天17–22每个整点完整。")
            subset = [r for r in surfaces if r["segment"] == segment and r["time_utc"].startswith(date)]
            for key in CRITICAL:
                if not any(np.isfinite(value(row, key)) for row in subset):
                    raise ValueError(f"关键输入整条缺失：{date} {segment} {key}，无法制作外部条件图。")
    seen = set()
    profile_lookup = {}
    for row in profiles:
        index = value(row, "native_level_index")
        if not np.isfinite(index) or index < 0 or index != int(index):
            raise ValueError("profiles缺少有效的native_level_index。")
        identity = row["time_utc"], row["segment"]
        key = (*identity, int(index))
        if key in seen:
            raise ValueError(f"profile存在重复或跨文件重叠记录：{key}；请指定唯一source_file。")
        seen.add(key)
        counterpart = surface_lookup.get(identity)
        if counterpart is None or row["source_file"] != counterpart["source_file"]:
            raise ValueError(f"profile和surface来源或时刻不匹配：{identity}")
        profile_lookup.setdefault(identity, []).append(row)
    for date in DATES:
        for segment in PROFILE_SEGMENTS:
            for hour in (21, 22):
                identity = f"{date}T{hour}:00:00", segment
                subset = profile_lookup.get(identity, [])
                visible = [row for row in subset if 0 <= value(row, "z_m") <= 400]
                if len(visible) < 2:
                    raise ValueError(f"{identity}在0–400 m内不足两个原生层数据点。")
                for key in ("theta_K", "U_m_s"):
                    if sum(np.isfinite(value(row, key)) for row in visible) < 2:
                        raise ValueError(f"{identity}缺少可画的{key}原生剖面。")
                ordered = sorted(subset, key=lambda row: value(row, "native_level_index"))
                zz = np.array([value(row, "z_m") for row in ordered])
                if np.any(np.diff(zz[np.isfinite(zz)]) <= 0):
                    raise ValueError(f"{identity}的平均层高不递增，请核对原生层定义。")
    manifest["sources"] = sorted({row["source_file"] for row in surfaces})
    manifest["missing_data"] = []
    manifest["valid_counts"] = []
    for date in DATES:
        for segment in SEGMENTS:
            subset = [row for row in surfaces if row["segment"] == segment and row["time_utc"].startswith(date)]
            for key in CRITICAL + OPTIONAL[:-1]:
                count = sum(np.isfinite(value(row, key)) for row in subset)
                entry = dict(date=date, segment=segment, variable=key, valid=count, total=len(subset))
                manifest["valid_counts"].append(entry)
                if count < len(subset):
                    manifest["missing_data"].append(entry)
                    note(manifest, f"{date} {segment} {key}: {len(subset)-count}条缺失值，将保留断线或标注No data。")
    manifest["profile_tke_quality"] = []
    for identity, subset in profile_lookup.items():
        if identity[1] not in PROFILE_SEGMENTS or identity[0][11:19] not in ("21:00:00", "22:00:00"):
            continue
        vals = np.array([value(row, "k_m2_s2") for row in subset if 0 <= value(row, "z_m") <= 400])
        entry = dict(time_utc=identity[0], segment=identity[1], total=int(vals.size),
                     positive=int(np.sum(np.isfinite(vals) & (vals > 0))),
                     nonpositive=int(np.sum(np.isfinite(vals) & (vals <= 0))),
                     missing=int(np.sum(~np.isfinite(vals))))
        manifest["profile_tke_quality"].append(entry)
        if entry["nonpositive"] or entry["missing"]:
            note(manifest, f"{identity} TKE: {entry['nonpositive']}个非正值、{entry['missing']}个缺失值不在对数轴上绘制；未添加floor。")
    return profile_lookup


def set_limits(axes, values, log=False):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if log:
        finite = finite[finite > 0]
    if not finite.size:
        return
    lo, hi = finite.min(), finite.max()
    if log:
        factor = max((hi / lo) ** .06, 1.25)
        bounds = lo / factor, hi * factor
    else:
        margin = .07 * (hi - lo) if hi > lo else max(abs(lo) * .01, .1)
        bounds = lo - margin, hi + margin
    for axis in axes:
        axis.set_xlim(bounds) if log else axis.set_ylim(bounds)


def save_figure(fig, basename, out, manifest):
    files = []
    for extension in ("png", "pdf"):
        path = out / f"{basename}.{extension}"
        fig.savefig(path, dpi=DPI, facecolor="white")
        files.append(str(path))
    manifest["figures"].append(dict(basename=basename, files=files))
    print("Saved", basename, flush=True)


def plot_timelines(surfaces, variables, labels, basename, out, manifest, plt, Line2D):
    nrows = len(variables)
    fig, axes = plt.subplots(nrows, 2, figsize=(8.3, 8.5 if nrows == 3 else 9.4), squeeze=False)
    fig.subplots_adjust(left=.13, right=.98, top=.89, bottom=.10, hspace=.19, wspace=.20)
    fig.legend(handles=[Line2D([], [], color=COLORS[s], marker="o", markersize=3.5, label=s) for s in SEGMENTS],
               loc="upper center", bbox_to_anchor=(.55, .985), ncol=5, frameon=False)
    for row_index, (key, label) in enumerate(zip(variables, labels)):
        all_values = []
        for col, date in enumerate(DATES):
            ax = axes[row_index, col]
            missing_segments = []
            for segment in SEGMENTS:
                data = {r["time_utc"]: value(r, key) for r in surfaces
                        if r["segment"] == segment and r["time_utc"].startswith(date)}
                # Explicit hourly slots preserve gaps; no smoothing or filling of values.
                times = sorted(set(data) | {f"{date}T{h:02d}:00:00" for h in HOURS})
                hours = [float((np.datetime64(t) - np.datetime64(date)) / np.timedelta64(1, "h")) for t in times]
                values = [data.get(t, np.nan) for t in times]
                if not np.isfinite(values).any():
                    missing_segments.append(segment)
                ax.plot(hours, values, color=COLORS[segment], marker="o", markersize=3.4, linewidth=1.25)
                all_values.extend(values)
            if missing_segments:
                message = "No data" if len(missing_segments) == 5 else "No data: " + ", ".join(missing_segments)
                ax.text(.03, .94, message, transform=ax.transAxes, va="top", fontsize=8,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
            if key in ("theta2_minus_surface_K", "HFX"):
                ax.axhline(0, color=".4", linewidth=.7, linestyle="--", zorder=0)
            ax.set_xlim(min(HOURS) - .15, max(HOURS) + .15)
            ax.set_xticks(HOURS)
            ax.grid(alpha=.2, linewidth=.6)
            ax.text(.98, 1.02, f"({chr(97+row_index*2+col)})", transform=ax.transAxes, ha="right", va="bottom")
            if col == 0:
                ax.set_ylabel(label)
            if row_index == 0:
                ax.set_title(date, pad=12, fontsize=12)
            if row_index == nrows - 1:
                ax.set_xlabel("Time (UTC)")
            else:
                ax.tick_params(labelbottom=False)
        if key in ("theta2_minus_surface_K", "HFX"):
            all_values.append(0.0)
        set_limits(axes[row_index], all_values)
    footer = "Stored WRF records; AST = UTC + 3 (17–22 UTC = 20–01 AST, crossing midnight)."
    if nrows == 4:
        footer += "\nUST and HFX are WRF diagnostics; positive HFX is upward."
    fig.text(.55, .025, footer, ha="center", va="bottom", fontsize=8)
    save_figure(fig, basename, out, manifest)
    plt.close(fig)


def plot_profiles(lookup, out, manifest, plt, Line2D):
    fig, axes = plt.subplots(len(PROFILE_SEGMENTS), 3, figsize=(8.3, 2.35 * len(PROFILE_SEGMENTS) + 1.0), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.10, right=.98, top=.875, bottom=.14, hspace=.25, wspace=.27)
    handles = [Line2D([], [], color=DATE_COLORS[date], linestyle="--" if hour == 21 else "-",
                      marker="o", markersize=3, label=f"{date}, {hour}:00 UTC")
               for date in DATES for hour in (21, 22)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .99), ncol=2, frameon=False, fontsize=9)
    keys = ("theta_K", "U_m_s", "k_m2_s2")
    labels = (r"Potential temperature (K)", r"Wind speed (m s$^{-1}$)", r"TKE (m$^2$ s$^{-2}$)")
    for row_index, segment in enumerate(PROFILE_SEGMENTS):
        for col, (key, label) in enumerate(zip(keys, labels)):
            ax = axes[row_index, col]
            all_values, missing_curves = [], 0
            for date in DATES:
                for hour in (21, 22):
                    data = sorted(lookup[(f"{date}T{hour}:00:00", segment)],
                                  key=lambda row: value(row, "native_level_index"))
                    data = [row for row in data if 0 <= value(row, "z_m") <= 400]
                    heights = np.array([value(row, "z_m") for row in data])
                    values = np.array([value(row, key) for row in data])
                    values[~np.isfinite(values)] = np.nan
                    if key == "k_m2_s2":
                        values[values <= 0] = np.nan
                    if not np.isfinite(values).any():
                        missing_curves += 1
                    all_values.extend(values)
                    ax.plot(values, heights, color=DATE_COLORS[date], linestyle="--" if hour == 21 else "-",
                            marker="o", markersize=3, linewidth=1.2)
            if key == "k_m2_s2":
                ax.set_xscale("log")
                ax.set_xlim(1e-6, 1)  # fallback only when the entire panel has no positive data
                set_limits([ax], all_values, log=True)
            else:
                finite = np.array(all_values)[np.isfinite(all_values)]
                lo, hi = finite.min(), finite.max()
                margin = max(.07 * (hi - lo), .1 if key == "theta_K" else .05)
                ax.set_xlim(lo - margin, hi + margin)
            if missing_curves:
                text = "No positive TKE data" if missing_curves == 4 else f"{missing_curves}/4 curves unavailable"
                ax.text(.04, .78, text, transform=ax.transAxes, fontsize=8, va="top",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
            ax.set_ylim(0, 400)
            ax.set_yticks([0, 100, 200, 300, 400])
            ax.grid(alpha=.2, linewidth=.6)
            ax.text(.02, 1.02, f"({chr(97+row_index*3+col)}) {segment}", transform=ax.transAxes, va="bottom")
            ax.tick_params(axis="x", labelsize=8)
            if col == 0:
                ax.set_ylabel("Height (m AGL)")
            if row_index == len(PROFILE_SEGMENTS) - 1:
                ax.set_xlabel(label, fontsize=9)
            if row_index == 0:
                ax.set_title((r"$\theta$", r"$U$", r"$k$ (log scale)")[col], fontsize=12)
    fig.text(.55, .035, "Markers: native WRF mean levels; these are not the 6.25 m solver initial profiles.\n"
             "21/22 UTC = 00/01 AST on the following local day. Nonpositive TKE is omitted, without a floor.",
             ha="center", va="bottom", fontsize=8)
    save_figure(fig, BASENAMES[2], out, manifest)
    plt.close(fig)


def json_safe(item):
    if isinstance(item, np.ndarray):
        return json_safe(item.tolist())
    if isinstance(item, np.generic):
        return json_safe(item.item())
    if isinstance(item, dict):
        return {key: json_safe(value) for key, value in item.items()}
    if isinstance(item, (list, tuple)):
        return [json_safe(value) for value in item]
    if isinstance(item, (float, np.floating)) and not np.isfinite(item):
        return None
    return item


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--csv-dir", help="Directory containing wrf_surface_records.csv and wrf_native_profiles.csv")
    mode.add_argument("--wrf", nargs="+", help="Input NetCDF files; overrides CSV_DIR")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Independent output directory; never figures")
    parser.add_argument("--source-file", nargs="+", help="Keep exact source_file strings or unique basenames in CSVs")
    args = parser.parse_args(argv)
    out = resolve_path(args.output_dir)
    if any(part.lower() == "figures" for part in out.parts):
        raise ValueError("按本次要求，输出目录不能是figures或其子目录；请使用generated_wrf_figures。")
    manifest = dict(dates_utc=list(DATES), hours_utc=list(HOURS), profile_hours_utc=[21, 22],
                    segments=list(SEGMENTS), profile_segments=list(PROFILE_SEGMENTS),
                    profile_height_range_m_AGL=[0, 400], warnings=[], figures=[], notes=NOTES,
                    range_policy="Surface rows share limits across both dates. Profile x limits use only 0–400 m native points, independently per segment; TKE log uses positive data only.",
                    strict_validation="Both dates, all S1–S5, and exact 17–22 UTC hourly records required. Profile endpoints 21/22 UTC required for S1/S4/S5. Duplicate or overlapping sources rejected.")
    csv_directory = args.csv_dir if args.csv_dir is not None else (CSV_DIR if args.wrf is None else None)
    if csv_directory:
        surfaces, profiles = load_csv(resolve_path(csv_directory), manifest)
    else:
        surfaces, profiles = load_raw(args.wrf or WRF_FILES, manifest)
    surfaces, profiles = source_filter(surfaces, profiles, args.source_file)
    lookup = validate(surfaces, profiles, manifest)
    # Validate all input before creating any figure or output directory.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    out.mkdir(parents=True, exist_ok=True)
    plot_timelines(surfaces, CRITICAL,
                   (r"Surface $\theta_s$ (K)", r"400 m $u$ (m s$^{-1}$)", r"400 m $v$ (m s$^{-1}$)"),
                   BASENAMES[0], out, manifest, plt, Line2D)
    plot_timelines(surfaces, OPTIONAL[:-1],
                   (r"$\theta_{2m}-\theta_s$ (K)", r"10 m wind (m s$^{-1}$)", r"WRF $u_*$ (m s$^{-1}$)",
                    r"WRF HFX (W m$^{-2}$)"), BASENAMES[1], out, manifest, plt, Line2D)
    plot_profiles(lookup, out, manifest, plt, Line2D)
    (out / "plot_manifest.json").write_text(json.dumps(json_safe(manifest), indent=2, ensure_ascii=False,
                                                       allow_nan=False), encoding="utf-8")
    print(f"完成：三组PNG/PDF及plot_manifest.json已输出至\n{out}\n图片尚未放入figures。")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(f"\n无法生成图片：{exc}", file=sys.stderr)
        raise SystemExit(1)
