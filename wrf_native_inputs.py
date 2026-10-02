"""WRF 变量提取、端点变化核验和 HX 高度廓线图。

默认 RUN_MODE='csv'：读取既有三份 CSV，不需要重读原始 WRF。
CSV_DIR 指向三份 CSV 所在目录，直接在 Spyder 中运行即可。
RUN_MODE='extract'：先按 WRF_CASES 重新提取，再分析并绘图。
提取时间可用 START_HOUR_UTC / END_HOUR_UTC 修改（默认 17--22 UTC）。
只使用实际保存的时刻；不插造时间记录，不运行列模型或计算动量收支。

依赖：numpy、pandas、matplotlib；提取模式另需 xarray、netCDF4。
命令行示例：python extract_wrf_inputs.py --csv-dir D:\\WRF\\wrf_extracted

提取模式输出到 OUTPUT_DIR（再次运行会覆盖同名文件）：
  wrf_mass_profiles.csv       各格点全部质量层的高度、风、位温和气压。
  wrf_surface.csv             各格点近地状态、热通量及摩擦速度等。
  wrf_native_diagnostics.csv  TKE 等诊断量；保留各变量自己的垂直网格。
  extraction_metadata.json   选区、单位、维度、缺失字段及处理说明。

分析输出到 CSV_DIR/analysis：共同高度廓线、变化统计、地表统计、
TKE 结构统计及每时刻总图和各变量单图（PNG + PDF）。
原始 CSV 不做平均、不插值、不施加下限；分析阶段逐格点插值到共同
AGL 高度后等权平均，不外推、不添加近地锚点，风速取平均风矢量的模。
这些是 WRF 输入/对照数据，不是列模型实际初态或终态。
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ==================== 只需修改这里 ====================
RUN_MODE = "csv"  # "csv"：只分析已提取数据；"extract"：重新提取后分析。
WRF_CASES = [
    (r"D:\WRF\wrfout_d01_2024-01-01_00_00_00_trimmed.nc", "2024-01-01"),
    (r"D:\WRF\wrfout_d01_2024-01-02_00_00_00_trimmed.nc", "2024-01-02"),
]
OUTPUT_DIR = Path(__file__).resolve().parent / "wrf_extracted"
CSV_DIR = OUTPUT_DIR
START_HOUR_UTC = 17
END_HOUR_UTC = 22
HEIGHT_MAX_M = 400.0
ANALYSIS_DZ_M = 5.0  # 仅分析取样间距，不代表 WRF 的垂直分辨率。
TARGET_LATITUDE = 20.0
LAT_HALF_WIDTH_CELLS = 1
PLOT_INDIVIDUAL_VARIABLES = False
SEGMENTS = {
    "S1": (47.2, 48.1),
    "S2": (48.1, 49.0),
    "S3": (49.0, 49.9),
    "S4": (49.9, 50.8),
    "S5": (50.8, 51.7),
}
# 以下可选原生诊断量只在文件中存在时提取，不估算缺失量。
NATIVE_DIAGNOSTICS = (
    "TKE_PBL", "EL_PBL", "W", "EXCH_M", "EXCH_H",
    "KM_PBL", "KH_PBL", "KVM", "KVH", "EPS_PBL", "EPSILON",
)
# =====================================================

G = 9.81
RD_OVER_CP = 287.0 / 1004.0


def decode_times(ds):
    if "Times" in ds:
        values = np.asarray(ds["Times"].values)
        strings = []
        for row in values:
            pieces = np.asarray(row).reshape(-1)
            text = "".join(
                x.decode("ascii") if isinstance(x, (bytes, np.bytes_)) else str(x)
                for x in pieces
            )
            strings.append(text.strip("\x00 ").replace("_", "T"))
        return pd.DatetimeIndex(pd.to_datetime(strings))
    if "XTIME" in ds:
        import xarray as xr

        values = xr.decode_cf(ds[["XTIME"]])["XTIME"].values
        if np.issubdtype(np.asarray(values).dtype, np.number):
            raise ValueError("XTIME 无可解码的时间单位；请保留原始 Times 变量。")
        return pd.DatetimeIndex(pd.to_datetime([str(x) for x in values]))
    raise ValueError("文件中没有 Times 或可解码的 XTIME。")


def field(ds, name, time_index, box=None):
    """读取一个时刻的小区域，并明确排列维度；保留错位维度。"""
    da = ds[name]
    indexers = {"Time": time_index} if "Time" in da.dims else {}
    if box is not None:
        j0, j1, i0, i1 = box
        for dim in da.dims:
            if dim == "south_north":
                indexers[dim] = slice(j0, j1 + 1)
            elif dim == "south_north_stag":
                indexers[dim] = slice(j0, j1 + 2)
            elif dim == "west_east":
                indexers[dim] = slice(i0, i1 + 1)
            elif dim == "west_east_stag":
                indexers[dim] = slice(i0, i1 + 2)
    da = da.isel(indexers)
    order = ("bottom_top", "bottom_top_stag", "south_north",
             "south_north_stag", "west_east", "west_east_stag")
    unknown = set(da.dims) - set(order)
    if unknown:
        raise ValueError(f"{name} 存在未支持的维度：{sorted(unknown)}")
    da = da.transpose(*(d for d in order if d in da.dims))
    return np.asarray(da.values, dtype=float), list(da.dims)


def destagger(values, dims, axis_name):
    axis = dims.index(axis_name)
    a = [slice(None)] * values.ndim
    b = a.copy()
    a[axis], b[axis] = slice(None, -1), slice(1, None)
    result = 0.5 * (values[tuple(a)] + values[tuple(b)])
    new_dims = [d.replace("_stag", "") if d == axis_name else d for d in dims]
    return result, new_dims


def spatial_selection(ds):
    lat, _ = field(ds, "XLAT", 0)
    lon, _ = field(ds, "XLONG", 0)
    land, _ = field(ds, "LANDMASK", 0)
    lon = (lon + 180.0) % 360.0 - 180.0
    centre = int(np.nanargmin(abs(np.nanmedian(lat, axis=1) - TARGET_LATITUDE)))
    if centre - LAT_HALF_WIDTH_CELLS < 0 or centre + LAT_HALF_WIDTH_CELLS >= lat.shape[0]:
        raise ValueError("目标纬度位于域边缘，无法提取中间行及相邻两行。")
    row_mask = np.zeros_like(lat, dtype=bool)
    row_mask[centre - LAT_HALF_WIDTH_CELLS:centre + LAT_HALF_WIDTH_CELLS + 1] = True
    selections = {}
    used = set()
    for number, (segment, (west, east)) in enumerate(SEGMENTS.items()):
        lower = west if number == 0 else west + 1.0e-7
        mask = row_mask & (land >= 0.5) & (lon >= lower) & (lon <= east)
        jj, ii = np.where(mask)
        if not len(jj):
            raise ValueError(f"{segment} 在所选纬度三行中没有陆地格点。")
        cells = set(zip(jj.tolist(), ii.tolist()))
        if cells & used:
            raise ValueError("分段选区有重复格点，请检查 SEGMENTS。")
        used.update(cells)
        selections[segment] = (jj, ii)
    jj = np.concatenate([x[0] for x in selections.values()])
    ii = np.concatenate([x[1] for x in selections.values()])
    box = (int(jj.min()), int(jj.max()), int(ii.min()), int(ii.max()))
    return selections, box


def rotate(u, v, cosine, sine):
    if cosine is None:
        return np.full_like(u, np.nan), np.full_like(v, np.nan)
    return u * cosine - v * sine, v * cosine + u * sine


def json_value(value):
    return value.tolist() if isinstance(value, np.ndarray) else (
        value.item() if isinstance(value, np.generic) else str(value)
    )


def extract():
    import xarray as xr

    mass_tables, surface_tables, diagnostic_tables = [], [], []
    metadata = {
        "theta_reconstruction": "T + 300 K; T00 is never used",
        "height": "(PH + PHB)/9.81; subtract local HGT for AGL",
        "wind": "U/V destaggered horizontally; east/north rotation uses COSALPHA/SINALPHA",
        "missing_rotation": "east/north components are NaN; grid-relative components retained",
        "averaging_and_interpolation": "no spatial aggregation or column-grid interpolation; horizontal U/V destaggering only",
        "diagnostics": "original values and vertical grids; no TKE floors or epsilon estimates",
        "surface_theta": "T * (100000/PSFC) ** (287/1004), using TSK or T2",
        "files": [],
    }
    required = ("XLAT", "XLONG", "LANDMASK", "HGT", "PH", "PHB", "U", "V",
                "T", "P", "PB", "TKE_PBL", "TSK", "T2", "PSFC", "U10", "V10", "HFX")
    surface_names = ("TSK", "T2", "PSFC", "U10", "V10", "HFX", "UST", "USTM",
                     "PBLH", "ZNT", "TH2")
    for filename, date in WRF_CASES:
        path = Path(filename).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"请修改 WRF_CASES；找不到文件：{path}")
        with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as ds:
            missing = [name for name in required if name not in ds]
            if missing:
                raise ValueError(f"{path.name} 缺少所需变量：{', '.join(missing)}")
            times = decode_times(ds)
            start = pd.Timestamp(date) + pd.Timedelta(hours=START_HOUR_UTC)
            end = pd.Timestamp(date) + pd.Timedelta(hours=END_HOUR_UTC)
            if start >= end or start not in times or end not in times:
                raise ValueError(f"{path.name} 必须包含精确起止记录：{start} 和 {end}")
            indices = np.flatnonzero((times >= start) & (times <= end))
            if times[indices].has_duplicates:
                raise ValueError(f"{path.name} 所选时间段存在重复时间。")
            selections, box = spatial_selection(ds)
            j0, _, i0, _ = box
            available = [n for n in NATIVE_DIAGNOSTICS if n in ds]
            rotation_ok = "COSALPHA" in ds and "SINALPHA" in ds
            tracked = list(dict.fromkeys(required + surface_names + NATIVE_DIAGNOSTICS
                                         + ("COSALPHA", "SINALPHA")))
            info = {
                "source_file": str(path.resolve()), "times_utc": [times[i].isoformat() for i in indices],
                "earth_relative_wind_available": rotation_ok,
                "cell_counts": {s: len(c[0]) for s, c in selections.items()},
                "requested_longitude_bounds": SEGMENTS,
                "missing_optional_variables": [n for n in tracked if n not in ds and n not in required],
                "variables": {n: {"dimensions": list(ds[n].dims), "units": ds[n].attrs.get("units", ""),
                                  "description": ds[n].attrs.get("description", "")} for n in tracked if n in ds},
                "wrf_attributes": {k: v for k, v in ds.attrs.items() if k in (
                    "TITLE", "START_DATE", "SIMULATION_START_DATE", "MAP_PROJ", "DX", "DY",
                    "CEN_LAT", "STAND_LON", "TRUELAT1", "TRUELAT2", "BL_PBL_PHYSICS",
                    "SF_SFCLAY_PHYSICS", "SF_SURFACE_PHYSICS")},
            }
            metadata["files"].append(info)
            if not rotation_ok:
                print(f"注意：{path.name} 缺少旋转字段，东/北风留空，保留网格相对风。")
            for ti in indices:
                read = lambda name: field(ds, name, int(ti), box)
                lat, _ = read("XLAT")
                lon, _ = read("XLONG")
                terrain, _ = read("HGT")
                ph, dims = read("PH")
                phb, dims_b = read("PHB")
                if dims != ["bottom_top_stag", "south_north", "west_east"] or dims != dims_b:
                    raise ValueError("PH/PHB 必须位于 WRF 垂直界面网格。")
                z_interface_msl = (ph + phb) / G
                z_interface = z_interface_msl - terrain[None, :, :]
                z_mass = 0.5 * (z_interface[:-1] + z_interface[1:])
                u, dims = read("U")
                if "west_east_stag" in dims:
                    u, dims = destagger(u, dims, "west_east_stag")
                v, dims_v = read("V")
                if "south_north_stag" in dims_v:
                    v, dims_v = destagger(v, dims_v, "south_north_stag")
                mass_dims = ["bottom_top", "south_north", "west_east"]
                if dims != mass_dims or dims_v != mass_dims:
                    raise ValueError("U/V 去错位后必须位于质量层网格。")
                theta, t_dims = read("T")
                pressure, p_dims = read("P")
                base_pressure, pb_dims = read("PB")
                if any(d != mass_dims for d in (t_dims, p_dims, pb_dims)):
                    raise ValueError("T/P/PB 必须位于质量层网格。")
                theta = theta + 300.0
                pressure = pressure + base_pressure
                cosine, sine = (read("COSALPHA")[0], read("SINALPHA")[0]) if rotation_ok else (None, None)
                east, north = rotate(u, v, cosine, sine)
                surfaces = {n: read(n)[0] for n in surface_names if n in ds}
                east10, north10 = rotate(surfaces["U10"], surfaces["V10"], cosine, sine)
                native = {}
                for name in available:
                    values, d = read(name)
                    if d == mass_dims:
                        heights, grid = z_mass, "mass"
                    elif d == ["bottom_top_stag", "south_north", "west_east"]:
                        heights, grid = z_interface, "interface"
                    else:
                        raise ValueError(f"{name} 的原生维度未支持：{d}")
                    if values.shape != heights.shape:
                        raise ValueError(f"{name} 与原生高度形状不一致，禁止自动截断。")
                    native[name] = (values, heights, grid)
                for segment, (jj, ii) in selections.items():
                    for j, i in zip(jj, ii):
                        y, x = int(j - j0), int(i - i0)
                        identity = {
                            "source_file": str(path.resolve()), "time_utc": times[ti].isoformat(),
                            "segment": segment, "south_north_index": int(j), "west_east_index": int(i),
                            "latitude_deg": lat[y, x], "longitude_deg": (lon[y, x] + 180) % 360 - 180,
                            "terrain_m": terrain[y, x],
                        }
                        mass_tables.append(pd.DataFrame({
                            **identity, "native_level_index": np.arange(z_mass.shape[0]),
                            "z_m_agl": z_mass[:, y, x], "z_m_msl": z_mass[:, y, x] + terrain[y, x],
                            "u_grid_m_s": u[:, y, x], "v_grid_m_s": v[:, y, x],
                            "u_east_m_s": east[:, y, x], "v_north_m_s": north[:, y, x],
                            "wind_speed_m_s": np.hypot(u[:, y, x], v[:, y, x]),
                            "theta_K": theta[:, y, x], "pressure_Pa": pressure[:, y, x],
                        }))
                        row = {**identity, **{n: a[y, x] for n, a in surfaces.items()},
                               "u10_east_m_s": east10[y, x], "v10_north_m_s": north10[y, x]}
                        factor = (100000.0 / row["PSFC"]) ** RD_OVER_CP
                        row["theta_surface_K"] = row["TSK"] * factor
                        row["theta_2m_from_T2_K"] = row["T2"] * factor
                        surface_tables.append(row)
                        for name, (values, heights, grid) in native.items():
                            diagnostic_tables.append(pd.DataFrame({
                                **identity, "variable": name, "vertical_grid": grid,
                                "native_level_index": np.arange(values.shape[0]),
                                "z_m_agl": heights[:, y, x], "value": values[:, y, x],
                                "unit": ds[name].attrs.get("units", ""),
                            }))
        print(f"已读取：{path.name}，{len(indices)} 个时刻。")
    if not mass_tables:
        raise ValueError("没有提取到数据，请检查 WRF_CASES。")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("wrf_mass_profiles.csv", pd.concat(mass_tables, ignore_index=True)),
        ("wrf_surface.csv", pd.DataFrame(surface_tables)),
        ("wrf_native_diagnostics.csv", pd.concat(diagnostic_tables, ignore_index=True)),
    ):
        table.to_csv(OUTPUT_DIR / name, index=False, encoding="utf-8-sig", float_format="%.15g")
    (OUTPUT_DIR / "extraction_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=json_value), encoding="utf-8"
    )
    print(f"提取完成：{OUTPUT_DIR.resolve()}")


CELL_KEYS = ["time_utc", "segment", "south_north_index", "west_east_index"]
MASS_ANALYSIS_FIELDS = ("u_east_m_s", "v_north_m_s", "theta_K", "pressure_Pa")


def load_extracted_csv(csv_dir):
    """读取既有输出，不修改源 CSV；拒绝重复格点/层记录。"""
    tables = []
    for filename in ("wrf_mass_profiles.csv", "wrf_native_diagnostics.csv", "wrf_surface.csv"):
        path = Path(csv_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {path}；请修改 CSV_DIR 或使用 --csv-dir。")
        frame = pd.read_csv(path)
        frame["time_utc"] = pd.to_datetime(frame["time_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S")
        extra = [] if filename == "wrf_surface.csv" else ["native_level_index"]
        if filename == "wrf_native_diagnostics.csv":
            extra += ["variable"]
        if frame.duplicated(CELL_KEYS + extra).any():
            raise ValueError(f"{filename} 有重复的时刻/格点/层；请勿拼接重叠输出。")
        tables.append(frame)
    mass, diagnostics, surface = tables
    members = set(map(tuple, mass[CELL_KEYS].drop_duplicates().to_numpy()))
    surface_members = set(map(tuple, surface[CELL_KEYS].to_numpy()))
    if members != surface_members:
        raise ValueError("质量层和地表数据的格点/时刻不一致。")
    if not set(map(tuple, diagnostics[CELL_KEYS].to_numpy())).issubset(members):
        raise ValueError("原生诊断量中存在质量层数据没有的格点/时刻。")
    return mass, diagnostics, surface


def interpolate_native(z_native, values, z_target):
    """仅在原生层支持区间内线性插值；不跨缺测值补值。"""
    z = np.asarray(z_native, dtype=float).copy()
    a = np.asarray(values, dtype=float)
    if not np.isfinite(z).all():
        raise ValueError("原生高度包含非有限值，不能进行可靠插值。")
    # PH/HGT 单精度舍入可能使实际地表偏离 0 几十微米。
    z[np.abs(z) < 1.0e-3] = 0.0
    order = np.argsort(z)
    z, a = z[order], a[order]
    if len(z) < 2 or np.any(np.diff(z) <= 0):
        raise ValueError("每个原生廓线至少需要两层严格递增的高度。")
    return np.interp(z_target, z, a, left=np.nan, right=np.nan)


def build_common_profiles(mass, diagnostics):
    """先插值再平均；每个变量只在全部段内格点都支持的高度输出均值。"""
    if ANALYSIS_DZ_M <= 0 or HEIGHT_MAX_M < 400:
        raise ValueError("分析间距必须为正；当前30--400 m统计要求 HEIGHT_MAX_M >= 400。")
    z = np.unique(np.r_[np.arange(0.0, HEIGHT_MAX_M, ANALYSIS_DZ_M),
                        HEIGHT_MAX_M, 5.0, 30.0, 50.0, 100.0, 200.0, 400.0])
    diag_groups = {
        key: group for key, group in diagnostics.groupby(CELL_KEYS + ["variable"], sort=False)
    }
    variables = sorted(diagnostics.variable.unique())
    if set(variables) & set(MASS_ANALYSIS_FIELDS):
        raise ValueError("诊断变量名与质量层分析字段重名。")
    cell_groups = list(mass.groupby(CELL_KEYS, sort=True))
    cell_profiles = {}
    for key, group in cell_groups:
        values = {name: interpolate_native(group.z_m_agl, group[name], z)
                  for name in MASS_ANALYSIS_FIELDS}
        for variable in variables:
            native = diag_groups.get(key + (variable,))
            values[variable] = (np.full(z.shape, np.nan) if native is None else
                                interpolate_native(native.z_m_agl, native.value, z))
        cell_profiles[key] = values
    frames = []
    for (time, segment), group in mass.groupby(["time_utc", "segment"], sort=True):
        cells = group[CELL_KEYS].drop_duplicates()
        keys = list(map(tuple, cells.to_numpy()))
        row = {"time_utc": time, "segment": segment, "z_m_agl": z,
               "n_cells_total": len(keys)}
        for name in (*MASS_ANALYSIS_FIELDS, *variables):
            values = np.stack([cell_profiles[key][name] for key in keys])
            count = np.isfinite(values).sum(axis=0)
            # 不用 nanmean 隐式改变不同高度/时刻的格点成员。
            row[name] = np.where(count == len(keys), np.sum(values, axis=0) / len(keys), np.nan)
            row[name + "_n_cells"] = count
        row["wind_speed_m_s"] = np.hypot(row["u_east_m_s"], row["v_north_m_s"])
        frames.append(pd.DataFrame(row))
    return pd.concat(frames, ignore_index=True)


def profile_interval_statistics(summary, surface):
    """比较同一天相邻的真实记录；RMS 是共同高度采样点的等权 RMS。"""
    rows, surface_rows = [], []
    required = ["wind_speed_m_s", "u_east_m_s", "v_north_m_s", "theta_K"]
    surface_fields = [v for v in ("TSK", "T2", "theta_surface_K", "theta_2m_from_T2_K",
                                  "HFX", "UST", "PBLH", "PSFC") if v in surface]
    surface_units = {"TSK": "K", "T2": "K", "theta_surface_K": "K",
                     "theta_2m_from_T2_K": "K", "HFX": "W m-2", "UST": "m s-1",
                     "PBLH": "m", "PSFC": "Pa"}
    for (date, segment), daily in summary.groupby([summary.time_utc.str[:10], "segment"], sort=True):
        times = sorted(daily.time_utc.unique())
        for start, end in zip(times[:-1], times[1:]):
            first = daily[daily.time_utc == start].set_index("z_m_agl")
            last = daily[daily.time_utc == end].set_index("z_m_agl").reindex(first.index)
            hours = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 3600.0
            identity = {"date": date, "segment": segment, "time_start_utc": start,
                        "time_end_utc": end, "interval_hours": hours}
            for lower, upper in ((30.0, 100.0), (100.0, 400.0)):
                mask = (first.index >= lower) & (first.index <= upper)
                a, b = first.loc[mask], last.loc[mask]
                valid = np.isfinite(a[required].to_numpy()).all(axis=1) & np.isfinite(b[required].to_numpy()).all(axis=1)
                item = {**identity, "layer_m_agl": f"{lower:g}-{upper:g}",
                        "n_heights_expected": len(a), "n_heights_valid": int(valid.sum())}
                if not valid.all() or not len(a):
                    item["status"] = "incomplete_native_support_or_missing_wind"
                    rows.append(item)
                    continue
                item["status"] = "ok"
                dU = (b.wind_speed_m_s - a.wind_speed_m_s).to_numpy()
                du = (b.u_east_m_s - a.u_east_m_s).to_numpy()
                dv = (b.v_north_m_s - a.v_north_m_s).to_numpy()
                dt = (b.theta_K - a.theta_K).to_numpy()
                rms = lambda values: float(np.sqrt(np.mean(values ** 2)))
                reference = rms(a.wind_speed_m_s.to_numpy())
                item.update({
                    "initial_speed_rms_m_s": reference,
                    "speed_change_rms_m_s": rms(dU),
                    "speed_change_max_abs_m_s": float(np.max(np.abs(dU))),
                    "vector_change_rms_m_s": float(np.sqrt(np.mean(du ** 2 + dv ** 2))),
                    "speed_change_rms_pct": 100.0 * rms(dU) / reference if reference > 0 else np.nan,
                    "vector_change_rms_pct": 100.0 * np.sqrt(np.mean(du ** 2 + dv ** 2)) / reference if reference > 0 else np.nan,
                    "theta_change_rms_K": rms(dt),
                    "theta_change_max_abs_K": float(np.max(np.abs(dt))),
                    "theta_change_mean_K": float(np.mean(dt)),
                    "speed_change_max_pointwise_pct": (float(np.max(100.0 * np.abs(dU) / a.wind_speed_m_s.to_numpy()))
                                                       if (a.wind_speed_m_s > 0).all() else np.nan),
                })
                rows.append(item)
            sa = surface[(surface.time_utc == start) & (surface.segment == segment)].set_index(["south_north_index", "west_east_index"])
            sb = surface[(surface.time_utc == end) & (surface.segment == segment)].set_index(["south_north_index", "west_east_index"])
            if set(sa.index) != set(sb.index):
                raise ValueError(f"{date} {segment} 的起止格点集合不同，不能直接比较。")
            sb = sb.reindex(sa.index)
            for name in surface_fields:
                x, y = sa[name].to_numpy(), sb[name].to_numpy()
                ok = np.isfinite(x).all() and np.isfinite(y).all()
                surface_rows.append({**identity, "variable": name, "unit": surface_units[name], "n_cells": len(x),
                                     "start_value": float(np.mean(x)) if ok else np.nan,
                                     "end_value": float(np.mean(y)) if ok else np.nan,
                                     "change": float(np.mean(y - x)) if ok else np.nan,
                                     "change_per_hour": float(np.mean(y - x) / hours) if ok else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(surface_rows)


def structure_statistics(summary):
    rows = []
    for (time, segment), frame in summary.groupby(["time_utc", "segment"], sort=True):
        frame = frame.set_index("z_m_agl")
        row = {"time_utc": time, "segment": segment}
        for variable, heights in (("TKE_PBL", (5, 50, 100, 200, 400)),
                                  ("wind_speed_m_s", (30, 100, 200, 400)),
                                  ("theta_K", (30, 100, 200, 400))):
            if variable in frame:
                for z in heights:
                    row[f"{variable}_at_{z}m"] = frame.loc[float(z), variable]
        if "TKE_PBL" in frame:
            for lower, upper in ((5, 100), (200, 400)):
                k = frame.loc[(frame.index >= lower) & (frame.index <= upper), "TKE_PBL"].to_numpy()
                row[f"TKE_PBL_mean_{lower}_{upper}m"] = float(np.mean(k))
        rows.append(row)
    return pd.DataFrame(rows)


def analyse_and_plot(csv_dir, analysis_dir=None, limits_reference=None):
    mass, diagnostics, surface = load_extracted_csv(csv_dir)
    summary = build_common_profiles(mass, diagnostics)
    intervals, surface_intervals = profile_interval_statistics(summary, surface)
    structure = structure_statistics(summary)
    output = Path(analysis_dir) if analysis_dir else Path(csv_dir) / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("wrf_common_height_profiles.csv", summary),
                        ("wrf_profile_interval_changes.csv", intervals),
                        ("wrf_surface_interval_changes.csv", surface_intervals),
                        ("wrf_profile_structure.csv", structure)):
        frame.to_csv(output / name, index=False, encoding="utf-8-sig", float_format="%.15g")
    metadata = {
        "input_directory": str(Path(csv_dir).resolve()),
        "times_utc": sorted(mass.time_utc.unique().tolist()),
        "available_native_diagnostics": sorted(diagnostics.variable.unique().tolist()),
        "native_diagnostic_grids": diagnostics[["variable", "vertical_grid", "unit"]].drop_duplicates().to_dict("records"),
        "cell_counts": surface.groupby(["time_utc", "segment"]).size().rename("n_cells").reset_index().to_dict("records"),
        "lowest_mass_height_range_m": [float(mass.groupby(CELL_KEYS).z_m_agl.min().min()),
                                      float(mass.groupby(CELL_KEYS).z_m_agl.min().max())],
        "interpolation": "Linear per cell on AGL, then equal cell mean within each segment; no extrapolation, surface anchors, TKE floors or epsilon/Km proxies.",
        "coverage": "A segment mean is valid only when all its cells support the variable at that height. Native abs(z)<0.001 m is treated as 0 to remove surface geopotential roundoff.",
        "analysis_spacing_m": ANALYSIS_DZ_M,
        "analysis_spacing_note": "Sampling interval only, not WRF vertical resolution. Added exact diagnostic heights are listed in the output CSV.",
        "wind_speed": "hypot(mean u_east, mean v_north), not mean of cell wind speeds",
        "intervals": "Adjacent actual records within each UTC date; never compare across dates. No sub-hourly evolution inferred.",
        "rms_definition": "Equal-weight RMS over the specified height samples of differences between segment-mean profiles; not a cellwise error or a height-integrated RMS.",
        "relative_speed_rms_pct": "100 * RMS(U_end-U_start) / RMS(U_start); distinct from maximum pointwise percent change.",
        "pointwise_percentage": "100 * max(abs(U_end-U_start)/U_start); undefined if any initial speed is zero, potentially large for weak winds.",
        "baseline_for_plots": "Previous available timestamp of the same UTC date; in particular 22 UTC uses 21 UTC. No cross-day baseline.",
        "limits": "WRF-to-WRF comparison only. Actual column initial/final states and discrete momentum budgets are not supplied. A finite background TKE platform does not by itself diagnose a turbulence depth or a confirmed scheme floor.",
    }
    (output / "analysis_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    paths = plot_wrf_hx(summary, mass, diagnostics, surface, output / "figures", HEIGHT_MAX_M,
                        limits_reference=limits_reference)
    print(f"分析完成：{output.resolve()}；{len(metadata['times_utc'])} 个实际时刻，{len(paths)} 个图文件。")
    return summary, intervals, structure


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter


def plot_wrf_hx(summary, mass, diagnostics, surface, output_dir,
                height_max=400.0, limits_reference=None):
    """Save one HX-style sheet per UTC record plus its individual panels.

    ``summary`` must already contain equal-cell means on common AGL heights,
    obtained by interpolating each cell separately without extrapolation.
    Wind speed in ``summary`` is the magnitude of the mean wind vector.
    The three other frames are the unmodified extractor CSV tables.
    Return a list of the generated PNG/PDF paths. No derived turbulence
    diagnostics or intermediate times are introduced by this function.
    """
    required = {"time_utc", "segment", "z_m_agl", "wind_speed_m_s", "theta_K",
                "u_east_m_s", "v_north_m_s", "TKE_PBL"}
    if required.difference(summary.columns):
        raise ValueError("Missing plot-summary columns: " +
                         ", ".join(sorted(required.difference(summary.columns))))
    if summary.empty:
        raise ValueError("No common-height WRF profiles are available to plot.")

    frames = []
    for original in (summary, mass, diagnostics, surface):
        frame = original.copy()
        frame["_plot_time"] = pd.to_datetime(frame["time_utc"], utc=True)
        frames.append(frame)
    mean, native, turbulence, ground = frames
    reference = []
    for original in (limits_reference if limits_reference is not None else
                     (summary, mass, diagnostics, surface)):
        frame = original.copy()
        frame["_plot_time"] = pd.to_datetime(frame["time_utc"], utc=True)
        reference.append(frame)
    reference_mean, reference_native, reference_turbulence, reference_ground = reference
    times = sorted(mean["_plot_time"].dropna().unique())
    previous_in_day = {}
    last_per_day = {}
    for timestamp in times:
        timestamp = pd.Timestamp(timestamp)
        previous_in_day[timestamp] = last_per_day.get(timestamp.date(), timestamp)
        last_per_day[timestamp.date()] = timestamp

    colors = {"S1": "#0072B2", "S2": "#D55E00", "S3": "#009E73",
              "S4": "#CC79A7", "S5": "#665F00"}
    present = set(mean["segment"].dropna().astype(str))
    segments = [segment for segment in colors if segment in present]
    if present.difference(colors):
        raise ValueError("Plotting expects segments S1--S5 only.")
    specs = [
        ("wind_speed_m_s", "Wind speed", r"$|\overline{\mathbf{U}}|$ (m s$^{-1}$)", "mass"),
        ("theta_K", "Potential temperature", r"$\theta$ (K)", "mass"),
        ("TKE_PBL", "Turbulent kinetic energy", r"$k$ (m$^2$ s$^{-2}$)", "diagnostic"),
        ("u_east_m_s", "Eastward wind", r"$u$ (m s$^{-1}$)", "mass"),
        ("v_north_m_s", "Northward wind", r"$v$ (m s$^{-1}$)", "mass"),
        ("EL_PBL", "WRF length scale", r"EL_PBL (m)", "diagnostic"),
    ]

    def finite_profile(frame, value_column):
        if value_column not in frame:
            return frame.iloc[0:0]
        valid = (np.isfinite(frame[value_column]) &
                 np.isfinite(frame["z_m_agl"]) &
                 (frame["z_m_agl"] >= -1.0e-3) &
                 (frame["z_m_agl"] <= height_max))
        return frame.loc[valid]

    def native_field(key, kind, timestamp=None, segment=None):
        if timestamp is None:
            frame = reference_native if kind == "mass" else reference_turbulence
        else:
            frame = native if kind == "mass" else turbulence
        if kind == "diagnostic":
            frame = frame.loc[frame["variable"] == key]
        if timestamp is not None:
            frame = frame.loc[frame["_plot_time"] == timestamp]
        if segment is not None:
            frame = frame.loc[frame["segment"] == segment]
        return finite_profile(frame, key if kind == "mass" else "value")

    def surface_values(frame, key):
        """Return independent spatial-mean surface markers (value, AGL, shape)."""
        result = []
        if key in ("wind_speed_m_s", "u_east_m_s", "v_north_m_s"):
            pair = ["u10_east_m_s", "v10_north_m_s"]
            if all(column in frame for column in pair):
                good = np.isfinite(frame[pair]).all(axis=1)
                if len(good) and good.all():
                    u10, v10 = frame.loc[good, pair].mean().to_numpy()
                    value = {"wind_speed_m_s": np.hypot(u10, v10),
                             "u_east_m_s": u10, "v_north_m_s": v10}[key]
                    result.append((float(value), 10.0, "^"))
        elif key == "theta_K":
            for column, height, marker in (("theta_2m_from_T2_K", 2.0, "v"),
                                            ("theta_surface_K", 0.0, "D")):
                if column in frame:
                    values = frame[column].to_numpy(dtype=float)
                    if values.size and np.isfinite(values).all():
                        result.append((float(np.mean(values)), height, marker))
        return result

    limits = {}
    available = {}
    for key, _, _, kind in specs:
        mean_subset = finite_profile(reference_mean, key)
        available[key] = not mean_subset.empty
        all_values = [mean_subset[key].to_numpy()] if key in mean_subset else []
        raw_subset = native_field(key, kind)
        raw_column = key if kind == "mass" else "value"
        if raw_column in raw_subset:
            all_values.append(raw_subset[raw_column].to_numpy())
        for _, cells in reference_ground.groupby(["_plot_time", "segment"], sort=False):
            all_values.append(np.array([v for v, _, _ in surface_values(cells, key)]))
        values = np.concatenate(all_values) if all_values else np.array([])
        values = values[np.isfinite(values)]
        if values.size == 0:
            limits[key] = (0.0, 1.0)
            continue
        low, high = float(values.min()), float(values.max())
        if key in ("wind_speed_m_s", "TKE_PBL", "EL_PBL") and low >= 0.0:
            limits[key] = (0.0, max(high * 1.07, 1.0e-6))
        else:
            padding = 0.06 * max(high - low, 0.1)
            limits[key] = (low - padding, high + padding)

    style = {
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titlesize": 12, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "grid.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 220,
    }
    paths = []
    plot_dir = Path(output_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    def panel(ax, spec, timestamp, initial, panel_letter=None):
        key, title, xlabel, kind = spec
        for segment in segments:
            color = colors[segment]
            raw = native_field(key, kind, timestamp, segment)
            raw_column = key if kind == "mass" else "value"
            if not raw.empty:
                ax.scatter(raw[raw_column], raw["z_m_agl"].clip(lower=0),
                           color=color, s=9, alpha=0.16, linewidths=0,
                           zorder=1)
            # NaNs break unsupported parts of a mean profile; do not drop them
            # and accidentally bridge a missing-height interval.
            for moment, linestyle, alpha, linewidth in (
                    (initial, "--", 0.70, 1.35),
                    (timestamp, "-", 1.00, 1.95)):
                if moment == initial == timestamp and linestyle == "--":
                    continue
                if key not in mean:
                    continue
                rows = mean.loc[(mean["_plot_time"] == moment) &
                                (mean["segment"] == segment) &
                                (mean["z_m_agl"] >= 0.0) &
                                (mean["z_m_agl"] <= height_max)].sort_values("z_m_agl")
                ax.plot(rows[key], rows["z_m_agl"], color=color,
                        linestyle=linestyle, alpha=alpha, linewidth=linewidth,
                        zorder=3 if linestyle == "-" else 2)
            cells = ground.loc[(ground["_plot_time"] == timestamp) &
                               (ground["segment"] == segment)]
            for value, height, marker in surface_values(cells, key):
                ax.scatter([value], [height], edgecolors=color, facecolors="white",
                           marker=marker, s=41, linewidths=1.15, zorder=5,
                           clip_on=False)
        ax.set(xlabel=xlabel, ylabel="Height (m AGL)", ylim=(0, height_max),
               xlim=limits[key])
        ax.set_title((f"({panel_letter}) " if panel_letter else "") + title,
                     loc="left", pad=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_powerlimits((-3, 4))
        ax.xaxis.set_major_formatter(formatter)
        ax.grid(True, color="#c3c8cd", alpha=0.55)
        ax.set_axisbelow(True)
        if not available[key]:
            ax.text(0.5, 0.5, f"{key} unavailable", ha="center", va="center",
                    transform=ax.transAxes, color="#666666")

    def decorate(fig, timestamp, initial, single=False, key=None):
        title = f"WRF profiles | {timestamp.strftime('%Y-%m-%d %H:%M UTC')}"
        fig.suptitle(title, y=0.99 if single else 0.985, fontsize=13, weight="medium")
        segment_handles = [Line2D([0], [0], color=colors[segment], linewidth=2,
                                  label=segment) for segment in segments]
        fig.legend(handles=segment_handles, loc="upper center", frameon=False,
                   ncol=len(segments), bbox_to_anchor=(0.5, 0.957 if not single else 0.945),
                   fontsize=10.5, handlelength=2.2, columnspacing=1.5)
        style_handles = [Line2D([0], [0], color="#444444", linewidth=1.9,
                                label="Current WRF mean")]
        if timestamp != initial:
            style_handles.append(Line2D([0], [0], color="#444444", linestyle="--",
                                         linewidth=1.35,
                                         label=f"{initial.strftime('%H:%M')} WRF mean"))
        style_handles.append(Line2D([0], [0], color="#888888", marker="o",
                                    markersize=4, linestyle="None", alpha=0.5,
                                    label="Current native cells"))
        fig.legend(handles=style_handles, loc="upper center", frameon=False,
                   ncol=1 if single else len(style_handles),
                   bbox_to_anchor=(0.5, 0.91 if not single else 0.90),
                   fontsize=9.3, handlelength=2.4, columnspacing=1.7,
                   labelspacing=0.4)
        if single:
            note = "Lines: cellwise AGL interpolation, then spatial mean.\nPoints: individual WRF native levels."
            if key in ("wind_speed_m_s", "u_east_m_s", "v_north_m_s"):
                note += " Triangles: independent 10 m wind."
            elif key == "theta_K":
                note += "\nDownward triangles: 2 m air; diamonds: skin at 0 m."
            if key == "wind_speed_m_s":
                note += "\nMean wind speed is the magnitude of the mean vector."
            fig.text(0.5, 0.02, note, ha="center", va="bottom", fontsize=8.5,
                     color="#555555", linespacing=1.5)
        else:
            note = ("Lines: cellwise AGL interpolation, then spatial mean; points: individual native cells. "
                    "Mean speed is the magnitude of the mean wind vector.\n"
                    "Independent markers: upward triangles = 10 m wind; downward triangles = 2 m air potential temperature; "
                    "diamonds = skin potential temperature at 0 m.")
            fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=8.7,
                     color="#555555", linespacing=1.5)

    def save(fig, stem):
        for extension in ("png", "pdf"):
            path = stem.with_suffix("." + extension)
            fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
            paths.append(path)
        plt.close(fig)

    with plt.rc_context(style):
        for timestamp in times:
            timestamp = pd.Timestamp(timestamp)
            initial = previous_in_day[timestamp]
            label = timestamp.strftime("%Y%m%d_%H%M%S_UTC")
            folder = plot_dir / label
            folder.mkdir(parents=True, exist_ok=True)
            fig, axes = plt.subplots(2, 3, figsize=(15.3, 10.6))
            for index, (ax, spec) in enumerate(zip(axes.flat, specs)):
                panel(ax, spec, timestamp, initial, chr(ord("a") + index))
            decorate(fig, timestamp, initial)
            fig.subplots_adjust(left=0.06, right=0.985, bottom=0.115, top=0.84,
                                wspace=0.30, hspace=0.35)
            save(fig, folder / f"wrf_hx_{label}")
            for spec in (specs if PLOT_INDIVIDUAL_VARIABLES else []):
                key = spec[0]
                if not available[key]:
                    continue
                fig, ax = plt.subplots(figsize=(6.6, 7.5))
                panel(ax, spec, timestamp, initial)
                decorate(fig, timestamp, initial, single=True, key=key)
                fig.subplots_adjust(left=0.15, right=0.965, bottom=0.16, top=0.745)
                save(fig, folder / f"wrf_{key}_{label}")
    return paths


def main():
    import argparse

    parser = argparse.ArgumentParser(description="WRF 原生变量提取、端点变化统计与 HX 廓线图。")
    parser.add_argument("--mode", choices=("csv", "extract"), default=RUN_MODE)
    parser.add_argument("--csv-dir", type=Path, default=CSV_DIR,
                        help="csv 模式中三份输入 CSV 所在目录。")
    parser.add_argument("--analysis-dir", type=Path,
                        help="分析结果目录；默认输入 CSV 目录下的 analysis。")
    args = parser.parse_args()
    if args.mode == "extract":
        extract()
        csv_dir = OUTPUT_DIR
    else:
        csv_dir = args.csv_dir
    analyse_and_plot(csv_dir, args.analysis_dir)


if __name__ == "__main__":
    main()
