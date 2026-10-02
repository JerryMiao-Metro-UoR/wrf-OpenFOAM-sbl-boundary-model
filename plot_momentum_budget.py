"""Plot time-averaged momentum budgets, or redraw them from plain CSV caches.

All input tendencies must be in m s^-2.  Every panel uses the same horizontal
scale, displayed in m s^-1 h^-1, including the endpoint-tendency markers.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


BUDGET_FIELDS = (
    "mean_Cu", "mean_Cv", "mean_Tu", "mean_Tv", "mean_RHSu", "mean_RHSv",
    "endpoint_du_dt", "endpoint_dv_dt",
)
GROUP_FIELDS = ("date_utc", "hour_start", "route", "forcing_source")
U_COLOR = "#0072B2"
V_COLOR = "#D55E00"


def _validated_case(case: dict, zmax: float) -> dict:
    """Reject incomplete budgets instead of hiding invalid entries in a plot."""
    result = {"segment_id": int(case["segment_id"])}
    z = np.asarray(case["z_m"], dtype=float)
    if z.ndim != 1 or not len(z) or not np.all(np.isfinite(z)):
        raise ValueError("z_m must be a nonempty, finite, one-dimensional array")
    if np.any(np.diff(z) <= 0):
        raise ValueError("Each segment must have strictly increasing heights")
    mask = (z >= 0.0) & (z <= zmax)
    if not np.any(mask):
        raise ValueError(f"S{result['segment_id']}: no levels in 0–{zmax:g} m")
    result["z_m"] = z[mask]
    for field in BUDGET_FIELDS:
        array = np.asarray(case[field], dtype=float)
        if array.shape != z.shape or not np.all(np.isfinite(array)):
            raise ValueError(f"S{result['segment_id']}: {field} must match z_m and be finite")
        result[field] = array[mask] * 3600.0
    return result


def plot_budget(
    cases: list[dict], output_stem: Path, title: str, zmax: float = 400.0,
    tendency_limit_m_s_h: float | None = None,
) -> list[Path]:
    """Save a rows-by-three budget figure as PDF and PNG (300 dpi).

    Each row is one segment.  Columns show the Coriolis/pressure-gradient
    residual, turbulent acceleration, and their sum.  The last column also
    shows the independent endpoint tendency.  No interpolation is used.
    """
    if not cases:
        raise ValueError("At least one segment is needed")
    if not np.isfinite(zmax) or zmax <= 0:
        raise ValueError("zmax must be positive and finite")
    prepared = [_validated_case(case, zmax) for case in cases]
    identifiers = [case["segment_id"] for case in prepared]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Each plot must contain each segment at most once")

    largest = max(float(np.max(np.abs(case[key])))
                  for case in prepared for key in BUDGET_FIELDS)
    # A zero budget still needs a defined axis.  This fallback is used only
    # when every term and endpoint tendency is exactly zero.
    limit = 1.08 * largest if largest > 0 else 1.0
    if tendency_limit_m_s_h is not None:
        if not np.isfinite(tendency_limit_m_s_h) or tendency_limit_m_s_h <= 0:
            raise ValueError("tendency_limit_m_s_h must be positive and finite")
        if tendency_limit_m_s_h < largest:
            raise ValueError("Requested tendency limit would clip the budget curves")
        limit = float(tendency_limit_m_s_h)
    height = 2.42 * len(prepared) + 1.45
    style = {
        "font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(
            len(prepared), 3, figsize=(10.7, height), sharex=True, sharey=True,
            squeeze=False,
        )
        fig.subplots_adjust(
            left=0.10, right=0.985, bottom=0.87 / height,
            top=1.0 - 0.92 / height, wspace=0.16, hspace=0.16,
        )
        fig.suptitle(title, fontsize=12.5, y=1.0 - 0.13 / height)
        titles = (
            "Coriolis / pressure-gradient residual\n"
            r"$f(v-v_g),\quad -f(u-u_g)$",
            "Turbulent acceleration\n"
            r"$-\partial_z\overline{u'w'},\quad -\partial_z\overline{v'w'}$",
            "Total tendency\n" + r"$C+T$ and endpoint check",
        )
        for column, heading in enumerate(titles):
            axes[0, column].set_title(heading, pad=10)
        pairs = (
            ("mean_Cu", "mean_Cv"),
            ("mean_Tu", "mean_Tv"),
            ("mean_RHSu", "mean_RHSv"),
        )
        for row, case in enumerate(prepared):
            z = case["z_m"]
            for column, (u_key, v_key) in enumerate(pairs):
                ax = axes[row, column]
                ax.axvline(0.0, color="0.50", linewidth=0.65, zorder=1)
                ax.plot(case[u_key], z, color=U_COLOR, linewidth=1.6, zorder=3)
                ax.plot(case[v_key], z, color=V_COLOR, linewidth=1.6, zorder=3)
                if column == 2:
                    # All levels are retained; marker size keeps the check
                    # readable without introducing a second vertical sampling.
                    ax.plot(case["endpoint_du_dt"], z, linestyle="none",
                            marker="o", markersize=3.5, markerfacecolor="none",
                            markeredgecolor=U_COLOR, markeredgewidth=0.85, zorder=4)
                    ax.plot(case["endpoint_dv_dt"], z, linestyle="none",
                            marker="s", markersize=3.4, markerfacecolor="none",
                            markeredgecolor=V_COLOR, markeredgewidth=0.85, zorder=4)
                ax.set_xlim(-limit, limit)
                ax.set_ylim(0, zmax)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3), useMathText=True)
                ax.grid(axis="y", color="0.88", linewidth=0.55)
                if column == 0:
                    ax.set_ylabel(f"S{case['segment_id']}\nHeight AGL (m)")
                if row == len(prepared) - 1:
                    ax.set_xlabel(r"Tendency (m s$^{-1}$ h$^{-1}$)")

        handles = [
            Line2D([0], [0], color=U_COLOR, lw=1.6, label=r"$u$ terms (time mean)"),
            Line2D([0], [0], color=V_COLOR, lw=1.6, label=r"$v$ terms (time mean)"),
            Line2D([0], [0], linestyle="none", color=U_COLOR, marker="o",
                   markerfacecolor="none", markersize=4, label=r"$\Delta u/\Delta t$"),
            Line2D([0], [0], linestyle="none", color=V_COLOR, marker="s",
                   markerfacecolor="none", markersize=4, label=r"$\Delta v/\Delta t$"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.53, 0.04 / height), columnspacing=1.7,
                   handlelength=2.0, fontsize=10)
        stem = Path(output_stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        outputs = [stem.with_suffix(suffix) for suffix in (".pdf", ".png")]
        try:
            for output in outputs:
                fig.savefig(output, dpi=300, facecolor="white")
        finally:
            plt.close(fig)
    return outputs


def plot_cache(
    cache_directory: Path, output_directory: Path, zmax: float = 400.0,
    segments: list[int] | None = None,
) -> list[Path]:
    """Group *_profiles.csv caches by date, starting hour, and model route."""
    files = sorted(path for path in Path(cache_directory).rglob("*_profiles.csv")
                   if path.name == "budget_profiles.csv"
                   or re.fullmatch(r"S\d+_profiles\.csv", path.name))
    if not files:
        raise FileNotFoundError(f"No budget_profiles.csv or S*_profiles.csv files in {cache_directory}")
    required = {*GROUP_FIELDS, "segment_id", "z_m", *BUDGET_FIELDS}
    frames = []
    for file in files:
        frame = pd.read_csv(file)
        if "forcing_source" not in frame:
            frame["forcing_source"] = "legacy_unspecified"
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{file}: missing columns {', '.join(sorted(missing))}")
        frames.append(frame[list(GROUP_FIELDS) + ["segment_id", "z_m"] + list(BUDGET_FIELDS)])
    data = pd.concat(frames, ignore_index=True)
    if data[list(GROUP_FIELDS) + ["segment_id", "z_m"]].isna().any().any():
        raise ValueError("Cache group identifiers, segment IDs, and heights must not be missing")
    if data.duplicated([*GROUP_FIELDS, "segment_id", "z_m"]).any():
        raise ValueError("Duplicate segment/height records: select one cache directory per replay run")
    if segments is not None:
        data = data[data["segment_id"].isin(segments)]
    if data.empty:
        raise ValueError("No cached segments match the requested selection")

    outputs = []
    for (date, hour, route, forcing_source), group in data.groupby(list(GROUP_FIELDS), sort=True):
        cases = []
        for segment, profile in group.groupby("segment_id", sort=True):
            profile = profile.sort_values("z_m")
            case = {"segment_id": int(segment), "z_m": profile["z_m"].to_numpy()}
            case.update({field: profile[field].to_numpy() for field in BUDGET_FIELDS})
            cases.append(case)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{date}_{hour}_{route}_{forcing_source}")
        try:
            hour_int = int(hour)
            interval = f"{hour_int:02d}:00–{(hour_int + 1) % 24:02d}:00 UTC"
        except (ValueError, TypeError):
            interval = f"start {hour} UTC"
        title = f"{date} | {interval} | {route} | {forcing_source.replace('_', ' ')}"
        outputs.extend(plot_budget(cases, Path(output_directory) / f"momentum_budget_{safe}", title, zmax))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-cache", type=Path, required=True,
                        help="Directory containing *_profiles.csv files; searched recursively")
    parser.add_argument("--output-dir", type=Path, default=Path("momentum_budget_figures"))
    parser.add_argument("--zmax", type=float, default=400.0)
    parser.add_argument("--segments", type=int, nargs="+", default=None,
                        help="Optional segment IDs, e.g. --segments 1 4 5; default is all cached segments")
    args = parser.parse_args()
    for output in plot_cache(args.from_cache, args.output_dir, args.zmax, args.segments):
        print(output)


if __name__ == "__main__":
    main()
