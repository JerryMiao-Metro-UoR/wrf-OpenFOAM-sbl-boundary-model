"""Drive the column with an analytic pressure field. No external data required."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Reuse the artificial 5 x 5 grid and column inputs used in the regression suite.
sys.path.insert(0, str(ROOT / "tests"))
from test_pressure_gradient import artificial_wrf, diagnose, F
from test_solver_diagnostics import BASE, REAL, artificial_real_input


def main():
    pressure = diagnose(artificial_wrf(slope=(0.0001, -0.0008)))
    ug, vg = pressure["ug_m_s"], pressure["vg_m_s"]
    cfg = replace(BASE.CONFIG, total_time_s=21., dt_s=.2, save_interval_s=.2,
                  profile_times_h=(), f_cor=F)
    inputs = replace(artificial_real_input(cfg), ug_proxy_m_s=np.full(2, ug),
                     vg_proxy_m_s=np.full(2, vg))
    case = replace(REAL.REAL_CASE, time_varying_large_scale_wind=True,
                   time_varying_surface_theta=True, time_varying_roughness=True)
    out = REAL.run_kepsilon_real(cfg, BASE.ORIGINAL_COEFFICIENTS, inputs, case)
    z = out["z_primary"]
    fields = [out[k][i] for k in ("U", "theta") for i in (0, -1)]
    table = np.column_stack([z, *fields])
    if not np.isfinite(table).all():
        raise ValueError("Non-finite synthetic profile")
    folder = ROOT / "results" / "synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "profiles.csv", table, delimiter=",", comments="",
               header="height_m,speed_initial_m_s,speed_final_m_s,theta_initial_K,theta_final_K")
    print(f"Synthetic forcing (m/s): ug={ug:.3f}, vg={vg:.3f}")
    print(f"Wrote {len(z)} levels to {folder / 'profiles.csv'}")

    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 4.1), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, pair, label in zip(axes, (fields[:2], fields[2:]),
                               ("Wind speed (m/s)", "Potential temperature (K)")):
        ax.plot(pair[0], z, color="#123755", lw=2, label="Initial")
        ax.plot(pair[1], z, color="#bd491d", lw=1.8, ls="--", label="After 21 s")
        ax.set(xlabel=label, ylim=(0, 60))
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlim(264.965, 265.005)
    axes[1].ticklabel_format(axis="x", useOffset=False)
    axes[0].set_ylabel("Height (m)")
    axes[0].legend(frameon=False)
    fig.suptitle("Synthetic column · lowest 60 m", fontweight="bold")
    fig.savefig(folder / "profiles.png", dpi=150)


if __name__ == "__main__":
    main()
