"""Original Ch5 preliminary 17–22 UTC transfer, with pressure forcing only changed."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import numpy as np
import pandas as pd


def run(settings, package_root):
    import WRF_case_trimodel_v4 as real
    import somrath_cuxart_three_model_full_time_comparison as base
    output = Path(settings["result_directory"]) / "continuous"
    output.mkdir(parents=True, exist_ok=True)
    first = settings["cases"][0]
    # This preliminary run used 47.2–48.3 E, not the five-slice S1 interval.
    rc = replace(real.REAL_CASE, wrf_file=first["wrf"],
        era5_mnth_roughness_file=settings["era5_mnth"],
        era5_moda_roughness_file=settings["era5_moda"],
        start_utc=f"{first['date']} 17:00:00", end_utc=f"{first['date']} 22:00:00",
        target_lat_deg=20.0, lon_min_deg=47.2, lon_max_deg=48.3,
        output_directory=str(output), show_figures=False)
    cfg, data = real.prepare_real_case(rc)
    real.install_real_case_surface_layer()
    original = real.run_kepsilon_real(cfg, base.ORIGINAL_COEFFICIENTS, data, rc)
    modified = real.run_kepsilon_real(cfg, base.COEFFICIENTS, data, rc)
    qnse = real.run_qnse_real(cfg, base.QNSE, data, rc)
    base.plot_three_model_reference_comparison(modified, original, qnse, cfg,
        output / "three_model_reference_comparison_real.png")
    real.plot_three_model_surface_timeseries_real(original, modified, qnse, data, cfg,
        output / "three_model_surface_timeseries_real.png")
    profiles, surface = [], []
    for label, out in (("somrath_original", original), ("ideal_fit", modified), ("QNSE", qnse)):
        for variable, grid in (("u", "z_primary"), ("v", "z_primary"), ("U", "z_primary"),
                               ("theta", "z_primary"), ("k", "z_secondary"),
                               ("epsilon", "z_secondary"), ("Km", "z_secondary")):
            if variable in out:
                for z, value in zip(out[grid], out[variable][-1]):
                    profiles.append(dict(model=label, variable=variable, z_m=z, value=value))
        for i, t in enumerate(out["time_s"]):
            surface.append(dict(model=label, elapsed_seconds=t, ustar_m_s=out["ustar"][i]))
    pd.DataFrame(profiles).to_csv(output / "final_profiles.csv", index=False)
    pd.DataFrame(surface).to_csv(output / "surface_timeseries.csv", index=False)
    (output / "metadata.json").write_text(json.dumps({"run_id": settings["run_id"],
        "real_case": asdict(rc), "physical_numerical_config": asdict(cfg),
        "forcing_source": "pressure_gradient", "continuous_initialization": True,
        "coefficient_search_performed": False}, indent=2), encoding="utf-8")
