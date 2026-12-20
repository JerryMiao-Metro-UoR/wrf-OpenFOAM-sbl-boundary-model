"""Internal stage worker: isolated processes prevent solver/scoring monkeypatch leakage."""
from __future__ import annotations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "modules"))


def stage_settings(settings, route, day):
    output = Path(settings["result_directory"])
    case = settings["cases"][day - 1]
    return {"wrf_file": case["wrf"], "era5_mnth_roughness_file": settings["era5_mnth"],
            "era5_moda_roughness_file": settings["era5_moda"],
            "output_directory": str(output / route / f"day{day}"),
            "date_utc": case["date"], "walk_forward": dict(settings["walk_forward"], date_utc=case["date"]),
            "frozen_parameters_file": str(output / route / "day1" / "frozen_parameters.json"),
            "qnse_parameters_file": str(output / "qnse" / "day1" / "frozen_parameters.json"),
            "make_hx": True, "hx_hours": list(range(settings["walk_forward"]["first_hour_utc"], settings["walk_forward"]["final_hour_utc"])),
            "include_qnse_in_hx": True, "run_id": settings["run_id"]}


def main():
    stage, filename = sys.argv[1:]
    settings = json.loads(Path(filename).read_text(encoding="utf-8"))
    root = Path(settings["result_directory"])
    if stage == "preflight":
        from rerun_checks import preflight
        preflight(settings, HERE)
    elif stage == "inputs":
        from source_figures import run
        config = dict(settings, output_directory=str(root / "inputs"), first_hour=17, last_hour=22,
                      corridor={"target_lat": 20.0, "lon_min": 47.2, "lon_max": 51.7,
                                "n_segments": 5, "latitude_band_half_width_cells": 1})
        run(config, HERE)
    elif stage == "continuous":
        from continuous_comparison import run
        run(settings, HERE)
    elif stage.startswith("qnse_"):
        import qnse_pipeline
        day = int(stage[-1])
        qnse_pipeline.run_stage(stage_settings(settings, "qnse", day), HERE,
                               "first_file" if day == 1 else "second_file")
    elif stage.startswith("direct_"):
        import wrf_direct_runtime as direct
        day = int(stage[-1])
        func = direct.run_first if day == 1 else direct.run_second
        func(stage_settings(settings, "direct", day), HERE)
    elif stage == "momentum":
        from momentum_stage import run
        config = dict(settings, output_directory=str(root / "momentum"),
                      qnse_parameters_file=str(root / "qnse/day1/frozen_parameters.json"),
                      direct_parameters_file=str(root / "direct/day1/frozen_parameters.json"),
                      segments=[1, 2, 3, 4, 5], routes=["qnse_fit", "wrf_fit"])
        run(config, HERE)
    elif stage == "collect":
        from rerun_checks import collect
        collect(settings, HERE)
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
