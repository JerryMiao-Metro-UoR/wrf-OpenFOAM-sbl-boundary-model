"""Redraw Appendix B.1 without running a column integration or calibration.

Place this file in wrf_pressure_gradient_rerun, beside run_all.py, and replace
modules/source_figures.py with the corrected copy supplied in this patch.
Then run this file in Spyder, or run: python redraw_B1.py

After one successful redraw, --payload PATH.npz replays the exact saved arrays
and needs neither WRF nor ERA5 files. Keep the companion PATH.json beside it.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def load_plotter(package):
    modules = package / "modules"
    path = modules / "source_figures.py"
    if not path.is_file():
        # Also permit payload replay directly from the downloaded patch folder.
        path = package / "source_figures.py"
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find the patched source_figures.py under {package}")
    sys.path.insert(0, str(modules))
    spec = importlib.util.spec_from_file_location("b1_source_figures", path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    if not hasattr(source, "_visible_profile_x_values"):
        raise RuntimeError("Install the corrected modules/source_figures.py before redrawing.")
    return source


def replay_payload(source, payload_path, stem):
    metadata = json.loads(payload_path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported theta-audit payload schema.")
    cases = []
    with np.load(payload_path, allow_pickle=False) as arrays:
        for item in metadata["cases"]:
            prefix = item["array_prefix"]
            get = lambda name: np.array(arrays[f"{prefix}_{name}"], copy=True)
            cfg = SimpleNamespace(domain_height_m=item["domain_height_m"],
                                  saved_z_primary=get("column_height_m"))
            inputs = SimpleNamespace(
                initial_native_height_m=get("native_height_m"),
                initial_native_theta_k=get("native_theta_K"),
                initial_theta=get("column_theta_K"),
                surface_theta_k=get("surface_theta_K"), wrf_theta2_k=get("theta_2m_K"))
            cases.append((item["date"], item["segment"], cfg, inputs, item["t00_K"]))
    base = SimpleNamespace(build_grid=lambda cfg: SimpleNamespace(z_primary=cfg.saved_z_primary))
    source._theta_audit(cases, base, stem)


def prepare_from_raw(source, package, config_path, output):
    settings = json.loads(config_path.read_text(encoding="utf-8-sig"))
    data = (package / settings["data_directory"]).resolve()
    for case in settings["cases"]:
        case["wrf"] = str((data / case["wrf"]).resolve())
    for name in ("era5_mnth", "era5_moda"):
        settings[name] = str((data / settings[name]).resolve())
    required = [Path(case["wrf"]) for case in settings["cases"]]
    required += [Path(settings[key]) for key in ("era5_mnth", "era5_moda")]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Set data_directory in run_config.json. Missing files:\n" + "\n".join(missing))

    # Identical to the existing run_stage.py inputs stage. Only the preparation
    # routine is called; native HX, screening, integrations and fits are omitted.
    settings.update(output_directory=str(output), first_hour=17, last_hour=22,
                    corridor=dict(target_lat=20.0, lon_min=47.2, lon_max=51.7,
                                  n_segments=5, latitude_band_half_width_cells=1))
    if len(settings["cases"]) != 2:
        raise ValueError("Figure B.1 requires the two original configured WRF dates.")
    edges = np.linspace(47.2, 51.7, 6)
    segments = {f"S{i+1}": (float(edges[i]), float(edges[i+1])) for i in range(5)}
    (output / "figures").mkdir(parents=True, exist_ok=True)
    for day in range(1, 3):
        (output / f"day{day}").mkdir(exist_ok=True)
    source._prepare_forcing(settings, output, segments)
    (output / "redraw_config.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv=None):
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=here)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--payload", type=Path, default=None)
    args = parser.parse_args(argv)
    package = args.package_root.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output or package / "results" / f"B1_redraw_{stamp}").resolve()
    source = load_plotter(package)
    stem = output / "figures" / "wrf_theta_reference_qc"
    if args.payload:
        replay_payload(source, args.payload.resolve(), stem)
    else:
        config = args.config or package / "run_config.json"
        prepare_from_raw(source, package, config.resolve(), output)
    print(f"B.1 saved: {stem.with_suffix('.png')}")
    print(f"Vector PDF: {stem.with_suffix('.pdf')}")
    print("No column integration or coefficient fitting was run.")


if __name__ == "__main__":
    main()
