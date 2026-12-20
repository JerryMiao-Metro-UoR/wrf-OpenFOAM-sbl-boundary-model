"""Run the complete pressure-gradient experiment. Safe to launch with Spyder %runfile."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGES = ("preflight", "inputs", "continuous", "qnse_day1", "qnse_day2",
          "direct_day1", "direct_day2", "momentum", "collect")


def source_hashes():
    return {str(p.relative_to(HERE)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(HERE.rglob("*.py")) if "results" not in p.relative_to(HERE).parts}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def resolve_inputs(config):
    data = (HERE / config["data_directory"]).resolve()
    for case in config["cases"]:
        case["wrf"] = str((data / case["wrf"]).resolve())
    for name in ("era5_mnth", "era5_moda"):
        config[name] = str((data / config[name]).resolve())
    paths = [case["wrf"] for case in config["cases"]] + [config["era5_mnth"], config["era5_moda"]]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError("Set data_directory in run_config.json. Missing files:\n" + "\n".join(missing))
    config["input_signatures"] = {p: {"size_bytes": Path(p).stat().st_size,
                                            "mtime_ns": Path(p).stat().st_mtime_ns} for p in paths}
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "run_config.json"))
    parser.add_argument("--check", action="store_true", help="Validate all 50 inputs and pressure stencils; no integrations")
    parser.add_argument("--resume", type=Path, help="Continue an interrupted output directory; completed stages are retained")
    args = parser.parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = HERE / config_path
    settings = resolve_inputs(json.loads(config_path.read_text(encoding="utf-8-sig")))
    hashes = source_hashes()
    if args.resume:
        output = args.resume.resolve()
        manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest["settings"] != settings or manifest["source_hashes"] != hashes:
            raise ValueError("Resume requires unchanged configuration, source files and raw inputs. Start a new run after edits.")
        run_id = manifest["run_id"]
    else:
        run_id = "pg_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output = (HERE / settings.get("output_directory", "results") / run_id).resolve()
        output.mkdir(parents=True, exist_ok=False)
        manifest = {"run_id": run_id, "settings": settings, "source_hashes": hashes,
                    "forcing_identity": {"method": "wrf_horizontal_pressure_gradient",
                        "reference_height_agl_m": 400.0, "height_independent": True},
                    "completed_stages": [], "completed": False}
    (output / "logs").mkdir(exist_ok=True)
    write_json(output / "run_manifest.json", manifest)
    payload = dict(settings, run_id=run_id, result_directory=str(output))
    write_json(output / "resolved_config.json", payload)
    stages = STAGES[:1] if args.check else STAGES
    print(f"Run: {run_id}\nResults: {output}", flush=True)
    for index, stage in enumerate(stages, 1):
        if stage in manifest["completed_stages"]:
            print(f"[{index}/{len(stages)}] {stage}: already complete", flush=True)
            continue
        log = output / "logs" / f"{stage}.log"
        print(f"[{index}/{len(stages)}] {stage} ...  (details: {log})", flush=True)
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, str(HERE / "run_stage.py"), stage,
                                     str(output / "resolved_config.json")],
                                    cwd=HERE, stdout=stream, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            manifest["failed_stage"] = stage
            write_json(output / "run_manifest.json", manifest)
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-24:])
            raise RuntimeError(f"Stage {stage} failed; no later stages were run.\n{tail}\n"
                               f'Resume after resolving the input/runtime problem: python run_all.py --resume "{output}"')
        manifest["completed_stages"].append(stage)
        manifest.pop("failed_stage", None)
        write_json(output / "run_manifest.json", manifest)
        print(f"  {stage}: complete", flush=True)
    manifest["completed"] = all(s in manifest["completed_stages"] for s in STAGES)
    write_json(output / "run_manifest.json", manifest)
    print("Input checks passed; no model integration performed." if args.check else "All experiments and figures complete.")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
