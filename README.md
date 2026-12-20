# Stable boundary layers from WRF to CFD

**Zaishi Miao · MSc dissertation · University of Reading**

Can a single-column k–ε model reproduce turbulent transport from a reduced QNSE closure when both models receive the same forcing? This project tests whether five calibrated dissipation coefficients transfer across five spatial segments and two days. The intended application is to supply vertical profiles for CFD inlet conditions. The code runs the atmospheric column experiments. OpenFOAM coupling remains future work.

[Data access](data/README.md) · [Methods and reproduction](docs/methods.md) · [中文运行指南](RUN_GUIDE_ZH.md) · [论文图件索引](FIGURE_MAP.md)

## Try the model without external data

From the repository root, use Python 3.10 or later in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python examples/synthetic_column.py
```

The example diagnoses geostrophic wind from an artificial 5 × 5 pressure field and advances a k–ε column for 21 seconds. Expect approximately **6.751 m/s eastward** and **0.844 m/s northward** for the forcing. The script writes a 64-level CSV and a figure under `results/synthetic/`.

![Synthetic wind and potential temperature profiles before and after 21 seconds of integration](docs/synthetic.png)

The dashed lines show near-surface adjustment in a synthetic test. The plot is independent of the WSP data.

## Dissertation experiment

The study uses 17–22 UTC on 1 and 2 January 2024. It fits the coefficients on the first day, freezes them and tests them on the second day. In the dissertation's 21–22 UTC comparison on day two, the mean error score against reduced QNSE fell by **37.1%** relative to the original coefficients. This measures agreement with a model reference. It does not establish accuracy against observations or validate a CFD simulation.

**WSP UK provided the two trimmed WRF output files used in the dissertation.** They are excluded from this repository. See [input files and access](data/README.md) for the provider, ERA5 source and configuration. The published code has been checked with synthetic tests. The reported dissertation result has not been rerun with the original WRF inputs in this release.

After configuring all four input files, run the following commands.

```bash
python run_all.py --check
python run_all.py
```

## Inspect the implementation

| Task | Code |
| --- | --- |
| Reconstruct pressure at a common height and diagnose geostrophic wind | [Pressure gradients](modules/wrf_pressure_gradient.py) |
| Map WRF levels to column inputs | [Native profiles](modules/wrf_native_inputs.py) |
| Compare reduced QNSE and k–ε | [QNSE pipeline](modules/qnse_pipeline.py) and [column solver](modules/somrath_cuxart_three_model_full_time_comparison.py) |
| Fit on day one and evaluate transfer | [Walk-forward calibration](modules/wrf_multislice_walkforward_calibration.py) and [frozen evaluation](modules/wrf_second_file_frozen_evaluation.py) |
| Diagnose the momentum budget | [Momentum diagnostics](modules/momentum_core.py) |

## Run the checks

```bash
python -m unittest discover -s tests -v
python tests/test_theta_audit_axes.py
```

These tests cover pressure-gradient geometry and sign, QNSE handoff, momentum diagnostics and the Appendix B.1 axis correction. They run without external datasets.
