# Methods and reproduction

## Forcing

The study samples five longitude segments along 20° N from 47.2° E to 51.7° E. The code reconstructs pressure from P + PB, geopotential height from (PH + PHB)/g, and potential temperature from T + 300 K.

For each central cell the reference plane is 400 m above its terrain. The neighbouring profiles are interpolated in log pressure to the **same altitude above mean sea level**. This avoids interpreting hydrostatic differences over sloping terrain as horizontal forcing. The local displacement matrix accounts for grid orientation.

The segment means of −(∂p/∂x)/ρ and −(∂p/∂y)/ρ give eastward and northward accelerations aₓ and aᵧ. The geostrophic components are uɡ = aᵧ/f and vɡ = −aₓ/f. These values apply throughout the column. This offline diagnostic approximates the large-scale forcing without reproducing the discrete WRF momentum operator.

## Calibration and transfer

Day one uses four hourly fits from 17 to 21 UTC with next-hour comparisons. The 21–22 UTC interval provides the final next-hour comparison. Day two reuses the frozen coefficients. Keep the reduced QNSE and direct WRF targets separate when interpreting scores. Agreement with one target need not imply agreement with the other.

## Running and auditing

1. Configure the [four inputs](../data/README.md). Start from the repository root. The 21 files in modules/ depend on one another.
2. Run `python run_all.py --check` for 50 date, interval and segment combinations. Check the pressure stencils in `checks/pressure_gradient_cells.csv`.
3. Run `python run_all.py` for the complete experiment. The [runner](../run_all.py) launches [isolated stages](../run_stage.py) for input screening, continuous comparisons, the two calibration routes, momentum diagnostics and collection.
4. Inspect `run_manifest.json` and `resolved_config.json` in the run directory. Compare the frozen parameters in `qnse/day1/frozen_parameters.json` and the corresponding direct route before comparing transfer scores.
5. To resume, pass the actual run folder to `python run_all.py --resume results/pg_RUN_ID`. Changes to the recorded input signatures, settings or source hashes require a fresh run.
6. Use `python redraw_B1.py` for the potential-temperature figure alone. It requires the real inputs.

## Scope and provenance

The 21 modules originally uploaded in commit d11ceb8 matched the archived pressure-gradient package. This layout restores the entry points and configuration, generalises local path defaults and incorporates the separately archived Appendix B.1 plotting correction. [Source records](../source_provenance.json) describe the historical baseline. The [archive manifest](../data/manifest.json) identifies the original package, not the current GitHub download. The separate GABLS experiments and supplementary Table E.4 analysis are outside this package.
