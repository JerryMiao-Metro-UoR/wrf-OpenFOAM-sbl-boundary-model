# Input files and access

## WRF output

WSP UK supplied two trimmed WRF-Chem v4.5.2 output files for the MSc project with WSP UK and Ricardo. This repository does not redistribute those files. Please direct requests for the fields, final run namelists and permission to reuse them to WSP UK. Availability is subject to the provider's approval.

- `wrfout_d01_2024-01-01_00_00_00_trimmed.nc`
- `wrfout_d01_2024-01-02_00_00_00_trimmed.nc`

The solver needs hourly records from 17 through 22 UTC and surrounding grid cells for horizontal pressure differences. Keep the staggered wind and geopotential levels intact. The final WRF namelist is relevant to rerunning WRF itself. The column workflow reads existing output.

## ERA5 surface roughness

Source: Copernicus Climate Change Service (2019), [ERA5 monthly averaged data on single levels from 1940 to present](https://doi.org/10.24381/cds.f17050d7), Climate Data Store. Follow the product's attribution and licence terms.

Select January 2024, the global 0.25° grid and forecast surface roughness (`fsr`). Obtain both monthly means by hour of day (all 24 UTC hours) and the monthly mean. Use NetCDF with dimensions valid_time, latitude and longitude. Rename the files if needed or edit the configuration.

| File | Role |
| --- | --- |
| `data_stream-mnth_stepType-avgua.nc` | Hourly roughness |
| `data_stream-moda_stepType-avgua.nc` | Monthly reference |

[Archived checksums](manifest.json) identify the original ERA5 conversions. Re-encoding NetCDF can change a checksum even when the physical values agree.

## Local layout

Place all four files together outside the checkout. By default the code looks one directory above the project. Set `data_directory` in [run_config.json](../run_config.json) to change this. Run `python run_all.py --check` before the full experiment. Avoid committing data, resolved paths or generated run folders.
