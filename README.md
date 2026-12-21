# Lava-Tube-Heat-Flow-Model
Modifying 1D heat flow model developed by Paladino, 2023.

1D explicit finite-difference model of heat conduction through a lava tube roof on Earth or the Moon. The surface is driven by ERA5 solar flux and 2 m air temperature, and loses heat through radiation and convection. On the Moon, the model uses two layers: regolith over basalt.

## Requirements

```bash
pip install numpy pandas matplotlib xarray netCDF4 imageio tqdm
```

## Input data

You need an ERA5 single-level timeseries NetCDF file that contains `ssrd` (surface solar radiation downwards) and `t2m` (2 m temperature) with a `valid_time` coordinate. You can download it from the [CDS archive](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries?tab=overview).

## Usage

```bash
python lava_tube_heat_flow.py --Earth --roof_thickness 5 --regolith_thickness 0 \
    --lower_boundary_type insulated --T_basalt 300 --epsilon 0.95 \
    --days 365 --starting_date 2020-06-02_06:00 --repeat day \
    --plot_interval 250 --ERA5_input_path data/Tabernacle_ERA5_ts.nc
```

This example runs a 5 m basalt roof on Earth for 365 days, repeating the first day of ERA5 forcing.

## Arguments

| Argument | Required | Description |
|---|---|---|
| `--Earth` / `--Moon` | one of them | Selects the body. Use `--regolith_thickness 0` for Earth. |
| `--roof_thickness` | yes | Basalt roof thickness (m) |
| `--regolith_thickness` | yes | Regolith thickness (m) |
| `--T_basalt` | yes | Initial column temperature (K) |
| `--epsilon` | yes | Surface emissivity (0–1) |
| `--lower_boundary_type` | yes | `insulated` (no flux) or `fixed` (constant temperature) |
| `--T_lower` | if `fixed` | Lower boundary temperature (K) |
| `--days` | yes | Simulation length (days) |
| `--starting_date` | yes | Start time in UTC, formatted `YYYY-MM-DD_HH:MM` |
| `--repeat` | yes | `day`, `year`, or `none`. Loops the first day or year of the forcing. |
| `--plot_interval` | yes | Timesteps between animation frames. Lower values give smoother GIFs but slower runs. |
| `--ERA5_input_path` | yes | Path to the ERA5 NetCDF file |
| `--nx` | no | Number of grid points. The default spacing is 0.1 m, and overriding it may cause instability. |
| `--output_dir` | no | Output folder. The default is `output/<YYYYMMDD_HHMMSS>/`. |

## Outputs

- `animation.gif`: temperature–depth profile alongside the solar forcing over time
- `surf_temp.csv`: time (s), surface temperature (K), incoming solar flux, and outgoing radiative flux (W/m²)
- `run_parameters.csv`: all input arguments for the run

## Notes

- The timestep is chosen automatically as the largest stable value for the explicit scheme.
- Each run needs some spin-up time to reach equilibrium, depending on roof and regolith thickness. Check the GIF and increase `--days` if needed.
- With `--repeat none` or `year`, the ERA5 file must cover the full simulation period.
- Thermal properties come from Fujii et al. (1973), Haenel & Zoth (1973), and Hayne et al. (2017). Convection uses a fixed h = 25 W m⁻² K⁻¹.
