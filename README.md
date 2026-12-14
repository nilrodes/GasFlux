# GasFlux: EK80 gas-flux and bubble-size analysis

Version 2.0.0. Gas flow of a single submarine bubble stream from static, broadband split-beam
echosounder recordings (Simrad EK80 WBT Tube, ES38-18DK, 35–45 kHz) made from land-fast sea ice.
The code accompanies Rodes et al., *Acoustic monitoring and flux quantification of submarine gas
seeps from land-fast sea ice*.

Version 2 replaces the two notebooks of version 1.0.0 (tag `v1.0.0`) with a tested Python package.
The method changed: bubble size now comes from beam-compensated single targets instead of from Sv.

## Method

For each ping and 0.5 m depth layer, the echo-integrated backscatter is corrected for the beam
pattern at the angle of the bubble stream, converted to a bubble number with the single-target size
distribution of that layer, and multiplied by the measured rise speed. See
[docs/method.md](docs/method.md) for the equations and [docs/calibration.md](docs/calibration.md)
for the sphere calibration.

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
```

## Data

The raw recordings, calibration and CTD profiles are not in this repository. They are published at
[doi:10.5281/zenodo.23261427](https://doi.org/10.5281/zenodo.23261427).

```bash
uv run python scripts/download_data.py --data-root /path/to/GasFlux_data
```

Then copy `config/paths.example.yaml` to `config/paths.local.yaml` and set `DATA_ROOT` to that
folder. Station settings are in `config/stations.yaml`.

## Run (station EK-07, the station reported in the paper)

```bash
uv run python -m gasflux.rise_velocity EK-07   # rise speed
uv run python scripts/run_station.py EK-07     # flux per ping and layer
uv run python scripts/uncertainty.py EK-07     # sensitivities and Monte Carlo
uv run python scripts/make_figures.py EK-07    # Figure 8
```

Results are written to `outputs/`.

`scripts/video_shape.py` derives the bubble aspect ratio from GoPro footage of the EK-07 seep. The
video is not part of the public dataset; the resulting distribution is in
`config/video_shape_ek07.csv`.

## Result and limitations

Station EK-07: about 4 mmol CH4 min⁻¹ (about 90 mL min⁻¹ at STP), scenario range 2–6 mmol min⁻¹.
This is a model-dependent estimate for one stream. It has not been validated against a reference
flow or optically measured bubble sizes.

- Overlapping echoes can pass the single-target criteria and look like larger bubbles. In synthetic
  streams with 0.7–3.4 bubbles per layer the flow was overestimated by 14–79 %, so the end-to-end
  synthetic recovery test fails for dense streams.
- A single stream angle neglects the lateral spread of the bubbles (flow could be 16–47 % higher).
  Compensating each sample with its own angle gives 6.0–9.6 mmol min⁻¹, regarded as an upper bound.
- Bubble shape matters: an aspect ratio of 1.5 or 2.3 instead of 1.8 changes the flow by +25 % or
  −25 %, and spherical bubbles would double it.
- The gas is assumed to be pure CH4 (ideal gas). No gas geochemistry is available.
- Stations EK-04 and EK-06 are configured, but no results from them are reported: their streams were
  in the beam only part of the time.

## Tests

```bash
uv run pytest
```

Some tests need the raw data. The expected failures (`xfail`) document the dense-stream bias.

## Licence and citation

Code, documentation and data are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
see [LICENSE](LICENSE). Please cite the software
([doi:10.5281/zenodo.23413038](https://doi.org/10.5281/zenodo.23413038), all versions) and the
article; see [CITATION.cff](CITATION.cff).
