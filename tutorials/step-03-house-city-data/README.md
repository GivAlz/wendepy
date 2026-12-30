# Step 3: Your City, Day Length, and Real Solar Data

> **Work in progress:** This tutorial is an early draft and will be expanded and refined in
> upcoming releases.

In [Step 1](../step-01-house-solar/README.md), we evaluated rooftop solar and a home battery using
synthetic solar and demand curves. In reality, solar output depends heavily on *where* you live:
latitude controls seasonal day length and sun angle, while local weather determines cloud cover.

## What this tutorial will cover

1. Picking a city by latitude and longitude.
2. Computing astronomical day length across the year from latitude.
3. Downloading real hourly solar data from open sources such as
   [PVGIS](https://re.jrc.ec.europa.eu/pvg_tools/),
   [Renewables.ninja](https://www.renewables.ninja/), or Copernicus ERA5.
4. Loading a downloaded CSV into `ModelBuilder` (with `Source` provenance).
5. Comparing how latitude and climate change optimal solar sizing, curtailment, and battery payback.

## Status

**To be completed.** This tutorial is planned as one of the next additions after `v0.1.0`. For
now, continue to [Step 2: A Small Power Grid](../step-02-power-grid/README.md).
