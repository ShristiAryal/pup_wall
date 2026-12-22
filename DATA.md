# Data availability and setup

This repository contains **code only**. The experimental data it analyses are
not redistributed here and must be obtained from their own archive.

## Dataset

> Petry, S. and Beyer, K. (2015). *Cyclic test data of six unreinforced masonry
> walls with different boundary conditions* [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.8443

- **Licence:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
- **Size:** about 13 GB, distributed as split archives (`Data.part01.rar` ...),
  together with the workbook `PUP_force_displ_hystereses_incl_vert_displ.xls`
- **Contents:** quasi-static cyclic in-plane tests on six unreinforced masonry
  walls (PUP1-PUP6): conventional channels, LED (photogrammetric) positions and
  the force-drift histories.

## Setup

1. Download the archives and extract them (extracting `Data.part01.rar` with a
   tool that reads multi-part RAR archives unpacks the whole set).
2. Put the wall folders `PUP1` ... `PUP6` in a folder named `Data` next to this
   repository:

   ```
   <any folder>/
     pup_wall/      this repository
     Data/
       PUP1/processed_data/...
       PUP2/processed_data/...
       ...
   ```

   The code reads, for each wall, from `Data/PUPx/processed_data/`:
   - `PUPx_conventional_at_LS.asc` (conventional channels at each load step) and
     `PUPx_conventional.asc` (continuous record);
   - `PUPx_LED_Ccc_Rrr_at_LS.asc` (LED positions at each load step) and
     `PUPx_LED_Ccc_Rrr.asc` (continuous LED records, for the reference state).
3. Copy `PUP_force_displ_hystereses_incl_vert_displ.xls` into `pup_wall/data/`
   (create the folder). It holds the recorded force-drift history of each wall
   (one sheet per wall) that drives the calibration and the blind predictions.

To keep the wall folders elsewhere, change `BASE_DIR` in `Codes/optical_data.py`,
give `sec2_checks_Shristi.py` the data folder as its argument, and give
`section6_figs.py` the option `--data <folder>`. The workbook is read from
`pup_wall/data/` by every script that uses it.

The code does not download the data; this is the one manual step of
reproduction.

## Licensing note

The **code** is released under the MIT Licence (see `LICENSE`). The
**experimental data** belong to their authors and are licensed CC BY-SA 4.0 by
them; they are neither included in nor relicensed by this repository.
