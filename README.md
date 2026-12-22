# Simplified micro-model of the PUP unreinforced masonry walls in OpenSeesPy

This repository contains the model and analysis code of the paper

> S. Aryal, *Blind prediction and local optical-field comparison of a simplified
> micro-model for unreinforced masonry walls*, Bulletin of Earthquake
> Engineering (revised manuscript, under review).

The model is a two-dimensional simplified micro-model: elastic quadrilateral
units joined by zero-length links (a normal spring, a cohesive shear spring and
a friction floor per link). It is calibrated on one wall of the EPFL PUP dataset
(PUP2), frozen, and used without any change to predict three further walls
(PUP3, PUP4, PUP5) under their own recorded drift histories. The frozen model is
then compared with the LED displacement fields of PUP2, PUP3 and PUP5.

**Version 2.0.0** (December 2026) is the code of the revised paper.
Version 1.0.0 (August 2026) is the code of the submitted version; it is kept in
the repository history and on Zenodo.

---

## 1. Requirements

- Python 3.12. Every result of the paper was obtained on Windows with
  Python 3.12 and OpenSeesPy 3.8.0.0.
- The packages pinned in `requirements.txt`:

  ```
  python -m pip install -r requirements.txt
  ```

Run the scripts from a command prompt (`cmd`), not from an IDE: OpenSees prints
many solver messages, and `2>nul` at the end of a command (Windows; `2>/dev/null`
on Linux and macOS) hides them without changing any number.

## 2. Experimental data (not included)

The data are those of Petry and Beyer (2015), *Cyclic test data of six
unreinforced masonry walls with different boundary conditions*, Zenodo,
<https://doi.org/10.5281/zenodo.8443> (CC BY-SA 4.0). They are not included
here; see `DATA.md`. In short:

1. Download and extract the dataset, and put its wall folders (`PUP1` ... `PUP6`)
   in a folder named `Data` **next to** this repository:

   ```
   <any folder>/
     pup_wall/                 this repository
     Data/
       PUP2/processed_data/PUP2_conventional_at_LS.asc
       PUP2/processed_data/PUP2_LED_C01_R01_at_LS.asc  ...
       PUP3/ ...
   ```

2. Copy the workbook `PUP_force_displ_hystereses_incl_vert_displ.xls` of the
   dataset into `pup_wall/data/` (create the folder).

To keep the wall folders elsewhere, change `BASE_DIR` in `Codes/optical_data.py`
(and see `DATA.md`).

## 3. Layout

```
pup_wall/
  Codes/                    model and shared modules; run every command from here
    model_builder.py          mesh, links, boundary conditions, solver (up to 12 halvings)
    interface_laws.py         link laws (normal spring, cohesive spring, friction floor)
    recorded_protocol.py      reads the recorded drift histories (.xls)
    stage2_recorded_harness.py  reduces a record to its reversal peaks
    blind_predict.py          shared functions for the frozen wall (build_calibrated, ...)
    optical_data.py, wall.py  read the LED fields and the conventional channels
    benchmarks.py             base rotation and shear-fraction decomposition
    model_optical_compare.py  drives the model to each optical load step
    mesh_sensitivity.py       refined meshes and the pushover mesh study
    fig1_specimen_schematic.py, fig2_load_protocol.py, fig3_model_schematic.py
    Easier codes/             Section 2 checks, link-law checks, calibration,
                              blind predictions, Figs. 4-6
    Diagnostics/              Sections 5 and 6: error sources, energy, optical comparison
    scratch/                  cyclic mesh check (Section 3.1)
  docs/
    material_properties.csv   material and link parameters (read by interface_laws.py)
    wall_test_matrix.csv      published test summary (read by benchmarks.py)
  results/                  outputs are written here
  data/                     put the .xls workbook here (not in the repository)
```

`Codes/blind_predict.py` is a shared module. Its own command line drives the
records as published (not re-zeroed), as in version 1.0.0; the blind predictions
of the paper are made with `Codes/Easier codes/blind_predict_Shristi.py`.

## 4. Which script gives which result

All commands are run from `Codes/`. Run times are approximate, for one run on the Windows computer.

| Paper | Command (from `Codes/`) | Output |
|---|---|---|
| Section 2: $H_0/H$ of PUP1, axial force at load step 1 | `python "Easier codes\sec2_checks_Shristi.py" ..\..\Data` | screen |
| Fig. 1 | `python fig1_specimen_schematic.py ..\results\figures\specimen_schematic_rev.png` | that file |
| Fig. 2 | `python fig2_load_protocol.py ..\results\figures\load_protocol_PUP2-6_rev.png` | that file |
| Fig. 3 | `python fig3_model_schematic.py ..\results\figures\fig3_model_schematic_rev.png` | that file |
| Section 3.1: mesh study, pushover | `python mesh_sensitivity.py 2 v` and `python mesh_sensitivity.py 2 h` | screen |
| Section 3.1: mesh study, two cycles to ±0.36% | `python scratch\mesh_cyclic_check.py all` | `results\mesh_check_*.csv` |
| Section 3.3: single-link checks of the laws | `python interface_laws.py` | screen, `results\figures\day3_*.png` |
| Sections 3.4 and 3.5: damage rule, middle-joint stiffness | `python "Easier codes\check_link_law_Shristi.py"` | screen |
| Fig. 4 | `python "Easier codes\fig_interface_Shristi.py"` | `results\figures\fig_interface_laws.pdf` |
| Table 8, Fig. 5 | `python "Easier codes\fig_pup2_calibration.py" 2>nul` (about 4 min); footnote a of Table 8: add `--as-published` | `results\figures\fig_pup2_calibration.pdf` and three `.csv` curves |
| Sections 4.2 and 4.3: calibration runs, parameter checks, shear laws | `python "Easier codes\check_calibration_Shristi.py" calib`, `probe`, `laws`, `pairs` (about 20 min) | screen |
| Table 9, Fig. 6 | `python "Easier codes\blind_predict_Shristi.py" PUP3 2>nul` (11 min), then `PUP4` (5 min) and `PUP5` (4 min) | `results\blind_predict\`, `results\figures\blind_PUPx_overlay.png` |
| Table 10 "Pushover", Fig. 7, Section 5.2 ($2f_u$ in the first course), Section 5.3 (energy) | `python Diagnostics\section5_runs.py all 2>nul` | `results\diagnostics\s5_*`, `fig7_pup3_four_curves.png` |
| Table 10 "No damage"; Section 5.2: base forces, damage off in one spring type, share of the friction floors | `python Diagnostics\probe_reversal_forces.py PUP3 --diag both_off --dstep 0.0125 --drift-offset auto 2>nul` (about 10 min); likewise `--diag none` and `normal_off`, each for PUP3, PUP4 and PUP5, and `shear_off` for PUP3 | `results\diagnostics\reversal_*.csv` |
| Section 6, Figs. 8-10 | `python Diagnostics\section6_runs.py all PUP2 2>nul`, likewise PUP3 and PUP5; for the no-damage PUP2 run of Section 6.4 add `--variant nodamage`; then `python Diagnostics\section6_figs.py` | `results\diagnostics\s6_*`, `results\figures\fig8_*`, `fig9_*`, `fig10_*` |

The "Frozen" column of Table 10 is Table 9. The error parts of Table 10 follow
from the four peak-force columns (backbone = pushover against test, cycling =
no damage against pushover, damage = frozen against no damage).

**Order.** The rows are independent, except that `section5_runs.py` runs its
parts in the order needed (`energy` and `fig7` use the curves of `pushover` and
`recorded`), and `section6_figs.py` needs `section6_runs.py` for PUP2, PUP3 and
PUP5 first.

## 5. Frozen configuration and solver

The configuration frozen after the PUP2 calibration is described in Section 4.4
of the paper. No material, damage or
stiffness parameter differs among the walls; the only per-wall inputs are those
of Table 4 of the paper and each wall's recorded drift history, re-zeroed by one
rule for every wall (Section 3.2). Runs that depart from the frozen
configuration (no damage, $2f_u$ in the first course, damage off in one spring
type) are diagnostics; they change the model in memory for that run only.

The solver halves a failed step up to 12 times (Section 3.2). The monotonic
pushovers give identical forces on different computers. In the cyclic runs, the
recovery sequence after some load reversals can differ between computers
(Section 7 of the paper). Each blind run writes a solver log
(`results/blind_predict/PUPx_solver_log.txt`) that lists every step on which the
recovery sequence was needed.

## 6. Changes from version 1.0.0

- Every recorded drift history is re-zeroed where the horizontal loading begins
  (Section 3.2); the blind runs use 0.0125 mm steps and up to 12 halvings.
- New scripts for the revision: calibration and shear-law checks, link-law
  checks, Fig. 4 and Fig. 5 (`Easier codes/`); the sources of the error, the
  energy and Fig. 7 (`Diagnostics/section5_runs.py`, `probe_reversal_forces.py`);
  the optical comparison of Section 6 and Figs. 8-10 (`Diagnostics/section6_*.py`).
- The folders follow the layout in which the code was run (`Codes/`, with
  `results/` and `docs/` next to it). The scripts of version 1.0.0 in `Figures/`
  and `Diagnostics/` belong to the submitted version and are not part of this
  version.

## 7. Licence and citation

The code is released under the MIT Licence (`LICENSE`). The experimental data
are not part of this repository and keep their own licence (CC BY-SA 4.0); cite
Petry and Beyer (2015), <https://doi.org/10.5281/zenodo.8443>.

If you use this code, please cite the paper and this repository's Zenodo
archive (`CITATION.cff`).
