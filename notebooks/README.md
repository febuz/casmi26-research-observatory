# Unified CASMI26 notebook (M1-M9 + BIO lane)

`casmi26_unified_m1_m9.ipynb` is generated from `unified/part1..5.py` by `python notebooks/unified/build.py` (60 cells, no outputs stored).
`python notebooks/unified/test_unified.py` executes the real notebook under both profiles and probes the profile gate
(needs `numpy scipy pandas rdkit lightgbm nbformat nbclient ipykernel`; `mlflow` optional).

## Status, stated plainly
* **Runs end to end on generated data only** (`DATA_MODE=synthetic`: isomer families, so mass alone cannot solve a list). Output files are prefixed `synthetic_` and the audit says `SYNTHETIC_SMOKE_NOT_A_CASMI_SCORE`. No CASMI number is claimed; the 0.70 target is reported `NOT_PROVEN`.
* **M8 and M9 are pending slots.** Their definition was not found in the supplied notebooks or searchable repositories. `define_module()` swaps in a real implementation. `M8P` (analog spectral-library matching) is a disabled, clearly provisional assumption.
* **Not exercised with real assets** (listed in `audit.json -> untested_real`): spectra loader, V39 library manifest loader, LOTUS/NPAtlas loader, DreaMS/UltraMS/FPNet backends, ICEBERG/GLACIER scorers, BIO2/BIO3 parquet loaders, xtb quantum dimension, Track B CSV adapter, CUDA path.
* BIO4 (metabolic network) and BIO5 (cross-scale mapping) are pending slots, matching the inactive flags of the V39 `BIO5-11100` pattern (that reading of the pattern is an inference).

## Profiles and provenance
* `CASMI_PROFILE=own_only` (default): any third-party source raises `PermissionError`.
* `CASMI_PROFILE=trackb_public`: the Track B stack (V66AG lineage, STRAT, analog fusion, MassGuard, neural rank-1 swap) enters **only as the ranked-list output of the verbatim public notebooks** via `TrackBAdapter`; its code is not copied. Several of its components are CC BY-NC-SA 4.0 / NC, and the Track B notebook records that the sanpier stack may be used in 1 of the 2 final submissions. Licences marked `verified=False` in the source registry still need owner confirmation.
