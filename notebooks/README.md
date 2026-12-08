# Unified CASMI26 notebook (M1-M9 + BIO lane)

`casmi26_unified_m1_m9.ipynb` is generated from `unified/part1..5.py` by `python notebooks/unified/build.py` (60 cells, no stored outputs).

## Real data only
There is **no synthetic mode and no fallback**. Without the inputs, cell 5 stops with `FileNotFoundError ... there is no synthetic fallback`.
Required under `CASMI_INPUT` (default `/kaggle/input`): `train.parquet` (columns `normalized_smiles, adduct, precursor_mz, ms2_mzs, ms2_normalized_intensities`),
`training_candidate_catalog.parquet` (`smiles, mass`), the V39 NP library (`kingdom_mask.npy` + `meta.parquet`) and, with `bio_flags=11100`,
`m2_enzyme_orthology.parquet` / `m3_molecule_alphafold.parquet`. Optional: a `*structure_cache*.parquet` (`smiles, metric_key, canonical_smiles`).
Env: `CASMI_PROFILE` (`own_only`|`trackb_public`), `CASMI_N_QUERIES` (dev queries, default 2000), `CASMI_WRITE_SUBMISSION=1` (rerun only, pinned RDKit 2026.03.3 required).

## Conventions taken from the private source repository
Ranking unit = query (`molecule_id`); identity = `metric_key` (RemoveStereochemistry -> canonical tautomer -> InChIKey[:14]); metric = **MRR@25**;
submission = `molecule_id` + up to 25 SMILES joined by `;`, unique per `metric_key`; molecule-split everywhere (held-out identities masked from the library, ridge, neighbours and rules).

## M7: seven frameworks and the reduction funnel
Chemical, physical, quantum-mechanical, electronic-structure, stoichiometric, stability/energy, spectral consistency. Each concrete test has one rule ID in one framework; only applicable hard FAILs remove candidates; missing evidence is UNKNOWN or NOT_APPLICABLE. Cell 37 reports per population (retrieved lists and generated candidates, never mixed): N0, sequential Nj with conditional survival, union F = N0 - N7, unresolved U, R = 100(1 - N7/N0)% with the range [F/N0, (F+U)/N0], order dependence and 1/k (Shapley) attribution, plus truth retention. Written to `m7_funnel.json` and `audit.json`. No reduction percentage exists until that cell has run on real data.

## M8 and M9
* **M8** = analogue support through spectral neighbours in the training library (monograph ch. 120 section 4). The repository also uses "M8" for the later automatic *decision layer* (routing/abstention); that is **not** implemented here and the owner must say which meaning governs.
* **M9** has no definition anywhere I could read: pending slot, `define_module()` hot-swap.

## What has and has not been verified
* Verified in this repo without any data (`CASMI_ALLOW_RDKIT_MISMATCH=1 python notebooks/unified/test_unified.py`): 60 cells, all compile, no undefined names, fail-fast without inputs, metric-identity invariants (stereo/tautomer), descriptors, generator recovery of a methylation, status algebra, slot neutrality, profile gate.
* **Not run on real data**: everything that touches spectra (M1, M3-M5, M8, fusion, CV, ablation, audit). First real run happens on Kaggle; expect to fix schema details there. Scores are dev-CV on a sample of train identities, never leaderboard scores; the 0.70 target stays `NOT_PROVEN` until measured.
* Untested adapters/paths are listed in `audit.json -> untested` (DreaMS/UltraMS/FPNet, ICEBERG/GLACIER, Track B CSV, CUDA, hidden-test path). QM-1 uses GFN2-xTB via `tblite` (checked here on caffeine: gap 3.36 eV); on Kaggle the tblite wheel must be attached offline, otherwise QM-1 stays UNKNOWN.

## Profiles and provenance
`own_only` (default) raises on any third-party source. `trackb_public` admits Track B only as the ranked-list output of the verbatim public notebooks (never copied code); several of its components are CC BY-NC-SA 4.0 / NC. Track tags (`A`, `B`, `S`, `R`) follow datamodel v1; licences marked `verified=False` need owner confirmation.
