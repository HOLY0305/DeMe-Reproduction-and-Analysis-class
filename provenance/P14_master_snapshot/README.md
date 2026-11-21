# DeMe Project Master Archive — README

This archive contains a P0–P13 technical handoff assembled on 2026-11-16 from existing project records. It includes Markdown documentation, 133 FID event rows, machine-readable comparison/cost/model/source registries, 259 lightweight evidence copies, and 20 project-owned code/script copies.

## Recommended reading order

1. `00_MASTER_INDEX.md`
2. `01_PROJECT_OVERVIEW_AND_GOALS.md`
3. `02_FULL_PROJECT_TIMELINE_P0_P13.md`
4. `03_PAPER_CODE_AND_MODEL_PROVENANCE.md`
5. `04_FULL_DEME_TECHNICAL_IMPLEMENTATION.md`
6. `05_TRAINING_AND_SAMPLING_PROTOCOLS.md`
7. `06_ALL_EXPERIMENTS_AND_RESULTS.md`
8. `07_BASE_AND_SAMPLER_SENSITIVITY.md`
9. `08_POOLED_AND_L2SP_STUDIES.md`
10. `09_ENGINEERING_ISSUES_AND_FIXES.md`
11. `10_COMPUTE_COST_AND_ASSET_REGISTRY.md`
12. `11_REPRODUCIBILITY_GUIDE.md`
13. `12_FINAL_RESEARCH_FINDINGS_AND_LIMITATIONS.md`
14. `13_WORK_HANDOFF_GUIDE.md`

The primary machine-readable FID table is `data/all_experiments.csv`; `data/fid_master_matrix.csv` is the compact main-results matrix. Source files are listed in both `data/source_code_registry.csv` and `data/source_code_registry.json`. The original model weights, full training checkpoints, generated PNG collections, feature caches, and Python environment are deliberately excluded. Their original Linux paths and available hashes are listed in the registries.

The archive is an evidence and writing handoff. It is not a newly run experiment, a strict numerical reproduction of the paper's FID 3.51, or a finished course paper/PPT. P0–P4 records are incomplete and explicitly labeled. Protocols P50, P100 legacy, and P100 corrected are kept separate.

## Windows handoff

The requested `F:\CLASS\生成式\验收\DEME_PROJECT_MASTER_ARCHIVE_20261115` destination was not synchronized from this server: the existing Linux `/mnt` NFS mount returned `Stale file handle`. The mount was not repaired or changed. The completed ZIP remains at `deliverables/DEME_PROJECT_MASTER_ARCHIVE_20261115.zip`; its sibling `.sha256` file contains the checksum for manual transfer and verification.
