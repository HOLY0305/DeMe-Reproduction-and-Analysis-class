# Third-party source attribution

This repository archives the DeMe CIFAR-10 reproduction, extensions, experiments, and study materials. It is **not the official DeMe repository**.

- **DeMe: Decouple-Then-Merge** — official project: https://github.com/MqLeet/DeMe , pinned historical commit `13d74a81b73706ec1dfea8c0ad08f395acba24f3`. Its official source snapshot is kept locally under `vendor/deme_official_pinned` but not republished in this public repository because the upstream repository does not provide a clear license grant.
- **Hugging Face Diffusers** — https://github.com/huggingface/diffusers , licensed under Apache-2.0. Historical locally patched copies are kept separately under `vendor/deme_local_patched`; the full patched snapshot is not included in this public Git history.
- **CIFAR-10** — dataset by Alex Krizhevsky et al. The full dataset and FID reference statistics are not part of this GitHub commit.

Original training/evaluation scripts, study records, and method-specific experiments under `src/`, `docs/`, `data/` reflect this project's history. Some experiments require the corresponding upstream code, historical patches, software environment, and model weights for exact replay. See `docs/reproducibility/V2/REPRO_RUNBOOK.md` and the SHA-based model registry.

**No umbrella license is implied.** Code and assets remain subject to their respective upstream rights and permissions. Do not assume that repository visibility grants permission to redistribute third-party models, datasets, or software.
