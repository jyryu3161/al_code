# Changes

## 0.2.0 · 2026-12-26

### Reproduction
- Added a CPU-only analysis path for the two recorded primary screens. It checks 131,072 requests and 366,947 poses, rebuilds the 60 assignments, exports the first 20 priorities and regenerates seven tables and four main figures.
- Added full-pool acquisition replay, optional fingerprint and UMAP refitting, and a portable archive of numeric model weights and a separate audit of saved Chemprop checkpoints and training history.
- Added three isolated installation profiles, a CPU replay container, upstream engine hash checks and a portable GNINA launcher.

### Screening
- Added `aldock init`, `aldock screen`, `aldock prioritize`, strict YAML validation and a generated JSON Schema. The original JSON interface remains available.
- Added configurable model, schedule, geometry, similarity and clustering settings. Default plan serialization matches the archived campaign. The two-target protocol observes 15 acquisitions on a 20-step schedule.
- Added purchase-tier export and optional tier-specific response checks. The assignment lock and original cluster IDs remain unchanged.
- Added synthetic integration tests and a small artificial site for optional engine tests. CI never requests study data.

## 0.1.3 · archived code

[Source snapshot](https://github.com/jyryu3161/al_code/commit/c51b358f25747bc4fd22d10f6cf3a21e78257dc1), Git tree `5e8cbc16d0f4ec4ddb9438268309726e24468e00`. The retrospective archive includes the study engine, checkpoint and queue verification, nomination procedure and optional comparison tools. The historical release is preserved in the Git history. The recorded study predates the new interface.
