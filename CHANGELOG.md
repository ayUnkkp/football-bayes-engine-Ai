# DFIS Changelog

## V3.8.0C Beta — 2026-12-15

### Changed
- Improved light-mode text contrast and semantic text colors.
- Improved score-matrix readability in light mode with dark text and lighter probability heatmap surfaces.
- Recolored the 8+ tail-probability panel and the DFIS combined-prediction panel for light mode.
- Updated the frontend version badge and internal build identifier to `DFIS-20261215.05`.

### Compatibility
- No prediction-engine, Poisson, Bayesian, ELO, machine-learning, in-play update, or post-match learning logic was changed in this release.
- Dark-mode styling and page layout/interaction behavior were intended to remain unchanged.

## Versioning policy

- Numeric version: `MAJOR.MINOR.PATCH`.
- Letter suffix: release iteration within the same numeric version.
- `A`: initial release; `B`: feature iteration; `C`: UI/experience iteration; `D`: stability/maintenance iteration.
- UI and prediction-engine versions are tracked separately. A UI-only release must not imply a prediction-engine version change.
- Increment the numeric version when the scope moves to a new feature/minor release or a major architecture/algorithm release; do not use letter suffixes as a substitute for numeric version changes.
