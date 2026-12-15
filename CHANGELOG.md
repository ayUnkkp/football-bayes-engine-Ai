# DFIS Changelog

## V3.9.0 Beta — 2026-12-15

### Changed
- Improved team and competition identity presentation, including crest/logo display and alias matching.
- Improved match-list ordering stability when fixtures share the same kickoff time.
- Fixed match timeline presentation and mobile match-detail interaction issues.
- Improved light-mode text contrast, score-matrix readability, and prediction-panel colors.
- Updated the website version badge and internal build identifier to `DFIS-20261215.08`.
- Added a horizontally swipeable match-date selector above the fixture list, with the selected date retained across reloads.
- Date navigation includes past dates available in the loaded match history and limits upcoming dates to the feed's three-day forecast window.
- Combined date selection with the existing All / Live / Scheduled / Finished filters; selecting a past date keeps its matches visible instead of hiding them in the recent-history archive.
- Date navigation changes only fixture-list filtering and does not alter prediction, learning, or match-data collection logic.
- Added a versioned first-visit announcement dialog; each new announcement revision is shown once, can be dismissed, and remains accessible from the top-right exclamation button.
- Added a data-coverage notice and usage disclaimer for the UEFA Europa League and UEFA Conference League, clarifying that historical samples, lineup information, and live statistics may be incomplete or delayed.
- Updated the internal diagnostic build identifier to `DFIS-20261215.08`.

### Compatibility
- This is a website release label. It does not by itself assert that every backend prediction, learning, or live-update change has passed production validation.
- Existing prediction and match data are not intentionally migrated or rewritten by this version-label update.

## Previous release

## V3.8.0C Beta — 2026-12-15

### Changed
- Improved light-mode text contrast and semantic text colors.
- Improved score-matrix readability in light mode with dark text and lighter probability heatmap surfaces.
- Recolored the 8+ tail-probability panel and the DFIS combined-prediction panel for light mode.
- Updated the frontend version badge and internal build identifier to `DFIS-20261215.05`.

## Versioning policy

- Numeric version: `MAJOR.MINOR.PATCH`.
- Use a plain numeric version for a stable release.
- Use `Alpha` for early experimental builds, `Beta` for public testing, and `RC` for release candidates.
- Letter suffixes such as `A`, `B`, or `C` may identify iterations within the same numeric version when that is clearer than a new patch number.
- Choose the format that reflects the release stage; do not append a letter or stage label mechanically.
- The website displays one user-facing website version. Internal build identifiers are diagnostic metadata, not a second version number.
