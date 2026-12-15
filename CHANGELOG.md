# DFIS Changelog

## Halftime clock synchronization — 2026-12-15

### Fixed
- ESPN halftime detection now checks type.name, description, detail and shortDetail. It no longer assumes the enum name itself contains HALFTIME.
- The live clock interpolation anchor is refreshed while a match is PAUSED, preventing the halftime duration from being added as elapsed match time when play resumes.

### Unchanged
- One-minute lightweight polling, 15-minute probability snapshots, key-event-triggered updates and the final-15-minute cadence remain separate and unchanged.

---

## Live timeline and chart reliability — 2026-12-15

### Fixed
- Probability-chart expanded state and interaction handlers no longer leak when switching between matches; same-match refreshes preserve the user's current chart view.
- A polling batch containing different key-event classes now produces separate event reports. Unprocessed events remain pending instead of being marked as seen prematurely.
- Existing mixed-event snapshots are inspected for secondary events that were shown only as badges; missing event-specific reports are recovered automatically, and their badges no longer appear twice.
- Live score and clock are reconciled upward when ESPN key-event evidence is newer than its scoreboard header, using both the current event feed and the persisted event ledger.
- The match row is synchronized even when no new probability snapshot is due.
- Pending 30-minute checkpoints remain eligible after goal/card reports and are emitted on the next eligible scheduler pass.

### Unchanged
- Prediction formulas, Poisson probabilities, Bayesian evidence weights, ELO, model learning and the existing 15-minute/key-event trigger cadence are unchanged.

---

## Backend scheduler update — 2026-12-15

### Changed
- Manual match refreshes, player-stat backfills, learning bootstrap and metadata repair now queue instead of immediately failing with a global `busy` response.
- A queued manual operation pauses new automatic `/tick` runs. An active tick yields after the current match's persistence work is complete, then the manual operation takes the lock.
- Unprocessed due matches remain eligible for the next scheduled tick; the scheduler resumes automatically after the manual queue drains.
- Automatic polling cadence, 15-minute live nodes, event-trigger rules, probability calculations, snapshots, ELO and post-match learning logic are unchanged.

### Safety
- Running writes are not force-cancelled or interrupted mid-match.
- The priority gate is process-local; existing database deduplication remains responsible for cross-worker duplicate protection.

---

## V4.01 — 2026-12-15

### Stable release
- Added explicit cup competition round labels to the fixture list for all currently scheduled cup-style competitions.
- Added a nullable `round_label` field to `matches_history`; the scheduler updates it from ESPN event round/stage metadata when available.
- Fixtures are grouped by competition and explicit round. Unknown rounds remain unlabelled rather than being inferred from dates or tournament format.
- Added normalized Chinese labels for common knockout rounds, group/league phases, qualifying rounds and first/second legs.
- Updated the internal frontend build identifier to `DFIS-20261215.14`.
- This is display metadata only: prediction calculations, probability snapshots, team ratings, ELO, post-match learning and historical prediction data are unchanged.

### Compatibility
- ESPN does not expose a usable round label for every event. Coverage is therefore best-effort and source-dependent; missing values remain NULL.
- The database migration is additive and does not rewrite existing match or prediction records.

---

# DFIS Changelog

## V4.00 — 2026-12-15

### Stable release
- Promoted the DFIS website release label to `V4.00` (stable).
- Updated the frontend version badge and internal version dialog to `V4.00`.
- Updated the internal build identifier to `DFIS-20261215.13`.
- This is a release/version alignment only; prediction algorithms, probability calculations, team ratings, post-match learning, database schemas, match records, and prediction snapshots are unchanged.

### Compatibility
- The stable label identifies the current website release baseline. It does not certify prediction accuracy or guarantee third-party data-source availability.
- No database migration or historical data rewrite is required for this version-label update.

---

## V3.9.3 — 2026-12-15

### Stable release
- Promoted the website frontend from Beta to the stable release label `V3.9.3`.
- This release finalizes the currently deployed frontend experience; no prediction-engine, probability, learning, or database behavior is changed by the version-label promotion.
- Updated the frontend internal build identifier to `DFIS-20261215.12`.
- Kept the version information dialog focused on the user-facing version and internal build identifier; update details remain in the separate announcement dialog.

### Compatibility
- This is a frontend release designation. It does not certify prediction accuracy or imply that backend services and third-party data sources have independent stability guarantees.
- Existing match records, prediction snapshots, model parameters, and learning data are not migrated or rewritten by this release.

---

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
