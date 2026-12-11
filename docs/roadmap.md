# DFIS development roadmap

This roadmap reflects the `dfis-rebuild` codebase audited at commit
`e74f01721676e80b446d1c9e5649db53f1890158`. It tracks implemented behavior
separately from planned work; a schema or policy contract is not evidence that a
scheduled production pipeline is running.

## Current foundation

- [x] Canonical fixtures and provider identities, with ESPN-first ingestion and
  field-level provenance.
- [x] Resumable monthly historical result backfill and per-match detail collection
  markers.
- [x] Team-by-match training facts, including scores, available xG/statistics, and
  source provenance.
- [x] Validated one-time seed of three completed seasons of five-league final scores
  from Football Charts (CC BY 4.0), linked to canonical matches and team facts with
  source attribution; successful seed advances the domestic history cursors.
- [x] Deterministic odds-independent Elo-style team update function, with separate
  long-term rating and decaying form. The function is not yet wired to database
  persistence or an exactly-once training job.
- [x] Six-hour refresh policy, fixture scheduling, backend-only writes, public
  read-only endpoints, and branch-scoped CI/Pages workflows.
- [x] Non-mutating retention gates that fail closed on missing match learning,
  incomplete archives, checksum/count mismatches, missing source sections, pending
  corrections, and protected anomalies. The gate is not connected to a cleanup job.

## Next milestones

### 1. Persist one versioned team-learning event per completed match

- Add an idempotency key on `(match_id, team_id)` and a monotonically increasing
  per-team learning version.
- Store before/after state, model version, applied-at time, and the evidence used.
- Update both teams and their event receipts atomically; skip or quarantine matches
  with incomplete or conflicting facts.
- Reconcile late score/stat corrections without silently applying a match twice.

The historical seed supplies score facts only. It does not update team strength
states or create learning events; those remain the next implementation milestone.

### 2. Add verified archive storage and controlled compaction

- Define the compressed archive format and its schema version.
- Archive canonical match data, provider provenance, team facts, enrichments,
  predictions, and learning receipts; verify restore checksum, row count, and section
  coverage before marking an archive ready.
- Keep full detail for the configured recent window (initially 90 days), compact
  older records, and retain a long-term team summary after the configured historical
  window (initially 730 days).
- Quarantine exceptional matches, score corrections, unresolved data quality issues,
  and extreme prediction errors from automatic compaction.
- Add dry-run reporting, bounded batches, audit logs, and rollback/recovery checks
  before enabling any delete operation.

### 3. Monitor model quality and data health

- Persist time-stamped pre-match forecasts separately from live updates.
- Compute chronological log loss, Brier score, calibration, and segment coverage by
  competition and forecast horizon.
- Compare model versions on held-out periods; alert on calibration drift, missing
  inputs, duplicate learning events, and suspicious forecast changes.
- Protect flagged matches and preserve the original forecast, inputs, and model
  version for review.

### 4. Complete football intelligence and analysis delivery

- Connect official/reputable news and press-conference sources with provenance,
  deduplication, and evidence status.
- Extract injury, rotation, lineup, tactical, and transfer claims without allowing
  unsupported AI summaries to change probabilities.
- Generate distinct pre-lineup, confirmed-lineup, halftime, and post-match analysis
  snapshots tied to immutable forecast versions.

## Acceptance rules

- No raw match detail is removed until its archive is restorable, its learning event
  is versioned for both teams, and all required sections and row counts reconcile.
- A protected or corrected match remains available for inspection until explicitly
  released from its hold.
- Team profiles and learning-version history survive detail compaction.
- Retention and learning jobs are idempotent, bounded, observable, and covered by
  unit tests plus migration checks before they are scheduled in production.
- Probability and archive changes are evaluated on chronological data; no betting
  odds or post-kickoff evidence may rewrite the model-only pre-match forecast.

## Current implementation boundary

The code in `app/data/lifecycle/retention.py` only returns a retention decision. It
does not create archives, update team profiles, or delete database rows. Migration
and job work must follow in the milestones above before any production cleanup is
enabled.
